"""Pure G2 command validation shared by preview and execution.

Arm poses use metres and xyzw quaternions; joint and gripper coordinates are
radians. These are native flange targets, never ARX grasp-centre coordinates.
"""
from copy import deepcopy

from ....core.contracts import (
    ROBOCOLISEUM_ACTION_TYPE as ACTION_TYPE,
    ROBOCOLISEUM_CHASSIS_UNAVAILABLE_REASON as CHASSIS_UNAVAILABLE_REASON,
    ROBOCOLISEUM_DEFAULT_OPTIONS as DEFAULT_OPTIONS,
    ROBOCOLISEUM_FRAME as FRAME,
    ROBOCOLISEUM_GRIPPER_MIN_RAD as GRIPPER_MIN_RAD,
    ROBOCOLISEUM_MAX_HORIZON as MAX_HORIZON,
    ROBOCOLISEUM_TCP as TCP,
    _robocoliseum_spec_body_sizes as _spec_body_sizes,
    _validate_robocoliseum_spec_command as _validate_spec_command,
    require_robocoliseum_controls as require_supported_controls,
    validate_robocoliseum_action as validate_action,
    validate_robocoliseum_command as validate_command,
    validate_robocoliseum_options as options,
    validate_robocoliseum_vector as vector,
)

ROBOT = "G2_omnipicker"
# robocoliseum.chassis_control only: the wheels field text of the robot_action command schema.
CHASSIS_WHEELS_DESCRIPTION = (
    "Base move [forward_m, left_m, yaw_rad]: one pose delta relative to the base pose at the start of this chunk, in "
    "that base_link frame (yaw counter-clockwise). The simulator follows only the last row, so every row must carry "
    "the same full delta (it is not split per row); the compiled chunk is padded with hold rows to the rows the move "
    "needs, and a move that cannot fit in 256 rows is refused. Allowed only with JOINT_ABS arm rows (holding the "
    "arms, carrying or pushing); EEF_ABS targets are refused with wheels, and settling is unavailable. Omitting "
    "wheels keeps the base at its last commanded pose. Base_link coordinates from before a move refer to the old "
    "base pose. robot_base_move builds this chunk for you.")
CAMERAS = ("head", "hand_left", "hand_right")


def wait_definition(default_timeout_s, description):
    """G2 wait is counted in official control rows, never a guessed duration.

    ``description`` is the tool description (wait_contract.WAIT_DESCRIPTION)."""
    return dict(type='function', name='robot_wait', description=description,
        inputSchema=dict(type='object', additionalProperties=False, required=['observation_id', 'native_steps'], properties={
            'observation_id': dict(type='string', description='Current formal observation reference; a stale reference is rejected before motion.'),
            'native_steps': dict(type='integer', minimum=1, maximum=MAX_HORIZON,
                description='Number of native control rows to consume, 1–256; required, no default. May end early at the official terminal signal.'),
            'timeout_s': dict(type='number', minimum=.1, maximum=300, default=default_timeout_s,
                description=f'Per-action wait deadline in seconds, default {default_timeout_s:g}. A timeout preserves uncertain execution and does not retry.'),
            'action_id': dict(type='string', description='Optional action identity for immutable replay; omission assigns one from the tool invocation.'),
        }))


def option_schema():
    """Shared public numeric knobs; defaults are also consumed by options()."""
    descriptions = {
        "position_tolerance_m": "Maximum measured flange position error in metres; default 0.01. Also bounds IK admission. No collision guarantee.",
        "orientation_tolerance_rad": "Maximum measured flange orientation error in radians; default 0.0872665 (5 degrees). Also bounds IK admission.",
        "joint_tolerance_rad": "Maximum per-joint measured arrival error in radians; default 0.02. A missed target stops later command rows.",
        "max_joint_step_rad": "Maximum joint-target increment per native action in radians; default 0.15. Targets are linearly interpolated in joint space, not Cartesian space.",
        "ik_iterations": "Maximum local vendor IK solves per EEF target; default 60, range 1–1000. Computation only; unreachable targets move nothing.",
        "gripper_tolerance_rad": "Optional maximum absolute measured gripper error in radians at the final request target; null (default) reports error without requiring gripper arrival. Closing on an object may prevent reaching zero: choose null when contact is intended.",
        "max_settle_rows": "Maximum additional confirmed native rows holding the final request targets until joint_tolerance_rad and, when set, gripper_tolerance_rad are met; default 0 (no added rows), range 0–255. Applies only after the complete requested route, not between stages. Earlier row errors still stop execution. Planned rows plus this allowance must not exceed 256. Every added row consumes the native task budget and the same action timeout; terminal/unknown/stop ends the action immediately. Relative wheels deltas are never replayed; settling is unavailable with wheels commands.",
    }
    schema = {name: dict(type="integer" if name == "ik_iterations" else "number",
                      **({"minimum": 1, "maximum": 1000} if name == "ik_iterations" else {"exclusiveMinimum": 0}),
                      default=value, description=descriptions[name]) for name, value in DEFAULT_OPTIONS.items()
              if name not in {"gripper_tolerance_rad", "max_settle_rows"}}
    schema['gripper_tolerance_rad'] = dict(type=['number','null'], exclusiveMinimum=0,
        default=None, description=descriptions['gripper_tolerance_rad'])
    schema['max_settle_rows'] = dict(type='integer', minimum=0, maximum=MAX_HORIZON-1,
        default=0, description=descriptions['max_settle_rows'])
    return schema


def command_schema(spec=None):
    """The model and backend share this single native command declaration.

    ``spec`` (a Season II EmbodimentSpec, robocoliseum.embodiment_profile) sizes the arm
    rows and body fields for that robot; None is the G2 declaration below."""
    if spec is not None:
        return _spec_command_schema(spec)
    def rows(size):
        return dict(type="array", minItems=1, maxItems=MAX_HORIZON,
                    items=dict(type="array", minItems=size, maxItems=size, items=dict(type="number")))
    arm = dict(type="object", additionalProperties=False, required=["kind", "values"], properties={
        "kind": dict(type="string", enum=["JOINT_ABS", "EEF_ABS"], description="Absolute seven-joint radians or native flange pose [x,y,z,qx,qy,qz,qw] in metres and unit xyzw. Both arms must use the same kind."),
        "base_link": dict(type="string", enum=[FRAME, "arm_base_link"], default=FRAME, description="EEF pose coordinate frame. Ignored for joint targets; both EEF arms must share it."),
        "values": dict(**rows(7), description="One absolute target per row. Both arms and grippers must have identical row counts, 1–256. Read measured residuals; dispatch is not arrival."),
    })
    jaw = rows(1)
    jaw["items"]["items"].update(minimum=GRIPPER_MIN_RAD, maximum=0)
    jaw["description"] = "Signed native gripper target radians per row: -0.785 open, 0 close. Keep the previous command to maintain a grasp; a measured aperture is not a commanded goal."
    props = {"left_arm": deepcopy(arm), "right_arm": deepcopy(arm),
             "left_effector": deepcopy(jaw), "right_effector": deepcopy(jaw)}
    for name, size, kind, description in (
        ("waist", 5, "JOINT_ABS", "Five absolute waist joint targets in radians, native observed joint order; omitted means retain current targets. EEF commands cannot simultaneously move the waist."),
        ("head", 3, "JOINT_ABS", "Three absolute head joint targets in radians, native observed joint order; omitted means retain current targets."),
        ("wheels", 3, "POSE_DELTA", "Per-row base delta [forward_m,left_m,yaw_rad], relative to the start of that native row. Currently unavailable: this adapter has no verified native chassis-controller binding. A chassis_states command-reference field does not establish motor/controller availability. Omit this field; any wheels request is rejected before dispatch."),
    ):
        props[name] = dict(type="object", additionalProperties=False, required=["values"], description=description,
                           properties=dict(kind=dict(type="string", const=kind, default=kind), values=rows(size)))
    return dict(type="object", additionalProperties=False,
                required=["left_arm", "right_arm", "left_effector", "right_effector"], properties=props)


_COUNT_WORDS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven"}


def _rows(size, low=None):
    low = size if low is None else low
    return dict(type="array", minItems=1, maxItems=MAX_HORIZON,
                items=dict(type="array", minItems=low, maxItems=size, items=dict(type="number")))


def _body_description(name, joints, units, retain):
    """Waist/head field text from the spec's joint names and units."""
    count = _COUNT_WORDS.get(len(joints), str(len(joints)))
    if all(unit == "rad" for unit in units):
        text = f"{count} absolute {name} joint targets in radians, native observed joint order; {retain}"
    else:
        order = ", ".join(f"{joint} ({unit})" for joint, unit in zip(joints, units))
        text = f"{count} absolute {name} targets in native order: {order}; {retain}"
    return text


def _spec_command_schema(spec):
    """command_schema for an EmbodimentSpec; for the G2 specs it equals the G2 declaration."""
    dof = spec.arm_dof
    word = _COUNT_WORDS.get(dof, str(dof)).lower()
    values = "One absolute target per row. Both arms and grippers must have identical row counts, 1–256. Read measured residuals; dispatch is not arrival."
    if dof != 7:
        values += f" JOINT_ABS rows have {dof} values (one per arm joint); EEF_ABS rows have 7 (x, y, z, qx, qy, qz, qw)."
    arm = dict(type="object", additionalProperties=False, required=["kind", "values"], properties={
        "kind": dict(type="string", enum=["JOINT_ABS", "EEF_ABS"], description=f"Absolute {word}-joint radians or native flange pose [x,y,z,qx,qy,qz,qw] in metres and unit xyzw. Both arms must use the same kind."),
        "base_link": dict(type="string", enum=[FRAME, "arm_base_link"], default=FRAME, description="EEF pose coordinate frame. Ignored for joint targets; both EEF arms must share it."),
        "values": dict(**_rows(max(dof, 7), min(dof, 7)), description=values),
    })
    jaw = _rows(1)
    jaw["items"]["items"].update(minimum=GRIPPER_MIN_RAD, maximum=0)
    jaw["description"] = "Signed native gripper target radians per row: -0.785 open, 0 close. Keep the previous command to maintain a grasp; a measured aperture is not a commanded goal."
    props = {"left_arm": deepcopy(arm), "right_arm": deepcopy(arm),
             "left_effector": deepcopy(jaw), "right_effector": deepcopy(jaw)}
    fields = []
    if spec.waist_joints:
        fields.append(("waist", len(spec.waist_joints), "JOINT_ABS", _body_description(
            "waist", spec.waist_joints, spec.waist_units,
            "omitted means retain current targets. EEF commands cannot simultaneously move the waist.")))
    if spec.head_joints:
        fields.append(("head", len(spec.head_joints), "JOINT_ABS", _body_description(
            "head", spec.head_joints, ("rad",)*len(spec.head_joints), "omitted means retain current targets.")))
    if spec.chassis:
        fields.append(("wheels", 3, "POSE_DELTA", "Per-row base delta [forward_m,left_m,yaw_rad], relative to the start of that native row. Currently unavailable: this adapter has no verified native chassis-controller binding. A chassis_states command-reference field does not establish motor/controller availability. Omit this field; any wheels request is rejected before dispatch."))
    for name, size, kind, description in fields:
        props[name] = dict(type="object", additionalProperties=False, required=["values"], description=description,
                           properties=dict(kind=dict(type="string", const=kind, default=kind), values=_rows(size)))
    return dict(type="object", additionalProperties=False,
                required=["left_arm", "right_arm", "left_effector", "right_effector"], properties=props)


def row_command(command, index):
    """Extract exactly one CoRobot action row without changing any coordinate."""
    result = {}
    for key, value in command.items():
        result[key] = ({**value, "values": [deepcopy(value["values"][index])]}
                       if isinstance(value, dict) else [deepcopy(value[index])])
    return result
