"""Shared v0.1 trust-boundary checks; unsupported motion stays unsupported."""

from copy import deepcopy
import hashlib
import json
import math
import uuid
from datetime import datetime, timezone

SCHEMA_VERSION = "0.1"
IDENTITY = ("run_id", "episode_id", "env_instance_id", "env_generation")
# Stable import paths for existing callers and archived source snapshots.
from .action_validation import (MAX_HOLD_NATIVE_STEPS, finite_vector, validate_gripper_motion,
    dual_path_shape, validate_gripper_events, validate_hold_native_steps, validate_arm_options,
    validate_dual_arm_progression, validate_action_speed)
OBSERVATION_PROFILES = (
    "rgb_proprio_v1", "rgb_proprio_calibrated_v1", "rgbd_proprio_calibrated_v1",
    "rgb_proprio_calibrated_synthetic_v1",
)

# RoboColiseum 纯数据动作契约常量（单一真相源，由 robot.backends.robocoliseum.contract 向下复用）。
ROBOCOLISEUM_FRAME = "base_link"
ROBOCOLISEUM_TCP = "G2_omnipicker/native-eef"
ROBOCOLISEUM_ACTION_TYPE = "RoboColiseumAction"
ROBOCOLISEUM_CHASSIS_UNAVAILABLE_REASON = "g2_chassis_control_unverified"
ROBOCOLISEUM_MAX_HORIZON = 256
ROBOCOLISEUM_GRIPPER_MIN_RAD = -.785
ROBOCOLISEUM_DEFAULT_OPTIONS = {
    "position_tolerance_m": .01,
    "orientation_tolerance_rad": math.radians(5),
    "joint_tolerance_rad": .02,
    "max_joint_step_rad": .15,
    "ik_iterations": 60,
    "gripper_tolerance_rad": None,
    "max_settle_rows": 0,
}


def validate_robocoliseum_vector(value, size, name):
    if (not isinstance(value, (list, tuple)) or len(value) != size
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in value)):
        raise ValueError("invalid_g2_" + name)
    return [float(x) for x in value]


def validate_robocoliseum_options(arguments):
    result = {name: arguments.get(name, default) for name, default in ROBOCOLISEUM_DEFAULT_OPTIONS.items()}
    for name in ROBOCOLISEUM_DEFAULT_OPTIONS.keys() - {"ik_iterations", "max_settle_rows"}:
        value = result[name]
        if name == 'gripper_tolerance_rad' and value is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("invalid_g2_" + name)
    if type(result["ik_iterations"]) is not int or not 1 <= result["ik_iterations"] <= 1000:
        raise ValueError("invalid_g2_ik_iterations")
    if type(result['max_settle_rows']) is not int or not 0 <= result['max_settle_rows'] < ROBOCOLISEUM_MAX_HORIZON:
        raise ValueError('invalid_g2_max_settle_rows')
    return result


def _robocoliseum_spec_body_sizes(spec):
    sizes = {}
    if spec.waist_joints:
        sizes["waist"] = len(spec.waist_joints)
    if spec.head_joints:
        sizes["head"] = len(spec.head_joints)
    if spec.chassis:
        sizes["wheels"] = 3
    return sizes


def _validate_robocoliseum_spec_command(command, spec):
    """按具身契约/spec 校验 RoboColiseum 动作命令字段与维度。"""
    required = {"left_arm", "right_arm", "left_effector", "right_effector"}
    sizes = _robocoliseum_spec_body_sizes(spec)
    if isinstance(command, dict):
        for name in ("waist", "head", "wheels"):
            if name in command and name not in sizes:
                raise ValueError("g2_" + name + "_not_on_this_robot")
    if not isinstance(command, dict) or not required <= command.keys() or command.keys() - required - set(sizes):
        raise ValueError("invalid_g2_command_fields")
    clean = deepcopy(command)
    horizon = None
    kinds, frames = set(), set()
    for name in ("left_arm", "right_arm"):
        block = clean[name]
        if not isinstance(block, dict) or set(block) - {"kind", "base_link", "values"}:
            raise ValueError("invalid_g2_arm_fields")
        kind, frame = block.get("kind"), block.get("base_link", ROBOCOLISEUM_FRAME)
        if kind not in ("JOINT_ABS", "EEF_ABS") or frame not in (ROBOCOLISEUM_FRAME, "arm_base_link"):
            raise ValueError("invalid_g2_arm_kind_or_frame")
        rows = block.get("values")
        if not isinstance(rows, list) or not 1 <= len(rows) <= ROBOCOLISEUM_MAX_HORIZON:
            raise ValueError("invalid_g2_horizon")
        if horizon is not None and len(rows) != horizon:
            raise ValueError("g2_row_count_mismatch")
        horizon = len(rows)
        block["values"] = [validate_robocoliseum_vector(row, spec.arm_dof if kind == "JOINT_ABS" else 7, name) for row in rows]
        if kind == "EEF_ABS" and any(abs(sum(x*x for x in row[3:]) - 1) > 1e-4 for row in rows):
            raise ValueError("g2_quaternion_must_be_unit_xyzw")
        block["base_link"] = frame
        kinds.add(kind)
        frames.add(frame)
    if len(kinds) != 1 or ("EEF_ABS" in kinds and len(frames) != 1):
        raise ValueError("g2_dual_arm_kind_or_frame_mismatch")
    for name in ("left_effector", "right_effector"):
        rows = clean[name]
        if not isinstance(rows, list) or len(rows) != horizon:
            raise ValueError("g2_row_count_mismatch")
        clean[name] = [validate_robocoliseum_vector(row, 1, name) for row in rows]
        if any(not ROBOCOLISEUM_GRIPPER_MIN_RAD <= row[0] <= 0 for row in rows):
            raise ValueError("g2_gripper_target_out_of_range")
    for name, size in sizes.items():
        if name not in clean:
            continue
        block = clean[name]
        kind = "POSE_DELTA" if name == "wheels" else "JOINT_ABS"
        if not isinstance(block, dict) or set(block) - {"kind", "values"} or block.get("kind", kind) != kind:
            raise ValueError("invalid_g2_" + name)
        rows = block.get("values")
        if not isinstance(rows, list) or len(rows) != horizon:
            raise ValueError("g2_row_count_mismatch")
        block["kind"] = kind
        block["values"] = [validate_robocoliseum_vector(row, size, name) for row in rows]
    return clean


def validate_robocoliseum_command(command, spec=None):
    """校验并返回规范化的 RoboColiseum 命令深拷贝；spec 为空时按默认 G2 规格校验。"""
    if spec is not None:
        return _validate_robocoliseum_spec_command(command, spec)
    required = {"left_arm", "right_arm", "left_effector", "right_effector"}
    if not isinstance(command, dict) or not required <= command.keys() or command.keys() - required - {"waist", "head", "wheels"}:
        raise ValueError("invalid_g2_command_fields")
    clean = deepcopy(command)
    horizon = None
    kinds, frames = set(), set()
    for name in ("left_arm", "right_arm"):
        block = clean[name]
        if not isinstance(block, dict) or set(block) - {"kind", "base_link", "values"}:
            raise ValueError("invalid_g2_arm_fields")
        kind, frame = block.get("kind"), block.get("base_link", ROBOCOLISEUM_FRAME)
        if kind not in ("JOINT_ABS", "EEF_ABS") or frame not in (ROBOCOLISEUM_FRAME, "arm_base_link"):
            raise ValueError("invalid_g2_arm_kind_or_frame")
        rows = block.get("values")
        if not isinstance(rows, list) or not 1 <= len(rows) <= ROBOCOLISEUM_MAX_HORIZON:
            raise ValueError("invalid_g2_horizon")
        if horizon is not None and len(rows) != horizon:
            raise ValueError("g2_row_count_mismatch")
        horizon = len(rows)
        block["values"] = [validate_robocoliseum_vector(row, 7, name) for row in rows]
        if kind == "EEF_ABS" and any(abs(sum(x*x for x in row[3:]) - 1) > 1e-4 for row in rows):
            raise ValueError("g2_quaternion_must_be_unit_xyzw")
        block["base_link"] = frame
        kinds.add(kind)
        frames.add(frame)
    if len(kinds) != 1 or ("EEF_ABS" in kinds and len(frames) != 1):
        raise ValueError("g2_dual_arm_kind_or_frame_mismatch")
    for name in ("left_effector", "right_effector"):
        rows = clean[name]
        if not isinstance(rows, list) or len(rows) != horizon:
            raise ValueError("g2_row_count_mismatch")
        clean[name] = [validate_robocoliseum_vector(row, 1, name) for row in rows]
        if any(not ROBOCOLISEUM_GRIPPER_MIN_RAD <= row[0] <= 0 for row in rows):
            raise ValueError("g2_gripper_target_out_of_range")
    for name, size in (("waist", 5), ("head", 3), ("wheels", 3)):
        if name not in clean:
            continue
        block = clean[name]
        kind = "POSE_DELTA" if name == "wheels" else "JOINT_ABS"
        if not isinstance(block, dict) or set(block) - {"kind", "values"} or block.get("kind", kind) != kind:
            raise ValueError("invalid_g2_" + name)
        rows = block.get("values")
        if not isinstance(rows, list) or len(rows) != horizon:
            raise ValueError("g2_row_count_mismatch")
        block["kind"] = kind
        block["values"] = [validate_robocoliseum_vector(row, size, name) for row in rows]
    return clean


def require_robocoliseum_controls(command, chassis=False):
    """校验命令所使用的控制端口是否受当前能力支持（默认拒绝 wheels）。"""
    if "wheels" in command and not chassis:
        raise ValueError(ROBOCOLISEUM_CHASSIS_UNAVAILABLE_REASON)
    return command


def validate_robocoliseum_action(action, spec=None, chassis=False):
    """校验 RoboColiseumAction 动作信封、参数选项与底层命令。"""
    if not isinstance(action, dict) or action.get("type") != ROBOCOLISEUM_ACTION_TYPE:
        raise ValueError("unsupported_g2_action_type")
    for field in ("action_id", "based_on_observation_id"):
        if not isinstance(action.get(field), str) or not action[field]:
            raise ValueError("missing_" + field)
    if action.get("mode") != "absolute" or action.get("frame_id") != ROBOCOLISEUM_FRAME or action.get("tcp_config_id") != ROBOCOLISEUM_TCP:
        raise ValueError("unsupported_g2_frame_tcp_or_mode")
    timeout = action.get("timeout_s")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("invalid_g2_timeout_s")
    validate_robocoliseum_options(action)
    if chassis:
        return require_robocoliseum_controls(validate_robocoliseum_command(action.get("command"), spec), chassis=True)
    if spec is not None:
        return require_robocoliseum_controls(validate_robocoliseum_command(action.get("command"), spec))
    return require_robocoliseum_controls(validate_robocoliseum_command(action.get("command")))


def validate_arm_queue_action(action, capabilities=None):
    from ..robot.motion.arm_queue_contract import validate_arm_queue_action as validate
    return validate(action, capabilities)


def new_id(prefix):
    return f"{prefix}-{uuid.uuid4().hex}"


def utc_now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def validate_identity(value):
    if value.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported_schema_version")
    for key in IDENTITY[:-1]:
        if not isinstance(value.get(key), str) or not value[key]:
            raise ValueError(f"invalid_{key}")
    generation = value.get("env_generation")
    if type(generation) is not int or generation < 1:
        raise ValueError("invalid_env_generation")


def validate_observation(value):
    from .observation_policy import DEPTH_FIELDS, DEPTH_STORAGE_FIELDS, PERMITTED_DEPTH_FIELDS, PRIVILEGED_FIELDS, allows_depth, has_calibration
    if not isinstance(value, dict):
        raise ValueError("observation_must_be_object")
    validate_identity(value)
    if value.get("world_kind") != "observed":
        raise ValueError("observation_requires_observed_world")
    if not value.get("observation_id") or not value.get("robot_state_ref"):
        raise ValueError("missing_observation_or_robot_state")
    profile = value.get("observation_profile", "rgb_proprio_v1")
    if not isinstance(profile, str) or profile not in OBSERVATION_PROFILES:
        raise ValueError("unsupported_observation_profile")
    forbidden = PRIVILEGED_FIELDS | (DEPTH_FIELDS - (PERMITTED_DEPTH_FIELDS if allows_depth(profile) else set())) | {"depth_path"}
    def inspect_fields(item):
        if isinstance(item, dict):
            if forbidden.intersection(item):
                raise ValueError("forbidden_observation_field")
            if DEPTH_STORAGE_FIELDS.intersection(item) and not any(item is camera for camera in value.get("cameras", [])):
                raise ValueError("depth_metadata_requires_camera")
            for child in item.values(): inspect_fields(child)
        elif isinstance(item, list):
            for child in item: inspect_fields(child)
    inspect_fields(value)
    if value.get("sim_step") is not None and not value.get("step_domain"):
        raise ValueError("sim_step_requires_domain")
    calibrated = has_calibration(profile) or profile == "rgb_proprio_calibrated_synthetic_v1"
    if calibrated and not value.get("calibration_id"):
        raise ValueError("calibrated_profile_requires_calibration")
    if not calibrated and value.get("calibration_id"):
        raise ValueError("calibration_not_permitted_by_observation_profile")
    for camera in value.get("cameras", []):
        if forbidden.intersection(camera) or not all(camera.get(k) for k in ("camera_id", "frame_id", "rgb_ref", "width", "height")):
            raise ValueError("invalid_or_privileged_camera")
        if calibrated and not camera.get("calibration_ref"):
            raise ValueError("calibrated_camera_requires_reference")
        if not calibrated and any(camera.get(key) for key in ("calibration_ref", "pose_sample_ref", "K", "T_world_camera")):
            raise ValueError("calibration_not_permitted_by_observation_profile")
        if allows_depth(profile):
            validate_depth_metadata(camera)
    return value


def validate_depth_metadata(camera, storage_field="depth_ref"):
    """Depth belongs to the same raster/frame as RGB; arrays remain in an NPZ artifact."""
    if storage_field not in ("depth_ref", "depth_path"):
        raise ValueError("invalid_depth_storage_field")
    if camera.get("depth_available") is False:
        if (any(key in camera for key in ("depth_path", "depth_ref", "depth_shape", "depth_clip_m", "depth_unit", "depth_kind"))
                or not isinstance(camera.get("depth_unavailable_reason"), str)
                or not camera["depth_unavailable_reason"].strip()):
            raise ValueError("invalid_unavailable_depth_metadata")
        return camera
    reference = camera.get(storage_field)
    if not isinstance(reference, str) or not reference or ("depth_path" if storage_field == "depth_ref" else "depth_ref") in camera:
        raise ValueError("invalid_depth_reference")
    if camera.get("depth_kind") != "z" or camera.get("depth_unit") != "m":
        raise ValueError("invalid_depth_semantics")
    width, height = camera.get("width"), camera.get("height")
    if any(type(value) is not int or not 0 < value <= 4096 for value in (width, height)):
        raise ValueError("invalid_depth_dimensions")
    shape = camera.get("depth_shape")
    if not isinstance(shape, list) or any(type(value) is not int for value in shape) or shape != [height, width]:
        raise ValueError("depth_rgb_shape_mismatch")
    finite_vector(camera.get("depth_clip_m"), 2, "depth_clip_m")
    near, far = camera["depth_clip_m"]
    if not 0 <= near < far:
        raise ValueError("invalid_depth_clip_m")
    return camera


def validate_action(value, identity, observation_id, capabilities):
    validate_identity(value)
    validate_dual_arm_progression(value, capabilities)
    if value.get("world_kind", "observed") != "observed":
        raise ValueError("internal_action_cannot_execute_observed_world")
    if any(value.get(k) != identity[k] for k in IDENTITY):
        raise ValueError("stale_environment_identity")
    if value.get("based_on_observation_id") != observation_id:
        raise ValueError("stale_observation")
    if not isinstance(value.get("action_id"), str) or not value["action_id"]:
        raise ValueError("missing_action_id")
    if value.get("mode") != "absolute" or value.get("frame_id") != capabilities["frame_id"] or value.get("tcp_config_id") != capabilities["tcp_config_id"]:
        raise ValueError("unsupported_frame_tcp_or_mode")
    if value.get("type") == "BackendPrimitiveAction":
        # A primitive the backend declares in capabilities.backend_primitives (RoboCasa: robot_stages); the shared
        # gate checks identity, declaration and deadline, and the backend's own validate_action checks arguments.
        if value.get("primitive") not in (capabilities.get("backend_primitives") or ()):
            raise ValueError("unsupported_capability:backend_primitive")
        if not isinstance(value.get("args"), dict):
            raise ValueError("invalid_action: args must be an object")
        timeout = value.get("timeout_s")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= capabilities.get("max_timeout_s", 300):
            raise ValueError("invalid_timeout_s")
        return value
    if value.get("type") == "RoboColiseumAction":
        # Season II robots (robocoliseum.embodiment_profile beyond the G2 profiles) name their profile here.
        profile = (capabilities.get("robocoliseum_action") or {}).get("embodiment_profile")
        if profile is None and capabilities.get("robot_model_id") not in {"G2_omnipicker", "G2_omnipicker_scoop"}:
            raise ValueError("unsupported_capability:robocoliseum_action")
        if (capabilities.get("body_control") or {}).get("chassis") is True:
            # robocoliseum.chassis_control (Season II wbc robot, profile g2_crsb_90d): the backend admits wheels.
            validate_robocoliseum_action(value, chassis=True)
        elif profile is None:
            validate_robocoliseum_action(value)
        else:
            from .robocoliseum_schema import resolve_embodiment_contract
            validate_robocoliseum_action(value, spec=resolve_embodiment_contract(profile))
        return value
    if value.get("type") == "BatchAction":
        from ..robot.motion.batch_contract import validate_batch_action
        validate_batch_action(value, capabilities)
        return value
    if value.get("type") == "ArmQueueAction":
        timeout = value.get("timeout_s")
        if type(timeout) not in (int, float) or not math.isfinite(timeout) or not .1 <= timeout <= capabilities.get("max_timeout_s", 300):
            raise ValueError("invalid_timeout_s")
        return validate_arm_queue_action(value, capabilities)
    if "hold_native_steps" in value:
        waiting = capabilities.get("bounded_wait")
        if not isinstance(waiting, dict) or type(waiting.get("max_native_steps")) is not int:
            raise ValueError("unsupported_capability:bounded_wait")
        validate_hold_native_steps(value, waiting["max_native_steps"])
    path = value.get("path", {})
    if not isinstance(path, dict):
        raise ValueError("invalid_action: path must be an object")
    if path.get("kind") not in capabilities["path_kinds"]:
        raise ValueError("unsupported_capability:path_kind")
    waypoints = path.get("waypoints", [])
    if not isinstance(waypoints, list):
        raise ValueError("invalid_action: waypoints must be a list")
    if (not waypoints and path.get("kind") != "hold") or len(waypoints) > capabilities.get("max_waypoints", 1):
        raise ValueError("unsupported_capability:waypoints")
    arm_set = None
    for waypoint in waypoints:
        if not isinstance(waypoint, dict) or not waypoint or set(waypoint) - {"left", "right"} or (len(waypoint) == 2 and not capabilities.get("dual_arm", False)):
            raise ValueError("unsupported_capability:arms")
        if (arm_set is not None and set(waypoint) != arm_set
                and value.get("dual_arm_progression") != "independent"):
            raise ValueError("unsupported_capability: all waypoints must use the same arms")
        arm_set = set(waypoint)
        for pose in waypoint.values():
            if not isinstance(pose, dict):
                raise ValueError("invalid_pose: pose must be an object")
            finite_vector(pose.get("position_m"), 3, "position_m")
            finite_vector(pose.get("quaternion_xyzw"), 4, "quaternion_xyzw")
            if abs(sum(x*x for x in pose["quaternion_xyzw"]) - 1) > 1e-4:
                raise ValueError("quaternion_must_be_normalized_xyzw")
    timeout = value.get("timeout_s")
    if type(timeout) not in (float, int) or not math.isfinite(timeout) or not 0 < timeout <= capabilities.get("max_timeout_s", 300):
        raise ValueError("invalid_timeout_s")
    validate_gripper_events(value, capabilities)
    validate_action_speed(value, capabilities)
    return value
