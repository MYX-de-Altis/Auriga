"""Default-off G2 motion extensions.

Independent ``robocoliseum`` switches, each off by default:

* ``ik_seeds='multi'``: ``robot_action`` accepts ``ik_seeds`` (default
  ``multi``); an EEF target that the single seed chain cannot admit is
  re-solved from a small fixed seed set and the solution is chosen by the
  documented criterion in :class:`SeededKinematics`.
* ``ik_alternatives``: when IK refuses an EEF target, a bounded, documented
  pose search reports reachable nearby poses in the preview. Nothing moves.
* ``pinch_point`` (CTEK 90d jaw, ``motion_report.py``): ``robot_action`` accepts
  ``eef_reference='pinch_point'``; targets then name the jaw pinch point
  (``pinch_point_offset_m`` along the flange +z axis) and are converted to the
  flange before IK.

This module is deliberately not part of ``actor_source.SOURCE_FILES``: the
model learns these options only from the ``robot_action`` schema, and only when
a switch is on. The published ``runtime/actions/robocoliseum.py`` imports this
module lazily, only when a switch is on, so its import inside the actor's
read-only source snapshot does not depend on this file. With every switch at
its default the backend calls ``kinematics.preview`` directly, so catalogue,
previews and receipts are byte-identical to the previous behaviour.

Bookkeeping stays out of model-visible data: ``prepare`` returns an extension
only when the call uses a non-default option (plus the stage row map the
alternatives search needs), and :func:`retain` keeps on the stored action only
the entries execution needs.

Only formal proprioception (joints, flange poses) and the robot's own IK/FK are
consulted. No scene, object, collision or evaluator state is read.

``robocoliseum.w34_profile='v4a'`` slims the model-visible text of the first two
switches (default 'v3' keeps it byte-identical): ``ik_seeds`` keeps a one-line
opt-out and gains the optional ``ik_seed_max_joint_change_rad`` bound;
``ik_alternatives`` keeps only ``max_alternatives`` (the search values come from
the ``ik_alternative_*`` config lists and are printed in its description) and
``searched`` no longer echoes those values.
"""
from __future__ import annotations

import copy
from copy import deepcopy
import math
import threading

import numpy as np
from scipy.spatial.transform import Rotation

from ....core.config import RoboColiseumConfig
from .contract import FRAME, options, require_supported_controls, validate_command, vector
from .kinematics import frame_transform, pose_matrix, pose_vector, preview, residual

ALTERNATIVE_FIELDS = ("alternative_z_offsets_m", "alternative_tilt_deg", "alternative_yaw_deg")
SEED_BOUND_FIELD = "ik_seed_max_joint_change_rad"  # w34_profile='v4a' only
SEED_BOUND_RANGE = (0.01, 2*math.pi)
EXTENSION_FIELDS = ("eef_reference", "ik_seeds", SEED_BOUND_FIELD, "max_alternatives", *ALTERNATIVE_FIELDS)
# Entries execution needs; everything else is planning-only and is dropped by retain().
RETAINED_FIELDS = ("eef_reference",)
SEED_ORDER = ("chain", "measured", "episode_start", "joint_limit_center")
FAMILIES = ("base_z_offset_m", "tilt_about_flange_x_deg", "tilt_about_flange_y_deg", "yaw_about_frame_z_deg")
# Same bounds as the RoboColiseumConfig ik_alternative_* lists: (config name, families, |value| bound, unit).
ALTERNATIVE_SOURCES = {
    "alternative_z_offsets_m": ("ik_alternative_z_offsets_m", ("base_z_offset_m",), 0.5, "m"),
    "alternative_tilt_deg": ("ik_alternative_tilt_deg", ("tilt_about_flange_x_deg", "tilt_about_flange_y_deg"), 90.0, "deg"),
    "alternative_yaw_deg": ("ik_alternative_yaw_deg", ("yaw_about_frame_z_deg",), 180.0, "deg"),
}
MAX_ALTERNATIVE_VALUES = 8


_DEFAULTS = RoboColiseumConfig()  # the single source of every default below


class Settings:
    """Effective switch values; ``rc`` is a RoboColiseumConfig or None (all off).

    Missing attributes (``rc`` None or a partial stand-in) take the
    RoboColiseumConfig defaults.
    """

    def __init__(self, rc=None):
        def get(name):
            return getattr(rc, name, getattr(_DEFAULTS, name)) if rc is not None else getattr(_DEFAULTS, name)
        self.ik_seeds = get("ik_seeds")
        self.ik_alternatives = bool(get("ik_alternatives"))
        self.alternative_values = {}
        for config_name, families, _, _ in ALTERNATIVE_SOURCES.values():
            for family in families:
                self.alternative_values[family] = tuple(float(x) for x in get(config_name))
        self.v4a = get("w34_profile") == "v4a"
        # robocoliseum.pinch_point (motion_report.py): eef_reference='pinch_point'.
        self.pinch_point = bool(get("pinch_point"))
        self.pinch_offset_m = float(get("pinch_point_offset_m"))

    @property
    def schema_options(self):
        return self.ik_seeds == "multi" or self.ik_alternatives or self.pinch_point


def _fmt(values):
    return "[" + ", ".join(f"{value:g}" for value in values) + "]"


def schema_properties(rc):
    """Extra robot_action properties; ``{}`` when every switch is off."""
    settings = Settings(rc)
    props = {}
    if settings.ik_seeds == "multi" and settings.v4a:
        props["ik_seeds"] = dict(type="string", enum=["single", "multi"], default="multi", description=(
            "EEF IK seeding. The chain seed is the measured joints for the first row, then the previous row's solution. "
            "'multi' (default): a row whose chain-seed solution is refused is solved again from the "
            "measured, episode-start and joint-limit-centre joints; rows the chain seed admits never change. The chosen "
            "solution is, in order: admissible; inside joint limits; inside [-pi, pi]; smallest residual relative to the "
            "tolerances; smallest max joint change from the chain seed; earlier seed. Rescued rows "
            "are listed in preview.ik_seeding with max_joint_change_rad (IK checks no collisions). 'single' disables this."))
        lo, hi = SEED_BOUND_RANGE
        props[SEED_BOUND_FIELD] = dict(type="number", minimum=lo, maximum=hi, description=(
            f"Optional bound in rad, {lo:g}–{hi:.4g}, for ik_seeds='multi': an alternate-seed solution that changes any "
            "joint by more than this from the chain seed (see ik_seeds) is not used; seeds it excluded are listed under "
            "over_max_joint_change on the row's preview.ik_seeding entry (rescued or refused_after_seeds). Default: no bound."))
    elif settings.ik_seeds == "multi":
        props["ik_seeds"] = dict(type="string", enum=["single", "multi"], default="multi", description=(
            "IK seeding for EEF targets. 'single': each row is solved once from the chain seed (measured joints for the "
            "first row, then the previous row's solution). 'multi' (default): a row whose chain-seed solution is refused "
            "(outside native joint limits, or residual above position_tolerance_m / orientation_tolerance_rad) is solved again "
            "from the measured joints, the joints of the episode's first observation and the centre of every native joint "
            "range. The chosen solution is, in order: admissible; inside the joint limits; every joint inside the principal "
            "branch [-pi, pi] rad; smallest residual relative to the tolerances; smallest maximum joint change in rad from the "
            "chain seed; earlier seed. A row the chain seed admits is never changed. preview.ik_seeding lists every rescued row "
            "with its seed and max_joint_change_rad; a large change is a large joint-space swing and IK does not check "
            "collisions, so review it before executing. Costs IK computation only."))
    if settings.pinch_point:
        props["eef_reference"] = _pinch_reference_schema(settings)
    if settings.ik_alternatives and settings.v4a:
        v = settings.alternative_values
        props["max_alternatives"] = dict(type="integer", minimum=0, maximum=len(FAMILIES), default=len(FAMILIES), description=(
            "When IK refuses an EEF target, search nearby poses for the first refused row and report up to this many "
            "reachable ones in preview.alternatives; default 4, 0 disables the search. Nothing moves: preview the one you "
            "choose. Families, in order, each reporting its first reachable value: base_z_offset_m (target point moved along "
            f"the command frame z axis by {_fmt(v['base_z_offset_m'])} m); tilt_about_flange_x_deg and tilt_about_flange_y_deg "
            f"(orientation rotated about the target's own flange x or y axis through the target point by "
            f"{_fmt(v['tilt_about_flange_x_deg'])} deg); yaw_about_frame_z_deg (rotated about the command frame z axis "
            f"through the target point by {_fmt(v['yaw_about_frame_z_deg'])} deg). The target point is the eef_reference "
            "point when that option exists, else the flange. Reachable means the request's own tolerances and native joint "
            "limits. Alternatives use the same command frame and reference as the request. Waist changes are not "
            "searched. Costs IK computation only."))
    elif settings.ik_alternatives:
        v = settings.alternative_values
        props["max_alternatives"] = dict(type="integer", minimum=0, maximum=len(FAMILIES), default=len(FAMILIES), description=(
            "When IK refuses an EEF target (residual above position/orientation tolerance, or joints outside native limits), "
            "search nearby poses for the first refused row and report up to this many reachable ones in preview.alternatives; "
            "default 4, 0 disables the search. Nothing moves and no alternative is executed: preview the one you choose. "
            "Families, in this order, each reporting only its first reachable value: base_z_offset_m (target point moved along "
            "the command frame z axis, values alternative_z_offsets_m); tilt_about_flange_x_deg and tilt_about_flange_y_deg "
            "(orientation rotated about the target's own flange x or y axis through the target point, values alternative_tilt_deg); "
            "yaw_about_frame_z_deg (rotated about the command frame z axis through the target point, values alternative_yaw_deg). "
            "The target point is the eef_reference point when that option exists, else the flange. Reachable means the "
            "request's own tolerances and native joint limits. Alternatives use the same command frame and reference as the "
            "request. Waist changes are not searched. Costs IK computation only."))
        for name, (_, families, bound, unit) in ALTERNATIVE_SOURCES.items():
            meaning = {"m": "offsets in metres along the command frame z axis",
                       "deg": "rotations in degrees"}[unit]
            props[name] = dict(type="array", minItems=1, maxItems=MAX_ALTERNATIVE_VALUES,
                               items=dict(type="number", minimum=-bound, maximum=bound), default=list(v[families[0]]),
                               description=(f"Search values, tried in order, for {' and '.join(families)}: {meaning}; "
                                            f"non-zero, |value| <= {bound:g}, at most {MAX_ALTERNATIVE_VALUES}; default "
                                            f"{_fmt(v[families[0]])}. Requires max_alternatives > 0."))
    return props


def _pinch_reference_schema(settings):
    """eef_reference with robocoliseum.pinch_point on."""
    points = ["flange", "pinch_point"]
    center = ""
    return dict(type="string", enum=points, default="flange", description=(
        "Point named by EEF targets: every EEF_ABS command row and the position_m of every move stage. "
        "'flange' (default) is the native arm_*_end_link pose reported as robot_state ee_pose. " + center +
        f"'pinch_point' is the jaw pinch point, the midpoint of the closed finger pads: {settings.pinch_offset_m:g} m "
        "along the flange +z axis, with the flange's orientation; thin or flat objects are pinched there. Each target "
        "is converted before IK: flange_position = target_position - R(quaternion_xyzw)·[0,0,offset]. Tolerances, IK "
        "admission and endpoint_residuals still bound the flange; preview.eef_reference adds the planned reference-point "
        "position error of the last row and the execution receipt adds the measured reference_point_residuals. "
        "Cannot be combined with grasp_position_m."))


def _reference_name(extension):
    """'flange' for a zero offset, as before robocoliseum.pinch_point; else the named point."""
    return ((extension or {}).get("eef_reference") or {}).get("point", "flange") if _offset(extension).any() else "flange"


def _offset(extension):
    reference = (extension or {}).get("eef_reference") or {}
    if reference.get("point") == "pinch_point":
        return np.asarray(reference["offset_local_m"], dtype=np.float64)
    return np.zeros(3)


def _flange_from_reference(row, offset):
    """[x,y,z,qx,qy,qz,qw] of the reference point -> the same pose at the flange."""
    position = np.asarray(row[:3], dtype=np.float64) - Rotation.from_quat(row[3:]).apply(offset)
    return [*position.tolist(), *[float(x) for x in row[3:]]]


def _reference_from_flange(row, offset):
    position = np.asarray(row[:3], dtype=np.float64) + Rotation.from_quat(row[3:]).apply(offset)
    return [*position.tolist(), *[float(x) for x in row[3:]]]


def _unit_quaternion(value, name):
    quaternion = vector(value, 4, name)
    if abs(sum(x*x for x in quaternion)-1) > 1e-4:
        raise ValueError("g2_quaternion_must_be_unit_xyzw")
    return quaternion


def prepare(rc, arguments, mode):
    """Strip and validate extension options before a plan is created.

    Returns ``(arguments, extension)``. The extension holds only options the
    call sets to a non-default value (plus the stage row map the alternatives
    search needs) and is ``None`` otherwise; the arguments object is returned
    unchanged when no extension field is present. Gripper-centre targets are
    converted to flange targets here, so the reviewed ``target_command`` and all
    existing flange residuals keep their meaning.
    """
    settings = Settings(rc)
    if not settings.schema_options:
        return arguments, None
    present = [name for name in EXTENSION_FIELDS if name in arguments]
    if mode in {"execute", "inspect"}:
        if present:
            raise ValueError("g2_motion_options_apply_only_when_creating_a_plan")
        return arguments, None
    clean = {key: value for key, value in arguments.items() if key not in EXTENSION_FIELDS} if present else arguments
    extension = {}
    if settings.ik_seeds == "multi":
        seeds = arguments.get("ik_seeds", "multi")
        if seeds not in ("single", "multi"):
            raise ValueError("invalid_g2_ik_seeds")
        if seeds == "single":
            extension["ik_seeds"] = "single"
    elif "ik_seeds" in arguments:
        raise ValueError("g2_ik_seeds_unavailable")
    if SEED_BOUND_FIELD in arguments:
        if not (settings.v4a and settings.ik_seeds == "multi"):
            raise ValueError("g2_" + SEED_BOUND_FIELD + "_unavailable")
        bound = arguments[SEED_BOUND_FIELD]
        lo, hi = SEED_BOUND_RANGE
        if type(bound) not in (int, float) or not math.isfinite(bound) or not lo <= bound <= hi:
            raise ValueError("invalid_g2_" + SEED_BOUND_FIELD)
        if arguments.get("ik_seeds", "multi") != "multi":
            raise ValueError("g2_" + SEED_BOUND_FIELD + "_requires_ik_seeds_multi")
        extension[SEED_BOUND_FIELD] = float(bound)
    if settings.pinch_point:
        point = arguments.get("eef_reference", "flange")
        points = ("flange", "pinch_point")
        if point not in points:
            raise ValueError("invalid_g2_eef_reference")
        if point != "flange":
            d = settings.pinch_offset_m
            extension["eef_reference"] = dict(point=point, offset_local_m=[0., 0., d])
            clean = _convert_reference(clean, np.asarray([0., 0., d]))
    elif "eef_reference" in arguments:
        raise ValueError("g2_eef_reference_unavailable")
    if settings.ik_alternatives:
        count = arguments.get("max_alternatives", len(FAMILIES))
        if type(count) is not int or not 0 <= count <= len(FAMILIES):
            raise ValueError("invalid_g2_max_alternatives")
        if "max_alternatives" in arguments:
            extension["max_alternatives"] = count
        for name, (_, _, bound, _) in ALTERNATIVE_SOURCES.items():
            if name not in arguments:
                continue
            if settings.v4a:
                raise ValueError("g2_" + name + "_unavailable")
            values = arguments[name]
            if (not isinstance(values, list) or not 1 <= len(values) <= MAX_ALTERNATIVE_VALUES
                    or any(type(x) not in (int, float) or not math.isfinite(x) or x == 0 or abs(x) > bound for x in values)):
                raise ValueError("invalid_g2_" + name)
            if count == 0:
                raise ValueError("g2_" + name + "_requires_max_alternatives_above_0")
            extension[name] = [float(x) for x in values]
        if count and "stages" in clean and isinstance(clean["stages"], list):
            # [first public row, row count, stage index, arm] for every stage.
            spans, row = [], 0
            for index, stage in enumerate(clean["stages"]):
                rows = stage.get("hold_steps", 1) if isinstance(stage, dict) else 1
                rows = rows if type(rows) is int and rows > 0 else 1
                spans.append([row, rows, index, stage.get("arm") if isinstance(stage, dict) else None])
                row += rows
            extension["stage_rows"] = spans
    else:
        for name in ("max_alternatives", *ALTERNATIVE_FIELDS):
            if name in arguments:
                raise ValueError("g2_" + name + "_unavailable")
    return clean, (extension or None)


def retain(action, preview_result):
    """Keep on the stored action only the extension entries execution needs.

    Planning-only entries (seed choice, alternatives search values, the stage
    row map) are dropped so they never reach execution replies.
    """
    extension = action.pop("motion_extension", None) or {}
    kept = {name: deepcopy(extension[name]) for name in RETAINED_FIELDS if name in extension}
    if kept:
        action["motion_extension"] = kept
    return action


def _convert_reference(arguments, offset):
    if "stages" in arguments and isinstance(arguments["stages"], list):
        stages = []
        for stage in arguments["stages"]:
            stage = deepcopy(stage)
            if isinstance(stage, dict) and stage.get("kind") == "move":
                if "grasp_position_m" in stage or "tool_offset_local_m" in stage:
                    raise ValueError("g2_eef_reference_conflicts_with_grasp_position_m")
                if "position_m" in stage and "quaternion_xyzw" in stage:
                    position = vector(stage["position_m"], 3, "position_m")
                    quaternion = _unit_quaternion(stage["quaternion_xyzw"], "quaternion_xyzw")
                    stage["position_m"] = _flange_from_reference(position + quaternion, offset)[:3]
            stages.append(stage)
        arguments = dict(arguments, stages=stages)
    if "command" in arguments:
        command = validate_command(arguments["command"])
        if command["left_arm"]["kind"] == "EEF_ABS":
            for side in ("left_arm", "right_arm"):
                command[side]["values"] = [_flange_from_reference(row, offset) for row in command[side]["values"]]
        arguments = dict(arguments, command=command)
    return arguments


# --------------------------------------------------------------------------- IK seeds

def seed_set(observation, kinematics, start_joints):
    """Ordered 14-joint seeds tried after the chain seed (see SEED_ORDER)."""
    seeds = [("measured", list(observation["states"]["arm_joint_states"]))]
    if start_joints is not None:
        seeds.append(("episode_start", list(start_joints)))
    seeds.append(("joint_limit_center", [(lo+hi)/2 for lo, hi in kinematics.arm_limits]))
    return seeds


def secondary_kinematics(kinematics):
    """A separate solver instance for extra solves and FK checks.

    VendorKinematics creates its vendor solvers lazily in ``_solvers``; a shallow
    copy with empty ``_solvers`` and its own lock loads the same URDF and solver
    configuration into new solver objects. Injected models without that state
    are returned unchanged.
    """
    if isinstance(getattr(kinematics, "_solvers", None), dict) and getattr(kinematics, "_lock", None) is not None:
        shadow = copy.copy(kinematics)
        shadow._solvers = {}
        shadow._lock = threading.Lock()
        return shadow
    return kinematics


def _principal(q):
    return all(-math.pi <= x <= math.pi for x in q)


def _assess(q, got, target, limits, knobs):
    error = residual(got, target)
    inside = len(q) == len(limits) and all(lo <= x <= hi for x, (lo, hi) in zip(q, limits))
    within = (error["position_error_m"] <= knobs["position_tolerance_m"]
              and error["orientation_error_rad"] <= knobs["orientation_tolerance_rad"])
    normalised = max(error["position_error_m"]/knobs["position_tolerance_m"],
                     error["orientation_error_rad"]/knobs["orientation_tolerance_rad"])
    return dict(admissible=bool(inside and within), inside=bool(inside), principal=_principal(q), normalised=normalised)


class SeededKinematics:
    """Kinematics proxy used by ``preview`` when ``ik_seeds='multi'``.

    Criterion, per arm and target row:
    1. Solve from the chain seed (measured joints for the first row, the previous
       row's target afterwards: exactly the single-seed behaviour). An admissible
       result (native joint limits and the request's position/orientation
       tolerances) is kept unchanged, so ``multi`` never changes a target that
       ``single`` already admits.
    2. Otherwise solve from each further seed in SEED_ORDER (exact duplicates of
       the chain seed are skipped) and choose, in order: an admissible solution;
       one inside the joint limits; one whose joints all lie in the principal
       branch [-pi, pi]; the smallest residual normalised by the request's
       tolerances, max(position_error/position_tolerance_m,
       orientation_error/orientation_tolerance_rad); the smallest maximum joint
       change from the chain seed. Ties keep the earlier seed.

    The chain-seed solve uses ``base``; every further solve uses ``secondary``
    (a separate solver instance, see :func:`secondary_kinematics`). The vendor
    solver object is reused across calls and whether it keeps internal state is
    not verified; as a precaution the primary instance sees the same call
    sequence as ``single`` up to the first row that ``multi`` rescues.
    """

    def __init__(self, base, knobs, seeds, secondary=None, max_joint_change=None):
        self._base, self._knobs, self._seeds = base, knobs, seeds
        # ik_seed_max_joint_change_rad (w34_profile='v4a'): candidates changing more are not used.
        self._max_change = max_joint_change
        self._secondary = secondary if secondary is not None else base
        self.records = []
        self.solves = 0

    def __getattr__(self, name):
        return getattr(self._base, name)

    def solve(self, side, target, seed, iterations):
        offset = 0 if side == "left" else 7
        limits = self._base.arm_limits[offset:offset+7]
        q, got = self._base.solve(side, target, seed, iterations)
        self.solves += 1
        verdict = _assess(q, got, target, limits, self._knobs)
        record = dict(side=side, seed="chain", tried=["chain"])
        self.records.append(record)
        if verdict["admissible"]:
            return q, got

        def change(cq):
            return max(abs(a-b) for a, b in zip(cq, seed))

        def key(item):
            label, cq, _, result = item
            return (0 if result["admissible"] else 1, 0 if result["inside"] else 1, 0 if result["principal"] else 1,
                    0. if result["admissible"] else result["normalised"], change(cq))
        best = ("chain", q, got, verdict)
        for label, full in self._seeds:
            candidate_seed = list(full[offset:offset+7])
            if candidate_seed == list(seed):
                continue
            cq, cgot = self._secondary.solve(side, target, candidate_seed, iterations)
            self.solves += 1
            record["tried"].append(label)
            if self._max_change is not None and change(cq) > self._max_change:
                record.setdefault("over_max_joint_change", []).append(label)
                continue
            item = (label, cq, cgot, _assess(cq, cgot, target, limits, self._knobs))
            if key(item) < key(best):
                best = item
        record.update(seed=best[0], admissible=best[3]["admissible"], principal_branch=best[3]["principal"],
                      max_joint_change_rad=change(best[1]))
        return best[1], best[2]


def _seeding_report(records, solves, row_map=None):
    alternate, refused = [], []
    for position, record in enumerate(records):
        row = position // 2
        where = dict(row=row, requested_row=row_map[row]) if row_map is not None and row < len(row_map) else dict(row=row)
        if record.get("seed", "chain") != "chain" and record.get("admissible"):
            alternate.append(dict(where, arm=record["side"], seed=record["seed"],
                                  max_joint_change_rad=record["max_joint_change_rad"],
                                  principal_branch=record["principal_branch"]))
            if record.get("over_max_joint_change"):  # only set under w34_profile='v4a' with the bound given
                alternate[-1]["over_max_joint_change"] = list(record["over_max_joint_change"])
        elif len(record["tried"]) > 1 and not record.get("admissible"):
            refused.append(dict(where, arm=record["side"], seeds_tried=record["tried"]))
            if record.get("over_max_joint_change"):
                refused[-1]["over_max_joint_change"] = list(record["over_max_joint_change"])
    return dict(mode="multi", seed_order=list(SEED_ORDER), rows_from_alternate_seed=alternate,
                refused_after_seeds=refused, ik_target_solves=solves)


# --------------------------------------------------------------------------- planned FK

def _fk(kinematics, side, q):
    """Planned FK in arm_base_link, or None when the kinematic model offers none."""
    forward = getattr(kinematics, "forward", None)
    if callable(forward):
        return list(forward(side, q))
    solver_of, lock = getattr(kinematics, "_solver", None), getattr(kinematics, "_lock", None)
    if callable(solver_of) and lock is not None:
        with lock:
            matrix = np.asarray(solver_of(side).compute_fk(np.asarray(q, dtype=np.float64)), dtype=np.float64).reshape(4, 4)
        return pose_vector(matrix)
    return None


def _planned_reference_residuals(result, planned, kinematics, transform, offset):
    """Planned gripper-centre position error of the last row (FK of its joint target), or None without FK."""
    target = result["joint_targets"][-1]
    residuals = {}
    for side, name, index in (("left", "left_arm", 0), ("right", "right_arm", 7)):
        local = _fk(kinematics, side, target[index:index+7])
        if local is None:
            return None
        point = _reference_from_flange(pose_vector(transform @ pose_matrix(local)), offset)[:3]
        requested = _reference_from_flange(planned[name]["values"][-1], offset)[:3]
        residuals[side] = dict(position_error_m=float(np.linalg.norm(np.asarray(point)-requested)))
    return residuals


# --------------------------------------------------------------------------- alternatives

def _variant(reference_pose, family, value):
    point = np.asarray(reference_pose[:3], dtype=np.float64)
    rotation = Rotation.from_quat(reference_pose[3:])
    if family == "base_z_offset_m":
        point = point + np.array([0., 0., value])
    elif family == "tilt_about_flange_x_deg":
        rotation = rotation*Rotation.from_euler("x", value, degrees=True)
    elif family == "tilt_about_flange_y_deg":
        rotation = rotation*Rotation.from_euler("y", value, degrees=True)
    else:
        rotation = Rotation.from_euler("z", value, degrees=True)*rotation
    return [*point.tolist(), *rotation.as_quat().tolist()]


def _stage_of(extension, row):
    for first, count, index, arm in extension.get("stage_rows", []):
        if first <= row < first+count:
            return index, arm
    return None, None


def _alternative_values(settings, extension):
    values = dict(settings.alternative_values)
    for name, (_, families, _, _) in ALTERNATIVE_SOURCES.items():
        if name in extension:
            for family in families:
                values[family] = tuple(extension[name])
    return values


def _alternatives(result, planned, observation, solver, knobs, extension, limit, values, transform, offset, row_map,
                  echo_values=True):
    rows = result.get("rows") or []
    if not rows or rows[-1].get("admissible", True):
        return None
    failing = rows[-1]["index"]
    original = row_map[failing] if row_map is not None else failing
    targets = result.get("joint_targets") or []
    seed = (targets[failing-1] if failing > 0 else list(observation["states"]["arm_joint_states"]))
    reports = []
    for side, name, offset_index in (("left", "left_arm", 0), ("right", "right_arm", 7)):
        error = rows[-1]["residuals"].get(side)
        q = targets[failing][offset_index:offset_index+7] if failing < len(targets) else []
        limits = solver.arm_limits[offset_index:offset_index+7]
        inside = len(q) == 7 and all(lo <= x <= hi for x, (lo, hi) in zip(q, limits))
        if error is None or (inside and error["position_error_m"] <= knobs["position_tolerance_m"]
                             and error["orientation_error_rad"] <= knobs["orientation_tolerance_rad"]):
            continue
        stage, arm = _stage_of(extension, original)
        requested = _reference_from_flange(planned[name]["values"][failing], offset)
        report = dict(row=original, arm=side, frame=planned[name]["base_link"],
                      reference=_reference_name(extension),
                      requested=dict(position_m=requested[:3], quaternion_xyzw=requested[3:]),
                      requested_residuals=error, joint_limits_satisfied=inside)
        if stage is not None:
            report["stage"] = stage
            if arm != side:
                report.update(reachable=[], unavailable_reason="retained_idle_arm_pose")
                reports.append(report)
                continue
        reachable, poses = [], 0
        counted = hasattr(solver, "solves")
        start = solver.solves if counted else 0
        for family in FAMILIES:
            if len(reachable) >= limit:
                break
            for value in values[family]:
                pose = _variant(requested, family, value)
                local = pose_vector(np.linalg.inv(transform) @ pose_matrix(_flange_from_reference(pose, offset)))
                candidate, got = solver.solve(side, local, seed[offset_index:offset_index+7], knobs["ik_iterations"])
                poses += 1
                verdict = _assess(candidate, got, local, limits, knobs)
                if verdict["admissible"]:
                    reachable.append(dict(family=family, value=value, position_m=pose[:3], quaternion_xyzw=pose[3:],
                                          residuals=residual(got, local)))
                    break
        # With ik_seeds='multi' each candidate pose may take several seeded solves.
        searched = dict(max_alternatives=limit, families={family: list(values[family]) for family in FAMILIES},
                        candidate_poses=poses, ik_target_solves=(solver.solves-start) if counted else poses)
        if not echo_values:  # w34_profile='v4a': the values are in the max_alternatives description
            del searched["families"]
        report.update(reachable=reachable, searched=searched)
        reports.append(report)
    return reports


# --------------------------------------------------------------------------- entry points

def active(settings, action):
    return settings.ik_seeds == "multi" or settings.ik_alternatives or bool(action.get("motion_extension"))


def plan(command, observation, kinematics, action, settings, start_joints=None, secondary=None):
    """``kinematics.preview`` plus the enabled extensions; moves nothing.

    Only the plan's own target rows are solved on ``kinematics``; alternate
    seeds, the alternatives search and planned FK use ``secondary``.
    """
    extension = action.get("motion_extension") or {}
    knobs = options(action)
    # robocoliseum.chassis_control (wbc robot): the backend sets kinematics.chassis, and the wheels of a
    # base move pass on to kinematics.preview, which compiles them; off: no chassis attribute, wheels refused.
    chassis = getattr(kinematics, "chassis", None) is not None
    clean = require_supported_controls(validate_command(command), chassis=chassis)
    eef = clean["left_arm"]["kind"] == "EEF_ABS"
    offset = _offset(extension)
    frame = clean["left_arm"]["base_link"]
    transform = frame_transform(observation) if eef and frame == FRAME else np.eye(4)
    secondary = secondary if secondary is not None else kinematics
    solver, seeds = kinematics, None
    if settings.ik_seeds == "multi" and extension.get("ik_seeds", "multi") == "multi" and eef:
        seeds = seed_set(observation, kinematics, start_joints)
        solver = SeededKinematics(kinematics, knobs, seeds, secondary, extension.get(SEED_BOUND_FIELD))
    limit = extension.get("max_alternatives", len(FAMILIES)) if settings.ik_alternatives else 0
    planned, row_map = clean, None
    result = preview(planned, observation, solver, action)
    records = list(getattr(solver, "records", []))
    solves = getattr(solver, "solves", 0)
    if result["status"] != "admissible" and eef and limit:
        searcher = (SeededKinematics(secondary, knobs, seeds, secondary, extension.get(SEED_BOUND_FIELD))
                    if seeds is not None else secondary)
        found = _alternatives(result, planned, observation, searcher, knobs, extension, limit,
                              _alternative_values(settings, extension), transform, offset, row_map,
                              echo_values=not settings.v4a)
        if found is not None:
            result["alternatives"] = found
    if seeds is not None:
        result["ik_seeding"] = _seeding_report(records, solves, row_map)
    result = _finish(result, extension)
    if "eef_reference" in result and result["status"] == "admissible":
        planned_residuals = _planned_reference_residuals(result, planned, secondary, transform, offset)
        result["eef_reference"]["planned_reference_point_residuals"] = planned_residuals
        if planned_residuals is None:
            result["eef_reference"]["planned_residuals_unavailable_reason"] = "kinematic_model_has_no_forward_kinematics"
    return result


def _finish(result, extension):
    if "eef_reference" in extension:
        result["eef_reference"] = deepcopy(extension["eef_reference"])
    return result


def execution_report(action, before, receipt):
    """Measured residuals at the named reference point."""
    extension = action.get("motion_extension") or {}
    report = {}
    if "eef_reference" in extension:
        report["eef_reference"] = deepcopy(extension["eef_reference"])
    target = action.get("target_command") or action.get("command")
    if not target or target["left_arm"]["kind"] != "EEF_ABS":
        return report
    offset = _offset(extension)
    frame = target["left_arm"]["base_link"]
    transform = frame_transform(before) if frame != FRAME else np.eye(4)
    pairs = [(dispatched, item["state"]) for dispatched, item in
             zip(receipt.get("dispatched_trace") or [], receipt.get("actual_trace") or [])
             if isinstance(item, dict) and item.get("state")]
    states = [state for _, state in pairs]

    def measured(state, side):
        pose = state["arms"][side]["ee_pose"]
        return _reference_from_flange(list(pose["position_m"]) + list(pose["quaternion_xyzw"]), offset)[:3]

    def in_base(pose):
        return pose_vector(transform @ pose_matrix(pose))
    if offset.any():
        if states:
            report["reference_point_residuals"] = {side: dict(position_error_m=float(np.linalg.norm(
                np.asarray(measured(states[-1], side)) - _reference_from_flange(in_base(target[side+"_arm"]["values"][-1]), offset)[:3])))
                for side in ("left", "right")}
        else:
            report["reference_point_residuals"] = None
    return report
