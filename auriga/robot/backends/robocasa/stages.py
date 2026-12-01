"""Stage programs of the RoboCasa ``robot_action``: validation, macro expansion, preview and execution.

A request is an ordered list of stages, executed in one model call so a whole sub-goal (approach, grasp,
lift, carry, place) costs one request. Preview checks inverse-kinematic reachability of every arm target
on a scratch copy without stepping physics; execution reports a measured outcome per stage and stops at
the first failed stage unless ``continue_on_failure`` is set.
"""
from __future__ import annotations

import math
from contextlib import contextmanager, nullcontext

import numpy as np

from . import motion as _motion
from . import step_costs
from .motion import (ARM_TOL_M, ARM_TOL_RAD, ARM_MAX_STEPS, ARM_STALL_WINDOWS, BACKOFF_M, BASE_TOL_M, BASE_TOL_RAD,
                              CARRY_LIFT_M, CARRY_LIFT_MAX_Z, GRASP_LIFT_TOL_M, GRIP_TARGETS, IK_ACCEPT_POS_M,
                              IK_ACCEPT_ROT_RAD, TORSO_TOL_M, TUCK_MIN_TRAVEL_M, TUCK_MIN_TURN_RAD, TUCK_RADIUS_M,
                              TUCK_RAISE_M, TUCK_RAISE_MAX_Z, TUCK_TRIGGER_M, approach_frame, mat_to_quat_xyzw,
                              path_kind_of, quat_xyzw_to_mat, resolve_grip_guard, rot_from_vec, rotvec, tuck_point,
                              GRIP_DROP_FLOOR_MARGIN_M, grip_guard_defaults)
from .termination import EPISODE_OVER_STAGE_REASON, NativeEpisodeOver

KINDS = ("move", "move_relative", "gripper", "grasp", "place", "line", "press", "base", "torso", "wait", "arc", "twist")
TARGET_KINDS = ("move", "grasp", "place", "press")
ARM_KINDS = ("move", "move_relative", "line", "grasp", "place", "press", "arc", "twist")
BACKOFF_KINDS = ("move", "move_relative", "line", "grasp", "place", "press")  # kinds that back off after a block
MACRO_KINDS = ("grasp", "place", "press")
STRAIGHT_KINDS = ("move", "move_relative", "line")  # no transit: they always go straight to their target
POST_CONTACT_TARGETS = ("lift", "retreat", "withdraw")  # follow a contact; never gate a program on them
MAX_STAGES = 24
# ---- Documented stage defaults (tools/robocasa.py builds the contract descriptions from these names). ----
PREGRASP_M = LIFT_M = PREPLACE_M = RETREAT_M = 0.08
STANDOFF_M, DEPTH_M = 0.06, 0.02
WAIT_STEPS = 10
APPROACH_SHORTFALL_M = 0.02   # grasp: an approach stopped by resistance farther than this from the target fails
PLACE_PROBE_M = 0.05          # place: extra descent searching for support contact before releasing (0: no probe)
PROBE_AXES = ("world_down", "approach")
MIN_PROGRESS_FRACTION = dict(line=0.5, arc=0.6, twist=0.6)  # ok share of the requested distance/angle on resistance
TWIST_CHUNK_DEG = 60.0        # larger twists ratchet: turn, release, back off, unwind the wrist, regrasp, repeat
TWIST_CHUNK_SLACK_DEG = 15.0  # a twist up to chunk_deg + this turns in one go
TWIST_DONE_DEG = 5.0          # a ratchet stops when this close to the requested angle
TWIST_REGRASP_BACKOFF_M = 0.05
# robocasa.preview_step_estimates: the cost model of each contact sub-step of a macro (step_costs.MOTIONS); every other
# macro motion (transit via, pregrasp, preplace, standoff, retreat, withdraw) is a free motion.
CONTACT_COST_MODELS = dict(approach="approach", lift="lift", lower="lower", press="press")
TRANSIT_MODES = ("direct", "auto", "explicit")
TRANSIT_DEFAULT = "direct"
VIA_RADIUS_M, VIA_CLEARANCE_M, VIA_MIN_TRAVEL_M = 0.45, 0.05, 0.2
VIA_MIN_SEPARATION_M = 0.04   # auto: no via point when it is this close to either end
MAX_VIA_POINTS = 4
TOLERANCE_KEYS = dict(base=("position_m", "yaw_rad"), torso=("position_m",), grasp=("position_m", "rotation_rad", "lift_position_m"))
GRIP_GUARD_KEYS = ("shift_warn_m", "drop_below_m", "drop_consecutive_steps", "empty_below_m")
# robocasa.speed_control: the speed of every arm motion a stage of these kinds runs, except its automatic backoff, named
# (speed_preset, the RoboDojo presets and multipliers) or numeric (speed_scale); motion.speed_terms maps the scale.
SPEED_KINDS = ARM_KINDS
SPEED_FIELDS = ("speed_preset", "speed_scale")
SPEED_PRESETS = dict(slow=0.8, normal=1.0, fast=1.25, faster=1.5)
SPEED_PRESET_DEFAULT = "normal"
SPEED_SCALE_RANGE = (0.25, 2.0)
SWEEP_STEP_DEG = 4.0          # arc/twist: one waypoint per this many degrees (x the speed scale under speed control)
# robocasa.carry_safety: its stage field (base stages: drive although the carry gate refused) and the stage reason of a
# ratcheting twist refused because it would open the jaws on a held object.
CARRY_SAFETY_FIELDS = ("accept_insecure_grasp",)
RATCHET_REFUSED = "ratchet_would_open_held_object"
def _vec(value, n, name):
    if not isinstance(value, (list, tuple)) or len(value) != n or not all(
            isinstance(v, (int, float)) and math.isfinite(v) for v in value):
        raise ValueError(f"invalid_stage_field:{name}")
    return np.asarray(value, float)


def _unit(value, name):
    v = _vec(value, 3, name)
    n = float(np.linalg.norm(v))
    if n < 1e-6:
        raise ValueError(f"invalid_stage_field:{name}")
    return v / n


def orientation(spec, current_R):
    """None keeps the current orientation; 'top_down', {approach, jaw_axis|yaw_deg}, {jaw_axis|yaw_deg} (current approach)
    or {quaternion_xyzw} set it."""
    if spec in (None, "keep"):
        return current_R
    if spec == "top_down":
        return approach_frame([0, 0, -1], None, current_R)
    if isinstance(spec, dict) and "quaternion_xyzw" in spec:
        return quat_xyzw_to_mat(_vec(spec["quaternion_xyzw"], 4, "quaternion_xyzw"))
    if isinstance(spec, dict) and "approach" in spec:
        return _frame(spec, _unit(spec["approach"], "approach"), current_R)
    if isinstance(spec, dict) and set(spec) & {"yaw_deg", "jaw_axis"} and not set(spec) - {"yaw_deg", "jaw_axis"}:
        # Only a jaw turn: keep the current approach direction.
        return _frame(spec, np.asarray(current_R)[:, 2], current_R)
    raise ValueError("invalid_stage_field:orientation")


def _frame(spec, approach, current_R):
    yaw = spec.get("yaw_deg")
    jaw = _unit(spec["jaw_axis"], "jaw_axis") if spec.get("jaw_axis") is not None else None
    return approach_frame(approach, None if yaw is None else float(yaw), current_R, jaw_axis=jaw)


def _num(value, lo, hi, name, integer=False, lo_open=False):
    ok = isinstance(value, int) if integer else isinstance(value, (int, float)) and not isinstance(value, bool)
    if not ok or not math.isfinite(value) or value > hi or value < lo or (lo_open and value == lo):
        raise ValueError(f"invalid_stage_field:{name}")
    return value


def _obj(value, allowed, name):
    if not isinstance(value, dict) or set(value) - set(allowed):
        raise ValueError(f"invalid_stage_field:{name} (allowed keys: {', '.join(allowed)})")
    return value


def tolerance_keys(kind):
    return TOLERANCE_KEYS.get(kind, ("position_m", "rotation_rad") if kind in ARM_KINDS else ())


# Which stage kinds each optional field acts on. A field given on another kind has no effect there: it is
# dropped before validation and execution and listed in the result's ignored_fields, so a misplaced field
# never costs the program (and its model request) and is never silently applied.
FIELD_KINDS = {
    "backoff_m": BACKOFF_KINDS, "no_backoff": BACKOFF_KINDS, "max_approach_shortfall_m": ("grasp",),
    "probe_m": ("place",), "probe_axis": ("place",), "release_without_contact": ("place",),
    "min_progress_fraction": ("line", "arc", "twist"), "chunk_deg": ("twist",), "regrasp_backoff_m": ("twist",),
    "transit": MACRO_KINDS, "via_m": MACRO_KINDS, "transit_auto": MACRO_KINDS, "direct": MACRO_KINDS + STRAIGHT_KINDS,
    "stall_guard": ARM_KINDS + ("base",), "tuck": ("base",), "carry_check": ("base",), "target_px": TARGET_KINDS,
    "speed_preset": SPEED_KINDS, "speed_scale": SPEED_KINDS, "accept_insecure_grasp": ("base",),
}
GRIP_FIELDS = ("grip_target", "grip_guard", "handle")  # act on grasp and on gripper 'close'


def inapplicable_fields(stage):
    """{field: description of where it applies} for optional fields given on a stage kind they do not act on."""
    if not isinstance(stage, dict):
        return {}
    kind = stage.get("kind")
    out = {field: "applies only to " + "/".join(kinds)
           for field, kinds in FIELD_KINDS.items() if field in stage and kind not in kinds}
    if not (kind == "grasp" or (kind == "gripper" and stage.get("command") == "close")):
        out.update({field: "applies only to grasp and gripper close" for field in GRIP_FIELDS if field in stage})
    if "tolerance" in stage and not tolerance_keys(kind):
        out["tolerance"] = f"not applicable to {kind}"
    return out


def split_inapplicable(stages):
    """(stages without inapplicable fields, [{stage, field, reason}]); non-list input is returned unchanged."""
    if not isinstance(stages, list):
        return stages, []
    clean, ignored = [], []
    for i, stage in enumerate(stages):
        drop = inapplicable_fields(stage)
        clean.append({k: v for k, v in stage.items() if k not in drop} if drop else stage)
        ignored += [dict(stage=i, field=field, reason=reason) for field, reason in drop.items()]
    return clean, ignored


def _validate_fields(stage, i, kind):
    """Range and applicability checks of the documented optional fields (one rule per field, no inference)."""
    f = f"stage_{i}"

    def only(field, kinds):
        if field in stage and kind not in kinds:
            raise ValueError(f"invalid_stage_field:{f}.{field}_only_on_{'_'.join(kinds)}")
        return field in stage
    if "tolerance" in stage:
        keys = tolerance_keys(kind)
        if not keys:
            raise ValueError(f"invalid_stage_field:{f}.tolerance_not_on_{kind}")
        t = _obj(stage["tolerance"], keys, f"{f}.tolerance")
        for key, value in t.items():
            _num(value, 0.0, 0.5 if key.endswith("_m") else math.pi, f"{f}.tolerance.{key}", lo_open=True)
    if only("backoff_m", BACKOFF_KINDS):
        _num(stage["backoff_m"], 0.0, 0.1, f"{f}.backoff_m")
    if only("no_backoff", BACKOFF_KINDS):
        if not isinstance(stage["no_backoff"], bool) or "backoff_m" in stage:
            raise ValueError(f"invalid_stage_field:{f}.no_backoff (deprecated bool; give backoff_m only)")
    if only("max_approach_shortfall_m", ("grasp",)):
        _num(stage["max_approach_shortfall_m"], 0.0, 0.2, f"{f}.max_approach_shortfall_m")
    if only("probe_m", ("place",)):
        _num(stage["probe_m"], 0.0, 0.15, f"{f}.probe_m")
    if only("probe_axis", ("place",)) and stage["probe_axis"] not in PROBE_AXES:
        raise ValueError(f"invalid_stage_field:{f}.probe_axis")
    if only("min_progress_fraction", ("line", "arc", "twist")):
        _num(stage["min_progress_fraction"], 0.0, 1.0, f"{f}.min_progress_fraction", lo_open=True)
    if only("chunk_deg", ("twist",)) and stage["chunk_deg"] != 0:
        _num(stage["chunk_deg"], 10, 180, f"{f}.chunk_deg")
    if only("regrasp_backoff_m", ("twist",)):
        _num(stage["regrasp_backoff_m"], 0.0, 0.15, f"{f}.regrasp_backoff_m")
    if "direct" in stage and kind in STRAIGHT_KINDS:
        if stage["direct"] is not True:  # these kinds always go straight; the alias only says so
            raise ValueError(f"invalid_stage_field:{f}.direct (move/move_relative/line always go straight; omit it)")
    elif only("direct", MACRO_KINDS) and (not isinstance(stage["direct"], bool) or "transit" in stage):
        raise ValueError(f"invalid_stage_field:{f}.direct (deprecated bool; give transit only)")
    if only("transit", MACRO_KINDS) and stage["transit"] not in TRANSIT_MODES:
        raise ValueError(f"invalid_stage_field:{f}.transit")
    mode = transit_mode(stage)
    if only("via_m", MACRO_KINDS) != (mode == "explicit"):
        raise ValueError(f"invalid_stage_field:{f}.via_m (required exactly when transit is 'explicit')")
    if mode == "explicit":
        via = stage["via_m"]
        if not isinstance(via, list) or not 1 <= len(via) <= MAX_VIA_POINTS:
            raise ValueError(f"invalid_stage_field:{f}.via_m")
        for k, point in enumerate(via):
            _vec(point, 3, f"{f}.via_m[{k}]")
    if only("transit_auto", MACRO_KINDS):
        if mode != "auto":
            raise ValueError(f"invalid_stage_field:{f}.transit_auto (only with transit 'auto')")
        t = _obj(stage["transit_auto"], ("radius_m", "clearance_m", "min_travel_m"), f"{f}.transit_auto")
        for key, value in t.items():
            _num(value, 0.0, 1.5, f"{f}.transit_auto.{key}")
    grips = kind == "grasp" or (kind == "gripper" and stage.get("command") == "close")
    for field in ("grip_target", "grip_guard", "handle"):
        if field in stage and not grips:
            raise ValueError(f"invalid_stage_field:{f}.{field}_only_on_grasp_or_gripper_close")
    if "grip_target" in stage and stage["grip_target"] not in GRIP_TARGETS:
        raise ValueError(f"invalid_stage_field:{f}.grip_target")
    if "handle" in stage and (not isinstance(stage["handle"], bool) or "grip_target" in stage):
        raise ValueError(f"invalid_stage_field:{f}.handle (deprecated bool on grasp/gripper close; give grip_target only)")
    if "grip_guard" in stage:
        g = _obj(stage["grip_guard"], GRIP_GUARD_KEYS, f"{f}.grip_guard")
        for key, value in g.items():
            if key == "drop_consecutive_steps":
                _num(value, 1, 20, f"{f}.grip_guard.{key}", integer=True)
            elif not (key == "drop_below_m" and value is None):
                _num(value, 0.0, 0.1, f"{f}.grip_guard.{key}")
    if only("stall_guard", ARM_KINDS + ("base",)):
        g = _obj(stage["stall_guard"], ("window_steps", "min_progress_m"), f"{f}.stall_guard")
        if "window_steps" in g:
            _num(g["window_steps"], 3, 200, f"{f}.stall_guard.window_steps", integer=True)
        if "min_progress_m" in g:
            _num(g["min_progress_m"], 0.0001, 0.05, f"{f}.stall_guard.min_progress_m")
    if only("tuck", ("base",)) and not isinstance(stage["tuck"], bool):
        t = _obj(stage["tuck"], ("enabled", "radius_m", "raise_m"), f"{f}.tuck")
        if "enabled" in t and not isinstance(t["enabled"], bool):
            raise ValueError(f"invalid_stage_field:{f}.tuck.enabled")
        if "radius_m" in t:
            _num(t["radius_m"], 0.2, 0.6, f"{f}.tuck.radius_m")
        if "raise_m" in t:
            _num(t["raise_m"], 0.0, 0.15, f"{f}.tuck.raise_m")
    if only("carry_check", ("base",)):
        c = _obj(stage["carry_check"], ("enabled", "lift_m", "fail_on_grip_shift"), f"{f}.carry_check")
        for key in ("enabled", "fail_on_grip_shift"):
            if key in c and not isinstance(c[key], bool):
                raise ValueError(f"invalid_stage_field:{f}.carry_check.{key}")
        if "lift_m" in c:
            _num(c["lift_m"], 0.0, 0.1, f"{f}.carry_check.lift_m")
    if only("release_without_contact", ("place",)) and not isinstance(stage["release_without_contact"], bool):
        raise ValueError(f"invalid_stage_field:{f}.release_without_contact")
    if only("speed_preset", SPEED_KINDS):
        if stage["speed_preset"] not in SPEED_PRESETS:
            raise ValueError(f"invalid_stage_field:{f}.speed_preset")
        if "speed_scale" in stage:  # even when the values agree, as RoboDojo's speed fields
            raise ValueError(f"invalid_stage_field:{f}.speed_preset (give speed_preset or speed_scale, not both)")
    if only("speed_scale", SPEED_KINDS):
        _num(stage["speed_scale"], *SPEED_SCALE_RANGE, f"{f}.speed_scale")
    if only("accept_insecure_grasp", ("base",)) and not isinstance(stage["accept_insecure_grasp"], bool):
        raise ValueError(f"invalid_stage_field:{f}.accept_insecure_grasp")


def speed_fields(stages, enabled):
    """robocasa.speed_control: speed_preset and speed_scale are rejected (never ignored) while the switch is off."""
    if not enabled and isinstance(stages, list) and any(
            isinstance(stage, dict) and set(SPEED_FIELDS) & set(stage) for stage in stages):
        raise ValueError("speed_control_not_enabled")


def carry_safety_fields(stages, enabled):
    """robocasa.carry_safety: accept_insecure_grasp is rejected (never ignored) while the switch is off. With it on, an
    object grasp (grasp or gripper close with grip_target 'object') must keep its grip_shift reports: grip_guard
    shift_warn_m 0 is rejected (the carry gate and the grip-shift stop of carrying base stages read those reports)."""
    if not isinstance(stages, list):
        return
    for i, stage in enumerate(stages):
        if not isinstance(stage, dict):
            continue
        if not enabled and set(CARRY_SAFETY_FIELDS) & set(stage):
            raise ValueError("carry_safety_not_enabled")
        grips = stage.get("kind") == "grasp" or (stage.get("kind") == "gripper" and stage.get("command") == "close")
        guard = stage.get("grip_guard")
        if enabled and grips and isinstance(guard, dict) and guard.get("shift_warn_m") == 0 \
                and not isinstance(guard.get("shift_warn_m"), bool) and grip_target_of(stage) == "object":
            raise ValueError(f"invalid_stage_field:stage_{i}.grip_guard.shift_warn_m (carry safety: above 0 for an "
                             "object grasp; 0 would turn off its grip_shift reports)")


def speed_settings(stage):
    """robocasa.speed_control: effective_speed of an arm stage (SPEED_KINDS): speed_preset (None when speed_scale is
    given), speed_scale (the preset's value, the given scale, or 1.0 when both are omitted) and the motion overhead
    terms that scale sets (motion.speed_terms), with sweep_step_deg (SWEEP_STEP_DEG x scale) on arc and twist."""
    if "speed_scale" in stage:
        preset, scale = None, float(stage["speed_scale"])
    else:
        preset = stage.get("speed_preset", SPEED_PRESET_DEFAULT)
        scale = SPEED_PRESETS[preset]
    out = dict(speed_preset=preset, speed_scale=scale, **_motion.speed_terms(scale))
    if stage["kind"] in ("arc", "twist"):
        out["sweep_step_deg"] = round(SWEEP_STEP_DEG * scale, 6)
    return out


def speed_kw(kw, speed, stage):
    """move() kwargs of one arm motion of ``stage`` at ``speed`` (speed_settings; None returns ``kw`` unchanged): the
    speed terms, and the motion's default stall window (kw's stall_steps, else the move default) scaled by
    motion.stall_window unless the stage sets stall_guard.window_steps, which is used as given."""
    if speed is None:
        return kw
    out = dict(kw, speed=speed)
    if "window_steps" not in (stage.get("stall_guard") or {}):
        default = kw.get("stall_steps", ARM_STALL_WINDOWS["move"])
        out["stall_steps"] = _motion.stall_window(default, speed["speed_scale"])
    return out


def ratchet_plan(stage):
    """A twist that ratchets (|angle_deg| above chunk_deg + TWIST_CHUNK_SLACK_DEG with chunk_deg above 0): (chunks,
    chunk_deg), its planned turns of chunk_deg until within TWIST_DONE_DEG of angle_deg (_run_sweep); None for a twist
    that turns in one go and for every other kind."""
    if stage.get("kind") != "twist":
        return None
    chunk, angle = effective_params(stage)["chunk_deg"], abs(float(stage["angle_deg"]))
    if not (chunk > 0 and angle > chunk + TWIST_CHUNK_SLACK_DEG):
        return None
    return max(1, math.ceil((angle - TWIST_DONE_DEG) / chunk)), chunk


def sweep_hold_per_deg(speed, economy):
    """The hold steps per degree an arc or twist estimate prices (step_costs.sweep hold_per_deg): None (the fit's own
    holds) without robocasa.speed_control and robocasa.step_economy, else the stage's post-motion hold steps per
    sweep_step_deg (``speed``: its effective_speed), 0 with step economy."""
    if speed is None and not economy:
        return None
    step_deg = SWEEP_STEP_DEG if speed is None else speed["sweep_step_deg"]
    hold = _motion.POST_MOTION_HOLD_STEPS if speed is None else speed["post_motion_hold_steps"]
    return (0 if economy else hold) / step_deg


# robocasa.carry_safety: what each weakened safety default stops doing (safety_overrides receipt lines).
SAFETY_EFFECTS = dict(
    carry_check_enabled="no lift-and-hold grip check before the drive; a grasp that would fail it is first noticed "
                        "while the base moves",
    drop_below_m="the grasp counts as lost only below the used finger opening; a narrowing between used and default "
                 "is not reported as a drop",
    # What a raised shift_warn_m delays.
    shift_warn_m_carry_safety="a grip_shift warning needs a narrowing over the used value, so the carry gate's "
                              "grip_shift rule, carry_check fail_on_grip_shift and the grip-shift stop of an "
                              "object-carrying base stage fire later or never",
    empty_below_m="a close that settles at or below the used finger opening holds nothing: no grasp is armed or "
                  "recorded, so the grip guard, the carry gate, the default carry check and the grip-shift stop of a "
                  "carrying base stage do not act on what the fingers hold; with step economy the jaws also count as "
                  "empty for the drive, which takes the free profile (no carry speed, acceleration or yaw-rate limit) "
                  f"and tucks only for a turn above {TUCK_MIN_TURN_RAD:g} rad",
    drop_consecutive_steps="a drop is declared only after the used number of consecutive readings below drop_below_m, "
                           "so the stage keeps moving longer while the object falls",
    carry_check_fail_on_grip_shift="a grip_shift during the carry check is reported but the base drives",
    accept_insecure_grasp="the base drives although the carry gate found the grasp insecure (carry_gate.failed)")


def validate(stages):
    """Checks every stage; optional fields on kinds they do not act on are ignored (see split_inapplicable)."""
    _validate_clean(split_inapplicable(stages)[0])
    return stages


def _validate_clean(stages):
    if not isinstance(stages, list) or not 1 <= len(stages) <= MAX_STAGES:
        raise ValueError(f"stages_must_be_list_of_1_to_{MAX_STAGES}")
    for i, stage in enumerate(stages):
        if not isinstance(stage, dict) or stage.get("kind") not in KINDS:
            raise ValueError(f"stage_{i}_unknown_kind")
        kind = stage["kind"]
        if stage.get("orientation") is not None:
            try:
                orientation(stage["orientation"], np.eye(3))
            except ValueError:
                raise ValueError(f"invalid_stage_field:stage_{i}.orientation"
                                 " (use 'keep', 'top_down', {approach[, jaw_axis|yaw_deg]} or {quaternion_xyzw})") from None
        if kind in TARGET_KINDS:
            px = stage.get("target_px")
            if px is not None and stage.get("position_m") is not None and not stage.get("resolved_from_pixels"):
                raise ValueError(f"stage_{i}_give_position_m_or_target_px_not_both")
            if px is not None and not stage.get("resolved_from_pixels"):
                if not isinstance(px, dict) or not isinstance(px.get("pixels"), list) or not px["pixels"] or not all(
                        isinstance(q, (list, tuple)) and len(q) == 2 for q in px["pixels"]):
                    raise ValueError(f"invalid_stage_field:stage_{i}.target_px")
            else:
                _vec(stage.get("position_m"), 3, f"stage_{i}.position_m")
        elif stage.get("target_px") is not None:
            raise ValueError(f"invalid_stage_field:stage_{i}.target_px_only_on_move_grasp_place_press")
        if kind == "arc":
            _vec(stage.get("axis_point_m"), 3, f"stage_{i}.axis_point_m")
            _unit(stage.get("axis_dir"), f"stage_{i}.axis_dir")
        if kind in ("arc", "twist"):
            a = stage.get("angle_deg")
            if not isinstance(a, (int, float)) or not 1 <= abs(a) <= (360 if kind == "twist" else 180):
                raise ValueError(f"invalid_stage_field:stage_{i}.angle_deg")
        if kind == "move_relative":
            _vec(stage.get("delta_m"), 3, f"stage_{i}.delta_m")
        if kind == "line":
            _unit(stage.get("direction"), f"stage_{i}.direction")
            d = stage.get("distance_m")
            if not isinstance(d, (int, float)) or not 0 < d <= 0.6:
                raise ValueError(f"invalid_stage_field:stage_{i}.distance_m")
        if kind == "press":
            _unit(stage.get("normal"), f"stage_{i}.normal")
        if stage.get("jaw_axis") is not None:
            jaw = _unit(stage["jaw_axis"], f"stage_{i}.jaw_axis")
            if kind in ("grasp", "place", "press"):
                axis = (-_unit(stage["normal"], "normal") if kind == "press"
                        else _unit(stage.get("approach", [0, 0, -1]), f"stage_{i}.approach"))
                if abs(float(jaw @ axis)) > 0.999:
                    raise ValueError(f"invalid_stage_field:stage_{i}.jaw_axis_parallel_to_approach")
        if kind == "gripper" and stage.get("command") not in ("open", "close"):
            raise ValueError(f"invalid_stage_field:stage_{i}.command")
        if kind == "torso":
            h = stage.get("height_m")
            if not isinstance(h, (int, float)) or not 0.0 <= h <= 0.34:
                raise ValueError(f"invalid_stage_field:stage_{i}.height_m")
        if kind == "base" and not any(k in stage for k in ("xy", "yaw_rad", "delta")):
            raise ValueError(f"invalid_stage_field:stage_{i}.base_target")
        if kind == "wait":
            steps = stage.get("steps", WAIT_STEPS)
            if not isinstance(steps, int) or not 1 <= steps <= 100:
                raise ValueError(f"invalid_stage_field:stage_{i}.steps")
        _validate_fields(stage, i, kind)
    return stages


# ---- effective values of the documented fields (one resolver per field; receipts echo what these return) ----
def tolerances(stage):
    """Effective tolerances of a stage (None for kinds without a motion goal)."""
    keys = tolerance_keys(stage["kind"])
    if not keys:
        return None
    given = stage.get("tolerance") or {}
    if stage["kind"] == "base":
        defaults = dict(position_m=BASE_TOL_M, yaw_rad=BASE_TOL_RAD)
    elif stage["kind"] == "torso":
        defaults = dict(position_m=TORSO_TOL_M)
    else:
        defaults = dict(position_m=ARM_TOL_M, rotation_rad=ARM_TOL_RAD, lift_position_m=GRASP_LIFT_TOL_M)
    return {k: float(given.get(k, defaults[k])) for k in keys}


def stall_override(stage):
    """Motion kwargs for a model-set stall_guard; {} keeps each motion's documented default window."""
    g = stage.get("stall_guard") or {}
    out = {}
    if "window_steps" in g:
        out["stall_steps"] = int(g["window_steps"])
    if "min_progress_m" in g:
        out["stall_min_progress_m"] = float(g["min_progress_m"])
    return out


def backoff_distance(stage):
    if "backoff_m" in stage:
        return float(stage["backoff_m"])
    return 0.0 if stage.get("no_backoff") else BACKOFF_M


def grip_target_of(stage):
    if "handle" in stage:
        return "fixture_handle" if stage["handle"] else "object"
    return stage.get("grip_target", "object")


def transit_mode(stage):
    if "transit" in stage:
        return stage["transit"]
    if "direct" in stage:
        return "direct" if stage["direct"] else "auto"
    return TRANSIT_DEFAULT


def tuck_settings(stage):
    t = stage.get("tuck", True)
    t = dict(enabled=t) if isinstance(t, bool) else dict(t)
    return dict(enabled=bool(t.get("enabled", True)), radius_m=float(t.get("radius_m", TUCK_RADIUS_M)),
                raise_m=float(t.get("raise_m", TUCK_RAISE_M)))


def carry_settings(stage, object_grasp_armed, carry_safety=False):
    """Effective carry_check of a base stage; fail_on_grip_shift defaults to true under robocasa.carry_safety."""
    c = stage.get("carry_check") or {}
    return dict(enabled=bool(c.get("enabled", object_grasp_armed)), lift_m=float(c.get("lift_m", CARRY_LIFT_M)),
                fail_on_grip_shift=bool(c.get("fail_on_grip_shift", bool(carry_safety))))


def effective_params(stage):
    """Side-action parameters a stage runs with (defaults filled in); echoed in each execute stage result."""
    kind, out = stage["kind"], {}
    if kind in BACKOFF_KINDS:
        out["backoff_m"] = backoff_distance(stage)
    if kind in MIN_PROGRESS_FRACTION:
        out["min_progress_fraction"] = float(stage.get("min_progress_fraction", MIN_PROGRESS_FRACTION[kind]))
    if kind == "grasp":
        out.update(pregrasp_m=float(stage.get("pregrasp_m", PREGRASP_M)), lift_m=float(stage.get("lift_m", LIFT_M)),
                   max_approach_shortfall_m=float(stage.get("max_approach_shortfall_m", APPROACH_SHORTFALL_M)),
                   grip_target=grip_target_of(stage))
    if kind == "place":
        out.update(preplace_m=float(stage.get("preplace_m", PREPLACE_M)), retreat_m=float(stage.get("retreat_m", RETREAT_M)),
                   probe_m=float(stage.get("probe_m", PLACE_PROBE_M)), probe_axis=stage.get("probe_axis", "world_down"),
                   release_without_contact=bool(stage.get("release_without_contact", False)))
    if kind == "press":
        out.update(standoff_m=float(stage.get("standoff_m", STANDOFF_M)), depth_m=float(stage.get("depth_m", DEPTH_M)))
    if kind == "twist":
        out.update(chunk_deg=float(stage.get("chunk_deg", TWIST_CHUNK_DEG)),
                   regrasp_backoff_m=float(stage.get("regrasp_backoff_m", TWIST_REGRASP_BACKOFF_M)))
    if stage.get("stall_guard"):
        out["stall_guard"] = dict(stage["stall_guard"])
    if kind == "base" and "accept_insecure_grasp" in stage:  # robocasa.carry_safety (refused without it)
        out["accept_insecure_grasp"] = bool(stage["accept_insecure_grasp"])
    return out


def via_point(tcp_p, entry, mount, radius_m=VIA_RADIUS_M, clearance_m=VIA_CLEARANCE_M, min_travel_m=VIA_MIN_TRAVEL_M):
    """transit 'auto': one waypoint for an entry more than ``min_travel_m`` away, pulled in to ``radius_m`` from the
    arm mount toward the entry point, ``clearance_m`` above the higher end, so the arm does not sweep straight
    through fixtures in between. None when it would lie within VIA_MIN_SEPARATION_M of either end."""
    if tcp_p is None or mount is None or np.linalg.norm(np.asarray(entry) - tcp_p) < min_travel_m:
        return None
    m, t = np.asarray(mount, float), np.asarray(entry, float)
    d = t[:2] - m[:2]
    r = float(np.linalg.norm(d))
    xy = t[:2] if r <= radius_m else m[:2] + d * (radius_m / r)
    via = np.array([xy[0], xy[1], max(float(tcp_p[2]), float(t[2])) + clearance_m])
    if np.linalg.norm(via - tcp_p) < VIA_MIN_SEPARATION_M or np.linalg.norm(via - t) < VIA_MIN_SEPARATION_M:
        return None
    return via


def via_points(stage, tcp_p, entry, mount):
    """Transit waypoints before a macro's entry pose, per the stage's transit mode."""
    mode = transit_mode(stage)
    if mode == "explicit":
        return [np.asarray(v, float) for v in stage["via_m"]]
    if mode == "auto":
        via = via_point(tcp_p, entry, mount, **(stage.get("transit_auto") or {}))
        return [] if via is None else [via]
    return []


def expand(stage, tcp_R, tcp_p=None, mount=None):
    """Macro stage -> list of (label, primitive, kwargs) for the executor. Transit waypoints follow the stage's
    transit mode (auto needs tcp_p and mount). Every move carries the stage's tolerances and stall_guard."""
    kind = stage["kind"]
    tol = tolerances(stage)
    stall = stall_override(stage)

    def mv(position, R, tol_m=None, **kw):
        return dict(position=position, rotation=R, tol_m=tol["position_m"] if tol_m is None else tol_m,
                    tol_rad=tol["rotation_rad"], **dict(kw, **stall))

    def transit(entry, R):
        vias = via_points(stage, tcp_p, entry, mount)
        return [("via" if len(vias) == 1 else f"via_{k + 1}", "move", mv(v, R)) for k, v in enumerate(vias)]
    if kind == "grasp":
        approach = _unit(stage.get("approach", [0, 0, -1]), "approach")
        R = _frame(stage, approach, tcp_R)
        p = np.asarray(stage["position_m"], float)
        pre = p - approach * float(stage.get("pregrasp_m", PREGRASP_M))
        lift = p + np.array([0, 0, float(stage.get("lift_m", LIFT_M))])  # executed from the measured grasp point
        return [("open", "gripper", dict(command="open"))] + transit(pre, R) + [("pregrasp", "move", mv(pre, R)),
                ("approach", "move", mv(p, R, step_m=0.015, expect_contact=True)),
                ("close", "gripper", dict(command="close", grip_target=grip_target_of(stage), grip_guard=stage.get("grip_guard"))),
                ("lift", "move", mv(lift, R, tol["lift_position_m"], step_m=0.02))]
    if kind == "place":
        approach = _unit(stage.get("approach", [0, 0, -1]), "approach")
        R = _frame(stage, approach, tcp_R) if {"approach", "yaw_deg", "jaw_axis"} & set(stage) else tcp_R
        p = np.asarray(stage["position_m"], float)
        pre = p - approach * float(stage.get("preplace_m", PREPLACE_M))
        retreat = p - approach * float(stage.get("retreat_m", RETREAT_M))
        return transit(pre, R) + [("preplace", "move", mv(pre, R)),
                ("lower", "move", mv(p, R, step_m=0.015, expect_contact=True, narrowing_is_contact=True)),
                ("release", "gripper", dict(command="open")), ("retreat", "move", mv(retreat, R))]
    if kind == "press":
        n = _unit(stage["normal"], "normal")
        p = np.asarray(stage["position_m"], float)
        R = _frame(stage, -n, tcp_R)
        standoff = p + n * float(stage.get("standoff_m", STANDOFF_M))
        pressed = p - n * float(stage.get("depth_m", DEPTH_M))
        press_kw = dict(step_m=0.01, expect_contact=True, stall_steps=ARM_STALL_WINDOWS["press"])
        return [("close", "gripper", dict(command="close"))] + transit(standoff, R) + [("standoff", "move", mv(standoff, R)),
                ("press", "move", mv(pressed, R, **press_kw)), ("withdraw", "move", mv(standoff, R))]
    raise ValueError("not_a_macro")


def held_twist_turn(stage):
    """robocasa.carry_safety: what a twist does when it starts while the jaws hold an 'object' grasp. None when it does
    not ratchet (chunk_deg 0, or |angle_deg| at most chunk_deg + TWIST_CHUNK_SLACK_DEG); 'continuous' (one turn, as with
    chunk_deg 0) when chunk_deg was left at its default; 'refused' (RATCHET_REFUSED, before moving) when the stage gave
    chunk_deg: a ratchet opens the jaws, which would drop the object."""
    chunk = effective_params(stage)["chunk_deg"]
    if not (chunk > 0 and abs(float(stage["angle_deg"])) > chunk + TWIST_CHUNK_SLACK_DEG):
        return None
    return "refused" if "chunk_deg" in stage else "continuous"


def grip_loss_kind(handle):
    """A lost fixture_handle grasp slipped off a fixture; any other lost grasp dropped an object."""
    return "handle_slipped" if handle else "object_dropped"


def tuck_decision(enabled, gripper_closed, handle, turn_rad, travel_m=None, holding=None):
    """(tuck?, why not): base stages tuck when carrying (gripper closed) or turning more than TUCK_MIN_TURN_RAD, unless
    tuck is disabled, a fixture_handle grasp is held (pulling it toward the mount would yank the fixture), or the move
    is short (under TUCK_MIN_TRAVEL_M without such a turn). ``holding`` (robocasa.step_economy: the jaws hold something,
    the gripper closed with the finger opening above empty_below_m) replaces gripper_closed as carrying; a gripper
    closed on nothing then tucks only for such a turn ('closed_empty_small_turn' otherwise)."""
    if not enabled:
        return False, "disabled"
    if gripper_closed and handle:
        return False, "fixture_handle_grasp"
    carrying = gripper_closed if holding is None else bool(holding)
    if travel_m is not None and travel_m < TUCK_MIN_TRAVEL_M and abs(turn_rad) <= TUCK_MIN_TURN_RAD:
        return False, "short_move"
    if carrying or abs(turn_rad) > TUCK_MIN_TURN_RAD:
        return True, None
    return False, "closed_empty_small_turn" if gripper_closed else "gripper_open_small_turn"


def should_tuck(stage, gripper_closed, handle, turn_rad, travel_m=None):
    return tuck_decision(tuck_settings(stage)["enabled"], gripper_closed, handle, turn_rad, travel_m)[0]


def base_target(stage, xy, heading):
    """World (xy, yaw) goal of a base stage from the base position ``xy`` and ``heading``; None leaves it free."""
    goal, yaw = stage.get("xy"), stage.get("yaw_rad")
    if "delta" in stage:
        delta = stage["delta"]
        f, l = float(delta.get("forward", 0)), float(delta.get("lateral", 0))
        goal = ([xy[0] + f * math.cos(heading) - l * math.sin(heading), xy[1] + f * math.sin(heading) + l * math.cos(heading)]
                if f or l else None)
        yaw = heading + float(delta.get("yaw_rad", 0)) if delta.get("yaw_rad") else (heading if goal is not None else None)
    return goal, yaw


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def sweep_poses(stage, p0, R0, step_deg=SWEEP_STEP_DEG):
    """Waypoints of an arc (rotation of the grip pose about a world axis) or a twist (about the tool z axis), one per
    ``step_deg`` (robocasa.speed_control: the stage's sweep_step_deg)."""
    angle = math.radians(float(stage["angle_deg"]))
    n = max(1, int(math.ceil(abs(math.degrees(angle)) / step_deg)))
    if stage["kind"] == "twist":
        axis, centre = R0[:, 2], np.asarray(p0, float)
    else:
        axis, centre = _unit(stage["axis_dir"], "axis_dir"), np.asarray(stage["axis_point_m"], float)
    poses = []
    for k in range(1, n + 1):
        Rk = rot_from_vec(axis * angle * k / n)
        poses.append((centre + Rk @ (np.asarray(p0) - centre), Rk @ R0, math.degrees(angle * k / n)))
    return poses


def _r(v):
    return [round(float(x), 4) for x in v]


def _spending(executor, part):
    """robocasa.stage_step_receipts: ``executor.spending(part)`` (MotionExecutor), or no context for an executor that
    does not attribute its steps."""
    spending = getattr(executor, "spending", None)
    return spending(part) if callable(spending) else nullcontext()


class StageRunner:
    # Reason of the stage a NativeEpisodeOver stopped, and the detail text of a stage that raises a ValueError when it
    # is evaluated (invalid_stage_argument:<text>). For --episode-identity instruction_only the worker sets the neutral
    # reason (termination.NEUTRAL_STOP_REASON) and a text that keeps only its own request codes (worker.neutral_text).
    episode_over_reason = EPISODE_OVER_STAGE_REASON
    argument_error_text = staticmethod(str)

    def __init__(self, executor):
        self.ex = executor

    def _target(self, stage, p=None, R=None):
        if p is None:
            p, R = self.ex.tcp()
        if stage["kind"] == "move":
            return np.asarray(stage["position_m"], float), orientation(stage.get("orientation"), R)
        if stage["kind"] == "move_relative":
            return p + np.asarray(stage["delta_m"], float), orientation(stage.get("orientation"), R)
        if stage["kind"] == "line":
            return p + _unit(stage["direction"], "direction") * float(stage["distance_m"]), R
        return None

    def _object_grasp_armed(self):
        return bool(self.ex.gripper_cmd > 0 and self.ex.grasp_width is not None and not self.ex.grasp_handle)

    @property
    def speed_control(self):
        """robocasa.speed_control: speed_preset / speed_scale on arm stages, echoed as effective_speed."""
        return bool(getattr(self.ex, "speed_control", False))

    @property
    def step_economy(self):
        """robocasa.step_economy: deferred post-motion holds (final_hold_steps), tuck and carry only while holding."""
        return bool(getattr(self.ex, "step_economy", False))

    @property
    def carry_safety(self):
        """robocasa.carry_safety: the carry gate and the grip-shift stop of carrying base stages, loss decisions
        (partial_loss), grasp reports at every stage and program end, and twists that never ratchet on a held object."""
        return bool(getattr(self.ex, "carry_safety", False))

    # robocasa.stage_step_receipts: the worker's count of env.step calls (a zero-argument callable the worker sets);
    # None (the default) leaves every stage row as it was. _marks holds (stage index, count, executor part counts) at
    # each stage start of the running program.
    step_counter = None
    _marks = ()
    # robocasa.preview_step_estimates: preview rows add estimated_native_steps (step_costs.py); False (the default)
    # leaves every preview as it was.
    step_estimates = False

    def _mark_stage(self, index):
        """robocasa.stage_step_receipts: stage ``index`` starts now."""
        if self.step_counter is not None:
            parts = getattr(self.ex, "step_parts", None)
            self._marks.append((index, self.step_counter(), dict(parts) if isinstance(parts, dict) else None))

    def _with_stage_steps(self, result):
        """robocasa.stage_step_receipts: every stage row of an execute result with native_steps, the env.step calls of
        that stage (from its start to the next stage's start, or to the end of the program), and native_step_parts
        {part: steps} when the executor attributes its steps (MotionExecutor.step_parts; the parts sum to native_steps).
        A row of a stage that never started (the preflight's unreachable stage) has native_steps 0 and no parts. The
        rows then sum exactly to the program's executed native steps."""
        if self.step_counter is None or not isinstance(result.get("stages"), list):
            return result
        end = self.step_counter()
        parts_now = getattr(self.ex, "step_parts", None)
        parts_now = dict(parts_now) if isinstance(parts_now, dict) else None
        spans = {}
        for k, (index, count, parts) in enumerate(self._marks):
            stop, stop_parts = (self._marks[k + 1][1:] if k + 1 < len(self._marks) else (end, parts_now))
            spent = None
            if parts is not None and stop_parts is not None:
                names = list(_motion.STEP_PARTS) + sorted(set(stop_parts) - set(_motion.STEP_PARTS))
                spent = {name: stop_parts.get(name, 0) - parts.get(name, 0) for name in names}
                spent = {name: value for name, value in spent.items() if value}
            spans[index] = (stop - count, spent)
        rows = []
        for row in result["stages"]:
            steps, spent = spans.get(row.get("index"), (0, None))
            rows.append(dict(row, native_steps=steps, **({} if spent is None else {"native_step_parts": spent})))
        return dict(result, stages=rows)

    def preview(self, stages):
        speed_fields(stages, self.speed_control)
        carry_safety_fields(stages, self.carry_safety)
        stages, ignored = split_inapplicable(stages)
        result = self._preview(stages, estimate=self.step_estimates)
        return dict(result, ignored_fields=ignored) if ignored else result

    def _preview(self, stages, estimate=False):
        """Reachability of every arm target (scratch IK; physics untouched). Base and torso stages move a scratch body
        pose in order (with the carry-check lift and tuck a base stage would make), and later arm targets are checked
        from the predicted grip site and arm mount at that pose; rows after one report the assumed body_pose.
        ``estimate`` (robocasa.preview_step_estimates): every row adds its step estimate from its planned start
        (_stage_estimate) and the result the program totals.
        robocasa.speed_control: arm rows echo effective_speed (the checked arc/twist samples do not depend on it).
        robocasa.step_economy: the tuck a base stage would make follows the jaws holding something (measured now,
        predicted after a gripper or macro stage: a close holds, a press closes on nothing, an open or place
        releases)."""
        validate(stages)
        kin = self.ex.kin
        results, q = [], None
        p, R = self.ex.tcp()
        mount = self.ex.mount()
        base_p, heading = self.ex.base_pose()
        xy, torso, body = [float(base_p[0]), float(base_p[1])], None, None
        closed, handle = self.ex.gripper_cmd > 0, bool(self.ex.grasp_handle)
        economy, holding = self.step_economy, None  # robocasa.step_economy: None = measure the jaws at the base stage
        grasped = self._object_grasp_armed()  # an object grasp is armed: base stages run the carry check by default
        # robocasa.preview_step_estimates: whether the next base drive runs without the calibration probe (the base
        # command map is known, or with robocasa.step_economy the constant map stands in for it until a drive
        # contradicts it) and the predicted torso height; with robocasa.step_economy the pricing state carried across
        # stages (_stage_terms: the hold the last arm motion still owes and whether the fingers are open with the
        # gripper commanded open) and the last row's raw terms.
        calibrated = (getattr(self.ex, "base_map", None) is not None
                      or bool(economy and not getattr(self.ex, "constant_map_contradicted", False)))
        height = float(self.ex.torso_height()) if estimate else None
        pricing = (dict(owed=0, fingers_open=bool(not closed
                                                   and self.ex.gripper_width() >= _motion.GRIP_OPEN_SKIP_MIN_M))
                   if estimate and economy else None)
        terms = None

        def reachable(pos_err, rot_err):
            return bool(pos_err <= IK_ACCEPT_POS_M and rot_err <= IK_ACCEPT_ROT_RAD)
        try:
            for i, stage in enumerate(stages):
                kind, targets, extra = stage["kind"], [], {}
                start, drive = (p, R, mount, closed), None   # robocasa.preview_step_estimates: the planned start
                priced = stage  # robocasa.carry_safety: a held twist that turns continuously is priced as one turn
                speed = speed_settings(stage) if self.speed_control and kind in SPEED_KINDS else None
                if speed is not None:  # robocasa.speed_control
                    extra["effective_speed"] = speed
                if kind in ("base", "torso"):
                    if kind == "base":
                        goal, yaw = base_target(stage, xy, heading)
                        turn = _wrap(yaw - heading) if yaw is not None else 0.0
                        travel = float(np.linalg.norm(np.asarray(goal) - xy)) if goal is not None else 0.0
                        pre = np.array(p, float)
                        carry = carry_settings(stage, grasped)
                        if carry["enabled"] and closed and pre[2] + carry["lift_m"] <= CARRY_LIFT_MAX_Z:
                            pre[2] += carry["lift_m"]
                        tuck = tuck_settings(stage)
                        trigger = max(TUCK_TRIGGER_M, tuck["radius_m"])
                        carrying = None
                        if economy:  # robocasa.step_economy: tuck while the jaws hold something
                            carrying = self.ex.holding() if holding is None else holding
                        tucks = bool(tuck_decision(tuck["enabled"], closed, handle, turn, travel, carrying)[0]
                                     and tuck_point(pre, mount, tuck["radius_m"], trigger) is not None)
                        drive = dict(travel=travel, turn=turn, carry=bool(carry["enabled"] and closed), tuck=tucks,
                                     carry_profile=bool(closed if carrying is None else carrying))
                        if tucks:
                            rise = tuck["raise_m"] if pre[2] + tuck["raise_m"] <= TUCK_RAISE_MAX_Z else 0.0
                            pre = tuck_point(pre + [0.0, 0.0, rise], mount, tuck["radius_m"], trigger)
                        if np.linalg.norm(pre - p) > 1e-6:
                            q_pre, pos_err, rot_err = kin.solve(pre, R, q_seed=q)
                            q = q_pre if reachable(pos_err, rot_err) else q
                        xy, heading = (list(goal) if goal is not None else xy), (yaw if yaw is not None else heading)
                    else:
                        torso = float(stage["height_m"])
                    kin.set_body(xy=xy, yaw=heading, torso=torso)
                    p, R, mount = kin.fk(q)
                    body = dict(base_xy=_r(xy), base_yaw_rad=round(float(heading), 4),
                                torso_height_m=round(float(self.ex.torso_height() if torso is None else torso), 4),
                                grip_site_m=_r(p))
                elif kind == "gripper":
                    closed = stage["command"] == "close"
                    handle = closed and grip_target_of(stage) == "fixture_handle"
                    grasped = closed and not handle
                    holding = closed if economy else holding
                elif kind in MACRO_KINDS:
                    subs = [(label, kw) for label, prim, kw in expand(stage, R, p, mount) if prim == "move"]
                    targets = [(label, kw["position"], kw["rotation"]) for label, kw in subs]
                    vias = [_r(kw["position"]) for label, kw in subs if label.startswith("via")]
                    extra["transit"] = dict(mode=transit_mode(stage), via_m=vias)
                    closed = kind != "place"
                    handle = kind == "grasp" and grip_target_of(stage) == "fixture_handle"
                    grasped = kind == "grasp" and not handle
                    holding = (kind == "grasp") if economy else holding
                elif kind in ("arc", "twist"):
                    # reachability samples at the default sub-step, whatever the speed
                    poses = sweep_poses(stage, p, R)
                    targets = [(f'{kind}_{round(deg)}deg', pk, Rk) for pk, Rk, deg in poses[len(poses) // 2::max(1, len(poses) // 2)]]
                    turn = held_twist_turn(stage) if self.carry_safety and kind == "twist" and grasped else None
                    if turn is not None:  # robocasa.carry_safety, for the object grasp predicted at this stage
                        extra["ratchet"] = dict(applied=False, reason="object_held", turn=turn, predicted=True)
                        priced = dict(stage, chunk_deg=0) if turn == "continuous" else stage
                else:
                    t = self._target(stage, p, R)
                    if t is not None:
                        targets = [(kind, *t)]
                    if stage.get("gripper") in ("open", "close"):
                        closed = stage["gripper"] == "close"
                        grasped = grasped and closed
                        holding = closed if economy else holding
                checks = []
                for label, position, rotation in targets:
                    q_new, pos_err, rot_err = kin.solve(position, rotation, q_seed=q)
                    ok = reachable(pos_err, rot_err)
                    check = dict(target=label, reachable=ok,
                                 ik_position_error_m=round(pos_err, 4), ik_rotation_error_rad=round(rot_err, 3))
                    q = q_new if ok else q
                    checks.append(check)
                if targets:  # later relative targets start where this stage ends
                    p, R = np.asarray(targets[-1][1], float), np.asarray(targets[-1][2], float)
                row = dict(index=i, kind=kind, checks=checks, reachable=all(c["reachable"] for c in checks) if checks else None)
                tol = tolerances(stage)
                if tol is not None:
                    row["effective_tolerances"] = tol
                row.update(extra)
                if body is not None:
                    row["body_pose"] = dict(body, predicted=True)
                if estimate:  # robocasa.preview_step_estimates
                    terms = self._stage_terms(priced, kind, *start, drive=drive, calibrated=calibrated, height=height,
                                              speed=speed, pricing=pricing)
                    row.update(step_costs.stage_estimate(terms))
                    calibrated = calibrated or kind == "base"
                    height = float(stage["height_m"]) if kind == "torso" else height
                results.append(row)
            if pricing is not None and pricing["owed"] and terms is not None:
                # robocasa.step_economy: the program's final hold, counted in its last stage (as the receipts count it).
                results[-1].update(step_costs.stage_estimate(terms + [step_costs.exact("final_hold", pricing["owed"])]))
        finally:
            kin.clear_body()
        out = dict(status="planned" if all(r["reachable"] is not False for r in results) else "unreachable",
                   stages=results, physics_advanced=False,
                   ik_accept=dict(position_m=IK_ACCEPT_POS_M, rotation_rad=IK_ACCEPT_ROT_RAD),
                   collision_scope="kinematic reachability only; fixtures and objects are not modelled")
        out["assumed_body_pose"] = (dict(body, source="predicted after the program's base/torso stages") if body is not None
                                    else dict(base_xy=_r(xy), base_yaw_rad=round(float(heading), 4), source="live"))
        if estimate:  # robocasa.preview_step_estimates: the program totals
            out.update(step_costs.program_estimate(results))
        return out

    def _stage_estimate(self, stage, kind, p, R, mount, closed, drive=None, calibrated=True, height=None, speed=None,
                        pricing=None):
        """robocasa.preview_step_estimates: the estimate fields of one preview row (step_costs.stage_estimate of
        _stage_terms)."""
        return step_costs.stage_estimate(self._stage_terms(stage, kind, p, R, mount, closed, drive=drive,
                                                           calibrated=calibrated, height=height, speed=speed,
                                                           pricing=pricing))

    def _stage_terms(self, stage, kind, p, R, mount, closed, drive=None, calibrated=True, height=None, speed=None,
                     pricing=None):
        """robocasa.preview_step_estimates: the priced parts of one stage (step_costs terms; None for a stage kind
        without a cost model), priced from the stage's planned start: grip-site pose (p, R), arm
        mount, commanded gripper (closed), the base stage's drive {travel, turn, carry, tuck, carry_profile}, whether
        a base stage drives without the calibration probe (``calibrated``: the map is known, or with
        robocasa.step_economy the constant map still stands) and the torso height. Each motion is priced by its own
        model over the straight distance from where the previous one ends. ``speed`` (robocasa.speed_control: the
        stage's effective_speed) sets the hold of its arm motions and sweep waypoints. ``pricing``
        (robocasa.step_economy: {owed, fingers_open}, carried across the program's stages) prices no hold of an arm
        motion (owed records what the last one owes; every part without an arm command pays it off) and each open by
        the skip and settle rule from fingers_open."""
        C = step_costs
        economy = pricing is not None
        hold = _motion.POST_MOTION_HOLD_STEPS if speed is None else speed["post_motion_hold_steps"]

        def arm(term, model, distance_m, owes=hold):
            # An arm motion: its own hold, or none with step economy (it owes ``owes`` hold steps instead).
            if economy:
                pricing["owed"] = owes
            return C.motion(term, model, distance_m, hold=0 if economy else owes)

        def pays(priced):
            # A part without an arm command: with step economy its control steps pay the hold still owed.
            if economy:
                pricing["owed"] = max(0, pricing["owed"] - priced["steps"])
            return priced

        def gripper(term, command, model="gripper_close"):
            if command == "open":
                priced = C.gripper_open(term, economy, economy and pricing["fingers_open"])
            else:
                priced = C.gripper_close(term, model)
            if economy:
                pricing["fingers_open"] = command == "open"
            return pays(priced)

        terms = []
        if kind in ("move", "move_relative"):
            position, rotation = self._target(stage, p, R)
            model = "free_joint" if path_kind_of(R, rotation) == "joint" else "free_cartesian"
            terms.append(arm(kind, model, float(np.linalg.norm(np.asarray(position, float) - p))))
        elif kind == "line":
            terms.append(arm(kind, "line", float(stage["distance_m"])))
        elif kind == "gripper":
            terms.append(gripper(stage["command"], stage["command"]))
        elif kind in MACRO_KINDS:
            point, frame = np.asarray(p, float), R
            for label, prim, kw in expand(stage, R, p, mount):
                if prim == "gripper":
                    terms.append(gripper(label, kw["command"], "press_close" if kind == "press" else "grasp_close"))
                    continue
                target = np.asarray(kw["position"], float)
                model = CONTACT_COST_MODELS.get(label) or (
                    "free_joint" if path_kind_of(frame, kw["rotation"]) == "joint" else "free_cartesian")
                terms.append(arm(label, model, float(np.linalg.norm(target - point))))
                point, frame = target, kw["rotation"]
            if kind == "grasp":
                terms.append(pays(C.exact("rerecord_hold", _motion.REGRASP_HOLD_STEPS)))
        elif kind == "torso":
            terms.append(pays(C.motion(kind, "torso", abs(float(stage["height_m"]) - float(height)))))
        elif kind == "wait":
            terms.append(pays(C.exact(kind, int(stage.get("steps", WAIT_STEPS)))))
        elif kind == "base":
            if not calibrated:      # step economy: only after a drive contradicted the constant base command map
                terms.append(C.exact("base_calibration", _motion.BASE_CALIBRATION_STEPS))
            if drive["carry"]:
                terms.append(pays(C.side_action("carry_check")))
            if drive["tuck"]:
                terms.append(C.side_action("tuck"))
                if economy:                                 # its last arm motion owes the default hold
                    pricing["owed"] = _motion.POST_MOTION_HOLD_STEPS
            terms.append(pays(C.base_drive(drive.get("carry_profile", closed), drive["travel"], drive["turn"])))
        elif kind == "arc":
            terms.append(C.sweep(kind, "arc", stage["angle_deg"], hold_per_deg=sweep_hold_per_deg(speed, economy)))
            if economy:
                pricing["owed"] = hold
        elif kind == "twist":
            terms.append(self._twist_term(stage, speed, economy))
            if economy:
                pricing["owed"] = hold
        else:
            return None
        if economy and kind in ("move", "move_relative", "line") and stage.get("gripper") in ("open", "close"):
            pricing["fingers_open"] = stage["gripper"] == "open"
        return terms

    def _twist_term(self, stage, speed, economy):
        """robocasa.preview_step_estimates: the estimate term of a twist stage (step_costs.sweep), one turn or, for a
        twist that ratchets (ratchet_plan), its planned chunks; its holds per sweep_hold_per_deg."""
        plan = ratchet_plan(stage)
        chunks, chunk = plan if plan is not None else (1, effective_params(stage)["chunk_deg"])
        return step_costs.sweep("twist", "twist", stage["angle_deg"], chunks=chunks, chunk_deg=chunk,
                                hold_per_deg=sweep_hold_per_deg(speed, economy))

    def preflight(self, stages):
        """Reachability of the absolute arm targets (move/grasp/place/press) that precede the first base/torso
        stage, which depend on the current body pose only; relative targets depend on where earlier stages end.
        Rejects only targets outside ik_accept (the same pair preview and execute use), never post-contact
        sub-targets."""
        indices = []
        for i, stage in enumerate(stages):
            if stage["kind"] in ("base", "torso"):
                break
            if stage["kind"] in TARGET_KINDS and not (stage["kind"] == "move" and stage.get("orientation") in (None, "keep")):
                indices.append(i)
        if not indices:
            return None
        # _preview, not preview: the program's own fields were already checked and split by execute().
        subset, ignored = split_inapplicable([stages[i] for i in indices])
        check = self._preview(subset)
        if ignored:
            check = dict(check, ignored_fields=ignored)
        for row, i in zip(check["stages"], indices):
            row["index"] = i
            row["blocking"] = [c for c in row["checks"] if c["target"] not in POST_CONTACT_TARGETS and not c["reachable"]]
        return check

    def _backoff(self, stage, direction, distance=None):
        """The stage's automatic backoff (None when backoff_m is 0)."""
        distance = backoff_distance(stage) if distance is None else distance
        if distance <= 0:
            return None
        tol = tolerances(stage) or dict(position_m=ARM_TOL_M, rotation_rad=ARM_TOL_RAD)
        return self.ex.backoff(direction, distance, tol_m=tol["position_m"], tol_rad=tol.get("rotation_rad", ARM_TOL_RAD))

    def _run_macro(self, stage, speed=None):
        """grasp/place/press with measured sub-step outcomes; stops (and backs off backoff_m) at the first real failure.
        ``speed`` (robocasa.speed_control, speed_settings): every sub-step motion, the place probe included, runs at
        it; the automatic backoff keeps its own settings."""
        kind = stage["kind"]
        p0, R = self.ex.tcp()
        steps = expand(stage, R, p0, self.ex.mount())
        approach = _unit(stage.get("approach", [0, 0, -1]), "approach") if kind != "press" else -_unit(stage["normal"], "normal")
        params = effective_params(stage)
        sub, reason = [], None

        def backoff(direction):
            b = self._backoff(stage, direction)
            if b is not None:
                sub.append(dict(step="backoff", **b))
        for label, prim, kw in steps:
            start, start_R = self.ex.tcp()
            if label == "lift":
                kw = dict(kw, position=start + np.array([0, 0, params["lift_m"]]))
            if speed is not None and prim == "move":  # robocasa.speed_control
                kw = speed_kw(kw, speed, stage)
            if label == "release" and self.ex.holding() and not params["release_without_contact"]:
                lower = sub[-1] if sub and sub[-1]["step"] == "lower" else {}
                if lower.get("reason") != "stopped_by_resistance":
                    # No contact on the way down: probe for the support before letting go, never drop from the air.
                    if params["probe_m"] <= 0:
                        reason = "no_support_contact"
                        break
                    p, Rp = self.ex.tcp()
                    axis = np.array([0.0, 0.0, -1.0]) if params["probe_axis"] == "world_down" else approach
                    tol = tolerances(stage)
                    probe = self.ex.move(p + axis * params["probe_m"], Rp, **speed_kw(dict(
                        step_m=0.01, max_steps=ARM_MAX_STEPS["probe"], tol_m=tol["position_m"],
                        tol_rad=tol["rotation_rad"], expect_contact=True, narrowing_is_contact=True,
                        **dict(dict(stall_steps=ARM_STALL_WINDOWS["probe"]), **stall_override(stage))), speed, stage))
                    sub.append(dict(step="probe", probe_m=params["probe_m"], probe_axis=params["probe_axis"], **probe))
                    if probe.get("reason") in ("grip_lost", "target_unreachable"):
                        reason = "grip_lost" if probe["reason"] == "grip_lost" else "probe_target_unreachable"
                        break
                    if probe.get("reason") != "stopped_by_resistance":
                        reason = "no_support_contact"
                        break
            result = getattr(self.ex, prim)(**kw)
            if kind == "grasp" and label == "close":
                result = {k: v for k, v in result.items() if k != "armed_thresholds"}  # reported once on the stage
            sub.append(dict(step=label, **result))
            if result.get("reason") == "grip_lost":
                reason = "grip_lost"
                break
            if kind == "grasp" and label == "approach" and result.get("reason") == "stopped_by_resistance" \
                    and result.get("position_error_m", 0) > params["max_approach_shortfall_m"]:
                reason = "approach_blocked_short"
                backoff(approach)
                break
            if kind == "grasp" and label == "close" and result.get("empty_grasp"):
                reason = "empty_grasp"
                self.ex.gripper("open")
                backoff(approach)
                break
            if not result.get("ok", True) and not (kw.get("expect_contact") and result.get("reason") == "stopped_by_resistance"):
                reason = f'{label}_{result.get("reason") or "failed"}'
                if prim == "move" and result.get("reason") == "blocked_or_stalled":
                    backoff(np.asarray(kw["position"]) - start)
                break
        out = dict(ok=reason is None, reason=reason, steps=sub)
        out["transit"] = dict(mode=transit_mode(stage), via_m=[_r(kw["position"]) for label, _, kw in steps if label.startswith("via")])
        if kind == "grasp" and reason is None:
            out["grasp_width_m"] = round(self.ex.rerecord_grasp(), 4)  # settled under the lifted object's weight
        if kind == "grasp" and self.ex.armed_thresholds() is not None:
            out["armed_thresholds"] = self.ex.armed_thresholds()  # the grip guard in force when the stage ends
        if kind == "grasp":
            out["holding_likely"] = bool(reason is None and self.ex.holding())
            if reason is None and not out["holding_likely"]:
                out.update(ok=False, reason="lost_after_lift")
        return out

    def _sweep_kw(self, stage):
        tol = tolerances(stage)
        return dict(dict(stall_steps=ARM_STALL_WINDOWS["sweep"]), tol_m=tol["position_m"], tol_rad=tol["rotation_rad"],
                    **stall_override(stage))

    def _run_sweep(self, stage, speed=None):
        """arc/twist: compliant rotation in small steps; stops on resistance and reports the swept angle. ok when at
        least min_progress_fraction of the angle was swept. A twist above chunk_deg + TWIST_CHUNK_SLACK_DEG ratchets in
        chunk_deg turns (release, back off regrasp_backoff_m, unwind the wrist, regrasp with the same grip guard).
        ``speed`` (robocasa.speed_control, speed_settings): waypoints every sweep_step_deg, and every motion at it
        except the ratchet's backoff."""
        requested = float(stage["angle_deg"])
        params = effective_params(stage)
        fraction, kw = params["min_progress_fraction"], speed_kw(self._sweep_kw(stage), speed, stage)
        chunk_deg = params.get("chunk_deg", 0.0)
        if stage["kind"] == "twist" and chunk_deg > 0 and abs(requested) > chunk_deg + TWIST_CHUNK_SLACK_DEG:
            p0, R0 = self.ex.tcp()
            approach = R0[:, 2].copy()
            grip_target, guard = self.ex.grip_target, self.ex.guard_override
            total, rounds, last = 0.0, [], None
            single = dict(stage, chunk_deg=0)
            while abs(requested - total) > TWIST_DONE_DEG:
                chunk = math.copysign(min(chunk_deg, abs(requested - total)), requested)
                last = (self._run_sweep(dict(single, angle_deg=chunk)) if speed is None
                        else self._run_sweep(dict(single, angle_deg=chunk), speed))
                total += last["swept_deg"]
                rounds.append(last["swept_deg"])
                if not last["ok"] or abs(requested - total) <= TWIST_DONE_DEG:
                    break
                if self.carry_safety and getattr(self.ex, "pending_loss", None) is not None:
                    # robocasa.carry_safety: a loss decided in the turn's last hold ends the twist there, before the
                    # release; the stage runner settles and reports it.
                    last = dict(last, ok=False, reason="grip_lost")
                    break
                self.ex.gripper("open")
                if params["regrasp_backoff_m"] > 0:
                    self.ex.backoff(approach, params["regrasp_backoff_m"], tol_m=kw["tol_m"], tol_rad=kw["tol_rad"])
                p, R = self.ex.tcp()
                self.ex.move(p, rot_from_vec(R[:, 2] * math.radians(-chunk)) @ R,
                             **speed_kw(dict(tol_m=kw["tol_m"], tol_rad=kw["tol_rad"]), speed, stage))  # unwind
                _, R = self.ex.tcp()
                self.ex.move(p0, R, **speed_kw(dict(step_m=0.015, expect_contact=True, tol_m=kw["tol_m"],
                                                    tol_rad=kw["tol_rad"]), speed, stage))               # back on
                if self.ex.gripper("close", grip_target=grip_target, grip_guard=guard).get("empty_grasp"):
                    return dict(ok=False, reason="regrasp_empty", requested_deg=requested, swept_deg=round(total, 1),
                                rounds_deg=rounds)
            ok = total * requested > 0 and abs(total) >= fraction * abs(requested) and (last or {}).get("reason") != "grip_lost"
            return dict(ok=ok, reason=None if ok else (last or {}).get("reason") or "insufficient_sweep",
                        requested_deg=requested, swept_deg=round(total, 1), rounds_deg=rounds,
                        finger_opening_m=round(self.ex.gripper_width(), 4))
        p0, R0 = self.ex.tcp()
        axis = R0[:, 2] if stage["kind"] == "twist" else _unit(stage["axis_dir"], "axis_dir")
        last = None
        for pk, Rk, _deg in sweep_poses(stage, p0, R0, *(() if speed is None else (speed["sweep_step_deg"],))):
            last = self.ex.move(pk, Rk, step_m=0.015, max_steps=ARM_MAX_STEPS["sweep"], expect_contact=True, **kw)
            if not last["ok"] and last.get("reason") in ("stopped_by_resistance", "target_unreachable", "step_limit", "grip_lost"):
                break
        p, R = self.ex.tcp()
        swept = math.degrees(float(rotvec(R @ R0.T) @ axis))
        ok = swept * requested > 0 and abs(swept) >= fraction * abs(requested) and (last or {}).get("reason") != "grip_lost"
        out = dict(ok=ok, reason=None if ok else (last or {}).get("reason") or "insufficient_sweep",
                   requested_deg=requested, swept_deg=round(swept, 1), final_position_m=_r(p),
                   finger_opening_m=round(self.ex.gripper_width(), 4))
        if (last or {}).get("stall_guard"):
            out["stall_guard"] = last["stall_guard"]
        return out

    def _run_base(self, stage):
        """Base stage: carry check (by default when an object grasp is armed), tuck per tuck_decision, then drive.
        robocasa.carry_safety: the carry gate comes first (_carry_gate), the carry check fails on a grip_shift by
        default, and from the tuck on the first grip_shift warning stops an object-carrying stage (the grip-shift stop:
        the tuck holds, the drive brakes; grip_slipping); weakened safety defaults are safety_overrides lines."""
        safety, lines = self.carry_safety, []
        gate = None
        if safety:
            refusal, gate = self._carry_gate(stage, lines)
            if refusal is not None:
                return refusal
        p, heading = self.ex.base_pose()
        xy, yaw = base_target(stage, p[:2], heading)
        turn = _wrap(yaw - heading) if yaw is not None else 0.0
        travel = float(np.linalg.norm(np.asarray(xy) - p[:2])) if xy is not None else 0.0
        closed = self.ex.gripper_cmd > 0
        carry_cfg = carry_settings(stage, self._object_grasp_armed(), safety)
        if safety:
            lines += self._carry_check_overrides(stage)
        carry = None
        if carry_cfg["enabled"]:
            carry = self.ex.carry_check(lift_m=carry_cfg["lift_m"], fail_on_grip_shift=carry_cfg["fail_on_grip_shift"])
            if carry.get("grip_slipping"):  # the grip-shift stop fired during the check: never drive
                return self._safe_base(dict(ok=False, reason="grip_slipping", carry_check=carry), gate, lines)
            if not carry.get("ok"):  # lost (or shifted with fail_on_grip_shift) while lifted and held: never drive
                return self._safe_base(dict(ok=False, reason="insecure_grasp_for_carry", carry_check=carry,
                                            **({"grip_loss": grip_loss_kind(self.ex.grasp_handle)}
                                               if carry.get("grip_lost") else {})), gate, lines)
        if safety and self._object_grasp_armed() and getattr(self.ex, "shift_stop", None) is None:
            # robocasa.carry_safety: from the tuck on, the first grip_shift warning stops the stage.
            self.ex.shift_stop = dict(after=_motion.CARRY_DRIVE_SHIFT_STOP_AFTER, start=len(self.ex.grip_shifts))
        cfg = tuck_settings(stage)
        holding = self.ex.holding() if self.step_economy else None  # robocasa.step_economy: tuck only while holding
        do_tuck, why = tuck_decision(cfg["enabled"], closed, self.ex.grasp_handle, turn, travel, holding)
        tuck_report = dict(cfg, applied=do_tuck)
        if not do_tuck:
            tuck_report["skipped"] = why
        else:
            tuck = self.ex.tuck(radius_m=cfg["radius_m"], raise_m=cfg["raise_m"])
            if tuck.get("reason") in ("grip_lost", "grip_slipping"):
                return self._safe_base(dict(tuck, tuck=tuck_report), gate, lines)
            tuck_report.update({k: tuck[k] for k in ("ok", "reason", "skipped", "travelled_m", "raised_m") if tuck.get(k) is not None})
        tol = tolerances(stage)
        g = stall_override(stage)
        result = self.ex.base_goal(xy=xy, yaw=yaw, tol_m=tol["position_m"], tol_rad=tol["yaw_rad"],
                                   **({"stall_steps": g["stall_steps"]} if "stall_steps" in g else {}),
                                   **({"stall_min_progress_m": g["stall_min_progress_m"]} if "stall_min_progress_m" in g else {}))
        if carry is not None:
            result["carry_check"] = carry
        result["tuck"] = tuck_report
        return self._safe_base(result, gate, lines)

    # ---- robocasa.carry_safety ----
    def _carry_gate(self, stage, lines):
        """Before a base stage moves anything while the jaws hold an 'object' grasp, read that grasp's history
        (MotionExecutor.carry_gate: a grip_shift warning since its close, a finger opening below
        CARRY_GATE_OPENING_RATIO x its reference width, the close's or the one a grasp stage's lift re-recorded, a loss
        report). Returns (refusal, gate): with a failed rule
        the stage fails insecure_grasp_for_carry with carry_gate before moving, unless the stage gives
        accept_insecure_grasp true, which drives anyway and adds a safety_overrides line to ``lines``."""
        if not (self.ex.holding() and self.ex.grip_target == "object"):
            return None, None
        gate = self.ex.carry_gate()
        if gate is None:
            # Something holds the closed fingers apart, but no close recorded a grasp (a move or line that opened the
            # gripper during its motion ended it, and the hold after the motion closed the fingers again): no guard is
            # armed and there is no history to read, so the gate fails it too.
            gate = dict(failed=["no_grasp_record"], finger_opening_m=round(self.ex.gripper_width(), 4))
        if not gate["failed"]:
            return None, None
        if not stage.get("accept_insecure_grasp"):
            return dict(ok=False, reason="insecure_grasp_for_carry", carry_gate=dict(gate, refused=True)), None
        lines.append(dict(field="accept_insecure_grasp", default=False, used=True,
                          effect=SAFETY_EFFECTS["accept_insecure_grasp"]))
        return None, dict(gate, refused=False, overridden_by="accept_insecure_grasp")

    def _carry_check_overrides(self, stage):
        """safety_overrides lines of a base stage that weakens the carry check of an armed object grasp."""
        if not self._object_grasp_armed():
            return []
        given = stage.get("carry_check") or {}
        if given.get("enabled") is False:
            return [dict(field="carry_check.enabled", default=True, used=False,
                         effect=SAFETY_EFFECTS["carry_check_enabled"])]
        if given.get("fail_on_grip_shift") is False:
            return [dict(field="carry_check.fail_on_grip_shift", default=True, used=False,
                         effect=SAFETY_EFFECTS["carry_check_fail_on_grip_shift"])]
        return []

    def _safe_base(self, result, gate, lines):
        """A base result under robocasa.carry_safety: the overridden carry gate, the grip-shift stop's measured state
        (grip_slipping) and the stage's safety_overrides lines; unchanged without the switch."""
        if not self.carry_safety:
            return result
        result = dict(result)
        if gate is not None:
            result["carry_gate"] = gate
        if "grip_slipping" not in result and getattr(self.ex, "shift_stop", None) is not None \
                and self.ex.shift_stop_due():  # the stop fired (also when the object then fell during its stop)
            result["grip_slipping"] = self.ex.slip_report()
        if lines:
            result["safety_overrides"] = list(result.get("safety_overrides") or []) + lines
        return result

    def _held_twist(self, stage):
        """A twist whose angle would ratchet (chunk_deg above 0 and |angle_deg| above chunk_deg +
        TWIST_CHUNK_SLACK_DEG) never opens the jaws on a held object: while the jaws hold an 'object' grasp at the
        stage start it turns in one continuous turn (chunk_deg 0) when the stage left chunk_deg at its default, and it
        is refused before it moves (reason RATCHET_REFUSED) when the stage asked for the ratchet. Returns (stage to
        run, refused, ratchet report or None)."""
        turn = held_twist_turn(stage)
        if turn is None or not (self.ex.holding() and self.ex.grip_target == "object"):
            return stage, False, None
        report = dict(applied=False, reason="object_held", chunk_deg=effective_params(stage)["chunk_deg"],
                      chunk_deg_given="chunk_deg" in stage, turn=turn, finger_opening_m=round(self.ex.gripper_width(), 4))
        return (dict(stage, chunk_deg=0) if turn == "continuous" else stage), turn == "refused", report

    def _decide_loss(self, result):
        """Settle the loss the guard decided during this stage (MotionExecutor.settle_loss) and report it: reason
        grip_lost or partial_loss (then <reason>_during_<kind>), grip_loss_check the evidence (with the re-armed
        thresholds after a partial loss) and reason_before_loss what else had stopped the stage first."""
        check = self.ex.settle_loss()
        partial = check["outcome"] == "partial_loss"
        if partial:
            check = dict(check, armed_thresholds=self.ex.armed_thresholds())
        out = dict(result, ok=False, reason="partial_loss" if partial else "grip_lost", grip_loss_check=check)
        if partial:
            out.pop("grip_loss", None)  # e.g. the carry check's report of the reading that decided it
        if result.get("reason") not in (None, "grip_lost", "grip_slipping", "partial_loss"):
            out["reason_before_loss"] = result["reason"]
        if "armed_thresholds" in out:
            thresholds = self.ex.armed_thresholds()
            if thresholds is None:
                del out["armed_thresholds"]
            else:
                out["armed_thresholds"] = thresholds
        if "holding_likely" in out:
            out["holding_likely"] = bool(self.ex.holding())
        return out

    def _settle_program_loss(self, out):
        """A loss decided in the program's final hold (robocasa.step_economy, counted in its last stage) is settled
        and reported on the last stage row; returns (rows, index of that row when it was ok before, else None)."""
        if getattr(self.ex, "pending_loss", None) is None or not out:
            return out, None
        row = dict(out[-1])
        check = self._settle_loss_check()
        reason = "partial_loss" if check["outcome"] == "partial_loss" else "grip_lost"
        was_ok = bool(row.get("ok"))
        if row.get("reason") is not None:
            row["reason_before_loss"] = row["reason"]
        row.update(ok=False, reason=f"{reason}_during_{row.get('kind')}", grip_loss_check=check,
                   finger_opening_m=round(self.ex.gripper_width(), 4))
        if reason == "grip_lost":
            row["grip_loss"] = grip_loss_kind(self.ex.grasp_handle)
        row.pop("grip", None)
        grip = self.ex.grip_report()
        if grip is not None:
            row["grip"] = grip
        return out[:-1] + [row], (row.get("index") if was_ok else None)

    def _settle_loss_check(self):
        """robocasa.carry_safety: settle the pending loss (MotionExecutor.settle_loss) where a program ends or a
        cancellation stopped it: its evidence, or, when the episode's native terminal (the stage stop reason) or a
        cancellation ('stopped_by_cancel') keeps the settle from running, the loss abandoned as undecided
        (MotionExecutor.abandon_loss)."""
        try:
            return self.ex.settle_loss()
        except NativeEpisodeOver:
            return self.ex.abandon_loss(self.episode_over_reason)
        except RuntimeError as error:
            if str(error) != "cancelled":
                raise
            return self.ex.abandon_loss("stopped_by_cancel")

    def _with_grip(self, result):
        """robocasa.carry_safety: a program result reports grip while the jaws hold something."""
        if not self.carry_safety:
            return result
        grip = self.ex.grip_report()
        return dict(result, grip=grip) if grip is not None else result

    def _guard_overrides(self, stage, closes_before):
        """robocasa.carry_safety: safety_overrides lines of a grasp/gripper close whose grip_guard weakens a
        default, compared with the guard as armed by this stage's close (MotionExecutor.last_close, never the width
        re-recorded after a lift or a grip_shift). drop_below_m below the default for the armed width (the default the
        grasp would have used under its other grip_guard values); with no grasp armed (empty close, no close in the
        stage) a drop_below_m below the lowest default any grasp gets (empty_below_m + the floor margin) is reported
        with default null and the reason. shift_warn_m 0 or above the default, drop_consecutive_steps above it."""
        guard = stage.get("grip_guard") or {}
        if not guard or not (stage["kind"] == "grasp" or (stage["kind"] == "gripper" and stage.get("command") == "close")):
            return []
        close = getattr(self.ex, "last_close", None) if getattr(self.ex, "close_count", 0) > closes_before else None
        target = close["grip_target"] if close else grip_target_of(stage)
        defaults = grip_guard_defaults(target)
        lines = []
        if guard.get("drop_below_m") is not None:
            used = float(guard["drop_below_m"])
            others = {k: v for k, v in guard.items() if k != "drop_below_m"}
            width = close["armed_width_m"] if close else None
            if width is not None:
                default = resolve_grip_guard(width, target, others, narrow_scaled=self.carry_safety)["drop_below_m"]
                if used < default - 1e-9:
                    lines.append(dict(field="grip_guard.drop_below_m", default=round(default, 4), used=round(used, 4),
                                      effect=SAFETY_EFFECTS["drop_below_m"]))
            else:
                empty = float(others.get("empty_below_m", defaults["empty_below_m"]))
                lowest = empty + GRIP_DROP_FLOOR_MARGIN_M
                if self.carry_safety and target != "fixture_handle":
                    # robocasa.carry_safety: a grasp just wider than empty_below_m gets half its width.
                    lowest = min(lowest, _motion.GRIP_DROP_FRACTION * empty)
                if used < lowest - 1e-9:
                    lines.append(dict(field="grip_guard.drop_below_m", default=None, used=round(used, 4),
                                      reason="no_grasp_armed" if close else "no_close_in_stage",
                                      lowest_default_m=round(lowest, 4), effect=SAFETY_EFFECTS["drop_below_m"]))
        warn = guard.get("shift_warn_m")
        if warn is not None and defaults["shift_warn_m"] > 0 and (warn == 0 or warn > defaults["shift_warn_m"] + 1e-9):
            lines.append(dict(field="grip_guard.shift_warn_m", default=defaults["shift_warn_m"], used=warn,
                              effect=SAFETY_EFFECTS["shift_warn_m_carry_safety"]))
        steps = guard.get("drop_consecutive_steps")
        if steps is not None and steps > defaults["drop_consecutive_steps"]:
            lines.append(dict(field="grip_guard.drop_consecutive_steps", default=defaults["drop_consecutive_steps"],
                              used=steps, effect=SAFETY_EFFECTS["drop_consecutive_steps"]))
        empty = guard.get("empty_below_m")
        if self.carry_safety and empty is not None and empty > defaults["empty_below_m"] + 1e-9:
            # robocasa.carry_safety: a raised empty threshold can turn a held object into an empty close.
            lines.append(dict(field="grip_guard.empty_below_m", default=defaults["empty_below_m"], used=empty,
                              effect=SAFETY_EFFECTS["empty_below_m"]))
        return lines

    def _run_arm_move(self, stage, speed=None):
        """move/move_relative/line; ``speed`` (robocasa.speed_control): speed_settings of the stage (its automatic
        backoff keeps its own settings)."""
        kind = stage["kind"]
        position, rotation = self._target(stage)
        gripper = {"open": -1.0, "close": 1.0}.get(stage.get("gripper"))
        start, _ = self.ex.tcp()
        tol = tolerances(stage)
        result = self.ex.move(position, rotation, **speed_kw(dict(
            gripper=gripper, expect_contact=kind == "line", step_m=0.015 if kind == "line" else 0.03,
            tol_m=tol["position_m"], tol_rad=tol["rotation_rad"], **stall_override(stage)), speed, stage))
        if kind == "line" and result.get("reason") == "stopped_by_resistance":
            fraction = effective_params(stage)["min_progress_fraction"]
            result["ok"] = result["travelled_m"] >= fraction * float(stage["distance_m"])
        if result.get("reason") == "blocked_or_stalled":
            b = self._backoff(stage, np.asarray(position) - start)
            if b is not None:
                result["backoff"] = b
        return result

    def execute(self, stages, continue_on_failure=False):
        speed_fields(stages, self.speed_control)
        carry_safety_fields(stages, self.carry_safety)
        stages, ignored = split_inapplicable(stages)
        self._marks = []
        result = self._with_stage_steps(self._execute(stages, continue_on_failure))
        return dict(result, ignored_fields=ignored) if ignored else result

    def _execute(self, stages, continue_on_failure=False):
        validate(stages)
        check = self.preflight(stages)
        bad = next((r for r in check["stages"] if r["blocking"]), None) if check is not None else None
        if bad is not None:
            return self._with_grip(dict(
                status="failed", reason="preflight_target_unreachable", completed_stages=0, failed_stage=bad["index"],
                physics_advanced=False, ik_accept=check["ik_accept"],
                stages=[dict(index=bad["index"], kind=bad["kind"], ok=False, reason="target_unreachable",
                             checks=bad["checks"])]))
        with self._owed_holds():
            return self._run_stages(stages, continue_on_failure)

    @contextmanager
    def _owed_holds(self):
        """robocasa.step_economy: while a program runs, its arm motions owe their post-motion holds instead of running
        them (MotionExecutor.defer_holds, paid by later steps without an arm command and by _final_hold); nothing stays
        owed after the program. Without the switch it does nothing."""
        if not self.step_economy:
            yield
            return
        self.ex.defer_holds, self.ex.pending_hold = True, 0
        try:
            yield
        finally:
            self.ex.defer_holds, self.ex.pending_hold = False, 0

    def _final_hold(self):
        """robocasa.step_economy: the hold the program still owes after its last arm motion (that motion's post-motion
        hold steps minus the control steps without an arm command taken since), run before the program's result is
        measured: {final_hold_steps} (with final_hold_interrupted, the stage stop reason ('episode_over', or 'stopped' under
        --episode-identity instruction_only) or 'stopped_by_cancel', when the episode ended or a cancellation arrived during it); {} without the switch. With robocasa.stage_step_receipts its steps
        count as post_motion_hold of the program's last stage."""
        if not self.step_economy:
            return {}
        owed = int(getattr(self.ex, "pending_hold", 0) or 0)
        self.ex.defer_holds, self.ex.pending_hold = False, 0
        done, interrupted = 0, None
        try:
            with _spending(self.ex, "post_motion_hold"):
                for _ in range(owed):
                    self.ex.hold(1)
                    done += 1
        except NativeEpisodeOver:
            # The worker's step wrapper ends the episode right after the step that ended it (the episode was still
            # running when the hold began: a stage that ends it stops the program before this hold).
            done += 1
            interrupted = self.episode_over_reason
        except RuntimeError as error:  # a cancellation is checked before a step: that step never ran
            if str(error) != "cancelled":
                raise
            interrupted = "stopped_by_cancel"
        return dict(final_hold_steps=done, **({} if interrupted is None else {"final_hold_interrupted": interrupted}))

    def _run_stages(self, stages, continue_on_failure):
        out, ok_all = [], True
        safety = self.carry_safety  # robocasa.carry_safety
        for i, stage in enumerate(stages):
            self._mark_stage(i)
            kind = stage["kind"]
            shifts = len(self.ex.grip_shifts)
            # robocasa.speed_control: the stage's speed (effective_speed) for every arm motion it runs.
            speed = speed_settings(stage) if self.speed_control and kind in SPEED_KINDS else None
            closes = getattr(self.ex, "close_count", 0)
            refused, ratchet = False, None  # robocasa.carry_safety: a twist on a held object
            try:
                if safety and kind == "twist":
                    stage, refused, ratchet = self._held_twist(stage)
                if refused:
                    result = dict(ok=False, reason=RATCHET_REFUSED)
                elif kind in MACRO_KINDS:
                    result = self._run_macro(stage) if speed is None else self._run_macro(stage, speed)
                elif kind in ("arc", "twist"):
                    result = self._run_sweep(stage) if speed is None else self._run_sweep(stage, speed)
                elif kind in ("move", "move_relative", "line"):
                    result = self._run_arm_move(stage) if speed is None else self._run_arm_move(stage, speed)
                elif kind == "gripper":
                    if stage["command"] == "close":
                        result = self.ex.gripper("close", grip_target=grip_target_of(stage), grip_guard=stage.get("grip_guard"))
                    else:
                        result = self.ex.gripper("open")
                elif kind == "torso":
                    result = self.ex.torso(float(stage["height_m"]), tol=tolerances(stage)["position_m"])
                elif kind == "wait":
                    with _spending(self.ex, "wait"):
                        self.ex.hold(int(stage.get("steps", WAIT_STEPS)))
                    result = dict(ok=True)
                elif kind == "base":
                    result = self._run_base(stage)
                else:
                    raise ValueError(f"unsupported_stage_kind:{kind}")
                if safety and getattr(self.ex, "pending_loss", None) is not None:
                    # robocasa.carry_safety: the loss the guard decided in this stage, partial_loss or lost.
                    result = self._decide_loss(result)
            except NativeEpisodeOver:
                # The episode ended at its native terminal inside this stage (the worker's step wrapper): the stage
                # stops where the step that ended it left the robot, and no later stage runs.
                row = dict(index=i, kind=kind, ok=False, reason=self.episode_over_reason)
                if safety and getattr(self.ex, "pending_loss", None) is not None:
                    # robocasa.carry_safety: a loss the guard decided in this stage; no step can settle it now.
                    row["grip_loss_check"] = self.ex.abandon_loss(self.episode_over_reason)
                out.append(row)
                return dict(status="stopped", stages=out, completed_stages=i)
            except RuntimeError as error:
                if str(error) == "cancelled":
                    row = dict(index=i, kind=kind, ok=False, reason="stopped_by_cancel")
                    if safety and getattr(self.ex, "pending_loss", None) is not None:
                        # robocasa.carry_safety: a loss the guard decided before the cancellation is reported here,
                        # never on the next program's first stage.
                        row["grip_loss_check"] = self._settle_loss_check()
                    out.append(row)
                    return self._with_grip(dict(status="stopped", stages=out, completed_stages=i))
                raise
            except ValueError as error:
                # A stage argument that only fails when evaluated (e.g. a degenerate frame): this stage fails,
                # the program stops, and the episode keeps accepting actions.
                result = dict(ok=False, reason=f"invalid_stage_argument:{self.argument_error_text(error)}")
            finally:
                self.ex.shift_stop = None
            if result.get("reason") == "grip_lost":
                result = dict(result, ok=False, reason=f"grip_lost_during_{kind}",
                              grip_loss=grip_loss_kind(self.ex.grasp_handle), finger_opening_m=round(self.ex.gripper_width(), 4))
            elif result.get("reason") == "partial_loss":  # robocasa.carry_safety: still between the fingers
                result = dict(result, ok=False, reason=f"partial_loss_during_{kind}",
                              finger_opening_m=round(self.ex.gripper_width(), 4))
            if len(self.ex.grip_shifts) > shifts:  # non-fatal: the object narrowed in the jaws but is still held
                result = dict(result, grip_shift=self.ex.grip_shifts[shifts:])
            if ratchet is not None:
                result = dict(result, ratchet=ratchet)
            if stage.get("resolved_from_pixels"):
                result = dict(result, target_position_m=stage["position_m"])
            tol, params = tolerances(stage), effective_params(stage)
            if tol is not None:
                result = dict(result, effective_tolerances=tol)
            if safety:  # robocasa.carry_safety: the base stage's lines and a close's weakened grip guard
                overrides = list(result.get("safety_overrides") or ()) + self._guard_overrides(stage, closes)
                if overrides:
                    result = dict(result, safety_overrides=overrides)
            if speed is not None:  # robocasa.speed_control
                result = dict(result, effective_speed=speed)
            if params:
                result = dict(result, effective_params=params)
            if safety:  # robocasa.carry_safety: the grasp as measured at the stage end
                grip = self.ex.grip_report()
                if grip is not None:
                    result = dict(result, grip=grip)
            out.append(dict(index=i, kind=kind, **result))
            if not result.get("ok", False):
                ok_all = False
                if not continue_on_failure:
                    final = self._final_hold()
                    if safety:
                        out, _ = self._settle_program_loss(out)
                    return self._with_grip(dict(status="failed", stages=out, completed_stages=i, failed_stage=i,
                                                **final))
        final = self._final_hold()
        failed_at = None
        if safety:
            out, failed_at = self._settle_program_loss(out)
        p, R = self.ex.tcp()
        result = dict(status="completed" if ok_all and failed_at is None else "failed", stages=out,
                      completed_stages=len(stages) if failed_at is None else failed_at,
                      tcp_position_m=_r(p), tcp_quaternion_xyzw=[round(v, 4) for v in mat_to_quat_xyzw(R)],
                      finger_opening_m=round(self.ex.gripper_width(), 4), **final)
        if failed_at is not None:
            result["failed_stage"] = failed_at
        return self._with_grip(result)
