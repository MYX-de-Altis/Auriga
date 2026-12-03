"""RoboCasa365 tools: the native stage-program robot_action and the backend's declared read-only queries.

``robot_action`` (``ToolSpec.replaces_builtin``) runs an ordered stage program on the RoboCasa worker's native
executor as one ``BackendPrimitiveAction`` (primitive ``robot_stages``) through ``ToolContext.execute``, so through
``Harness.execute``. Its preview and the world-point reads (``back_project_batch``, ``query_world_map``) are read-only
worker queries through ``Harness.backend_query``; none of them steps physics. A tool is registered only when its
robocasa switch is on and is available only while the worker declares it (``capabilities.backend_primitives`` /
``backend_queries``), so the catalog and an invocation give the same reason. Every RoboCasa tool runs in arrival order
(``ToolSpec.parallel`` False).

The contracts state every bound, enum value and item count in the text of their own field, name exactly the run's
cameras in every camera enum, offer stage target_px only when the run records world points, and mention no task
predicate. Every number in the stage contract is read from the executor's own constants
(``robot/backends/robocasa/motion.py`` and ``stages.py``). The switches extend the contract: ``stage_steps``
(robocasa.stage_step_receipts) documents the per-stage native steps of execute receipts, ``step_estimates``
(robocasa.preview_step_estimates) the preview's step estimates and their cost model (``step_costs.py``), ``step_limit``
(a declared native step limit) the remaining native steps, ``speed_control`` (robocasa.speed_control) publishes the
stage fields speed_preset and speed_scale with their mapping table, ``step_economy`` (robocasa.step_economy) states the
executor's step savings and their receipt fields, and ``carry_safety`` (robocasa.carry_safety) states the carry-safety
rules, their stage field accept_insecure_grasp and their receipt fields; all off, the contract is the one without them,
byte for byte.

The technical-report condition (robocasa.legacy_observation_contract; ``report_texts``) publishes frozen definitions
instead, the model-visible texts of the v1 package that measured the technical report's result, byte for byte: RPent's
world-map contracts (``robot/backends/robocasa/robocasa_tools.json``) and the v1 robot_action, success_criteria and
task_progress definitions (``robocasa_report_tools.json``, rendered once by revision 48f64ee). They are data, never
edited or generated here: the handlers are the current ones, and the tests check that the frozen robot_action schema
accepts exactly what the current stage contract accepts and that every executor constant its text states is still the
executor's value. Only that condition adds the privileged task queries (``task_queries``, robocasa.legacy_task_queries)
and task_progress in the execute display.
"""
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable

from ....core.contracts import SCHEMA_VERSION
from ....core.tool_output import StructuredText, ToolOutput, ToolResponse, output_contract_error
from ....robot.backends.robocasa import motion as M
from ....robot.backends.robocasa import stages as S
from ....robot.backends.robocasa import step_costs
from ....robot.backends.robocasa.contracts import load_contracts
from ..registry import ToolSpec

# s, the deadline of one stage program (actor calls have no timeout_s field); the host waits REPLY_GRACE_S more.
NATIVE_STAGE_TIMEOUT_S = 600
NATIVE_PRIMITIVE = "robot_stages"
# The camera a query or target_px reads when the call names none (the worker's default).
DEFAULT_CAMERA = "agentview"
ACTION_SCHEMA = dict(type="object", properties={"receipt": dict(type="object", properties={"status": {"type": "string"}},
    required=["status"], additionalProperties=True)}, required=["receipt"], additionalProperties=True)
DATA_SCHEMA = dict(type="object", additionalProperties=True, description="Backend query result.")
# back_project_batch: pixels per call (RPent's bound, kept by the current contract).
MAX_PROJECTED_PIXELS = 50
# query_world_map: RPent's clustering, which the current contract describes (robots/robocasa/tools.py query_world_map).
QUERY_DEFAULTS = dict(z_min=0.85, z_max=0.95, min_cluster_size=10)
QUERY_SAMPLE_STRIDE = 5      # every 5th kept pixel, in row-major order, is a sample
QUERY_MAX_CLUSTERS = 20
# The technical-report condition's frozen tool definitions (robot_action, success_criteria, task_progress,
# object_table), as the v1 package sent them; see the module docstring.
REPORT_TOOLS = Path(__file__).with_name("robocasa_report_tools.json")
# The cameras the technical-report condition publishes (RPent's set plus navview); the frozen camera enums name them.
REPORT_CAMERAS = ("agentview", "wrist", "navview")


@dataclass(frozen=True)
class RoboCasaToolPort:
    """The owner-bound callbacks of the RoboCasa tools; never the robot, the Store or the registry.

    ``query(name, arguments, correlation)``: ``Harness.backend_query``, one declared read-only worker query.
    ``present_observation(observation_id, correlation)``: the actor content items of a stored observation (metadata
    projection and images), as an action result attaches them. ``record(event_type, payload, correlation, **timing)``:
    one internal Store event (an observer record, never model-visible)."""
    query: Callable
    present_observation: Callable
    record: Callable

    @classmethod
    def bind(cls, harness):
        """Bind to the run's Harness through ``harness()``, a zero-argument callable (a Workbench binds late)."""
        def present(observation_id, correlation):
            runtime = harness()
            return runtime.observation_content(runtime.store.read("observation", observation_id), correlation)
        return cls(query=lambda name, arguments, correlation: harness().backend_query(name, arguments, correlation),
                   present_observation=present,
                   record=lambda event_type, payload, correlation, **timing: harness().store.event(
                       event_type, payload, correlation, world_kind="internal", **timing))


def _declared(kind, name):
    def unavailable(availability, arguments):
        declared = (availability.capabilities or {}).get(kind) or ()
        return None if name in declared else f"backend_does_not_declare:{name}"
    return unavailable


def report_definition(name):
    """A fresh copy of one frozen definition of the technical-report condition (REPORT_TOOLS), key order kept."""
    for entry in json.loads(REPORT_TOOLS.read_text())["tools"]:
        if entry["name"] == name:
            return entry
    raise KeyError(f"robocasa_report_tool_unknown:{name}")


def _rpent_definition(entry):
    """An RPent world-map contract entry (contracts.load_contracts) as a function definition: its name, description
    and input schema, closed to additional properties, as the v1 package sent it."""
    schema = dict(entry["inputSchema"])
    schema.setdefault("type", "object")
    schema["additionalProperties"] = False
    return dict(type="function", name=entry["name"], description=entry["description"], inputSchema=schema)


def _query_spec(definition, port, query_name):
    def handler(context, arguments, correlation):
        return ToolOutput(port.query(query_name, arguments, correlation)).response()

    return ToolSpec(definition, handler, frozenset({"actor", "program"}), "read",
                    _declared("backend_queries", query_name), api_version="1.0", output_schemas=dict(data=DATA_SCHEMA),
                    parallel=False)


def camera_list(cameras):
    """``a``, ``a or b``, ``a, b or c``: the run's camera ids as prose (every enum value stated in its field text)."""
    names = list(cameras)
    if not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("robocasa_tools_require_cameras")
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " or " + names[-1]


def _camera_field(cameras, purpose):
    return dict(type="string", enum=list(cameras),
                description=f"{purpose}: {camera_list(cameras)} (default {DEFAULT_CAMERA}).")


def world_point_queries(cameras):
    """The current contracts of the two world-point reads, for the run's ``cameras`` (published camera ids)."""
    pixel = dict(type="array", items={"type": "integer"}, minItems=2, maxItems=2,
                 description="One [row, col] pixel: 2 integers.")
    back_project = dict(type="function", name="back_project_batch", description=(
        "Read the world points under pixels of one camera's latest image in one call: each [row, col] pixel's "
        "world_xyz (world metres) and summary {valid_count, total_count, median_xyz} over the valid pixels. Sample 3-8 "
        "pixels firmly on a target and read summary.median_xyz for a robust point. A pixel outside the image or without "
        "a world point (no depth there) is reported with valid false and an error. The points are the ones recorded "
        "after the latest robot_action (or at the start), which is the current physical state. Read-only; does not step "
        "physics."), inputSchema=dict(type="object", additionalProperties=False, required=["pixels"], properties=dict(
            pixels=dict(type="array", minItems=1, maxItems=MAX_PROJECTED_PIXELS, items=pixel,
                        description=f"1 to {MAX_PROJECTED_PIXELS} [row, col] pixels (2 integers each) of the camera's "
                                    "latest image."),
            camera=_camera_field(cameras, "Camera whose latest image the pixels refer to"))))
    tiles = ("n x n tiles, n = max(8, min(32, image height // 32)): 8 x 8 tiles of 32 x 32 pixels on a 256 x 256 "
             "image")
    query = dict(type="function", name="query_world_map", description=(
        "Find surfaces and objects by height in one camera's latest world points. Keeps the pixels whose world z is "
        "within [z_min, z_max] (and whose x and y are within x_range and y_range when given), takes every "
        f"{QUERY_SAMPLE_STRIDE}th kept pixel in row-major order as a sample and groups the samples by image tile ({tiles}). "
        "Each tile with at least min_cluster_size samples is one cluster: center_xyz (median world point, m), bbox_xyz "
        "{min, max} (m), pixel_count (its samples) and sample_pixels [[row, col]]. Returns at most "
        f"{QUERY_MAX_CLUSTERS} clusters, most samples first, and summary {{total_clusters, total_pixels_matched}}. A "
        "cluster is an image tile at that height, not an object: one object can span several tiles and one tile can hold "
        "several objects. Read-only; does not step physics."),
        inputSchema=dict(type="object", additionalProperties=False, properties=dict(
            z_min=dict(type="number", description=f"m, lowest world z of a kept pixel (default {QUERY_DEFAULTS['z_min']:g}, "
                                                  "near counter-top height)."),
            z_max=dict(type="number", description=f"m, highest world z of a kept pixel (default "
                                                  f"{QUERY_DEFAULTS['z_max']:g})."),
            x_range=dict(type=["array", "null"], items={"type": "number"}, minItems=2, maxItems=2,
                         description="World x bounds [min, max] in m (2 numbers) of a kept pixel; null or omitted: no x "
                                     "filter."),
            y_range=dict(type=["array", "null"], items={"type": "number"}, minItems=2, maxItems=2,
                         description="World y bounds [min, max] in m (2 numbers) of a kept pixel; null or omitted: no y "
                                     "filter."),
            camera=_camera_field(cameras, "Camera whose latest world points are searched"),
            min_cluster_size=dict(type="integer", minimum=1,
                                  description=f"Samples a tile needs to be reported, at least 1 (default "
                                              f"{QUERY_DEFAULTS['min_cluster_size']})."))))
    return [back_project, query]


def make_robocasa_tools(port, *, cameras, world_maps=False, task_queries=False, report_texts=False, stage_steps=False,
                        step_limit=False, step_estimates=False, speed_control=False, step_economy=False,
                        carry_safety=False):
    """The RoboCasa ToolSpecs of one run, in catalog order.

    ``cameras`` are the run's published camera ids; every camera enum is ``cameras`` in their order. ``world_maps``
    (the run records world points: the observation record of robocasa.state_record='observation_v1', or RPent's record
    of robocasa.legacy_world_maps) adds back_project_batch and query_world_map and stage target_px. ``report_texts``
    (robocasa.legacy_observation_contract) gives the technical-report condition's frozen definitions instead
    (report_tools), with the privileged task queries when ``task_queries`` (robocasa.legacy_task_queries), which only
    that condition has; it excludes every switch below. ``stage_steps`` (robocasa.stage_step_receipts)
    documents the per-stage native_steps and native_step_parts of the execute receipts. ``step_limit`` (the worker
    declares a native step limit: robocasa.horizon='official') shows and documents native_steps_remaining next to
    executed_native_steps. ``step_estimates`` (robocasa.preview_step_estimates) documents the preview's step estimates
    and their cost model and, with ``step_limit``, adds the remaining native steps and the estimate_exceeds_remaining
    mark to every preview. ``speed_control`` (robocasa.speed_control), ``step_economy`` (robocasa.step_economy) and
    ``carry_safety`` (robocasa.carry_safety) extend the robot_action contract."""
    if report_texts:
        if stage_steps or step_limit or step_estimates or speed_control or step_economy or carry_safety:
            # The frozen texts document none of these switches (the configuration refuses them together).
            raise ValueError("robocasa_report_texts_exclude_the_contract_switches")
        return report_tools(port, cameras=cameras, world_maps=world_maps, task_queries=task_queries)
    if task_queries:
        # Only the frozen report texts document the task tools and the receipt field.
        raise ValueError("robocasa_task_queries_require_report_texts")
    specs = ([_query_spec(definition, port, definition["name"]) for definition in world_point_queries(cameras)]
             if world_maps else [])
    specs.append(make_native_robot_action(port, cameras=cameras, world_points=world_maps, stage_steps=stage_steps,
                                          step_limit=step_limit, step_estimates=step_estimates,
                                          speed_control=speed_control, step_economy=step_economy,
                                          carry_safety=carry_safety))
    return specs


def report_tools(port, *, cameras, world_maps, task_queries):
    """The technical-report condition's ToolSpecs, in its catalog order: RPent's back_project_batch and query_world_map,
    the v1 robot_action and, with ``task_queries``, success_criteria and task_progress; definitions frozen byte for byte
    (RPent's contracts and REPORT_TOOLS), handlers the current ones. The condition publishes REPORT_CAMERAS and RPent's
    world maps, which the frozen texts name; other cameras or no world maps are refused."""
    if sorted(cameras) != sorted(REPORT_CAMERAS) or not world_maps:
        raise ValueError("robocasa_report_texts_require_the_report_cameras_and_world_maps")
    specs = [_query_spec(_rpent_definition(entry), port, entry["name"]) for entry in load_contracts()]
    specs.append(_robot_action_spec(port, report_definition("robot_action"), task_queries=task_queries))
    if task_queries:
        specs += [_query_spec(report_definition(name), port, name) for name in ("success_criteria", "task_progress")]
    return specs


def _vec3(description):
    return dict(type="array", items={"type": "number"}, minItems=3, maxItems=3, description=description)


SPEED_STAGE_KINDS = "/".join(S.SPEED_KINDS)


def speed_preset_table():
    """robocasa.speed_control: the overhead terms of every speed_preset, from the executor's own mapping."""
    rows = []
    for name, scale in S.SPEED_PRESETS.items():
        terms = M.speed_terms(scale)
        hold = terms["post_motion_hold_steps"]
        rows.append(f"{name} (speed_scale {scale:g}): joint-path waypoints every {terms['joint_path_step_rad']:g} rad, "
                    f"at most {terms['joint_path_settle_steps']} steps each, convergence to "
                    f"{terms['converge_fraction']:g} x the tolerance, {hold} hold step{'' if hold == 1 else 's'}, move "
                    f"stall window {M.stall_window(M.ARM_STALL_WINDOWS['move'], scale)}, arc/twist waypoints every "
                    f"{S.SWEEP_STEP_DEG * scale:g} deg")
    return "; ".join(rows)


def speed_fields():
    """robocasa.speed_control: the speed_preset and speed_scale stage fields (current contract only)."""
    names = list(S.SPEED_PRESETS)
    w, cap = M.ARM_STALL_WINDOWS, M.ARM_MAX_STEPS
    low, high = S.SPEED_SCALE_RANGE
    preset = dict(type="string", enum=names, description=(
        f"{SPEED_STAGE_KINDS}: named speed of every arm motion of the stage: " + ", ".join(names[:-1]) + " or "
        + names[-1] + " (speed_scale " + ", ".join(f"{scale:g}" for scale in S.SPEED_PRESETS.values()) + "). Default "
        f"{S.SPEED_PRESET_DEFAULT!r} (speed_scale 1.0: the motion without a speed setting). Give speed_preset or "
        "speed_scale, never both. What a speed changes is stated under speed_scale."))
    scale = dict(type="number", minimum=low, maximum=high, description=(
        f"{low:g} to {high:g}, {SPEED_STAGE_KINDS}: numeric speed s of every arm motion of the stage (default 1.0, the "
        "motion without a speed setting); give speed_scale or speed_preset, never both. The native OSC controller caps "
        f"how fast the grip site follows its setpoint (a command changes it by at most {M.POS_SCALE:g} m and "
        f"{M.ROT_SCALE:g} rad per control step) and the setpoint lead is not scaled, so s changes the motions' settle "
        "and precision overheads, not their top speed: joint-path waypoints (a motion that turns the grip site by more "
        f"than {M.JOINT_PATH_MIN_TURN:g} rad follows a joint-interpolated path) every {M.JOINT_PATH_STEP_RAD:g} x s rad "
        f"of the largest joint, at most ceil({M.JOINT_PATH_SETTLE_STEPS} / s) control steps tracking each, convergence "
        f"to min({M.CONVERGE_FRACTION_MAX:g}, {M.CONVERGE_FRACTION:g} x s) of the tolerance, "
        f"{M.POST_MOTION_HOLD_STEPS} / s post-motion hold steps (nearest integer, halves up), each motion's default "
        f"stall window x 1 / s (nearest integer, halves up, at least 3; move {w['move']}, press {w['press']}, arc/twist "
        f"waypoints {w['sweep']}, place probe {w['probe']}; a stage that sets stall_guard.window_steps keeps every "
        f"window unscaled) and arc/twist waypoints every {S.SWEEP_STEP_DEG:g} x s deg. A faster speed ends motions "
        "sooner and less settled, measures their residual after a shorter hold and stops a motion as blocked after "
        "fewer steps without progress; a slower one the reverse. A speed does not scale the step caps, the control "
        f"steps a motion runs toward its target at most: move, move_relative, line and every macro sub-step "
        f"{cap['move']}, each arc/twist waypoint {cap['sweep']}, the place probe {cap['probe']}, a backoff "
        f"{cap['backoff']}, and in a base stage a tuck's raise or a carry check's lift {cap['carry_lift']} and a tuck's "
        f"pull-in {cap['tuck']}. A motion that reaches its cap short of its target without the stall guard stopping it "
        "ends with reason step_limit (a joint path first finishes the waypoint it is tracking); a slower speed, with its "
        "tighter convergence, longer stall windows and longer waypoint settles, makes that likelier. Every arm motion "
        "of the stage follows it, contact "
        "sub-steps included; backoffs (backoff_m, a twist ratchet's regrasp_backoff_m) keep their own settings. The "
        "presets: " + speed_preset_table() + ". "
        "Results echo effective_speed {speed_preset (null when speed_scale was given), speed_scale, joint_path_step_rad, "
        "joint_path_settle_steps, converge_fraction, post_motion_hold_steps, stall_window_factor (1 / s), "
        "sweep_step_deg (arc/twist)} on every arm stage and preview row."))
    return dict(speed_preset=preset, speed_scale=scale)


def economy_open_rule():
    """robocasa.step_economy: what an open does (gripper stage and grasp's open sub-step)."""
    return (f"an open runs no control step when the gripper is already commanded open and its finger opening is at least "
            f"{M.GRIP_OPEN_SKIP_MIN_M:g} m (open_end 'already_open', gripper_steps 0), and an open that runs ends once the "
            f"opening changes under {M.GRIP_SETTLE_M:g} m per step for {M.GRIP_SETTLE_STEPS} steps, after at least "
            f"{M.GRIP_MIN_OPEN_STEPS} and at most {M.GRIP_OPEN_STEPS} steps (open_end 'settled' or 'max_steps')")


def _stage_item(target_px_cameras, *, world_points=True, speed_control=False, step_economy=False,
                carry_safety=False):
    """Stage contract. Every default and threshold in the prose is read from the constants the executor uses.

    ``target_px_cameras``: the target_px camera enum. Each field states its bounds, enum values and item counts, and
    target_px exists only with ``world_points`` (the worker resolves it on recorded world points). ``speed_control``
    adds speed_preset and speed_scale (speed_fields), ``step_economy`` states the open rule on the gripper command and
    the jaws-hold rule on tuck, and ``carry_safety`` adds accept_insecure_grasp and states its rules on grip_guard,
    carry_check and chunk_deg (carry_safety_fields)."""
    w = M.ARM_STALL_WINDOWS
    conv = f"motions converge to {M.CONVERGE_FRACTION:g} x the tolerance (or until the stall guard stops them)"
    # robocasa.speed_control: the arm defaults below hold at speed_scale 1; a stage's speed changes them.
    at_normal = "" if not speed_control else " (at speed_scale 1, normal; the stage's effective_speed gives the value used"
    if speed_control:
        conv += (f"; for arm motions {M.CONVERGE_FRACTION:g} is the value{at_normal}, converge_fraction)")
    guard_formula = (f"max(empty_below_m + {M.GRIP_DROP_FLOOR_MARGIN_M:g}, min(w - {M.GRIP_DROP_MARGIN_M:g}, "
                     f"{M.GRIP_DROP_FRACTION:g} x w)) with w the grasp width (re-armed at the width after a grasp's lift)")
    tuck_obj = dict(type="object", additionalProperties=False, properties=dict(
        enabled=dict(type="boolean", description="Default true: tuck when the tuck rule applies (see tuck)."),
        radius_m=dict(type="number", minimum=0.2, maximum=0.6,
                      description=f"m, 0.2 to 0.6: grip-site horizontal distance from the arm mount after the tuck "
                                  f"(default {M.TUCK_RADIUS_M:g}); only done when the grip site is farther out than "
                                  f"max({M.TUCK_TRIGGER_M:g}, radius_m)."),
        raise_m=dict(type="number", minimum=0, maximum=0.15,
                     description=f"m, 0 to 0.15: raise of the grip site before pulling in (default "
                                 f"{M.TUCK_RAISE_M:g}; skipped when it would end above world z "
                                 f"{M.TUCK_RAISE_MAX_Z:g}; 0: no raise).")))
    orientation_keep = dict(type="string", enum=["keep", "top_down"])
    orientation_keep["description"] = "'keep' (the current orientation) or 'top_down' (approach [0,0,-1])."
    properties = dict(
        kind=dict(type="string", enum=list(S.KINDS),
                  description="move: grip-site pose; move_relative: offset from the current pose; gripper: open/close; "
                              "grasp: open, [transit], pregrasp, approach, close, lift; place: [transit], preplace, lower "
                              "(stops on support contact), [probe], release, retreat; line: straight push/pull that may "
                              "stop on resistance; press: close, [transit], standoff, press, withdraw; base: [carry_check], "
                              "[tuck], drive; torso: set lift height; wait: hold still; arc: swing the held grip pose about "
                              "a world axis (hinged doors, lids, levers); twist: rotate the grip about the finger axis "
                              "(knobs, dials, caps). Every side action (backoff, probe, transit, tuck, carry check, grip "
                              "guard, stall guard) is a field below with its default; results echo the values used."),
        position_m=_vec3("World [x,y,z] m (3 numbers) of the grip site (move) or of the grasp/place/press point."),
        axis_point_m=_vec3("arc: world [x,y,z] m (3 numbers) of a point on the rotation axis (e.g. on a door hinge "
                           "line)."),
        axis_dir=_vec3("arc: world axis direction [x,y,z] (3 numbers, unitless, normalized). Positive angle_deg turns "
                       "counter-clockwise about it (right-hand rule)."),
        angle_deg=dict(type="number", minimum=-360, maximum=360,
                       description="deg, -360 to 360. arc: |angle| <= 180 about axis_dir; twist: about the finger "
                                   "approach axis (right-hand rule: positive is counter-clockwise looking along the "
                                   "approach), see chunk_deg for large twists."),
        tolerance=dict(type="object", additionalProperties=False, properties=dict(
            position_m=dict(type="number", exclusiveMinimum=0, maximum=0.5,
                            description=f"m, above 0 and at most 0.5: final position residual accepted as ok. "
                                        f"Defaults: arm kinds {M.ARM_TOL_M:g}, base (origin xy) {M.BASE_TOL_M:g}, "
                                        f"torso (height) {M.TORSO_TOL_M:g}."),
            rotation_rad=dict(type="number", exclusiveMinimum=0, maximum=3.1416,
                              description=f"rad, above 0 and at most 3.1416, arm kinds: final grip-site orientation "
                                          f"residual accepted as ok (default {M.ARM_TOL_RAD:g})."),
            lift_position_m=dict(type="number", exclusiveMinimum=0, maximum=0.5,
                                 description=f"m, above 0 and at most 0.5, grasp only: position tolerance of the "
                                             f"lift sub-step (default {M.GRASP_LIFT_TOL_M:g})."),
            yaw_rad=dict(type="number", exclusiveMinimum=0, maximum=3.1416,
                         description=f"rad, above 0 and at most 3.1416, base only: heading tolerance (default "
                                     f"{M.BASE_TOL_RAD:g}).")),
            description=f"Per-stage arrival tolerance (all arm kinds, base, torso). A motion is ok when its final "
                        f"residual is within it; {conv}. Tighten for precise insertions or alignment, loosen for "
                        "compliant contact. Echoed as effective_tolerances in preview rows, stage results and every "
                        "macro sub-step."),
        stall_guard=dict(type="object", additionalProperties=False, properties=dict(
            window_steps=dict(type="integer", minimum=3, maximum=200,
                              description=f"control steps, 3 to 200 ({M.CONTROL_HZ} per second), without progress "
                                          f"before the motion stops. Defaults: move/line/macro moves {w['move']}, "
                                          f"press {w['press']}, arc/twist waypoints {w['sweep']}, place probe "
                                          f"{w['probe']}"
                                          + (f"{at_normal}, stall_window_factor)" if speed_control else "")
                                          + f"; base {M.BASE_FREE['stall_steps']} (free) / "
                                          f"{M.BASE_CARRY['stall_steps']} (carry)."),
            min_progress_m=dict(type="number", minimum=0.0001, maximum=0.05,
                                description=f"m, 0.0001 to 0.05: improvement of the progress measure that counts as "
                                            f"progress (default arm {M.ARM_STALL_MIN_PROGRESS_M:g}, base "
                                            f"{M.BASE_STALL_MIN_PROGRESS_M:g}).")),
            description=f"Arm kinds and base: when a motion counts as blocked (progress = position error + "
                        f"{M.ARM_STALL_ROT_WEIGHT:g} m/rad x rotation error; base: distance + {M.BASE_STALL_YAW_WEIGHT:g} "
                        "m/rad x heading error). Set on a stage it applies to all its motions except the automatic backoff. "
                        f"A base drive also stops after {M.BASE_SLOW_STEPS} steps under {M.BASE_PUSH_FRACTION:.0%} of the "
                        "profiled progress and speed (pushing). Reported as stall_guard on the motion that it stopped."),
        transit=dict(type="string", enum=list(S.TRANSIT_MODES),
                     description=f"grasp/place/press: path to the entry pose (pregrasp/preplace/standoff). 'direct' "
                                 f"(default {S.TRANSIT_DEFAULT!r}): straight from the current pose. 'auto': one waypoint "
                                 "per transit_auto. 'explicit': through via_m in order. Results report transit {mode, via_m}."),
        via_m=dict(type="array", minItems=1, maxItems=S.MAX_VIA_POINTS,
                   items=dict(type="array", items={"type": "number"}, minItems=3, maxItems=3,
                              description="One world [x,y,z] waypoint in m: 3 numbers."),
                   description=f"transit 'explicit' only (required then): 1 to {S.MAX_VIA_POINTS} world [x,y,z] m "
                               "waypoints (3 numbers each) of the grip site, visited in order before the entry pose. "
                               "Use to route around fixtures."),
        transit_auto=dict(type="object", additionalProperties=False, properties=dict(
            radius_m=dict(type="number", minimum=0, maximum=1.5,
                          description=f"m, 0 to 1.5: horizontal distance from the arm mount the waypoint is pulled "
                                      f"in to (default {S.VIA_RADIUS_M:g})."),
            clearance_m=dict(type="number", minimum=0, maximum=1.5,
                             description=f"m, 0 to 1.5: height of the waypoint above the higher of current and "
                                         f"entry grip-site height (default {S.VIA_CLEARANCE_M:g})."),
            min_travel_m=dict(type="number", minimum=0, maximum=1.5,
                              description=f"m, 0 to 1.5: no waypoint for entries closer than this (default "
                                          f"{S.VIA_MIN_TRAVEL_M:g}).") ),
            description=f"transit 'auto' only: waypoint geometry. The waypoint is dropped when within "
                        f"{S.VIA_MIN_SEPARATION_M:g} m of either end."),
        direct=dict(type="boolean", description="Deprecated alias of transit on grasp/place/press: true = 'direct', false "
                                                "= 'auto'. Give transit instead (never both). Accepted as true on "
                                                "move/move_relative/line, which always go straight to their target."),
        backoff_m=dict(type="number", minimum=0, maximum=0.1,
                       description=f"m, 0 to 0.1, move/move_relative/line/grasp/place/press: retreat distance after "
                                   f"a blocked motion (against the motion direction) and after a failed grasp "
                                   f"(approach_blocked_short, empty_grasp: against the approach). Default "
                                   f"{M.BACKOFF_M:g}; 0 keeps the contact pose. Reported as backoff {{distance_m, "
                                   "travelled_m} or a 'backoff' sub-step."),
        no_backoff=dict(type="boolean", description="Deprecated alias: true = backoff_m 0. Give backoff_m instead."),
        max_approach_shortfall_m=dict(type="number", minimum=0, maximum=0.2,
                                      description=f"m, 0 to 0.2, grasp: an approach stopped by resistance farther "
                                                  f"than this from the grasp point fails as approach_blocked_short "
                                                  f"without closing (default {S.APPROACH_SHORTFALL_M:g}). Raise it to "
                                                  "close on whatever the fingers reached."),
        probe_m=dict(type="number", minimum=0, maximum=0.15,
                     description=f"m, 0 to 0.15, place: when lowering ended without support contact, descend up to "
                                 f"this much more searching for it before releasing (default {S.PLACE_PROBE_M:g}; "
                                 "0: no probe). Still no contact: the object stays held, reason "
                                 "no_support_contact."),
        probe_axis=dict(type="string", enum=list(S.PROBE_AXES),
                        description="place: probe direction. 'world_down' (default) or 'approach' (along the place "
                                    "approach, e.g. into a shelf back)."),
        release_without_contact=dict(type="boolean", description="place: release even without support contact (e.g. "
                                                                 "dropping into a bin). Default false."),
        min_progress_fraction=dict(type="number", exclusiveMinimum=0, maximum=1,
                                   description="above 0 and at most 1, line/arc/twist: ok when stopped by "
                                               "resistance after at least this fraction of distance_m/angle_deg. "
                                               "Defaults: " + ", ".join(f"{k} {v:g}" for k, v in
                                                                        S.MIN_PROGRESS_FRACTION.items()) + "."),
        chunk_deg=dict(type="number", minimum=0, maximum=180,
                       description=f"deg, twist: a twist larger than chunk_deg + {S.TWIST_CHUNK_SLACK_DEG:g} ratchets in "
                                   f"chunks of this size (turn, open, back off regrasp_backoff_m, unwind the wrist, move "
                                   f"back, close with the same grip_target and grip_guard), until within "
                                   f"{S.TWIST_DONE_DEG:g} deg of angle_deg. Default {S.TWIST_CHUNK_DEG:g}; 0 or 10-180 "
                                   "(0: one continuous turn). Reports rounds_deg."),
        regrasp_backoff_m=dict(type="number", minimum=0, maximum=0.15,
                               description=f"m, 0 to 0.15, twist ratchet: retreat along the approach before "
                                           f"unwinding (default {S.TWIST_REGRASP_BACKOFF_M:g})."),
        grip_target=dict(type="string", enum=list(M.GRIP_TARGETS),
                         description="grasp and gripper close: what the jaws grip. 'object' (default): a loose object "
                                     "(drop -> grip_loss object_dropped; base stages run the carry check and may tuck). "
                                     "'fixture_handle': a handle/knob/lever attached to a fixture (loss -> handle_slipped; "
                                     "no grip_shift warnings, drop only on near-full closure; base stages neither carry-check "
                                     "nor tuck). Echoed as grip_target_used."),
        handle=dict(type="boolean", description="Deprecated alias (grasp, gripper close): true = grip_target "
                                                "'fixture_handle', false = 'object'. Give grip_target instead (never both)."),
        grip_guard=dict(type="object", additionalProperties=False, properties=dict(
            shift_warn_m=dict(type="number", minimum=0, maximum=0.1,
                              description=f"m, 0 to 0.1: narrowing below the grasp width reported as a non-fatal "
                                          f"grip_shift (the width is then re-recorded). Default object "
                                          f"{M.GRIP_SHIFT_WARN_M:g}, fixture_handle 0 (0: no warnings)."),
            drop_below_m=dict(type="number", minimum=0, maximum=0.1,
                              description=f"m, 0 to 0.1: finger opening below which the grasp counts as lost. "
                                          f"Default (omitted) object: {guard_formula}; fixture_handle: empty_below_m "
                                          f"+ {M.GRIP_DROP_FLOOR_MARGIN_M:g}."),
            drop_consecutive_steps=dict(type="integer", minimum=1, maximum=20,
                                        description=f"control steps, 1 to 20, in a row below drop_below_m before "
                                                    f"the loss is declared (default {M.GRIP_DROP_STEPS})."),
            empty_below_m=dict(type="number", minimum=0, maximum=0.1,
                               description=f"m, 0 to 0.1: a settled close at or below this opening holds nothing "
                                           f"(empty_grasp, guard unarmed); also the holding_likely threshold "
                                           f"(default {M.GRIP_EMPTY_BELOW_M:g}).") ),
            description=f"grasp and gripper close: the grip guard armed when the close holds something. While armed, "
                        f"every motion reads the finger opening each step: a loss stops the stage with grip_lost_during_"
                        f"<kind>. A close keeps closing until the opening changes under {M.GRIP_SETTLE_M:g} m/step for "
                        f"{M.GRIP_SETTLE_STEPS} steps (at most {M.GRIP_CLOSE_MAX_STEPS}). Place lower/probe treat a "
                        f"narrowing over {M.CONTACT_NARROWING_M:g} m as support contact. The close/grasp result reports "
                        "armed_thresholds and grasp_width_m."),
        tuck=dict(anyOf=[dict(type="boolean"), tuck_obj],
                  description=(f"base: before driving, raise the grip site and pull it in toward the arm mount at the same "
                               f"orientation. Applies with the gripper closed or for a turn above {M.TUCK_MIN_TURN_RAD:g} rad, "
                               f"but not for moves under {M.TUCK_MIN_TRAVEL_M:g} m without such a turn and never while a "
                               "fixture_handle grasp is held. true/false or {enabled, radius_m, raise_m}; default enabled. "
                               "Pass false for any grip that must not move relative to the base. Reported as tuck "
                               "{enabled, radius_m, raise_m, applied, skipped}." if not step_economy else
                               f"base: before driving, raise the grip site and pull it in toward the arm mount at the same "
                               f"orientation. Applies while the jaws hold something (gripper closed and finger opening "
                               f"above grip_guard empty_below_m, default {M.GRIP_EMPTY_BELOW_M:g} m) or for a turn above "
                               f"{M.TUCK_MIN_TURN_RAD:g} rad, but not for moves under {M.TUCK_MIN_TRAVEL_M:g} m without "
                               "such a turn and never while a fixture_handle grasp is held. true/false or {enabled, "
                               "radius_m, raise_m}; default enabled. Pass false for any grip that must not move relative "
                               "to the base. Reported as tuck {enabled, radius_m, raise_m, applied, skipped} (skipped "
                               "'closed_empty_small_turn': the gripper is closed on nothing and the turn is small).")),
        carry_check=dict(type="object", additionalProperties=False, properties=dict(
            enabled=dict(type="boolean", description="Default: true when an 'object' grasp is armed, else false."),
            lift_m=dict(type="number", minimum=0, maximum=0.1,
                        description=f"m, 0 to 0.1: lift before the hold (default {M.CARRY_LIFT_M:g}; skipped when it "
                                    f"would end above world z {M.CARRY_LIFT_MAX_Z:g})."),
            fail_on_grip_shift=dict(type="boolean",
                                    description="Default false: a grip_shift during the check is reported but the base "
                                                "drives; true fails insecure_grasp_for_carry on a shift too.")),
            description=f"base: before driving with a grasp, lift, hold {M.CARRY_HOLD_STEPS} control steps and read the grip "
                        "guard; a loss fails insecure_grasp_for_carry without driving. Reported as carry_check "
                        "{lifted_m, finger_opening_m, grip_shifted, grip_lost, settings}."),
        target_px=dict(type="object", additionalProperties=False, required=["pixels"], properties=dict(
            camera=dict(type="string", enum=list(target_px_cameras),
                        description=f"Camera whose LATEST image the pixels refer to: {camera_list(target_px_cameras)} "
                                    f"(default {DEFAULT_CAMERA})."),
            pixels=dict(type="array", minItems=1, maxItems=20,
                        items=dict(type="array", items={"type": "integer"}, minItems=2, maxItems=2,
                                   description="One [row, col] pixel: 2 integers."),
                        description="1 to 20 [row, col] pixels (2 integers each) on the target in the LATEST image "
                                    "of that camera."),
            offset_m=_vec3("World [x,y,z] m offset (3 numbers) added to the back-projected point (default "
                           "[0,0,0]).") ),
            description="move/grasp/place/press: INSTEAD of position_m (never both), the median back-projected world point of "
                        "these pixels (plus offset_m), resolved by the robot at execution. Saves a separate "
                        "back_project_batch call; the resolved point is reported as target_position_m."),
        delta_m=_vec3("move_relative: world [x,y,z] m offset (3 numbers) of the grip site from its current "
                      "position."),
        orientation=dict(anyOf=[orientation_keep,
                                dict(type="object", additionalProperties=False, properties=dict(
                                    approach=_vec3("World direction [x,y,z] out of the fingers (3 numbers, "
                                                   "unitless)."),
                                    jaw_axis=_vec3("World direction [x,y,z] the fingers close along (3 numbers, "
                                                   "unitless); preferred over yaw_deg."),
                                    yaw_deg=dict(type="number", description="deg, jaw turn about the approach."),
                                    quaternion_xyzw=dict(type="array", items={"type": "number"}, minItems=4, maxItems=4,
                                                         description="Full world orientation of the grip site "
                                                                     "[x,y,z,w] (4 numbers).") ))],
                         description="move/move_relative: tool orientation; default (or 'keep') keeps the current one. "
                                     "'top_down' = approach [0,0,-1]. {approach[, jaw_axis|yaw_deg]}; jaw_axis or yaw_deg "
                                     "alone keeps the current approach and only turns the jaw; omitted jaw: the turn closest "
                                     "to the current wrist."),
        gripper=dict(type="string", enum=["open", "close"],
                     description="move/move_relative/line: gripper command held during the motion, 'open' or "
                                 "'close' (default: unchanged)."),
        command=dict(type="string", enum=["open", "close"], description="gripper stage: open or close." + (
            " With step economy " + economy_open_rule() + "; grasp's open sub-step does the same." if step_economy
            else "")),
        approach=_vec3("grasp/place: world direction [x,y,z] (3 numbers) out of the fingers toward the point "
                       "(default [0,0,-1], top-down). place without approach, jaw_axis and yaw_deg keeps the current "
                       "grip orientation; its preplace/retreat offsets still follow the default approach."),
        jaw_axis=_vec3("grasp/place/press: world direction [x,y,z] (3 numbers, unitless) the fingers close along; "
                       "set it across the thin dimension of the part grasped. Must not be parallel to the approach. "
                       "Omitted: the jaw turn closest to the current wrist."),
        yaw_deg=dict(type="number", description="deg, grasp/place/press: jaw turn about the approach (jaw_axis is preferred)."),
        pregrasp_m=dict(type="number", minimum=0, maximum=0.3,
                        description=f"m, 0 to 0.3, grasp: entry pose distance back along the approach from the "
                                    f"grasp point (default {S.PREGRASP_M:g})."),
        lift_m=dict(type="number", minimum=0, maximum=0.4,
                    description=f"m, 0 to 0.4, grasp: vertical lift from the measured grasp point after closing "
                                f"(default {S.LIFT_M:g}; 0 for a fixture handle you then pull or turn). Does not set "
                                "grip_target."),
        preplace_m=dict(type="number", minimum=0, maximum=0.3,
                        description=f"m, 0 to 0.3, place: entry pose distance back along the approach (default "
                                    f"{S.PREPLACE_M:g})."),
        retreat_m=dict(type="number", minimum=0, maximum=0.3,
                       description=f"m, 0 to 0.3, place: retreat distance back along the approach after release "
                                   f"(default {S.RETREAT_M:g})."),
        direction=_vec3("line: world direction [x,y,z] (3 numbers, unitless) of the straight motion."),
        distance_m=dict(type="number", exclusiveMinimum=0, maximum=0.6,
                        description="m, above 0 and at most 0.6, line: distance along direction."),
        normal=_vec3("press: outward surface normal [x,y,z] (3 numbers, unitless) at the button/switch."),
        depth_m=dict(type="number", minimum=0, maximum=0.06,
                     description=f"m, 0 to 0.06, press: travel past the surface point along -normal (default "
                                 f"{S.DEPTH_M:g})."),
        standoff_m=dict(type="number", minimum=0.01, maximum=0.2,
                        description=f"m, 0.01 to 0.2, press: entry and withdraw distance out along the normal "
                                    f"(default {S.STANDOFF_M:g})."),
        xy=dict(type="array", items={"type": "number"}, minItems=2, maxItems=2,
                description="base: world [x,y] m (2 numbers) goal of the base origin."),
        yaw_rad=dict(type="number", description="rad, base: world heading goal."),
        delta=dict(type="object", additionalProperties=False, properties=dict(
            forward=dict(type="number", description="m along the current base heading (default 0)."),
            lateral=dict(type="number", description="m to the base's left (default 0)."),
            yaw_rad=dict(type="number", description="rad, counter-clockwise heading change (default 0)."),),
            description="base: relative goal in the current base frame (instead of xy/yaw_rad)."),
        height_m=dict(type="number", minimum=0, maximum=0.34,
                      description="m, 0 to 0.34, torso: lift height."),
        steps=dict(type="integer", minimum=1, maximum=100,
                   description=f"wait: control steps to hold still, 1 to 100 ({M.CONTROL_HZ} per second; default "
                               f"{S.WAIT_STEPS})."),
    )
    if not world_points:
        del properties["target_px"]
    if speed_control:  # robocasa.speed_control
        properties.update(speed_fields())
    if carry_safety:  # robocasa.carry_safety
        carry_safety_fields(properties)
    return dict(type="object", additionalProperties=False, required=["kind"], properties=properties)


def narrow_drop_rule():
    """robocasa.carry_safety: the default drop threshold of an object grasp (motion.grip_drop_width, narrow_scaled)."""
    floor, fraction = M.GRIP_DROP_FLOOR_MARGIN_M, M.GRIP_DROP_FRACTION
    return (f"min(max(empty_below_m + {floor:g}, min(w - {M.GRIP_DROP_MARGIN_M:g}, {fraction:g} x w)), {fraction:g} x w) "
            f"with w the grasp width (re-armed at the width after a grasp's lift), so a grasp narrower than 2 x "
            f"(empty_below_m + {floor:g}) counts as lost only below {fraction:g} x its own width")


def carry_safety_fields(properties):
    """robocasa.carry_safety: the stage field accept_insecure_grasp and the carry-safety rules on the grip_guard,
    carry_check and chunk_deg fields (the rules themselves are stated in the tool description)."""
    properties["accept_insecure_grasp"] = dict(type="boolean", description=(
        "base, carry safety: true drives although the carry gate refused the stage (default false; the gate and its "
        "carry_gate report are described under carry safety in the tool description). The stage then reports carry_gate "
        "with refused false and a safety_overrides line."))
    guard = properties["grip_guard"]["properties"]
    guard["shift_warn_m"] = dict(guard["shift_warn_m"], description=guard["shift_warn_m"]["description"] + (
        " Carry safety: above 0 for an 'object' grasp; 0 is refused (it would turn off the grip_shift reports the carry "
        "gate and the grip-shift stop of carrying base stages read)."))
    guard["drop_below_m"] = dict(guard["drop_below_m"], description=(
        "m, 0 to 0.1: finger opening below which the grasp counts as lost. Default (omitted) object, with carry safety: "
        + narrow_drop_rule() + f"; fixture_handle: empty_below_m + {M.GRIP_DROP_FLOOR_MARGIN_M:g}."))
    check = properties["carry_check"]["properties"]
    check["fail_on_grip_shift"] = dict(check["fail_on_grip_shift"], description=(
        "Default true (carry safety): a grip_shift during the check fails insecure_grasp_for_carry without driving; "
        "false reports it and drives (a safety_overrides line)."))
    properties["chunk_deg"] = dict(properties["chunk_deg"], description=properties["chunk_deg"]["description"] + (
        " Carry safety: a twist that starts while the jaws hold an 'object' grasp never ratchets (it turns continuously "
        "with chunk_deg left at its default and is refused with chunk_deg given; see carry safety in the tool "
        "description)."))


NO_COLLISION_MODEL = ("there is no collision model of fixtures or objects, so choose approach/retreat points in free "
                      "space and treat 'blocked_or_stalled' as contact. ")


def stage_steps_text(speed_control=False, step_economy=False, carry_safety=False):
    """robocasa.stage_step_receipts: the per-stage step fields of an execute receipt, from motion.step_parts under the
    run's motion switches (motion.STEP_PARTS without them)."""
    parts = "; ".join(f"{name}: {meaning}" for name, meaning in
                      M.step_parts(speed_control, step_economy, carry_safety).items())
    return (f", native_steps (control steps, {M.CONTROL_HZ} per second, this stage spent including its side actions; "
            "the rows sum to executed_native_steps, and a stage the preflight refused spent 0) and native_step_parts "
            f"(the same steps by part, only parts above 0: {parts})")


def step_estimates_text(step_limit=False, speed_control=False, step_economy=False):
    """robocasa.preview_step_estimates: the preview's estimate fields and the cost model (step_costs.contract_text, as
    the estimate follows the run's motion switches)."""
    budget = (", native_steps_remaining (control steps left of the run's native step limit when previewed) and "
              "estimate_exceeds_remaining (true when estimated_native_steps is above native_steps_remaining, false "
              "when not, null when either is unknown; a mark for comparing candidates: the program can still be "
              "executed)" if step_limit else "")
    return (" With step estimates, every preview row also has estimated_native_steps (control steps the stage is "
            "expected to spend if every motion reaches its target; null for a stage kind without a cost model), "
            "estimated_native_steps_range ([low, high] control steps: the sums of the parts' p10 and p90) and "
            "estimate_terms (the parts added up: [{term (the sub-step or side action, e.g. pregrasp or tuck), model "
            "(its cost model below), distance_m (m of straight travel priced), height_change_m (m, torso), turn_rad "
            "(rad, base), angle_deg (deg, arc or twist; a ratcheting twist adds chunks, a count, and chunk_deg, deg), steps "
            "(estimated control steps of the part)}], each field only where it applies), and the result has the "
            f"program's estimated_native_steps and estimated_native_steps_range (the sums over the stages){budget}. "
            + step_costs.contract_text(speed_control, step_economy))


# A run whose worker declares a native step limit: the execute display's budget field.
STEP_LIMIT_TEXT = (", native_steps_remaining (control steps left of the run's native step limit after this call; the "
                   "observation's current_action_budget reports the same count)")


def _native_description(stage_steps=False, step_limit=False, step_estimates=False, speed_control=False,
                        step_economy=False, carry_safety=False):
    """The robot_action text, which names the receipt fields of this run (the per-stage native steps only with
    ``stage_steps``, native_steps_remaining only with ``step_limit``, the preview's step estimates only with
    ``step_estimates``, effective_speed only with ``speed_control``, the step-economy fields and rules only with
    ``step_economy``, the carry-safety rules and fields only with ``carry_safety``) and execute's reachability
    preflight."""
    return (
        f"Move the PandaOmron with an ordered stage program of 1 to {S.MAX_STAGES} stages, executed in one call. Put a "
        "whole sub-goal in one request (e.g. base, grasp, move, place) to save model calls. Positions are world metres "
        "of the grip site between the fingertips; " + NO_COLLISION_MODEL +
        f"mode='preview' checks inverse-kinematic reachability (ik_accept: residual <= {M.IK_ACCEPT_POS_M:g} m and "
        f"{M.IK_ACCEPT_ROT_RAD:g} rad, the same pair execute's preflight uses) without moving; base/torso stages move a "
        "scratch body pose in order. Preview returns status planned|unreachable, ik_accept, assumed_body_pose and per "
        "stage {checks [{target, reachable, ik_position_error_m, ik_rotation_error_rad}], effective_tolerances, "
        + ("effective_speed, " if speed_control else "") + "transit "
        "{mode, via_m}, body_pose}."
        + (step_estimates_text(step_limit, speed_control, step_economy) if step_estimates else "")
        + " mode='execute' (the default) first checks every arm target the same way and runs "
        "nothing when one is unreachable (result reason preflight_target_unreachable, physics_advanced false); otherwise "
        "it runs the stages in order and stops at the first failed stage unless continue_on_failure=true. Execute returns "
        "status (completed, failed or stopped), reason (stage_<index>_not_achieved unless completed), "
        "executed_native_steps (control steps run)" + (STEP_LIMIT_TEXT if step_limit else "") + ", result {completed_stages, "
        "failed_stage, tcp_position_m, tcp_quaternion_xyzw, finger_opening_m, "
        + ("final_hold_steps, " if step_economy else "") + "stages} and a fresh observation; each "
        "stages row has index, kind, ok, reason, effective_tolerances"
        + (", effective_speed (arm stages)" if speed_control else "") + " and effective_params (side-action values used)"
        + (stage_steps_text(speed_control, step_economy, carry_safety) if stage_steps else "")
        + "; motions add position_error_m, "
        "rotation_error_rad, travelled_m, final_position_m, path_kind (cartesian, or joint for a reorientation above "
        f"{M.JOINT_PATH_MIN_TURN:g} rad), setpoint_bias_m (when payload-sag compensation offset the setpoint), stall_guard "
        "(when it stopped the motion), backoff; macros add steps (sub-step results) and transit; closes add "
        "grip_target_used and armed_thresholds (with grasp_width_m; a grasp reports them once on the stage); base adds "
        + ("motion_profile (carry while the gripper is closed, else free: speed/acceleration limits), tuck, carry_check; "
           if not step_economy else
           "motion_profile (carry while the jaws hold something: the gripper closed and the finger opening above "
           "empty_below_m, else free: speed/acceleration limits; reason holding, closed_empty or gripper_open), tuck, "
           "carry_check; ") +
        "arc/twist add swept_deg (rounds_deg); grip_shift (non-fatal narrowing) and grip_loss "
        "(object_dropped|handle_slipped) when they occur. " + (_economy_description() if step_economy else "")
        + (carry_safety_description() if carry_safety else "") +
        "Stage results report what the robot did and measured, not the "
        "state of the task. A program that fails stage validation is rejected before anything moves (status rejected, "
        "reason invalid_stage_program:<error>, physics_advanced false). An optional field given on a stage kind it does "
        "not act on is ignored rather than rejected: the program still runs and preview/execute list it in "
        "ignored_fields [{stage, field, reason}].")


def _economy_description():
    """robocasa.step_economy: the executor's step savings and their receipt fields (robot_action text)."""
    return ("Step economy is on: " + economy_open_rule() + "; a gripper stage and a grasp's open sub-step report "
            "open_end. Arm motions run no post-motion hold of their own, so a motion's position_error_m is measured at "
            "its last control step; the program holds the arm still once after its last arm motion, before its result "
            "and observation (final_hold_steps: the hold steps still owed after control steps without an arm command; "
            "final_hold_interrupted when the program was stopped during it). The first base stage drives with the "
            "robot's constant base command map instead of running the calibration probe (reported once as "
            "base_command_map 'constant'). " + constant_map_check_text())


def constant_map_check_text():
    """robocasa.step_economy: the fail-closed check of the constant base command map
    (motion.constant_map_contradiction) and its receipt fields."""
    return ("A drive with the constant map that ends not ok contradicts it when it ended more than "
            f"{M.BASE_MAP_CONTRADICTION_M:g} m farther from its goal than it started (so also whenever its measured "
            "base-origin displacement from the drive start has a component of more than that against the direction "
            "from the start to its goal), or its measured heading change is more than "
            f"{M.BASE_MAP_CONTRADICTION_RAD:g} rad against the commanded turn: the stage then reports base_command_map "
            "'constant_contradicted' with base_command_map_check {goal_distance_m ([start, end] m of the base origin "
            "from its goal; null without a position goal), displacement_m (m) and desired_direction (unit vector; null "
            "without a position goal or with the goal at the start) in the base frame at the drive start (x forward, y "
            "left), "
            "along_desired_m (m, the displacement's component along desired_direction; null when it is null), "
            "turn_rad (rad, the measured heading change, counter-clockwise positive), commanded_turn_rad (rad, the "
            "heading goal minus the start heading; null without a heading goal)}, the next base stage first runs the "
            f"calibration probe ({M.BASE_CALIBRATION_STEPS} control steps, base_command_map 'calibrated'), and no "
            "later drive uses the constant map; a probe that cannot move the base (a blocked base) reports "
            "base_calibration_probe 'degenerate' on that stage, which then drives with the constant map, and the next "
            "base stage probes again. ")


def carry_safety_description():
    """robocasa.carry_safety: every carry-safety rule with its numbers (from the executor's constants) and its receipt
    fields (robot_action text)."""
    hold = M.GRIP_SLIP_HOLD_STEPS
    return (
        "Carry safety is on. A grasp is the hold a close starts from an open gripper; a close while the gripper is "
        "already closed (a re-close in the air) continues it, history included, until the next open. Carry gate: before "
        "a base stage moves anything (carry check, tuck, drive) while the jaws hold an 'object' grasp (gripper closed "
        "and finger opening above empty_below_m), it reads that grasp's history: a grip_shift warning since its close, a "
        f"finger opening at the gate below {M.CARRY_GATE_OPENING_RATIO:g} x the grasp's reference width "
        "(reference_width_m: the width recorded at its close, re-recorded at the end of a grasp stage's lift, settled "
        "under the object's weight, as that stage's grasp_width_m; a re-close in the air keeps it), or a loss report on "
        "it (lost, partial_loss or undecided). With any of them the stage fails before moving with reason "
        "insecure_grasp_for_carry and carry_gate {failed (the rules that hold: grip_shift, narrowed, loss_reported), "
        "grip_shift_warnings, reference_width_m, finger_opening_m, opening_ratio, ratio_limit, loss_reports [{outcome, "
        "detected_in, finger_opening_m, drop_below_m}], re_closes_in_air, refused}. Jaws that hold something no close "
        "recorded (the fingers closed on it again after a move or line opened them during its motion, so no guard is "
        "armed) fail it the same way with carry_gate {failed [no_grasp_record], finger_opening_m, refused}; a gripper "
        "close stage records a grasp. accept_insecure_grasp true drives anyway (carry_gate with refused false and a "
        "safety_overrides line). A fixture_handle grasp is not gated. The carry check's fail_on_grip_shift "
        "defaults to true. From the tuck on, the first grip_shift warning stops an object-carrying base stage with "
        "reason grip_slipping and grip_slipping {grip_shift_warnings, grip_shift_stop_after, finger_opening_m, "
        "grasp_width_m, gripper, grip_site_m, base_xy, base_yaw_rad, hold_steps}: the tuck holds; the drive brakes to "
        f"rest at the carry profile's accelerations (braking_steps), then holds {hold} control steps. A carry drive "
        "keeps its measured yaw rate at or below motion_profile.yaw_rate_rps: its ramp raises the desired yaw rate by "
        f"at most {M.CARRY_YAW_APPROACH_FRACTION:g} of the margin left to that cap per control step (besides the yaw "
        f"acceleration limit), and every control step lowers the yaw command by {M.CARRY_YAW_EXCESS_GAIN:g} per rad/s "
        "by which the measured yaw rate exceeds the desired one, accumulated and never above the command without it "
        "(peak_yaw_rate_rps reports the measured peak). The grip guard reads the finger opening in every control step "
        "while a grasp is armed: motions and their post-motion holds, waits, re-record holds, carry checks, tucks, "
        "backoffs, torso motions and the base calibration probe; a drive reads it outside the carry profile too. A "
        "loss it decides (drop_consecutive_steps readings below drop_below_m) stops the stage: no later motion or "
        "gripper command of the stage runs, a drive first brakes to rest, and the arm then holds with the gripper "
        f"closed until the finger opening settles (changes under {M.GRIP_SETTLE_M:g} m per step for "
        f"{M.GRIP_SETTLE_STEPS} steps, at most {M.GRIP_CLOSE_MAX_STEPS} steps). Settled above empty_below_m, "
        "something is still between the fingers: the stage fails partial_loss_during_<kind> and the guard is re-armed "
        "at that width; otherwise it fails grip_lost_during_<kind> with grip_loss. Both add grip_loss_check {outcome "
        "(partial_loss or lost), detected_in (the step part whose reading decided it, e.g. motion, post_motion_hold, "
        "backoff, wait, carry_check, tuck, braking, base_calibration), opening_at_decision_m, finger_opening_m, "
        "drop_below_m, empty_below_m, grasp_width_m, settle_steps, settled, armed_thresholds (partial_loss)} and "
        "reason_before_loss when another reason had stopped the stage first; a loss decided in the program's final "
        "hold is reported on its last stage, one decided before a cancellation on the stage the cancellation stopped "
        "(grip_loss_check, outcome undecided with interrupted when the settle could not run). Every stage row that "
        "ends with the jaws holding something, and the result while they do, add grip "
        "{finger_opening_m, grasp_width_m (the width the guard compares with; null while no guard is armed), "
        "reference_width_m (the carry gate's), narrowing_m (reference_width_m minus finger_opening_m), opening_ratio "
        "(finger_opening_m / reference_width_m), grip_shifts, loss_reports (counts since the close)}. A twist that "
        "would ratchet (chunk_deg above 0 and "
        f"|angle_deg| above chunk_deg + {S.TWIST_CHUNK_SLACK_DEG:g}) never opens the jaws while they hold an 'object' "
        "grasp at its start: with chunk_deg left at its default it turns in one continuous turn (effective_params "
        f"chunk_deg 0), and with chunk_deg given it fails before moving with reason {S.RATCHET_REFUSED}; both report "
        "ratchet {applied false, reason object_held, chunk_deg, chunk_deg_given, turn (continuous or refused), "
        "finger_opening_m}, and a preview row marks the same with predicted true. Grip guard: shift_warn_m 0 is refused "
        "for an 'object' grasp; drop_below_m below its default, shift_warn_m above its default, "
        "drop_consecutive_steps above its default and empty_below_m above its default are used as given and add a "
        "safety_overrides [{field, default, used, effect}] line to the stage, as do carry_check enabled false or "
        "fail_on_grip_shift false while an object grasp is armed, and accept_insecure_grasp when it drove past a "
        "refusal. ")


def estimate_budget(estimate, action_budget):
    """robocasa.preview_step_estimates with a declared native step limit: the preview's budget fields from the Harness's
    public budget when the preview was made. estimate_exceeds_remaining marks a program whose estimated_native_steps is
    above native_steps_remaining (null when either is unknown); it is never a refusal."""
    remaining = (action_budget or {}).get("native_steps_remaining")
    remaining = remaining if type(remaining) is int and remaining >= 0 else None
    exceeds = estimate > remaining if type(estimate) is int and remaining is not None else None
    return dict(native_steps_remaining=remaining, estimate_exceeds_remaining=exceeds)


def stage_preview_event(port, context, result, correlation):
    """Record a native stage preview's outcome for recovery evidence (a tested candidate at this observation)."""
    observation = context.observation or {}
    if not isinstance(result, dict) or not observation.get("observation_id"):
        return
    rows = [dict(index=row.get("index"), kind=row.get("kind"), reachable=row.get("reachable"),
                 unreachable_targets=[c.get("target") for c in row.get("checks", []) if not c.get("reachable")])
            for row in result.get("stages", []) if isinstance(row, dict)]
    port.record("action.stage_preview", dict(status=result.get("status"), observation_id=observation["observation_id"],
                                             physics_advanced=result.get("physics_advanced"), stages=rows),
                correlation, sim_step=observation.get("sim_step"), step_domain=observation.get("step_domain"))


def make_native_robot_action(port, *, cameras, world_points=False, stage_steps=False, step_limit=False,
                             step_estimates=False, speed_control=False, step_economy=False, carry_safety=False):
    """robot_action for this backend: Auriga stage programs executed by the RoboCasa worker, actor role only.

    ``mode='preview'`` (effect read) answers the worker's preview_stages query; ``execute`` (the default, effect
    physical) sends one robot_stages BackendPrimitiveAction with a NATIVE_STAGE_TIMEOUT_S deadline. A program that
    fails the executor's stage validation is rejected (status 'rejected', physics_advanced false) before anything
    is sent. Programs cannot call it: there is no program review path for stage programs.

    The contract: target_px only with ``world_points``, its camera enum ``cameras`` in their order, every bound stated
    in prose, the per-stage native steps only with ``stage_steps`` (robocasa.stage_step_receipts) and
    native_steps_remaining (the receipt's action_budget) in the execute display only with ``step_limit`` (a declared
    native step limit), and the preview's step estimates only with ``step_estimates``
    (robocasa.preview_step_estimates), with the remaining native steps and the estimate_exceeds_remaining mark when
    ``step_limit`` too. ``speed_control`` adds the stage speed fields and effective_speed; ``step_economy`` states the
    step savings; ``carry_safety`` adds accept_insecure_grasp and states the carry-safety rules. The handler checks
    stage fields with the executor's own validation."""
    stage_item = _stage_item(tuple(cameras), world_points=world_points, speed_control=speed_control,
                             step_economy=step_economy, carry_safety=carry_safety)
    description = _native_description(stage_steps, step_limit, step_estimates, speed_control, step_economy,
                                      carry_safety)
    stages_text = f"Ordered stage program of 1 to {S.MAX_STAGES} stages, executed in one call (fields per stage below)."
    properties = dict(
        mode=dict(type="string", enum=["execute", "preview"], description="Default execute."),
        stages=dict(type="array", minItems=1, maxItems=S.MAX_STAGES, items=stage_item, description=stages_text),
        continue_on_failure=dict(type="boolean", description="Default false."))
    definition = dict(type="function", name="robot_action", description=description,
        inputSchema=dict(type="object", additionalProperties=False, required=["stages"], properties=properties))
    return _robot_action_spec(port, definition, stage_steps=stage_steps, step_limit=step_limit,
                              step_estimates=step_estimates, speed_control=speed_control, step_economy=step_economy,
                              carry_safety=carry_safety)


def _robot_action_spec(port, definition, *, stage_steps=False, step_limit=False, step_estimates=False,
                       speed_control=False, step_economy=False, carry_safety=False, task_queries=False):
    """The robot_action ToolSpec for ``definition`` (the current contract of make_native_robot_action, or the frozen
    report definition): the stage validation, preview and execute handler and the api_version the switches select.
    ``task_queries`` (the technical-report condition's robocasa.legacy_task_queries) adds the receipt's task_progress
    to the execute display."""
    def effect(arguments):
        return "read" if arguments.get("mode") == "preview" else "physical"

    def handler(context, arguments, correlation):
        try:
            S.speed_fields(arguments.get("stages"), speed_control)
            S.carry_safety_fields(arguments.get("stages"), carry_safety)
            S.validate(arguments.get("stages"))
        except ValueError as error:
            return ToolOutput(dict(status="rejected", reason=f"invalid_stage_program:{error}", physics_advanced=False)).response()
        if arguments.get("mode") == "preview":
            result = port.query("preview_stages", {"stages": arguments["stages"]}, correlation)
            stage_preview_event(port, context, result, correlation)
            if step_estimates and step_limit and isinstance(result, dict) and "estimated_native_steps" in result:
                result = dict(result, **estimate_budget(result["estimated_native_steps"], context.action_budget))
            return ToolOutput(result).response()
        capabilities = context.capabilities or {}
        action = dict(schema_version=SCHEMA_VERSION, **context.identity, world_kind="observed",
                      based_on_observation_id=(context.observation or {}).get("observation_id"),
                      mode="absolute", frame_id=capabilities.get("frame_id"),
                      tcp_config_id=capabilities.get("tcp_config_id"), type="BackendPrimitiveAction",
                      primitive=NATIVE_PRIMITIVE, args=dict(stages=arguments["stages"],
                      continue_on_failure=bool(arguments.get("continue_on_failure", False))),
                      timeout_s=NATIVE_STAGE_TIMEOUT_S)
        result = context.execute(action)
        try:
            receipt = result["receipt"]
            budget = receipt.get("action_budget") if isinstance(receipt.get("action_budget"), dict) else {}
            content = [StructuredText(dict(status=receipt.get("status"), reason=receipt.get("reason"),
                                           result=receipt.get("primitive_result"),
                                           executed_native_steps=receipt.get("executed_native_steps"),
                                           **({"native_steps_remaining": budget.get("native_steps_remaining")}
                                              if step_limit else {}),
                                           **({"task_progress": receipt["task_progress"]}
                                              if task_queries and "task_progress" in receipt else {}),
                                           result_observation_id=receipt.get("result_observation_id")),
                                      "action_display")]
            observation_id = receipt.get("result_observation_id")
            if observation_id:
                content += port.present_observation(observation_id, correlation)
            return ToolResponse(content, data=result, kind="action", data_projection="action_result")
        except Exception:
            # The stages already executed; keep their receipt and never replay them.
            return output_contract_error(ToolResponse([StructuredText(result, "action_result")], data=result,
                kind="action", data_projection="action_result"), "robot_action", "action_feedback_unavailable", "/content")

    # 2.1: the extensions (per-stage step receipts, preview step estimates, the remaining native steps, the stage speed
    # fields, the step-economy receipt fields). Each accepts every program the 2.0 contract accepts and ends a stage only
    # with reasons that contract gives; with none of them, 2.0. 2.2: carry safety, with or without them, which refuses
    # stages the earlier contracts accept (grip_guard.shift_warn_m 0 on an object grasp, a requested ratchet of a held
    # object, a base stage on an insecure grasp) and ends stages with reasons they never give
    # (partial_loss_during_<kind>, ratchet_would_open_held_object).
    api_version = ("2.2" if carry_safety else
                   "2.1" if stage_steps or step_limit or step_estimates or speed_control or step_economy else "2.0")
    return ToolSpec(definition, handler, frozenset({"actor"}), effect, _declared("backend_primitives", NATIVE_PRIMITIVE),
                    api_version=api_version, output_schemas=dict(action=ACTION_SCHEMA, data=DATA_SCHEMA), parallel=False,
                    replaces_builtin=True)
