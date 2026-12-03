"""RoboCasa tools (runtime/tools/plugins/robocasa.py) through the real registry, Harness and program broker.

The robot is the real RoboCasa worker adapter in process on the fixture kitchen (tests/robocasa_fixture.py
InProcessRobot), configured from the real backend's worker command line. Covered: the contracts (the run's cameras
in every enum, target_px only with world points, no task predicate, the world-point queries' arguments), robot_action
replacing the built-in, execute through ToolContext.execute and Harness.execute (one action; a repeated
call identity is never re-sent; the receipt survives a presentation failure), a stage preview that never steps physics,
stage programs
rejected before the worker, query tools from the actor and program entry points, availability that follows the
worker's declarations, and arrival-order dispatch of every RoboCasa tool. The technical-report condition's frozen
definitions (ReportToolTests): byte for byte the startup golden's, a robot_action schema that accepts exactly what the
current stage contract accepts, every executor constant its text states still the executor's value, and its task
queries and receipt field through both entry points.
"""
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest

from auriga.core.config import Config
from auriga.core.storage.store import Store
from auriga.core.tool_errors import ToolInputError
from auriga.robot.backends.robocasa.binding import get_robocasa_robot
from auriga.runtime.harness import Harness
from auriga.runtime.programs.runner import ProgramRunner
from auriga.runtime.tools.builtins import create_registry
from auriga.runtime.tools.plugins import robocasa as plugin
from auriga.robot.backends.robocasa import motion as M
from auriga.robot.backends.robocasa import stages as S
from auriga.runtime.tools.plugins.robocasa import RoboCasaToolPort, make_native_robot_action, make_robocasa_tools
from robocasa_fixture import InProcessRobot

# The worker's own observation record with the object-table lift (the world-point reads).
RECORD = dict(object_table=True, state_record="observation_v1")
# The camera ids of the official RoboCasa365 policy cameras (robot0_agentview_left, robot0_agentview_right,
# robot0_eye_in_hand) as a compliant run publishes them.
OFFICIAL_CAMERAS = ("agentview", "agentview_right", "wrist")
# Catalogue order of the plugin's tools (object_table follows them, robocasa_object_table.py).
ROBOCASA_TOOLS = ("back_project_batch", "query_world_map", "robot_action")
# The robocasa settings of configs/robocasa-report.json that select its tools (the technical-report condition).
REPORT = dict(object_table=True, legacy_worker_contract=True, legacy_task_queries=True, legacy_navview_camera=True,
              legacy_world_maps=True, legacy_observation_contract=True)
REPORT_STARTUP = Path(__file__).with_name("fixtures") / "robocasa_report_startup.json"


def robocasa_config(root, **robocasa):
    return Config.from_dict({"backend": {"environment": "robocasa", "robot_model_id": "panda-omron", "root": str(root),
                                         "python": sys.executable},
                             "run": {"task": "OpenDrawer", "seed": 2},
                             "features": {"observation_profile": "rgb_proprio_v1", "completion_guidance": "none",
                                          "external_perception": False},
                             "robocasa": robocasa})


def response_observation(store, sim_step):
    """The id of the stored observation taken at ``sim_step`` (the one an action was based on)."""
    return next(record["observation_id"] for record in store.records("observation") if record["sim_step"] == sim_step)


class RoboCasaToolHarness(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def harness(self, robocasa=RECORD, port=None, **factory):
        config = robocasa_config(self.root, **robocasa)
        robot = InProcessRobot(self.root / f"robot-{len(list(self.root.iterdir()))}", config)
        self.addCleanup(robot.close)
        store = Store(self.root / f"run-{len(list(self.root.iterdir()))}", dict(
            run_id="robocasa-tools", episode_id="ep", env_instance_id="env", env_generation=1))
        self.addCleanup(store.close)
        holder = {}
        # As the Workbench wires them (_robocasa_tool_specs): the run's camera set and its world-point record, and
        # the technical-report condition's frozen texts and task queries.
        cameras = get_robocasa_robot().camera_ids(config.robocasa.cameras,
                                                  legacy_navview_camera=config.robocasa.legacy_navview_camera)
        options = dict(cameras=cameras, world_maps=config.robocasa.world_points,
                       task_queries=config.robocasa.legacy_task_queries,
                       report_texts=config.robocasa.legacy_observation_contract)
        options.update(factory)
        specs = make_robocasa_tools(port or RoboCasaToolPort.bind(lambda: holder["harness"]), **options)
        harness = Harness(store, robot, observation_profile="rgb_proprio_v1", motion_review=False, config=config,
                          tool_specs=specs)
        holder["harness"] = harness
        harness.thread_id = "thread"
        harness.start()
        return harness, robot, store

    def call(self, harness, tool, arguments, call_id="call"):
        return harness.handle_tool(dict(threadId="thread", turnId="turn", callId=call_id, tool=tool, arguments=arguments))

    def program(self, harness, source, call_id="program"):
        runner = ProgramRunner(harness.program_services())
        self.addCleanup(runner.close)
        return runner.run(dict(source="from auriga_client import AurigaClient\nclient = AurigaClient()\n" + source),
                          dict(thread_id="thread", turn_id="turn", tool_call_id=call_id))


class DefinitionTests(RoboCasaToolHarness):
    def test_robot_action_replaces_the_builtin_after_the_world_point_reads(self):
        specs = make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=OFFICIAL_CAMERAS, world_maps=True)
        self.assertEqual([spec.name for spec in specs], list(ROBOCASA_TOOLS))
        registry = create_registry(specs)
        self.assertEqual(registry.spec("robot_action", role="actor").api_version, "2.0")
        self.assertEqual(list(registry._specs)[-len(specs):], [spec.name for spec in specs])
        self.assertEqual((specs[2].replaces_builtin, specs[2].roles), (True, frozenset({"actor"})))
        self.assertEqual([spec.roles for spec in specs if spec.name != "robot_action"],
                         [frozenset({"actor", "program"})] * 2)

    def test_the_camera_sets(self):
        self.assertEqual(get_robocasa_robot().camera_ids(), ("agentview", "wrist"))
        self.assertEqual(get_robocasa_robot().camera_ids("official_v1"), OFFICIAL_CAMERAS)
        with self.assertRaisesRegex(ValueError, "unsupported_robocasa_camera_set:all"):
            get_robocasa_robot().camera_ids("all")

    def test_the_current_contracts_name_the_run_cameras_and_publish_target_px_only_with_world_points(self):
        def stage_fields(specs):
            action = next(spec for spec in specs if spec.name == "robot_action")
            return action.definition["inputSchema"]["properties"]["stages"]["items"]["properties"]
        without = make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=OFFICIAL_CAMERAS)
        self.assertEqual([spec.name for spec in without], ["robot_action"])
        self.assertNotIn("target_px", stage_fields(without))       # nothing would resolve it
        specs = make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=OFFICIAL_CAMERAS, world_maps=True)
        self.assertEqual([spec.name for spec in specs], ["back_project_batch", "query_world_map", "robot_action"])
        definitions = {spec.name: spec.definition for spec in specs}
        enums = [stage_fields(specs)["target_px"]["properties"]["camera"]["enum"],
                 definitions["back_project_batch"]["inputSchema"]["properties"]["camera"]["enum"],
                 definitions["query_world_map"]["inputSchema"]["properties"]["camera"]["enum"]]
        self.assertEqual(enums, [list(OFFICIAL_CAMERAS)] * 3)        # every camera, in the run's order
        # The world-point queries take only arguments every world-point source answers: no RPent record index or
        # high-resolution map.
        self.assertEqual(set(definitions["back_project_batch"]["inputSchema"]["properties"]), {"pixels", "camera"})
        self.assertEqual(set(definitions["query_world_map"]["inputSchema"]["properties"]),
                         {"z_min", "z_max", "x_range", "y_range", "camera", "min_cluster_size"})
        text = json.dumps(list(definitions.values()))
        for absent in ("task_progress", "success", "navview", "_check_success", "terminal"):
            self.assertNotIn(absent, text)

    def test_native_steps_remaining_is_documented_only_with_a_declared_step_limit(self):
        def description(**options):
            return make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=OFFICIAL_CAMERAS,
                                       **options)[0].definition["description"]
        plain, limited = description(), description(step_limit=True)
        self.assertNotIn("native_steps_remaining", plain)
        self.assertEqual(limited.replace(plugin.STEP_LIMIT_TEXT, ""), plain)
        self.assertIn("executed_native_steps (control steps run), native_steps_remaining (control steps left",
                      limited)
        for word in ("success", "terminal", "ends", "episode"):
            self.assertNotIn(word, plugin.STEP_LIMIT_TEXT)

    def test_every_robocasa_tool_runs_in_arrival_order(self):
        # Queries share the worker and its robot lock.
        specs = make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=OFFICIAL_CAMERAS, world_maps=True)
        registry = create_registry(specs)
        for spec in specs:
            with self.subTest(tool=spec.name):
                self.assertIs(spec.parallel, False)
                self.assertFalse(registry.parallel_safe(spec.name, {"stages": [{"kind": "wait"}], "pixels": [[1, 1]]}))


def description_texts(schema):
    """Every description string of a JSON schema, in document order."""
    if isinstance(schema, dict):
        return ([schema["description"]] if isinstance(schema.get("description"), str) else []) + [
            text for key, value in schema.items() if key != "description" for text in description_texts(value)]
    if isinstance(schema, list):
        return [text for value in schema for text in description_texts(value)]
    return []


def without_descriptions(schema):
    if isinstance(schema, dict):
        return {key: without_descriptions(value) for key, value in schema.items() if key != "description"}
    if isinstance(schema, list):
        return [without_descriptions(value) for value in schema]
    return schema


def stated_constants():
    """Every executor constant the frozen robot_action text states, formatted as the text states it (the v1 package
    rendered the text from the same constants of motion.py and stages.py)."""
    w = M.ARM_STALL_WINDOWS
    return [
        f"(ik_accept: residual <= {M.IK_ACCEPT_POS_M:g} m and {M.IK_ACCEPT_ROT_RAD:g} rad",
        f"path_kind (cartesian, or joint for a reorientation above {M.JOINT_PATH_MIN_TURN:g} rad)",
        plugin.NO_COLLISION_MODEL,
        f"(default {M.TUCK_RADIUS_M:g}); only done when the grip site is farther out than max({M.TUCK_TRIGGER_M:g}, "
        "radius_m).",
        f"(default {M.TUCK_RAISE_M:g}; skipped when it would end above world z {M.TUCK_RAISE_MAX_Z:g}; 0: no raise).",
        f"Defaults: arm kinds {M.ARM_TOL_M:g}, base (origin xy) {M.BASE_TOL_M:g}, torso (height) {M.TORSO_TOL_M:g}.",
        f"orientation residual accepted as ok (default {M.ARM_TOL_RAD:g}).",
        f"position tolerance of the lift sub-step (default {M.GRASP_LIFT_TOL_M:g}).",
        f"heading tolerance (default {M.BASE_TOL_RAD:g}).",
        f"motions converge to {M.CONVERGE_FRACTION:g} x the tolerance",
        f"control steps ({M.CONTROL_HZ} per second) without progress before the motion stops. Defaults: "
        f"move/line/macro moves {w['move']}, press {w['press']}, arc/twist waypoints {w['sweep']}, place probe "
        f"{w['probe']}; base {M.BASE_FREE['stall_steps']} (free) / {M.BASE_CARRY['stall_steps']} (carry).",
        f"(default arm {M.ARM_STALL_MIN_PROGRESS_M:g}, base {M.BASE_STALL_MIN_PROGRESS_M:g}).",
        f"progress = position error + {M.ARM_STALL_ROT_WEIGHT:g} m/rad x rotation error; base: distance + "
        f"{M.BASE_STALL_YAW_WEIGHT:g} m/rad x heading error",
        f"A base drive also stops after {M.BASE_SLOW_STEPS} steps under {M.BASE_PUSH_FRACTION:.0%} of the profiled",
        f"'direct' (default {S.TRANSIT_DEFAULT!r})",
        f"the waypoint is pulled in to (default {S.VIA_RADIUS_M:g}).",
        f"entry grip-site height (default {S.VIA_CLEARANCE_M:g}).",
        f"no waypoint for entries closer than this (default {S.VIA_MIN_TRAVEL_M:g}).",
        f"The waypoint is dropped when within {S.VIA_MIN_SEPARATION_M:g} m of either end.",
        f"Default {M.BACKOFF_M:g}; 0 keeps the contact pose.",
        f"without closing (default {S.APPROACH_SHORTFALL_M:g}).",
        f"before releasing (default {S.PLACE_PROBE_M:g}; 0: no probe).",
        "Defaults: " + ", ".join(f"{k} {v:g}" for k, v in S.MIN_PROGRESS_FRACTION.items()) + ".",
        f"a twist larger than chunk_deg + {S.TWIST_CHUNK_SLACK_DEG:g} ratchets",
        f"until within {S.TWIST_DONE_DEG:g} deg of angle_deg. Default {S.TWIST_CHUNK_DEG:g};",
        f"before unwinding (default {S.TWIST_REGRASP_BACKOFF_M:g}).",
        f"Default object {M.GRIP_SHIFT_WARN_M:g}, fixture_handle 0",
        f"max(empty_below_m + {M.GRIP_DROP_FLOOR_MARGIN_M:g}, min(w - {M.GRIP_DROP_MARGIN_M:g}, "
        f"{M.GRIP_DROP_FRACTION:g} x w))",
        f"fixture_handle: empty_below_m + {M.GRIP_DROP_FLOOR_MARGIN_M:g}.",
        f"before the loss is declared (default {M.GRIP_DROP_STEPS}).",
        f"also the holding_likely threshold (default {M.GRIP_EMPTY_BELOW_M:g}).",
        f"until the opening changes under {M.GRIP_SETTLE_M:g} m/step for {M.GRIP_SETTLE_STEPS} steps (at most "
        f"{M.GRIP_CLOSE_MAX_STEPS}).",
        f"treat a narrowing over {M.CONTACT_NARROWING_M:g} m as support contact.",
        f"for a turn above {M.TUCK_MIN_TURN_RAD:g} rad, but not for moves under {M.TUCK_MIN_TRAVEL_M:g} m",
        f"lift before the hold (default {M.CARRY_LIFT_M:g}; skipped when it would end above world z "
        f"{M.CARRY_LIFT_MAX_Z:g}).",
        f"lift, hold {M.CARRY_HOLD_STEPS} control steps and read the grip",
        f"back along the approach from the grasp point (default {S.PREGRASP_M:g}).",
        f"after closing (default {S.LIFT_M:g};",
        f"entry pose distance back along the approach (default {S.PREPLACE_M:g}).",
        f"after release (default {S.RETREAT_M:g}).",
        f"along -normal (default {S.DEPTH_M:g}).",
        f"out along the normal (default {S.STANDOFF_M:g}).",
        f"wait: control steps to hold still ({M.CONTROL_HZ} per second; default {S.WAIT_STEPS}).",
    ]


class ReportToolTests(RoboCasaToolHarness):
    """configs/robocasa-report.json (robocasa.legacy_observation_contract): the frozen definitions of the
    technical-report condition with the current handlers."""

    def report_specs(self):
        return make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=("agentview", "wrist", "navview"),
                                   world_maps=True, task_queries=True, report_texts=True)

    def test_report_definitions_are_the_startup_goldens_and_robot_action_replaces_the_builtin(self):
        specs = self.report_specs()
        self.assertEqual([spec.name for spec in specs], list(ROBOCASA_TOOLS) + ["success_criteria", "task_progress"])
        golden = {tool["name"]: tool for tool in json.loads(REPORT_STARTUP.read_text())["catalog"]}
        for spec in specs:
            with self.subTest(tool=spec.name):
                self.assertEqual(json.dumps(spec.definition), json.dumps(golden[spec.name]))
                self.assertIs(spec.parallel, False)
        registry = create_registry(specs)
        self.assertEqual(registry.spec("robot_action", role="actor").api_version, "2.0")
        self.assertEqual((specs[2].replaces_builtin, specs[2].roles), (True, frozenset({"actor"})))
        self.assertEqual([spec.roles for spec in specs if spec.name != "robot_action"],
                         [frozenset({"actor", "program"})] * 4)
        # The frozen files: RPent's world-map entries and the v1 package's four definitions, read as data.
        self.assertEqual([entry["name"] for entry in json.loads(plugin.REPORT_TOOLS.read_text())["tools"]],
                         ["robot_action", "success_criteria", "task_progress", "object_table"])

    def test_the_frozen_robot_action_schema_accepts_exactly_what_the_current_stage_contract_accepts(self):
        frozen = plugin.report_definition("robot_action")["inputSchema"]
        current = make_native_robot_action(RoboCasaToolPort(None, None, None), cameras=("agentview", "navview", "wrist"),
                                           world_points=True).definition["inputSchema"]
        # Only texts differ: every type, bound, enum, item count and required field is the executor's.
        self.assertEqual(without_descriptions(frozen), without_descriptions(current))
        stage = frozen["properties"]["stages"]
        self.assertEqual((stage["maxItems"], stage["items"]["properties"]["kind"]["enum"]), (S.MAX_STAGES, list(S.KINDS)))

    def test_every_executor_constant_the_frozen_text_states_is_the_executor_value(self):
        definition = plugin.report_definition("robot_action")
        texts = "\n".join([definition["description"], *description_texts(definition["inputSchema"])])
        for fragment in stated_constants():
            with self.subTest(fragment=fragment):
                self.assertIn(fragment, texts)

    def test_the_report_texts_refuse_what_they_do_not_document(self):
        port = RoboCasaToolPort(None, None, None)
        with self.assertRaisesRegex(ValueError, "robocasa_task_queries_require_report_texts"):
            make_robocasa_tools(port, cameras=OFFICIAL_CAMERAS, world_maps=True, task_queries=True)
        for switch in ("stage_steps", "step_limit", "step_estimates", "speed_control", "step_economy", "carry_safety"):
            with self.subTest(switch=switch), self.assertRaisesRegex(
                    ValueError, "robocasa_report_texts_exclude_the_contract_switches"):
                make_robocasa_tools(port, cameras=("agentview", "wrist", "navview"), world_maps=True, report_texts=True,
                                    **{switch: True})
        for cameras, world_maps in ((("agentview", "wrist"), True), (("agentview", "wrist", "navview"), False)):
            with self.subTest(cameras=cameras, world_maps=world_maps), self.assertRaisesRegex(
                    ValueError, "robocasa_report_texts_require_the_report_cameras_and_world_maps"):
                make_robocasa_tools(port, cameras=cameras, world_maps=world_maps, report_texts=True)

    def test_execute_display_carries_the_receipt_task_progress(self):
        harness, robot, _ = self.harness(robocasa=REPORT)
        catalog = {tool["name"]: tool for tool in harness.tool_registry.catalog(harness)}
        self.assertEqual(json.dumps(catalog["robot_action"]), json.dumps(plugin.report_definition("robot_action")))
        response = self.call(harness, "robot_action", {"stages": [{"kind": "wait", "steps": 3}]})
        display = json.loads(response["contentItems"][0]["text"])
        self.assertEqual((display["status"], display["executed_native_steps"]), ("completed", 3))
        self.assertEqual(display["task_progress"]["success"], False)
        self.assertEqual(set(display), {"status", "reason", "result", "executed_native_steps", "task_progress",
                                        "result_observation_id"})

    def test_task_and_world_map_queries_answer_both_entry_points_without_stepping(self):
        harness, robot, _ = self.harness(robocasa=REPORT)
        before = harness.latest["sim_step"]
        result = json.loads(self.call(harness, "back_project_batch", {"pixels": [[1, 2], [3, 4]]})["contentItems"][0]["text"])
        self.assertEqual((result["summary"]["valid_count"], result["camera"]), (2, "agentview"))
        progress = json.loads(self.call(harness, "task_progress", {}, call_id="progress")["contentItems"][0]["text"])
        self.assertEqual(progress["success"], False)
        criteria = json.loads(self.call(harness, "success_criteria", {}, call_id="criteria")["contentItems"][0]["text"])
        self.assertIn("_check_success", criteria["text"])
        program = self.program(harness, "r = client.call('query_world_map', {'z_min': 0.8, 'z_max': 1.0})\n"
                                        "assert r['success'] and r['kind'] == 'data', r\nprint(len(r['data']['clusters']))")
        self.assertEqual(program["status"], "succeeded", program)
        self.assertEqual([name for name, _ in robot.queries],
                         ["back_project_batch", "task_progress", "success_criteria", "query_world_map"])
        self.assertEqual((robot.executions, harness.latest["sim_step"]), ([], before))


class RobotActionTests(RoboCasaToolHarness):
    def test_execute_runs_one_stage_program_through_the_harness_and_never_resends_a_call(self):
        harness, robot, store = self.harness()
        catalog = {tool["name"]: tool for tool in harness.tool_registry.catalog(harness)}
        expected = make_robocasa_tools(RoboCasaToolPort(None, None, None), cameras=("agentview", "wrist"),
                                       world_maps=True)[-1].definition
        self.assertEqual(json.dumps(catalog["robot_action"]), json.dumps(expected))
        before = harness.latest["sim_step"]
        response = self.call(harness, "robot_action", {"stages": [{"kind": "wait", "steps": 3}]})
        self.assertTrue(response["success"])
        display = json.loads(response["contentItems"][0]["text"])
        self.assertEqual((display["status"], display["executed_native_steps"]), ("completed", 3))
        self.assertNotIn("task_progress", display)
        self.assertTrue(any(item["type"] == "inputImage" for item in response["contentItems"][1:]))
        self.assertEqual(len(robot.executions), 1)
        action = robot.executions[0]
        self.assertEqual((action["type"], action["primitive"], action["timeout_s"]),
                         ("BackendPrimitiveAction", "robot_stages", plugin.NATIVE_STAGE_TIMEOUT_S))
        self.assertEqual(action["args"], {"stages": [{"kind": "wait", "steps": 3}], "continue_on_failure": False})
        self.assertEqual(action["based_on_observation_id"], response_observation(store, before))
        self.assertEqual(harness.latest["sim_step"], before + 3)
        # The same call identity after the world moved is a different request under the same action id: refused,
        # never re-sent (Harness.execute idempotency through ToolContext.execute's deterministic action ids).
        with self.assertRaisesRegex(ValueError, "action_id_content_conflict"):
            self.call(harness, "robot_action", {"stages": [{"kind": "wait", "steps": 3}]})
        self.assertEqual(len(robot.executions), 1)
        self.assertEqual(harness.latest["sim_step"], before + 3)
        self.assertEqual([record["primitive"] for record in store.records("action_request")], ["robot_stages"])

    def test_preview_is_a_read_only_query_recorded_for_recovery_evidence(self):
        harness, robot, store = self.harness()
        before = harness.latest["sim_step"]
        response = self.call(harness, "robot_action", {"mode": "preview", "stages": [{"kind": "wait"}]})
        result = json.loads(response["contentItems"][0]["text"])
        self.assertEqual(result["status"], "planned")
        self.assertEqual((robot.executions, harness.latest["sim_step"]), ([], before))
        self.assertEqual([name for name, _ in robot.queries], ["preview_stages"])
        events = {event["type"]: event for event in store.events(limit=500)}
        self.assertEqual(events["backend.query"]["payload"]["name"], "preview_stages")
        preview = events["action.stage_preview"]
        self.assertEqual((preview["world_kind"], preview["payload"]["status"], preview["payload"]["stages"][0]["kind"]),
                         ("internal", "planned", "wait"))
        self.assertEqual(store.records("action_request"), [])

    def test_invalid_programs_are_rejected_before_the_worker(self):
        harness, robot, store = self.harness()
        for index, stages in enumerate(([{"kind": "move"}], [{"kind": "grasp"}])):
            with self.subTest(stages=stages):
                result = json.loads(self.call(harness, "robot_action", {"stages": stages},
                                              call_id=f"invalid-{index}")["contentItems"][0]["text"])
                self.assertEqual((result["status"], result["physics_advanced"]), ("rejected", False))
                self.assertTrue(result["reason"].startswith("invalid_stage_program:"))
        for index, stages in enumerate(([{"kind": "wait", "plan_id": "p"}], [{"kind": "teleport"}])):
            with self.subTest(stages=stages), self.assertRaises(ToolInputError):     # the schema refuses these
                self.call(harness, "robot_action", {"stages": stages}, call_id=f"schema-{index}")
        self.assertEqual((robot.executions, robot.queries), ([], []))
        self.assertEqual(store.records("action_request"), [])

    def test_presentation_failure_keeps_the_executed_receipt_without_replay(self):
        holder = {}
        bound = RoboCasaToolPort.bind(lambda: holder["harness"])

        def broken(observation_id, correlation):
            raise RuntimeError("image delivery failed")
        harness, robot, _ = self.harness(port=replace(bound, present_observation=broken))
        holder["harness"] = harness
        response = harness.invoke("robot_action", {"stages": [{"kind": "wait", "steps": 2}]},
                                  dict(thread_id="thread", turn_id="turn", tool_call_id="broken"), role="actor")
        self.assertFalse(response.success)
        self.assertEqual(response.kind, "action")
        self.assertEqual(response.data["receipt"]["status"], "completed")
        self.assertEqual(response.contract_error["reason"], "action_feedback_unavailable")
        self.assertEqual(len(robot.executions), 1)

    def test_programs_cannot_call_robot_action(self):
        harness, robot, _ = self.harness()
        result = self.program(harness, "try:\n    client.call('robot_action', {'stages': [{'kind': 'wait'}]})\n"
                                       "except RuntimeError as error:\n    print(error)")
        self.assertEqual(result["status"], "succeeded", result)
        self.assertEqual(result["stdout_text"].strip(), "program_tool_not_permitted")
        self.assertEqual(result["call_summary"]["calls"], 0)                     # refused by the broker, never invoked
        self.assertEqual(robot.executions, [])
        with self.assertRaisesRegex(ToolInputError, "tool_not_permitted_for_role"):
            harness.tool_registry.validate("robot_action", {"stages": [{"kind": "wait"}]}, role="program")


class QueryToolTests(RoboCasaToolHarness):
    def test_world_map_queries_answer_both_entry_points_without_stepping(self):
        harness, robot, _ = self.harness()
        before = harness.latest["sim_step"]
        result = json.loads(self.call(harness, "back_project_batch", {"pixels": [[1, 2], [3, 4]]})["contentItems"][0]["text"])
        self.assertEqual((result["summary"]["valid_count"], result["camera"]), (2, "agentview"))
        program = self.program(harness, "r = client.call('query_world_map', {'z_min': 0.8, 'z_max': 1.0})\n"
                                        "assert r['success'] and r['kind'] == 'data', r\nprint(len(r['data']['clusters']))")
        self.assertEqual(program["status"], "succeeded", program)
        self.assertEqual(program["call_summary"]["failed_calls"], 0)
        self.assertEqual([name for name, _ in robot.queries], ["back_project_batch", "query_world_map"])
        self.assertEqual((robot.executions, harness.latest["sim_step"]), ([], before))

    def test_availability_follows_the_worker_declarations_and_the_switches(self):
        plain = dict(object_table=False)                      # no observation record: no world points
        harness, robot, _ = self.harness(robocasa=plain, world_maps=True)
        catalog = {tool["name"] for tool in harness.tool_registry.catalog(harness)}
        self.assertIn("robot_action", catalog)
        self.assertFalse(catalog & {"back_project_batch", "query_world_map"})
        manifest = {tool["name"]: tool for tool in harness.tool_registry.manifest(harness)["tools"]}
        self.assertEqual(manifest["query_world_map"]["unavailable_reason"], "backend_does_not_declare:query_world_map")
        with self.assertRaises(ToolInputError) as raised:
            self.call(harness, "query_world_map", {})
        self.assertEqual(raised.exception.code, "backend_does_not_declare:query_world_map")
        self.assertEqual(robot.queries, [])
        unregistered, _, _ = self.harness(robocasa=plain)
        self.assertFalse({"back_project_batch", "query_world_map"} & unregistered.tool_registry.names)

    def test_a_query_reply_forbidden_to_the_actor_is_never_returned(self):
        harness, robot, _ = self.harness()
        # The worker drops evaluator fields itself; a depth array is not, and rgb_proprio_v1 forbids it.
        robot.adapter._world_map_query = lambda name, args: {"clusters": [], "depth": [[0.9]]}
        with self.assertRaisesRegex(ValueError, "privileged_data_not_permitted_for_actor"):
            self.call(harness, "query_world_map", {})
        self.assertEqual([name for name, _ in robot.queries], ["query_world_map"])


if __name__ == "__main__":
    unittest.main()
