"""RoboCasa JSONL worker: the default contract, the technical-report condition's worker (its golden and RPent's
world-map record), queries, stage programs, observer operations and the worker-side import boundary.

CPU only: the real RoboCasaAdapter on tests/robocasa_fixture.py's kitchen and executor (no MuJoCo, robosuite or
RPent). Key order is part of the capability comparison because capabilities reach the model verbatim. The report
worker's golden (tests/fixtures/robocasa_report_worker.json, tests/robocasa_report_worker.py) holds the outputs on
which revision 48f64ee checked its worker against the v1 package's worker.
"""
from argparse import Namespace
import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from auriga.core.observation_policy import LEGACY_ACTOR_PROFILE, actor_robot_state
from auriga.robot.backends.robocasa import worker
from auriga.robot.backends.robocasa.object_lift import encode_mask
from robocasa_fixture import FIXTURE_INPUTS, FixtureKitchen, fixture_adapter, robot_snapshot
from robocasa_report_worker import FIXTURE as REPORT_WORKER_GOLDEN, report_worker_outputs

ROOT = Path(__file__).resolve().parents[1]
# The capability keys of the default contract, in the order the worker declares them.
CAPABILITY_KEYS = ["backend", "environment", "data_origin", "runtime_protocol", "robot_model_id", "frame_id",
                   "tcp_config_id", "limits_profile", "world_kind", "dual_arm", "mobile_base", "torso", "effectors",
                   "path_kinds", "max_waypoints", "modes", "max_timeout_s", "unified_action", "motion_preview",
                   "bounded_wait", "backend_primitives", "backend_queries", "action_budget", "observation_profile",
                   "observation_profiles", "clock_policy", "observer_video", "versions"]


def arguments(directory, **switches):
    values = dict(task=FIXTURE_INPUTS["task"], seed=FIXTURE_INPUTS["seed"], split=FIXTURE_INPUTS["split"], gpu=None,
                  run_dir=str(directory), robot_model_id="panda-omron", observation_profile=LEGACY_ACTOR_PROFILE,
                  object_table=False, legacy_worker_contract=False, legacy_task_queries=False,
                  legacy_navview_camera=False, legacy_world_maps=False, success_check="action_end", horizon="none",
                  cameras="rpent_v1", state_record="none", episode_identity="full", stage_step_receipts=False,
                  preview_step_estimates=False)
    values.update(switches)
    return Namespace(**values)


# The worker flags of configs/robocasa-report.json (the technical-report condition).
REPORT = dict(object_table=True, legacy_worker_contract=True, legacy_task_queries=True, legacy_navview_camera=True,
              legacy_world_maps=True)


class WorkerCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.enterContext(mock.patch("auriga.robot.backends.robocasa.motion.robot_snapshot", robot_snapshot))

    def adapter(self, kitchen=None, **switches):
        self.kitchen = kitchen or FixtureKitchen()
        return fixture_adapter(arguments(self.root / "worker", **switches), self.kitchen)


class DefaultContractTests(WorkerCase):
    def test_capabilities_name_no_task_and_declare_video_and_versions(self):
        adapter = self.adapter()
        capabilities = adapter.capabilities()
        for name in ("task", "split", "seed", "native_evaluator", "object_table"):
            self.assertNotIn(name, capabilities)
        self.assertEqual(list(capabilities), CAPABILITY_KEYS)
        self.assertIs(capabilities["observer_video"], True)
        self.assertEqual(set(capabilities["versions"]), {"robocasa", "robosuite", "mujoco", "rpent_commit"})
        self.assertEqual(capabilities["backend_queries"], ["preview_stages"])
        self.assertEqual(capabilities["backend_primitives"], ["robot_stages"])
        self.assertEqual(capabilities["action_budget"], {"native_step_limit": None, "source": "robocasa_ignore_done"})
        self.assertEqual((capabilities["dual_arm"], capabilities["mobile_base"], capabilities["torso"]), (False, True, True))

    def test_result_filter_is_the_harness_privileged_set(self):
        from auriga.core.observation_policy import PRIVILEGED_FIELDS
        self.assertTrue(PRIVILEGED_FIELDS <= worker.FORBIDDEN_RESULT_FIELDS)
        self.assertEqual(worker.FORBIDDEN_RESULT_FIELDS, {
            "reward", "score", "task_state", "object_poses", "scene_truth", "scene_graph", "planning_diagnostics",
            "contact_forces", "contact_points", "object_contacts", "evaluator_state", "native_usd_pose_diagnostic",
            "success", "task_progress", "robocasa_terminated"})

    def test_state_carries_the_measured_torso_and_the_official_cameras_only(self):
        adapter = self.adapter()
        observation = adapter.observe()
        self.assertEqual([camera["camera_id"] for camera in observation["cameras"]], ["agentview", "wrist"])
        torso = observation["robot_state"]["torso"]
        self.assertEqual(torso, {"height_m": 0.12, "joint_names": ["mobilebase0_joint_torso_height"],
                                 "source_kind": "measurement"})
        self.assertEqual(actor_robot_state(observation["robot_state"], LEGACY_ACTOR_PROFILE)["torso"],
                         {"height_m": 0.12, "source_kind": "measurement"})
        navview = self.adapter(legacy_navview_camera=True).observe()
        self.assertEqual([camera["camera_id"] for camera in navview["cameras"]], ["agentview", "wrist", "navview"])

    def test_world_point_reads_need_the_observation_record(self):
        adapter = self.adapter()
        for name in ("success_criteria", "task_progress", "back_project_batch", "query_world_map", "lift_masks"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, f"^backend_query_unavailable:{name}$"):
                adapter.query(name, {})
        receipt = adapter.execute(self.program([{"kind": "wait", "steps": 2}]), lambda value: None, threading.Event())
        self.assertNotIn("task_progress", receipt)
        self.assertIsNone(adapter.observation_record)
        self.assertEqual((self.kitchen.records, self.kitchen.env.progress_reads), ([], 0))   # no RPent record or read
        failed = adapter.execute(self.program([{"kind": "move", "target_px": {"pixels": [[1, 2]]}}]), lambda value: None,
                                 threading.Event())
        self.assertEqual((failed["status"], failed["reason"], failed["executed_native_steps"]),
                         ("failed", "invalid_stage_program:stage_0_target_px_unresolved:world_maps_not_recorded", 0))

    @staticmethod
    def program(stages, **args):
        return dict(type="BackendPrimitiveAction", primitive="robot_stages", args=dict(stages=stages, **args), timeout_s=60)


class ConfigurationTests(unittest.TestCase):
    def test_worker_refuses_unsupported_profiles_robots_and_switch_combinations(self):
        with tempfile.TemporaryDirectory() as directory:
            adapter = worker.RoboCasaAdapter.__new__(worker.RoboCasaAdapter)
            for switches, error in ((dict(observation_profile="rgb_proprio_calibrated_v1"),
                                     "robocasa_observation_profile_unsupported:rgb_proprio_calibrated_v1"),
                                    (dict(observation_profile="rgbd_proprio_calibrated_v1"),
                                     "robocasa_observation_profile_unsupported:rgbd_proprio_calibrated_v1"),
                                    (dict(object_table=True),
                                     "robocasa_object_table_requires_legacy_world_maps_or_state_record_observation_v1"),
                                    (dict(legacy_world_maps=True, state_record="observation_v1"),
                                     "robocasa_legacy_world_maps_excludes_state_record"),
                                    (dict(legacy_world_maps=True, cameras="official_v1"),
                                     "robocasa_legacy_navview_camera_and_world_maps_require_rpent_v1_cameras"),
                                    (dict(legacy_navview_camera=True, cameras="official_v1"),
                                     "robocasa_navview_camera_requires_rpent_v1_cameras"),
                                    (dict(legacy_task_queries=True, success_check="every_step"),
                                     "robocasa_every_step_success_check_excludes_legacy_task_queries_and_world_maps"),
                                    (dict(legacy_world_maps=True, success_check="every_step"),
                                     "robocasa_every_step_success_check_excludes_legacy_task_queries_and_world_maps"),
                                    (dict(legacy_worker_contract=True, episode_identity="instruction_only"),
                                     "robocasa_instruction_only_identity_excludes_legacy_worker_contract"),
                                    (dict(robot_model_id="arx-x5"), "unsupported_robocasa_robot")):
                with self.subTest(switches=switches), self.assertRaisesRegex(ValueError, error):
                    adapter._configure(arguments(directory, **switches))

    def test_command_line_defaults_keep_every_switch_off(self):
        args = worker.parse_args(["--task", "OpenDrawer", "--seed", "2", "--run-dir", "/tmp/w"])
        self.assertEqual((args.split, args.gpu, args.robot_model_id, args.observation_profile),
                         ("target", None, "panda-omron", "rgb_proprio_v1"))
        self.assertFalse(any((args.object_table, args.stage_step_receipts, args.preview_step_estimates,
                              args.speed_control, args.step_economy, args.carry_safety, args.legacy_worker_contract,
                              args.legacy_task_queries, args.legacy_navview_camera, args.legacy_world_maps)))
        self.assertEqual((args.success_check, args.horizon, args.cameras, args.state_record, args.episode_identity),
                         ("action_end", "none", "rpent_v1", "none", "full"))
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            worker.parse_args(["--task", "OpenDrawer", "--seed", "2", "--run-dir", "/tmp/w", "--split", "test"])


class ReportConditionTests(WorkerCase):
    """The technical-report condition's worker (robocasa.legacy_*): its golden, the projection of its observations
    and the privileged replies it adds."""

    def test_report_worker_outputs_equal_the_golden_byte_for_byte(self):
        golden = json.loads(REPORT_WORKER_GOLDEN.read_text())
        self.assertEqual(json.dumps(report_worker_outputs(self.root)),
                         json.dumps({key: value for key, value in golden.items() if key != "source"}))
        # The capabilities name the episode (task, split, seed) and the privileged queries; the robot state has no torso.
        capabilities = golden["capabilities"]
        self.assertEqual((capabilities["task"], capabilities["split"], capabilities["seed"]), ("OpenDrawer", "target", 2))
        self.assertEqual(capabilities["backend_queries"], ["back_project_batch", "query_world_map", "preview_stages",
                                                           "success_criteria", "task_progress", "lift_masks"])
        self.assertNotIn("observer_video", capabilities)
        self.assertNotIn("torso", golden["state_summary"])
        self.assertEqual(golden["camera_ids"], ["agentview", "wrist", "navview"])

    def test_privileged_replies_round_and_drop_like_the_v1_worker(self):
        adapter = self.adapter(**REPORT)
        self.assertEqual(adapter.query("task_progress"), {"task_progress": {
            "drawer_open": True, "handle_dist": 0.0346, "count": 2, "numpy_flag": True, "numpy_count": 3,
            "numpy_value": 0.1235}, "success": False})                    # 4 decimals; the NaN value dropped
        self.assertEqual(adapter.query("success_criteria"), {"text": FIXTURE_INPUTS["success_criteria"]})
        receipt = adapter.execute(DefaultContractTests.program([{"kind": "wait", "steps": 2}]), lambda value: None,
                                  threading.Event())
        self.assertEqual(receipt["task_progress"]["success"], False)
        self.assertEqual(receipt["task_progress"]["predicates"]["handle_dist"], 0.0346)

    def test_report_observations_pass_the_actor_projection(self):
        adapter = self.adapter(**REPORT)
        state = actor_robot_state(adapter.observe()["robot_state"], LEGACY_ACTOR_PROFILE)
        self.assertEqual(state["arms"]["right"]["gripper"], {"opening_m": 0.04, "opening_source_kind": "measurement"})
        self.assertNotIn("torso", state)
        self.assertEqual(state["mobile_base"]["quaternion_xyzw"], [0.0, 0.0, 0.6, 0.8])

    def test_the_official_sequential_protocol_refuses_the_report_reads(self):
        # The world maps and task queries are refused earlier with the per-step success check the protocol needs.
        with self.assertRaisesRegex(ValueError, "robocasa_official_sequential_excludes_legacy_reads"):
            worker.RoboCasaAdapter.__new__(worker.RoboCasaAdapter)._configure(arguments(
                self.root / "w", legacy_worker_contract=True, success_check="every_step", horizon="official",
                cameras="official_v1", trial_protocol="official_sequential", trial_index=0))


class WorldMapTests(WorkerCase):
    """RPent's world-map record of the technical-report condition (robocasa.legacy_world_maps)."""

    def test_initial_and_per_program_records_with_the_rpent_retention_window(self):
        adapter = self.adapter(object_table=True, legacy_world_maps=True, legacy_navview_camera=True)
        self.assertEqual(self.kitchen.records[0]["command"], {"action": "initial_observation"})
        self.kitchen.keep_heavy = 2
        for _ in range(3):
            adapter.execute(DefaultContractTests.program([{"kind": "wait", "steps": 1}]), lambda value: None,
                            threading.Event())
        self.assertEqual([record["command"]["action"] for record in self.kitchen.records],
                         ["initial_observation"] + ["robot_stages"] * 3)
        self.assertEqual(sorted(adapter._maps), [2, 3])
        self.assertEqual(adapter._maps[3]["cam_pos"], {"agentview": [0.5, 0.0, 1.5], "wrist": [0.6, 0.0, 1.5],
                                                       "navview": [0.7, 0.0, 1.5]})
        self.assertEqual((adapter._maps[3]["sim_step"], adapter._maps[3]["robot"]), (3, robot_snapshot(None, None)))
        self.assertEqual(adapter.capabilities()["object_table"]["map_window_steps"], 2)

    def test_world_map_queries_return_the_rpent_payload_json_safe(self):
        adapter = self.adapter(legacy_world_maps=True)
        out = adapter.query("back_project_batch", {"pixels": [[1, 2], [40, 0]]})
        expected = worker._json_safe(self.kitchen.world_map_query("back_project_batch", {"pixels": [[1, 2], [40, 0]]}))
        self.assertEqual(out, expected)
        self.assertEqual(out["results"][1]["error"], "out of bounds")
        clusters = adapter.query("query_world_map", {"z_min": 0.8})["clusters"]
        self.assertEqual(clusters, [{"centroid_xyz": [0.575, 0.075, 0.9], "pixel_count": 256}])
        with self.assertRaisesRegex(ValueError, "^invalid_camera:navview$"):          # navview is not published here
            adapter.query("back_project_batch", {"pixels": [[1, 2]], "camera": "navview"})

    def test_target_px_resolves_to_the_median_point_plus_offset(self):
        adapter = self.adapter(legacy_world_maps=True)
        stage, = adapter._resolve_pixel_targets([{"kind": "move", "target_px": {"camera": "agentview",
                                                  "pixels": [[1, 2], [3, 4]], "offset_m": [0, 0, 0.05]}}])
        self.assertEqual(stage, {"kind": "move", "position_m": [0.53, 0.02, 0.95], "resolved_from_pixels": True})
        for spec, error in (({"pixels": []}, "invalid_stage_field:stage_0.target_px"),
                            ({"pixels": [[1, 2]], "camera": "navview"}, "invalid_stage_field:stage_0.target_px.camera"),
                            ({"pixels": [[99, 99]]}, "stage_0_target_px_unresolved:no_valid_depth")):
            with self.subTest(spec=spec), self.assertRaisesRegex(ValueError, error):
                adapter._resolve_pixel_targets([{"kind": "move", "target_px": spec}])

    def mask(self, shape=(16, 16)):
        mask = np.zeros(shape, bool)
        mask[2:6, 3:9] = True
        return encode_mask(mask)

    def lift(self, adapter, **updates):
        return adapter.query("lift_masks", dict(dict(camera="agentview", sim_step=0, ring_px=2, self_exclusion_m=0.03,
                                                     masks=[self.mask()]), **updates))

    def test_lift_on_the_rpent_map_of_the_observation_step(self):
        adapter = self.adapter(legacy_world_maps=True, legacy_navview_camera=True, object_table=True)
        self.assertEqual(adapter.capabilities()["object_table"]["source"], "sam31_text_masks+rpent_world_map")
        out = self.lift(adapter)
        self.assertEqual((out["status"], out["map_sim_step"], out["map_age_steps"], out["map_shape"], out["far_range_m"]),
                         ("ok", 0, 0, [16, 16], 9.9))
        self.assertEqual((out["masks"][0]["status"], out["masks"][0]["n_points"]), ("measured", 24))
        self.assertAlmostEqual(out["masks"][0]["top_z"], 0.9, places=4)
        # navview's far plane is agentview's (RPent writes no navview metadata).
        self.assertEqual(self.lift(adapter, camera="navview")["far_range_m"], 9.9)
        self.assertEqual(self.lift(adapter, sim_step=5)["reason"], "world_map_not_recorded_for_observation_step")
        self.assertEqual(self.lift(adapter, masks=[self.mask((8, 8))])["reason"], "mask_shape_mismatch")


class ObjectTableTests(WorkerCase):
    def test_query_and_capability_only_with_the_switch(self):
        record = dict(state_record="observation_v1")
        off, on = self.adapter(**record), self.adapter(object_table=True, **record)
        self.assertNotIn("object_table", off.capabilities())
        self.assertEqual(on.queries_available(), off.queries_available() + ["lift_masks"])
        self.assertEqual(on.capabilities()["object_table"], {
            "available": True, "source": "sam31_text_masks+rendered_depth_world_map", "cameras": ["agentview", "wrist"],
            "pixel_order": "[row, col], row 0 = top of the published image", "map_window_steps": 25})
        self.assertEqual(list(on.capabilities())[-3:], ["object_table", "observer_video", "versions"])


class StageProgramTests(WorkerCase):
    def run_program(self, adapter, stages, cancel=None, **args):
        progress = []
        receipt = adapter.execute(DefaultContractTests.program(stages, **args), progress.append, cancel or threading.Event())
        return receipt, progress

    def test_real_stage_runner_streams_counted_native_steps(self):
        adapter = self.adapter()
        receipt, progress = self.run_program(adapter, [{"kind": "wait", "steps": 4}])
        self.assertEqual((receipt["status"], receipt["reason"], receipt["executed_native_steps"], receipt["physics_advanced"]),
                         ("completed", None, 4, True))
        self.assertEqual(progress, [{"phase": "started", "executed_steps": 0}])
        self.assertEqual(receipt["terminal_observation"]["sim_step"], 4)
        self.assertEqual(receipt["episode_terminal"], {"ended": False, "success": False, "reason": None,
                                                       "native_action_count": 4, "native_step_limit": None})
        self.assertIsNone(adapter.motion.check_cancelled)                            # hook removed after the program

    def test_cancellation_stops_between_native_steps_with_a_confirmed_stop(self):
        adapter = self.adapter()
        cancel = threading.Event()
        cancel.set()
        receipt, _ = self.run_program(adapter, [{"kind": "wait", "steps": 50}], cancel)
        self.assertEqual((receipt["status"], receipt["executed_native_steps"], receipt["stop_confirmed"]), ("stopped", 0, True))
        self.assertEqual(receipt["primitive_result"]["stages"], [{"index": 0, "kind": "wait", "ok": False,
                                                                  "reason": "stopped_by_cancel"}])

    def test_native_success_is_published_only_in_the_terminal(self):
        adapter = self.adapter(kitchen=FixtureKitchen(success_after_steps=2))
        receipt, _ = self.run_program(adapter, [{"kind": "wait", "steps": 3}])
        self.assertEqual((receipt["episode_terminal"]["ended"], receipt["episode_terminal"]["reason"]), (True, "native_success"))
        self.assertNotIn("success", json.dumps(receipt["primitive_result"]))
        self.assertEqual(adapter.evaluate(), {"task_success": True, "normalized_score": 1.0, "valid_episode": True,
                                              "episode_terminal": receipt["episode_terminal"],
                                              "success_authority": "robocasa env._check_success", "final_check": True})

    def test_fields_of_switches_that_are_off_are_rejected_before_motion(self):
        adapter = self.adapter()
        for stages, args, reason in (
                ([{"kind": "move_relative", "delta_m": [0, 0, 0.1], "speed_preset": "fast"}], {},
                 "speed_control_not_enabled"),
                ([{"kind": "base", "delta": {"forward": 0.1}, "accept_insecure_grasp": True}], {},
                 "carry_safety_not_enabled"),
                ([{"kind": "teleport"}], {}, "stage_0_unknown_kind")):
            with self.subTest(reason=reason):
                receipt, progress = self.run_program(adapter, stages, **args)
                self.assertEqual((receipt["status"], receipt["reason"], receipt["executed_native_steps"], progress),
                                 ("failed", "invalid_stage_program:" + reason, 0, []))
        with self.assertRaisesRegex(ValueError, "robocasa_requires_backend_primitive_action"):
            adapter.execute({"type": "BatchAction"}, None, None)
        with self.assertRaisesRegex(ValueError, "backend_primitive_unavailable:move_to"):
            adapter.execute(dict(DefaultContractTests.program([]), primitive="move_to"), None, None)

    def test_preview_stages_never_steps(self):
        adapter = self.adapter()
        preview = adapter.query("preview_stages", {"stages": [{"kind": "move", "position_m": [0.9, 0.0, 1.0]}]})
        self.assertEqual((preview["status"], preview["stages"][0]["reachable"]), ("planned", True))
        self.assertEqual(self.kitchen.env.steps, 0)


class ObserverOperationTests(WorkerCase):
    def test_snapshot_reset_refusal_and_close(self):
        adapter = self.adapter()
        self.assertEqual(adapter.observer_snapshot()["task"], "OpenDrawer")
        with self.assertRaisesRegex(ValueError, "robocasa_reset_disabled_in_evaluation"):
            adapter.reset(seed=1, layout_id=0)
        with self.assertRaisesRegex(ValueError, "motion_preview_unavailable_for_backend"):
            adapter.preview_batch({})
        progress = []
        adapter.close(progress.append)
        self.assertTrue(self.kitchen.closed)
        self.assertEqual(progress, [{"phase": "environment_closed"}])

    def test_failed_native_close_is_logged_and_never_claims_the_environment_closed(self):
        adapter = self.adapter()
        adapter.kitchen = SimpleNamespace(close=lambda: (_ for _ in ()).throw(RuntimeError("EGL teardown")))
        progress = []
        with mock.patch("sys.stderr") as stderr:
            adapter.close(progress.append)
        # Only the exception type reaches the close report; the native text stays in the worker log.
        self.assertEqual(progress, [{"phase": "environment_close_failed", "error_type": "RuntimeError"}])
        self.assertIn("EGL teardown", "".join(call.args[0] for call in stderr.write.call_args_list))

    def test_recording_collects_one_frame_per_step_and_exports_an_agentview_video(self):
        adapter = self.adapter()
        self.assertEqual(adapter.save_video(), {"videos": [], "frames": 0})
        self.assertEqual(adapter.record(enabled=True), {"recording": True})
        adapter.observe()
        adapter.observe()                                                           # same step: one frame
        adapter.execute(DefaultContractTests.program([{"kind": "wait", "steps": 1}]), lambda value: None,
                        threading.Event())
        written = []

        class Writer:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def append_data(self, frame):
                written.append(frame)
        imageio = ModuleType("imageio")
        imageio.v2 = SimpleNamespace(get_writer=lambda path, fps: Writer(), imread=lambda path: Path(path).name)
        with mock.patch.dict(sys.modules, {"imageio": imageio, "imageio.v2": imageio.v2}):
            video = adapter.save_video()
        self.assertEqual(video["videos"][0]["camera_id"], "agentview")
        self.assertEqual((video["frames"], video["videos"][0]["frames"], video["videos"][0]["fps"]), (2, 2, 2))
        self.assertEqual(written, ["agentview.jpg", "agentview.jpg"])


WORKER_SIDE = ("worker", "environment", "binding", "motion", "stages", "object_lift", "map_quality",
               "termination", "observation_record", "world_maps", "trial")
# gymnasium: the official RoboCasa gym environment of the official sequential trial protocol (environment.OfficialKitchen).
WORKER_THIRD_PARTY = {"numpy", "PIL", "mujoco", "scipy", "imageio", "robosuite", "robocasa", "robots", "rpent", "torch",
                      "gymnasium"}


class ImportBoundaryTests(unittest.TestCase):
    def test_worker_side_modules_import_only_core_robot_and_simulator_packages(self):
        allowed = set(sys.stdlib_module_names) | WORKER_THIRD_PARTY
        for name in WORKER_SIDE:
            path = ROOT / "auriga/robot/backends/robocasa" / f"{name}.py"
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    if node.level:
                        # Relative imports stay inside auriga.robot (the backend package is three levels below it).
                        self.assertLessEqual(node.level, 3, f"{name}: relative import above auriga.robot")
                        continue
                    modules = [node.module]
                else:
                    continue
                for module in modules:
                    with self.subTest(module=name, imports=module):
                        if module.startswith("auriga"):
                            self.assertTrue(module.startswith(("auriga.core", "auriga.robot")), module)
                        else:
                            self.assertIn(module.split(".")[0], allowed)

    def test_importing_the_worker_loads_no_simulator_model_or_upper_layer(self):
        code = ("import sys, auriga.robot.backends.robocasa.worker, auriga.robot.backends.robocasa.environment, "
                "auriga.robot.backends.robocasa.observation_record, auriga.robot.backends.robocasa.world_maps, "
                "auriga.robot.backends.robocasa.trial;"
                "bad=[m for m in sys.modules if m.split('.')[0] in ('robosuite','mujoco','robocasa','torch','rpent','robots',"
                "'numpy','PIL','gymnasium') or m.startswith(('auriga.runtime','auriga.cortex','auriga.apps','auriga.perception'))];"
                "print(bad)")
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT,
                                env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"})
        self.assertEqual(result.stdout.strip(), "[]")


if __name__ == "__main__":
    unittest.main()
