"""RoboCasa JSONL worker: the default contract, queries, stage programs, observer operations and the worker-side
import boundary.

CPU only: the real RoboCasaAdapter on tests/robocasa_fixture.py's kitchen and executor (no MuJoCo, robosuite or
RPent). Key order is part of the capability comparison because capabilities reach the model verbatim.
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

from auriga.core.observation_policy import LEGACY_ACTOR_PROFILE, actor_robot_state
from auriga.robot.backends.robocasa import worker
from robocasa_fixture import FIXTURE_INPUTS, FixtureKitchen, fixture_adapter, robot_snapshot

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
                  object_table=False, success_check="action_end", horizon="none",
                  cameras="rpent_v1", state_record="none", episode_identity="full", stage_step_receipts=False,
                  preview_step_estimates=False)
    values.update(switches)
    return Namespace(**values)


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

    def test_world_point_reads_need_the_observation_record(self):
        adapter = self.adapter()
        for name in ("success_criteria", "task_progress", "back_project_batch", "query_world_map", "lift_masks"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, f"^backend_query_unavailable:{name}$"):
                adapter.query(name, {})
        receipt = adapter.execute(self.program([{"kind": "wait", "steps": 2}]), lambda value: None, threading.Event())
        self.assertNotIn("task_progress", receipt)
        self.assertIsNone(adapter.observation_record)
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
                                    (dict(object_table=True), "robocasa_object_table_requires_state_record_observation_v1"),
                                    (dict(robot_model_id="arx-x5"), "unsupported_robocasa_robot")):
                with self.subTest(switches=switches), self.assertRaisesRegex(ValueError, error):
                    adapter._configure(arguments(directory, **switches))

    def test_command_line_defaults_keep_every_switch_off(self):
        args = worker.parse_args(["--task", "OpenDrawer", "--seed", "2", "--run-dir", "/tmp/w"])
        self.assertEqual((args.split, args.gpu, args.robot_model_id, args.observation_profile),
                         ("target", None, "panda-omron", "rgb_proprio_v1"))
        self.assertFalse(any((args.object_table, args.stage_step_receipts, args.preview_step_estimates,
                              args.speed_control, args.step_economy, args.carry_safety)))
        self.assertEqual((args.success_check, args.horizon, args.cameras, args.state_record, args.episode_identity),
                         ("action_end", "none", "rpent_v1", "none", "full"))
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            worker.parse_args(["--task", "OpenDrawer", "--seed", "2", "--run-dir", "/tmp/w", "--split", "test"])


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
