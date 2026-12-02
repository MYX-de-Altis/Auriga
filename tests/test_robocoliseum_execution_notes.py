"""Season II default-off switches of the execution contract and the private dispatch accounting: the physics note,
the manipulation guidance v3 and robocoliseum.dispatch_accounting."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import tempfile
import time
import unittest

from auriga.core.config import Config
from auriga.core.storage.store import Store
from auriga.robot.backends.robocoliseum import RobotBackend, dispatch_budget, s2_guidance
from auriga.robot.backends.robocoliseum.protocol import Bridge
from auriga.runtime.dispatch_accounting import harness_class
from auriga.runtime.harness import Harness
from robocoliseum_fixtures import start_workbench
from test_robocoliseum_backend import Kinematics
from test_robocoliseum_protocol import command, request

HANG = "g2op_crsemb_hang_cups_on_cup_tree"
SWITCHES = dict(chunk_dispatch=True, w34_profile="v4a")


class ConfigTests(unittest.TestCase):
    def test_defaults_are_off(self):
        rc = Config().robocoliseum
        self.assertEqual((rc.inference_physics_note, rc.dispatch_accounting, rc.s2_manipulation_guidance,
                          rc.s2_manipulation_guidance_version), (False, False, False, "v3"))


class TextTests(unittest.TestCase):
    def test_physics_note_states_the_unknown_hosted_setting(self):
        note = dispatch_budget.physics_note()
        self.assertEqual(note, dispatch_budget.PHYSICS_NOTE)
        self.assertIn("may keep running while this policy computes", note)
        self.assertIn("whether the hosted evaluation does is unknown", note)
        self.assertIn("not pouring, not pressing against anything, nothing balanced", note)
        self.assertNotIn("task check", note)

    def test_guidance_v3_ends_with_item_six(self):
        v3 = s2_guidance.instructions("v3")
        self.assertTrue(v3.startswith("Manipulation preferences (Season II; preferences, not rules): (1) "))
        self.assertIn(" hold with a fresh view of the object lifted clear before carrying it. (6) For hang and insert "
                      "goals", v3)
        self.assertIn("choose the grasp yaw from the final pose", v3)
        self.assertTrue(v3.endswith("so the carry needs little wrist rotation."))
        self.assertEqual(sorted(s2_guidance.TEXTS), ["v3"])


def _harness(test, **robocoliseum):
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    config = Config.from_dict({'backend': {'environment': 'robocoliseum', 'robot_model_id': 'G2_omnipicker'},
        'features': {'observation_profile': 'rgbd_proprio_calibrated_v1', 'external_perception': False,
                     'object_table': False, 'scene3d': False, 'completion_guidance': 'none', 'default_task_notes': False},
        'robocoliseum': robocoliseum})
    bridge = Bridge(); bridge.connect(); bridge.receive(request())
    backend = RobotBackend(config=config, run_dir=Path(directory.name)/'robot', bridge=bridge, kinematics=Kinematics())
    store = Store(Path(directory.name)/'store', dict(run_id='r', episode_id='ep', env_instance_id='env', env_generation=1))
    test.addCleanup(store.close); test.addCleanup(backend.close)
    cls, extra = harness_class(config)
    harness = cls(store, backend, config=config, **extra)
    backend.on_episode_end = harness._native_progress
    harness.start()
    return harness


def _serve(harness, future):
    """Fake native loop: answer every reply until ``future`` is done; returns the reply row counts."""
    bridge, rows = harness.robot.bridge, []
    deadline = time.monotonic() + 20
    while not future.done() and time.monotonic() < deadline:
        if bridge._pending is None:
            time.sleep(.005)
            continue
        wire = bridge.next_command()["result"]
        rows.append(len(wire["left_arm"]["values"]))
        bridge.mark_sent()
        bridge.receive(request())
    return rows


class DispatchAccountingTests(unittest.TestCase):
    def test_switch_off_selects_the_base_harness(self):
        config = Config.from_dict({'backend': {'environment': 'robocoliseum', 'robot_model_id': 'G2_omnipicker'},
                                   'robocoliseum': SWITCHES})
        self.assertEqual(harness_class(config), (Harness, {}))
        self.assertEqual(harness_class(Config()), (Harness, {}))

    def test_private_event_only(self):
        harness = _harness(self, **SWITCHES, dispatch_accounting=True)
        with ThreadPoolExecutor() as pool:
            future = pool.submit(harness.invoke, 'robot_action', dict(
                mode='direct', observation_id=harness.latest["observation_id"], command=command(3)),
                {'tool_call_id': 'move'}, role='actor')
            _serve(harness, future)
            data = future.result(timeout=5).data
        self.assertNotIn("dispatches", json.dumps(data["receipt"].get("action_budget", {})))
        events = harness.store.events(limit=10000)
        counters = [event["payload"] for event in events if event.get("type") == "dispatch.counters"]
        self.assertEqual(len(counters), 1)
        self.assertEqual((counters[0]["dispatches"], counters[0]["keepalive_dispatches"],
                          counters[0]["native_steps_used"]), (1, 0, 3))


class WorkbenchTests(unittest.TestCase):
    BASE = dict(SWITCHES, keepalive_hold_s=85, keepalive_notice=True, s2_manipulation_guidance=True)

    def test_explicit_off_values_equal_absent_switches(self):
        base = start_workbench(self, self.BASE, HANG)
        explicit = start_workbench(self, dict(self.BASE, inference_physics_note=False, dispatch_accounting=False), HANG)
        self.assertEqual(base[0]["prompt"], explicit[0]["prompt"])
        scrub = lambda text: re.sub(r"/\S*?/run/", "<run>/", text)  # noqa: E731  (per-test temporary run root)
        self.assertEqual(scrub(base[1]), scrub(explicit[1]))

    def test_physics_note_and_guidance_v3_reach_the_instructions(self):
        _, off = start_workbench(self, self.BASE, HANG)
        _, instructions = start_workbench(self, dict(self.BASE, inference_physics_note=True), HANG)
        paragraph = dispatch_budget.instructions(85)
        self.assertIn(dispatch_budget.physics_note(), instructions)
        self.assertNotIn(dispatch_budget.physics_note(), off)
        self.assertIn("(6) For hang and insert goals", instructions)
        self.assertIn(paragraph.split(" The simulator's native request")[0], instructions)


if __name__ == "__main__":
    unittest.main()
