"""Season II default-off switches: public step descriptions (forward_segments), the keepalive notice and the
keepalive hold's gripper source, and the manipulation guidance."""
from concurrent.futures import ThreadPoolExecutor
import re
import time
import unittest

from auriga.core.config import Config
from auriga.robot.backends.robocoliseum import dispatch_budget, s2_guidance
from auriga.robot.backends.robocoliseum.protocol import Bridge, formal_payload, public_segments
from robocoliseum_fixtures import start_workbench
from test_robocoliseum_hosted_protocol import request36
from test_robocoliseum_protocol import command, request

KEYCAP = "g2op_crsemb_keyboard_keycap_swap"
TRASH = "g2op_crsemb_open_short_trash_can_and_throw_garbage"
STEPS = ["either gripper picks up the keycap puller by its handle",
         "lowers the puller onto the numpad One keycap and pulls it straight off",
         "places the green One keycap onto the empty numpad socket and releases it"]


def with_segments(segments=STEPS):
    payload = request36()
    payload["params"]["segments"] = segments
    return payload


class ConfigDefaultsTests(unittest.TestCase):
    def test_every_new_switch_defaults_off(self):
        rc = Config().robocoliseum
        self.assertEqual((rc.forward_segments, rc.keepalive_notice, rc.keepalive_hold_gripper,
                          rc.s2_manipulation_guidance),
                         (False, False, "measured", False))
        with self.assertRaises(Exception):
            Config.from_dict({"backend": {"environment": "robocoliseum"},
                              "robocoliseum": {"keepalive_hold_gripper": "zero"}})


class SegmentsTests(unittest.TestCase):
    def test_public_segments_accepts_only_bounded_lists_of_text(self):
        self.assertEqual(public_segments(with_segments()), STEPS)
        self.assertEqual(public_segments(with_segments(["  a\n b "])), ["a b"])
        for bad in (None, [], "text", ["ok", ""], ["ok", 3], ["x" * 401], ["s"] * 17, {"a": 1}):
            self.assertIsNone(public_segments(with_segments(bad)), bad)
        self.assertIsNone(public_segments(request36()))
        self.assertIsNone(public_segments(None))

    def test_formal_payload_is_unchanged_by_segments(self):
        self.assertEqual(formal_payload(with_segments()), formal_payload(request36()))
        self.assertNotIn("segments", formal_payload(with_segments()))

    def test_bridge_keeps_valid_segments_only(self):
        for payload, expected in ((request36(), None), (with_segments(["", "x"]), None), (with_segments(), STEPS)):
            bridge = Bridge(); bridge.connect(); self.addCleanup(bridge.close)
            bridge.receive(payload)
            self.assertEqual(bridge.public_segments, expected)


class DispatchAndGuidanceTests(unittest.TestCase):
    def test_keepalive_notice_is_additive_and_off_by_default(self):
        base = dispatch_budget.instructions()
        self.assertEqual(dispatch_budget.instructions(0.), base)
        on = dispatch_budget.instructions(110.)
        self.assertIn("within about 110 s", on)
        self.assertIn("mode='direct'", on)
        self.assertTrue(on.startswith(base))

    def test_guidance_names_no_task_objects(self):
        text = s2_guidance.instructions()
        for forbidden in ("keycap", "keyboard", "trash", "paper", "puller", "benchmark_"):
            self.assertNotIn(forbidden, text)
        self.assertIn("preferences, not rules", text)


class KeepaliveGripperTests(unittest.TestCase):
    def bridge(self, mode):
        bridge = Bridge()
        bridge.keepalive_hold_s = .5
        bridge.keepalive_hold_gripper = mode
        bridge.connect()
        bridge.receive(request36())
        self.addCleanup(bridge.close)
        return bridge

    def run_actor_row_then_keepalive(self, bridge):
        sent = command()
        sent["left_effector"] = [[0.]]
        sent["right_effector"] = [[.3]]
        with ThreadPoolExecutor() as pool:
            result = pool.submit(bridge.step, sent, timeout_s=2)
            time.sleep(.05)
            bridge.next_command()
            bridge.mark_sent()
            bridge.receive(request36())  # measured grippers stay [-.5, -.5]
            result.result(timeout=1)
        wire = bridge.next_command()["result"]
        self.assertEqual(bridge.keepalive_rows, 0)
        return wire

    def test_measured_default_holds_the_measured_opening(self):
        wire = self.run_actor_row_then_keepalive(self.bridge("measured"))
        self.assertEqual((wire["left_effector"], wire["right_effector"]), ([[-.5]], [[-.5]]))

    def test_commanded_repeats_the_last_actor_gripper_values(self):
        wire = self.run_actor_row_then_keepalive(self.bridge("commanded"))
        self.assertEqual((wire["left_effector"], wire["right_effector"]), ([[0.]], [[.3]]))
        self.assertEqual(wire["left_arm"], {"kind": "JOINT_ABS", "values": [[0.] * 7]})

    def test_commanded_before_any_actor_row_falls_back_to_measured(self):
        wire = self.bridge("commanded").next_command()["result"]
        self.assertEqual(wire["right_effector"], [[-.5]])


class Season2WorkbenchTests(unittest.TestCase):
    """The benchmark Workbench start path, with an optional params.segments in the first native request."""

    def start(self, robocoliseum, task, segments=None):
        payload = request()
        if segments is not None:
            payload["params"]["segments"] = list(segments)
        return start_workbench(self, robocoliseum, task, payload=payload)

    def test_all_new_switches_off_keep_prompt_and_instructions_identical(self):
        common = {'chunk_dispatch': True, 'keepalive_hold_s': 85}
        base, base_instructions = self.start(common, KEYCAP)
        record, instructions = self.start(common, KEYCAP, segments=STEPS)
        self.assertEqual(record["prompt"], base["prompt"])
        scrub = lambda text: re.sub(r"/\S*?/run/", "<run>/", text)  # noqa: E731  (per-test temporary run root)
        self.assertEqual(scrub(instructions), scrub(base_instructions))
        self.assertNotIn("public_task_segments", record)
        self.assertNotIn("Manipulation preferences", instructions)
        self.assertNotIn("within about", instructions)

    def test_switches_on_reach_the_task_text_and_instructions(self):
        record, instructions = self.start({'forward_segments': True, 'chunk_dispatch': True, 'keepalive_hold_s': 85,
                                           'keepalive_notice': True, 's2_manipulation_guidance': True,
                                           'w34_profile': 'v4a'}, KEYCAP, segments=STEPS)
        prompt = record["prompt"]
        self.assertIn("Step descriptions sent by the simulator", prompt)
        self.assertIn("2. lowers the puller onto the numpad One keycap and pulls it straight off", prompt)
        self.assertEqual(record["public_task_segments"]["segments"], STEPS)
        self.assertIn("within about 85 s", instructions)
        self.assertIn("Manipulation preferences", instructions)

    def test_forward_segments_without_segments_records_not_delivered(self):
        record, _ = self.start({'forward_segments': True}, TRASH)
        self.assertFalse(record["public_task_segments"]["delivered"])
        self.assertNotIn("Step descriptions", record["prompt"])


if __name__ == "__main__":
    unittest.main()
