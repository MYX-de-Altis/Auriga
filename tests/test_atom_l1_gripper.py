"""wall_oss.atom_level_updates = gripper at gate atom_l1_v1: a call carries the motions of one step in order, each with
a declared end event per arm (left_arm_ends_on / right_arm_ends_on: close, open, none), and switches to the next one when
every arm declared close or open has made that transition on the policy's predicted rows.

CPU only: the gripper event detector, config validation, the published tool contract and text (every / suited, send /
omit), the request checks and budget, and the delegation loop with a fake policy bridge whose predicted gripper commands
are scripted. The 'fixed' text and loop are covered unchanged by test_atom_l1_gate / test_atom_l2l1 / test_atom_l1_use.
"""
import json
import re
import unittest

from auriga.core.config import Config, ConfigError
from auriga.cortex.context import atom_delegation_gate as gate
from auriga.cortex.context import delegation_gate
from auriga.runtime.policy import atom_levels, delegation, gripper_events
from auriga.runtime.policy.gripper_events import GripperTracker
from auriga.runtime.tools.definitions import public_definitions
from test_atom_levels import LevelPolicy
import test_policy_delegation
from test_policy_delegation import CameraRobot, DelegationFixture, FakeMonitor, temporary

L1 = dict(adapter="atom", gate="atom_l1_v1", instruction_levels="model_choice", replan_steps=24, monitor_every_chunks=3,
          call_budget_max_steps=144, monitor_base_url="http://monitor.invalid/v1", monitor_key_file="/nonexistent/key")
GRIP = dict(L1, atom_level_updates="gripper")
SUB = "Put the red apple into the basket."
GRASP = "Grasp the red apple on the table."
PLACE = "Place the red apple in the basket."
AWAY = "Move the empty gripper away from the basket."
PLACEHOLDER = re.compile(r"\{[a-z_0-9]+\}")


def rows(left, right=None):
    """Predicted rows with the given commanded grippers (right defaults to open)."""
    right = right if right is not None else [1.0] * len(left)
    return [dict(left_ee_pose=[0.3, 0.2, 0.9, 1, 0, 0, 0], right_ee_pose=[0.3, -0.2, 0.9, 1, 0, 0, 0],
                 left_ee_joint_state=[l], right_ee_joint_state=[r]) for l, r in zip(left, right)]


def closing(at, length=32, low=0.33):
    """Open until row ``at``, then a ramp of about 0.11 per row to ``low`` (the measured shape of a close)."""
    values = []
    for index in range(length):
        values.append(1.0 if index < at else max(low, 1.0 - 0.11 * (index - at + 1)))
    return values


def opening(at, length=32, low=0.33):
    """Closed at ``low`` until row ``at``, then a ramp of 0.15 per row to 1.0 (first row >= 0.9: ``at`` + 3)."""
    return [low if index < at else min(1.0, low + 0.15 * (index - at + 1)) for index in range(length)]


def open_then_close(open_at, close_at, length=32):
    """A closed gripper that opens from row ``open_at`` and closes again from row ``close_at``."""
    return opening(open_at, length)[:close_at] + closing(close_at, length)[close_at:]


def tracker(initial, left="none", right="none"):
    """A tracker at the start of motion 1 with the given declared end events."""
    value = GripperTracker(initial)
    value.begin(dict(left=left, right=right), 1)
    return value


def ends(left="none", right="none"):
    return dict(left_arm_ends_on=left, right_arm_ends_on=right)


class DetectorCheck(unittest.TestCase):
    def test_open_to_closed(self):
        track = tracker(dict(left=1.0, right=1.0), left="close")
        values = closing(10)   # 0.89, 0.78, 0.67 ... from row 10
        event = track.scan(rows(values), 24)
        self.assertEqual({key: event[key] for key in ("row", "arm", "gripper", "policy_step")},
                         dict(row=11, arm="left", gripper="closed", policy_step=11))
        self.assertEqual(event["events"], [dict(motion=1, arm="left", gripper="closed", policy_step=11)])
        self.assertEqual(values[11] <= gripper_events.CLOSED_AT_MOST < values[10], True)
        self.assertEqual(track.state["left"], "closed")
        # The offset is the policy step of row 0.
        self.assertEqual(tracker(dict(left=1.0), left="close").scan(rows(values), 24, 48)["policy_step"], 59)

    def test_closed_to_open(self):
        track = tracker(dict(left=0.0, right=1.0), left="open")
        event = track.scan(rows(opening(5)), 24)
        self.assertEqual((event["arm"], event["gripper"], event["row"]), ("left", "opened", 8))
        self.assertGreaterEqual(rows(opening(5))[event["row"]]["left_ee_joint_state"][0], gripper_events.OPEN_AT_LEAST)
        self.assertEqual(track.state["left"], "open")

    def test_jitter_does_not_fire(self):
        # One- and two-row dips below the threshold, and a long stay inside the hysteresis band (0.8, 0.9).
        for values in ([1.0] * 5 + [0.7] + [1.0] * 26, [1.0] * 5 + [0.75, 0.7] + [1.0] * 25,
                       [1.0] * 5 + [0.85] * 27, [0.99, 1.01] * 16):
            track = tracker(dict(left=1.0, right=1.0), left="close")
            self.assertIsNone(track.scan(rows(values), 24), values)
            self.assertEqual((track.state["left"], track.ignored), ("open", []))
        # Closed: brief rises above 0.9 or a stay at 0.85 do not open it.
        track = tracker(dict(left=0.3, right=1.0), left="open")
        self.assertIsNone(track.scan(rows([0.3] * 5 + [0.95, 0.95] + [0.3] * 5 + [0.85] * 20), 32))
        self.assertEqual(track.state["left"], "closed")

    def test_persistence_and_end_of_chunk(self):
        # Three rows needed inside the chunk; fewer only when the predicted chunk ends.
        track = tracker(dict(left=1.0, right=1.0), left="close")
        self.assertIsNone(track.scan(rows([1.0] * 10 + [0.7, 0.7] + [1.0] * 20), 24))
        track = tracker(dict(left=1.0, right=1.0), left="close")
        self.assertEqual(track.scan(rows([1.0] * 30 + [0.6, 0.5]), 32)["row"], 30)
        # An event starting after the executed rows is not reported.
        track = tracker(dict(left=1.0, right=1.0), left="close")
        self.assertIsNone(track.scan(rows(closing(26)), 24))
        self.assertEqual(track.state["left"], "open")

    def test_closed_at_start_grasp_ends_at_the_next_close(self):
        # Declared close, the gripper closed at the start: the preparatory opening is ignored, the closing after it fires.
        track = tracker(dict(left=0.0, right=1.0), left="close")
        event = track.scan(rows(open_then_close(2, 15)), 32)
        self.assertEqual((event["row"], event["gripper"]), (16, "closed"))
        self.assertEqual(track.ignored, [dict(motion=1, arm="left", gripper="opened", policy_step=5,
                                              reason="other_direction")])
        self.assertEqual(track.fired, event["events"])

    def test_opposite_direction_is_ignored_but_followed(self):
        track = tracker(dict(left=1.0, right=1.0), left="open")
        self.assertIsNone(track.scan(rows(closing(3)), 24))
        self.assertEqual(track.state["left"], "closed")
        self.assertEqual([(item["gripper"], item["reason"]) for item in track.ignored], [("closed", "other_direction")])
        event = track.scan(rows(opening(4)), 24, 24)
        self.assertEqual((event["arm"], event["gripper"], event["policy_step"]), ("left", "opened", 31))

    def test_arms_declared_none_never_fire(self):
        track = tracker(dict(left=1.0, right=1.0))
        self.assertIsNone(track.scan(rows(closing(3), closing(6)), 24))
        self.assertEqual(track.state, dict(left="closed", right="closed"))
        self.assertEqual([(item["arm"], item["reason"]) for item in track.ignored],
                         [("left", "arm_none"), ("right", "arm_none")])
        self.assertIsNone(track.scan(rows(opening(1), opening(1)), 24))
        self.assertEqual((len(track.ignored), track.fired), (4, []))

    def test_two_arms_end_at_the_second_event(self):
        track = tracker(dict(left=1.0, right=1.0), left="close", right="close")
        event = track.scan(rows(closing(3), closing(10)), 24)
        self.assertEqual((event["row"], event["arm"]), (11, "right"))
        self.assertEqual([(item["arm"], item["policy_step"]) for item in event["events"]], [("left", 4), ("right", 11)])
        # Across chunks: the left arm's event in the first chunk is kept, the right arm's in the second ends the motion.
        track = tracker(dict(left=1.0, right=1.0), left="close", right="close")
        self.assertIsNone(track.scan(rows(closing(3)), 24))
        event = track.scan(rows([0.33] * 32, closing(5)), 24, 24)
        self.assertEqual((event["row"], event["policy_step"], len(event["events"])), (6, 30, 2))
        # A further change of an arm whose event has fired does not end the motion.
        track = tracker(dict(left=1.0, right=1.0), left="close", right="close")
        self.assertIsNone(track.scan(rows(closing(3)[:12] + opening(12)[12:]), 24))
        self.assertEqual([item["reason"] for item in track.ignored], ["after_arm_event"])

    def test_begin_resets_the_required_events(self):
        track = tracker(dict(left=1.0, right=1.0), left="close", right="close")
        self.assertIsNone(track.scan(rows(closing(3)), 24))
        track.begin(dict(left="open", right="none"), 2)
        self.assertEqual((track.events, track.motion, len(track.fired)), ([], 2, 1))
        event = track.scan(rows(opening(0)), 24, 24)
        self.assertEqual((event["arm"], event["gripper"], event["events"][0]["motion"]), ("left", "opened", 2))

    def test_follow_lists_transitions_as_ignored(self):
        track = tracker(dict(left=1.0, right=1.0), left="close")
        event = track.scan(rows(closing(3), closing(4)), 24)
        self.assertEqual(event["row"], 4)
        track.follow(rows(closing(3), closing(4)), 5, 8)
        self.assertEqual((track.state["right"], [item["reason"] for item in track.ignored]), ("closed", ["arm_none"]))

    def test_initial_state(self):
        self.assertEqual(gripper_events.classify(1.0), "open")
        self.assertEqual(gripper_events.classify(0.0), "closed")
        self.assertEqual(gripper_events.classify(0.86), "open")
        self.assertIsNone(gripper_events.classify(None))
        # Unknown at the start: the first predicted row sets the state silently.
        track = tracker({}, left="close")
        self.assertIsNone(track.scan(rows([0.3] * 32), 24))
        self.assertEqual((track.state["left"], track.ignored), ("closed", []))
        track = tracker({}, left="close")
        self.assertEqual(track.scan(rows(closing(6)), 24)["gripper"], "closed")


class ConfigCheck(unittest.TestCase):
    def test_gripper_needs_atom_l1(self):
        settings = Config.from_dict(dict(wall_oss=GRIP)).wall_oss
        self.assertEqual((settings.atom_level_updates, settings.atom_l1_event_settle_steps), ("gripper", 2))
        Config.from_dict(dict(wall_oss=dict(GRIP, atom_l1_use="suited", atom_global_task="omit", atom_memory="episode",
                                            atom_l1_event_settle_steps=0)))
        levels = dict(adapter="atom", gate="atom_levels_v1", instruction_levels="model_choice")
        for bad in (dict(levels, atom_level_updates="gripper"),
                    dict(adapter="atom", gate="atom_l3l2_v1", instruction_levels="l3_l2", atom_level_updates="gripper"),
                    dict(adapter="atom", gate="pickplace_v9", atom_level_updates="gripper"),
                    dict(atom_level_updates="gripper")):
            with self.subTest(bad=bad), self.assertRaisesRegex(
                    ConfigError, "wall_oss_atom_level_updates_gripper_requires_adapter_atom_and_gate_atom_l1_v1"):
                Config.from_dict(dict(wall_oss=bad))
        with self.assertRaisesRegex(ConfigError, "wall_oss_atom_level_updates_requires_gate_atom_levels_v1"):
            Config.from_dict(dict(wall_oss=dict(L1, atom_level_updates="supervisor")))
        Config.from_dict(dict(wall_oss=dict(levels, atom_level_updates="supervisor")))
        for value in (-1, 24):
            with self.assertRaises((ConfigError, ValueError)):
                Config.from_dict(dict(wall_oss=dict(GRIP, atom_l1_event_settle_steps=value)))


def config(**wall_oss):
    return Config.from_dict(dict(features=dict(wall_oss=True), wall_oss=dict(GRIP, server_url="ws://h:1", **wall_oss)))


def rendered(cfg):
    settings = cfg.wall_oss
    monitor = (delegation_gate.monitor_steps(settings), settings.monitor_takeover_consecutive,
               settings.call_budget_fraction)
    item = {entry["name"]: entry for entry in public_definitions(
        wall_oss_gate=settings.gate, wall_oss_call_budget=delegation_gate.published_budget(settings),
        wall_oss_monitor=monitor, wall_oss_atom=delegation_gate.atom_settings(settings))}["robot_policy_delegate"]
    return item, delegation_gate.developer_instructions(cfg)


class TextCheck(unittest.TestCase):
    def test_contract(self):
        item, developer = rendered(config(atom_memory="episode"))
        schema = item["inputSchema"]
        self.assertEqual(schema["required"], ["observation_id", "sub_task", "left_arm_ends_on", "right_arm_ends_on"])
        for name in ("left_arm_ends_on", "right_arm_ends_on"):
            self.assertEqual(schema["properties"][name]["enum"], ["close", "open", "none"])
            self.assertTrue(schema["properties"][name]["description"].startswith("Required. The gripper change"))
        self.assertEqual(tuple(gate.ENDS_ON), atom_levels.END_EVENTS)
        nxt = schema["properties"]["next_motions"]
        self.assertEqual((nxt["type"], nxt["maxItems"], nxt["items"]["minProperties"],
                          nxt["items"]["additionalProperties"], nxt["items"]["required"]),
                         ("array", 3, 3, False, ["left_arm_ends_on", "right_arm_ends_on"]))
        self.assertEqual(sorted(nxt["items"]["properties"]), ["left_arm_ends_on", "left_arm_motion", "right_arm_ends_on",
                                                              "right_arm_motion"])
        self.assertEqual(nxt["items"]["properties"]["right_arm_ends_on"]["enum"], ["close", "open", "none"])
        self.assertTrue(nxt["description"].startswith("Optional. Up to three motions of the same step"))
        self.assertIn("first motion", schema["properties"]["left_arm_motion"]["description"])
        self.assertEqual(schema["examples"], gate.EXAMPLES_L1_GRIPPER)
        text = item["description"]
        for phrase in ("for the arm motions of one step, in order", "the motions of one step per call",
                       "next_motions lists up to three following ones",
                       "the gripper change that ends that arm's part of it (left_arm_ends_on / right_arm_ends_on)",
                       "close for a motion that ends with the gripper closing on an object",
                       "open for a motion that ends with the gripper releasing",
                       "none for a motion without a gripper change, such as pushing, pressing, moving or holding",
                       "the approach and the closing are one grasp motion (close)",
                       "the carry and the release are one placing motion (open)",
                       "what follows a release is a separate motion",
                       "Only a change into the stated state counts",
                       "has to open and then close again",
                       "A motion ends when every arm stated close or open has made its change",
                       "the run then switches to the next motion without returning to you",
                       "A motion whose arms are all none is ended by the supervisor's check",
                       "Give the motions of a step as one list by default",
                       "does not depend on what the camera shows after the previous one",
                       "give a single motion when the next motion depends on the observed outcome of this one",
                       "stop_reason motions_done", "The step limit applies per motion", "(and at most 144 steps)",
                       "Keep still"):
            self.assertIn(phrase, text)
        for phrase in ("One call is one motion per arm", "for one arm motion", "one motion per call",
                       "can only be the last", "repeat the text of the arm"):
            self.assertNotIn(phrase, text)
        for phrase in ("the motions of one step per call", "next_motions", "(motions_done)",
                       "(at most 144 steps per motion)", "(left_arm_ends_on / right_arm_ends_on)",
                       "Only a change into the stated state counts", "as one list by default",
                       "A motion whose arms are all none is ended by the supervisor's check"):
            self.assertIn(phrase, developer)
        for phrase in ("one motion per call", "can only be the last"):
            self.assertNotIn(phrase, developer)

    def test_every_suited_send_omit_render_fully(self):
        texts = {}
        for use in ("every", "suited"):
            for global_task in ("send", "omit"):
                for memory in ("episode", "delegation"):
                    item, developer = rendered(config(atom_l1_use=use, atom_global_task=global_task, atom_memory=memory))
                    blob = item["description"] + developer + json.dumps(item["inputSchema"])
                    with self.subTest(use=use, global_task=global_task, memory=memory):
                        self.assertIsNone(PLACEHOLDER.search(blob), PLACEHOLDER.search(blob))
                        self.assertIn("next_motions", item["description"])
                        self.assertIn("motions_done", developer)
                        if global_task == "omit":
                            self.assertNotIn("all three levels", item["description"] + developer)
                    texts[(use, global_task, memory)] = (item["description"], developer)
        # suited differs from every only in the use paragraph and the developer text's use sentences.
        every, suited = texts[("every", "send", "episode")], texts[("suited", "send", "episode")]
        self.assertEqual(suited[0], every[0].replace(gate._render(gate.USE_L1_GRIPPER, 144, 24, 1, 0.8),
                                                     gate._render(gate.USE_L1_SUITED_GRIPPER, 144, 24, 1, 0.8)))
        self.assertIn("where the policy is suited, the suited motions of one step per call", suited[1])
        # The end-event and list-default sentences are the same for every and suited.
        for part in (gate.MOTION_LIST, gate._LIST_DEFAULT):
            self.assertIn(part.strip(), suited[0])
            self.assertIn(part.strip(), every[0])
        self.assertIn(gate._LIST_DEFAULT, suited[1])
        self.assertIn(gate._LIST_DEFAULT, every[1])

    def test_shared_sentences_unchanged(self):
        text = gate.tool_description_l1(144, 24, 1, 0.8, "episode", updates="gripper")
        v9 = delegation_gate.pickplace_v9(144, 24, 1, 0.8)
        for part in (gate.TASK_RULE.strip(), gate._render(gate.STOPPING, 144, 24, 1, 0.8)):
            self.assertIn(part, v9)
            self.assertIn(part, text)
        self.assertIn(gate._POLICY_L1_BODY, text)
        self.assertIn(gate.MEMORY["episode"], text)

    def test_no_benchmark_nouns(self):
        item, developer = rendered(config(atom_memory="episode"))
        # The suited paragraph is the approved 753d795 wording with only the call-format words changed.
        blob = " ".join((item["description"], developer, json.dumps(item["inputSchema"])))
        for noun in test_policy_delegation.PickPlaceV9Check.NOUNS:
            self.assertIsNone(re.search(rf"\b{noun}(e?s)?\b", blob, re.I), noun)
        for name in ("RoboDojo", "max_policy_steps", "instruction_levels", "atom_level_updates", "0.8", "0.9"):
            self.assertNotIn(name, blob)

    def test_fixed_text_is_unchanged(self):
        for use in ("every", "suited"):
            for global_task in ("send", "omit"):
                fixed = gate.tool_description_l1(144, 24, 1, 0.8, "episode", global_task, use)
                self.assertEqual(gate.tool_description_l1(144, 24, 1, 0.8, "episode", global_task, use, "fixed"), fixed)
                self.assertNotIn("next_motions", fixed)
                self.assertEqual(gate.developer_text_l1(144, 24, 1, 0.8, "episode", global_task, use, "fixed"),
                                 gate.developer_text_l1(144, 24, 1, 0.8, "episode", global_task, use))
        item, _ = rendered(Config.from_dict(dict(features=dict(wall_oss=True), wall_oss=dict(L1, server_url="ws://h:1"))))
        self.assertNotIn("next_motions", item["inputSchema"]["properties"])
        self.assertNotIn("left_arm_ends_on", item["inputSchema"]["properties"])
        self.assertEqual(item["inputSchema"]["required"], ["observation_id", "sub_task"])
        self.assertNotIn("ends_on", item["description"])
        self.assertEqual(delegation_gate.field_help("atom_l1_v1"), gate.FIELD_HELP_L1)
        self.assertEqual(delegation_gate.examples("atom_l1_v1"), gate.EXAMPLES_L1)
        with self.assertRaisesRegex(ValueError, "unsupported_atom_level_updates_at_atom_l1_v1"):
            gate.tool_description_l1(updates="supervisor")


class RequestCheck(unittest.TestCase):
    def test_next_motions_validation_and_budget(self):
        settings = Config.from_dict(dict(wall_oss=GRIP)).wall_oss
        base = dict(observation_id="o", sub_task=SUB, left_arm_motion=GRASP, **ends("close"))
        place = dict(left_arm_motion=PLACE, **ends("open"))
        request = delegation._request(dict(base, next_motions=[place, dict(left_arm_motion=AWAY, right_arm_motion="Keep still",
                                                                           **ends())]), settings, 1000)
        self.assertEqual(request["next_motions"], [dict(left_arm_motion=PLACE, right_arm_motion=None, **ends("open")),
                                                   dict(left_arm_motion=AWAY, right_arm_motion="Keep still", **ends())])
        self.assertEqual((request["left_arm_ends_on"], request["right_arm_ends_on"]), ("close", "none"))
        self.assertEqual(request["max_policy_steps"], 3 * 144)
        self.assertEqual(delegation._request(dict(base), settings, 1000)["next_motions"], [])
        self.assertEqual(delegation._request(dict(base), settings, 1000)["max_policy_steps"], 144)
        # Capped by the same share of the remaining native budget.
        self.assertEqual(delegation._request(dict(base, next_motions=[place] * 3), settings, 300)["max_policy_steps"], 240)
        for bad, pattern in ((place, "expected a list"),
                             ([place] * 4, "at most 3"),
                             ([ends()], "give left_arm_motion and/or right_arm_motion"),
                             ([dict(place, sub_task=SUB)], "expected an object"),
                             (["Place it."], "expected an object"),
                             ([dict(place, left_arm_motion="  ")], "empty after trimming"),
                             ([dict(right_arm_motion="x" * 301, **ends())], "at most 300 characters"),
                             ([dict(left_arm_motion=PLACE)], "invalid_left_arm_ends_on: required"),
                             ([dict(left_arm_motion=PLACE, left_arm_ends_on="open")], "invalid_right_arm_ends_on: required"),
                             ([dict(place, left_arm_ends_on="opened")], "invalid_left_arm_ends_on: required, one of"),
                             ([dict(place, right_arm_ends_on="close")], "invalid_right_arm_ends_on: an arm that keeps still"),
                             ([dict(left_arm_motion=PLACE, right_arm_motion="keep still.", **ends("open", "open"))],
                              "invalid_right_arm_ends_on: an arm that keeps still")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid_next_motions.*" + pattern):
                delegation._request(dict(base, next_motions=bad), settings, 1000)
        # The first motion's declared end events: required, close / open / none, none for an arm that keeps still.
        first = dict(observation_id="o", sub_task=SUB, left_arm_motion=GRASP)
        for bad, pattern in ((first, "invalid_left_arm_ends_on: required"),
                             (dict(first, left_arm_ends_on="close"), "invalid_right_arm_ends_on: required"),
                             (dict(first, **ends("grasp")), "invalid_left_arm_ends_on: required, one of"),
                             (dict(first, **ends(None, "none")), "invalid_left_arm_ends_on: required"),
                             (dict(first, **ends("close", "close")), "invalid_right_arm_ends_on: an arm that keeps still"),
                             (dict(first, right_arm_motion="Keep still", **ends("close", "open")),
                              "invalid_right_arm_ends_on: an arm that keeps still")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "^" + pattern):
                delegation._request(bad, settings, 1000)
        self.assertEqual(delegation._request(dict(first, right_arm_motion=PLACE, **ends("close", "open")), settings,
                                             1000)["right_arm_ends_on"], "open")
        fixed = Config.from_dict(dict(wall_oss=L1)).wall_oss
        with self.assertRaisesRegex(ValueError, "next_motions_unavailable"):
            delegation._request(dict(first, next_motions=[place]), fixed, 1000)
        with self.assertRaisesRegex(ValueError, "arm_ends_on_unavailable_at_this_setting"):
            delegation._request(dict(first, left_arm_ends_on="close"), fixed, 1000)
        request = delegation._request(dict(first), fixed, 1000)
        for name in ("next_motions", "left_arm_ends_on", "right_arm_ends_on"):
            self.assertNotIn(name, request)

    def test_normalised_items(self):
        self.assertEqual(atom_levels.item_ends(dict(left_arm_motion=PLACE, **ends("open"))), dict(left="open", right="none"))
        self.assertEqual(atom_levels.normalize_ends(dict(right_arm_motion=AWAY, **ends("none", "none"))), ends())

    def test_item_atom(self):
        self.assertEqual(atom_levels.item_atom(dict(left_arm_motion=PLACE, right_arm_motion="keep still.")),
                         dict(left=PLACE, right=None))
        self.assertEqual(atom_levels.item_atom(dict(right_arm_motion=AWAY)), dict(left=None, right=AWAY))


class GripperPolicy(LevelPolicy):
    """Returns 32 predicted rows per inference with scripted commanded grippers: script[i] = (left, right) lists."""

    def __init__(self, script):
        super().__init__()
        self.script = list(script)

    def infer(self, capture_paths, instruction, task_instruction=None, task_levels=None):
        result = super().infer(capture_paths, instruction, task_instruction, task_levels)
        index = len(self.calls) - 1
        if index < len(self.script):
            left, right = self.script[index]
        else:  # after the script each gripper holds its last commanded value
            last = self.script[-1] if self.script else ([1.0], [1.0])
            left, right = [last[0][-1]] * 32, [last[1][-1]] * 32
        result["actions"] = rows(left, right)
        return result


class GripperRobot(CameraRobot):
    """CameraRobot whose observation reports the commanded left gripper (robot_state goal_normalized)."""
    left_goal = 0.0

    def observe(self):
        value = super().observe()
        value["robot_state"]["arms"]["left"]["gripper"] = dict(goal_normalized=self.left_goal,
                                                               goal_source_kind="command")
        return value


class LoopCheck(DelegationFixture):
    def call_policy(self, script, monitor=None, robot_class=CameraRobot, wall_oss=None, call="g1", **args):
        policy = GripperPolicy(script)
        harness, robot = self.harness(temporary(self), policy, wall_oss=dict(GRIP, **(wall_oss or {})),
                                      robot_class=robot_class)
        from auriga.runtime.tools.builtins import create_registry
        harness.tool_registry = create_registry((), runtime=harness)
        harness.delegate_monitor = monitor or FakeMonitor([])
        response = self.delegate(harness, call=call, **args)
        return harness, policy, robot, response

    def events(self, harness, kind):
        return [event["payload"] for event in harness.store.events(limit=2000) if event["type"] == kind]

    def test_event_cuts_the_chunk_and_starts_the_next_motion(self):
        harness, policy, robot, response = self.call_policy([(closing(10), [1.0] * 32)], sub_task=SUB, left_arm_motion=GRASP,
                                                    next_motions=[dict(left_arm_motion=PLACE, **ends("open"))], **ends("close"))
        self.assertTrue(response.success, response.data)
        receipt = response.data["receipt"]
        # Event at row 11 (first of three rows <= 0.8), settle 2: rows 0..13 executed, then the next motion.
        self.assertEqual(len(robot.received[0]["actions"]), 14)
        self.assertEqual(receipt["atom_updates"][0], dict(
            policy_steps=14, atom_key=1, atom_task="Left arm: Place the red apple in the basket; right arm: Keep still.",
            motion=2, trigger="gripper_event", arm="left", gripper="closed", event_policy_step=11,
            arm_events=[dict(arm="left", gripper="closed", policy_step=11)]))
        self.assertEqual(receipt["motion_ends"], [dict(left="close", right="none"), dict(left="open", right="none")])
        self.assertEqual(receipt["end_events"], [dict(motion=1, arm="left", gripper="closed", policy_step=11)])
        self.assertEqual(receipt["ignored_gripper_events"], [])
        request = harness.store.read("policy_delegation_request", receipt["delegation_id"])
        self.assertEqual(request["policy_task_levels"]["motion_ends"], receipt["motion_ends"])
        native = harness.actor_presentation.present_text(harness.latest["task_instruction"]).strip()
        first = dict(global_task=native, sub_task=SUB, atom=dict(left=GRASP, right=None))
        self.assertEqual(policy.levels[0], first)
        self.assertEqual(policy.levels[1], dict(first, atom=dict(left=PLACE, right=None), atom_key=1))
        self.assertEqual((receipt["motions_given"], receipt["motion_reached"]), (2, 2))
        self.assertEqual(receipt["max_policy_steps"], 288)
        # No supervisor check right after the switch; the next one judges the new motion.
        contexts = [call[0]["instruction"] for call in harness.delegate_monitor.calls]
        self.assertTrue(contexts[0].startswith("Arm motions: Left arm: Place the red apple in the basket"))
        self.assertEqual(len(contexts), (receipt["policy_steps_used"] - 14) // 24)
        events = self.events(harness, "policy_delegation.atom_update")
        self.assertEqual([(e["applied"], e["trigger"], e["atom_key"]) for e in events], [(True, "gripper_event", 1)])

    def test_three_motions_then_motions_done(self):
        script = [(closing(5), [1.0] * 32), (opening(3), [1.0] * 32), (closing(8), [1.0] * 32)]
        harness, policy, robot, response = self.call_policy(script, sub_task=SUB, left_arm_motion=GRASP, **ends("close"),
                                                    next_motions=[dict(left_arm_motion=PLACE, **ends("open")),
                                                                  dict(left_arm_motion=GRASP, **ends("close"))])
        receipt = response.data["receipt"]
        self.assertEqual((receipt["status"], receipt["stop_reason"]), ("finished", "motions_done"))
        self.assertIn("left gripper closed", receipt["stop_detail"])
        self.assertIn("(3 of 3)", receipt["stop_detail"])
        self.assertEqual([update["atom_key"] for update in receipt["atom_updates"]], [1, 2])
        self.assertEqual([update["gripper"] for update in receipt["atom_updates"]], ["closed", "opened"])
        self.assertEqual([levels.get("atom_key") for levels in policy.levels], [None, 1, 2])
        self.assertEqual([len(action["actions"]) for action in robot.received], [9, 9, 12])
        self.assertEqual([update["event_policy_step"] for update in receipt["atom_updates"]], [6, 15])
        self.assertIn("at policy step 27 ", receipt["stop_detail"])
        self.assertEqual(receipt["policy_steps_used"], 30)
        self.assertEqual((receipt["motions_given"], receipt["motion_reached"]), (3, 3))
        summary = harness.store.read_state("runtime", "policy_delegation")
        self.assertEqual(summary["stop_reasons"], {"motions_done": 1})
        self.assertEqual(summary["motion_advances"], dict(gripper_event=2, supervisor_done=0))
        self.assertEqual(summary["calls"][0]["motions"], dict(given=3, reached=3, gripper_event=2, supervisor_done=0,
                                                              end_events=3, ignored_events=0))
        self.assertEqual([(item["motion"], item["gripper"]) for item in receipt["end_events"]],
                         [(1, "closed"), (2, "opened"), (3, "closed")])
        finished = self.events(harness, "policy_delegation.finished")[-1]
        self.assertEqual(finished["gate_log"]["motions"]["gripper_event"], 2)
        self.assertEqual([i.get("gripper_event", {}).get("row") for i in finished["inferences"]], [6, 6, 9])

    def test_single_motion_ends_with_motions_done(self):
        harness, policy, robot, response = self.call_policy([(closing(10), [1.0] * 32)], sub_task=SUB, left_arm_motion=GRASP,
                                                    **ends("close"))
        receipt = response.data["receipt"]
        self.assertEqual((receipt["stop_reason"], receipt["policy_steps_used"], receipt["atom_updates"]),
                         ("motions_done", 14, []))

    def test_unnamed_arm_and_still_arm_do_not_fire(self):
        # The right arm closes while it keeps still: no event; the left motion runs on.
        harness, policy, robot, response = self.call_policy([([1.0] * 32, closing(2))], FakeMonitor(["normal", "done"]),
                                                    sub_task=SUB, left_arm_motion=GRASP, right_arm_motion="Keep still",
                                                    **ends("close"))
        receipt = response.data["receipt"]
        self.assertEqual((receipt["stop_reason"], receipt["atom_updates"]), ("monitor_done", []))
        self.assertEqual(len(robot.received[0]["actions"]), 24)
        self.assertEqual(receipt["ignored_gripper_events"], [dict(motion=1, arm="right", gripper="closed", policy_step=3,
                                                                  reason="arm_none")])
        finished = self.events(harness, "policy_delegation.finished")[-1]
        self.assertEqual(finished["gate_log"]["motions"]["ignored_events"], 1)

    def test_supervisor_done_advances_then_ends(self):
        monitor = FakeMonitor(["done", "normal", "done"])
        harness, policy, robot, response = self.call_policy([], monitor, sub_task=SUB, left_arm_motion=AWAY, **ends(),
                                                    next_motions=[dict(right_arm_motion=GRASP, **ends("none", "close"))])
        receipt = response.data["receipt"]
        self.assertEqual((receipt["status"], receipt["stop_reason"]), ("finished", "monitor_done"))
        self.assertEqual(receipt["atom_updates"], [dict(
            policy_steps=24, atom_key=1, atom_task="Left arm: Keep still; right arm: Grasp the red apple on the table.",
            motion=2, trigger="supervisor_done", supervisor_reason="scripted done")])
        contexts = [call[0]["instruction"] for call in monitor.calls]
        self.assertTrue(contexts[0].startswith("Arm motions: Left arm: Move the empty gripper away"))
        self.assertTrue(contexts[1].startswith("Arm motions: Left arm: Keep still; right arm: Grasp the red apple"))
        self.assertEqual(receipt["policy_steps_used"], 72)
        self.assertEqual((receipt["motions_given"], receipt["motion_reached"]), (2, 2))
        self.assertEqual(harness.store.read_state("runtime", "policy_delegation")["motion_advances"],
                         dict(gripper_event=0, supervisor_done=1))

    def test_takeover_ends_the_call(self):
        harness, policy, robot, response = self.call_policy([], FakeMonitor(["takeover"]), sub_task=SUB, left_arm_motion=GRASP,
                                                    next_motions=[dict(left_arm_motion=PLACE, **ends("open"))],
                                                    **ends("close"))
        receipt = response.data["receipt"]
        self.assertEqual((receipt["stop_reason"], receipt["atom_updates"], receipt["motion_reached"]),
                         ("monitor_takeover", [], 1))

    def test_initial_state_from_the_observation(self):
        # The observation reports the left gripper closed (0.0); the policy opens it at once: an 'opened' event at row 0.
        harness, policy, robot, response = self.call_policy([(opening(0, low=0.9), [1.0] * 32)], robot_class=GripperRobot,
                                                    sub_task=SUB, left_arm_motion=PLACE, **ends("open"))
        receipt = response.data["receipt"]
        self.assertEqual((receipt["stop_reason"], receipt["policy_steps_used"]), ("motions_done", 3))
        self.assertIn("left gripper opened at policy step 0", receipt["stop_detail"])
        self.assertEqual(delegation._initial_grippers(harness), dict(left=0.0, right=None))
        # Without the observation value the first row sets the state: no event.
        harness, policy, robot, response = self.call_policy([(opening(0, low=0.9), [1.0] * 32)], FakeMonitor(["done"]),
                                                    sub_task=SUB, left_arm_motion=PLACE, **ends("open"))
        self.assertEqual(response.data["receipt"]["stop_reason"], "monitor_done")

    def test_settle_option(self):
        harness, policy, robot, response = self.call_policy([(closing(10), [1.0] * 32)], wall_oss=dict(atom_l1_event_settle_steps=0),
                                                    sub_task=SUB, left_arm_motion=GRASP, **ends("close"))
        self.assertEqual(len(robot.received[0]["actions"]), 12)

    def test_closed_at_start_grasp_ends_at_the_close_after_the_opening(self):
        # The observation reports the left gripper closed; the policy opens it to prepare the grasp (ignored: the grasp
        # is declared close), then closes it (row 16): the motion ends there and the placing motion starts.
        harness, policy, robot, response = self.call_policy([(open_then_close(2, 15), [1.0] * 32), (opening(4), [1.0] * 32)],
                                                    robot_class=GripperRobot, sub_task=SUB, left_arm_motion=GRASP,
                                                    next_motions=[dict(left_arm_motion=PLACE, **ends("open"))],
                                                    **ends("close"))
        receipt = response.data["receipt"]
        self.assertEqual([len(action["actions"]) for action in robot.received], [19, 10])
        self.assertEqual((receipt["atom_updates"][0]["gripper"], receipt["atom_updates"][0]["event_policy_step"]),
                         ("closed", 16))
        self.assertEqual(receipt["ignored_gripper_events"], [dict(motion=1, arm="left", gripper="opened", policy_step=5,
                                                                  reason="other_direction")])
        self.assertEqual((receipt["stop_reason"], receipt["stop_detail"]),
                         ("motions_done", "left gripper opened at policy step 26 in the last motion (2 of 2)"))

    def test_opposite_direction_does_not_end_the_motion(self):
        # Declared open; the gripper closes first (ignored, state followed), then opens in the next chunk.
        harness, policy, robot, response = self.call_policy([(closing(3), [1.0] * 32), (opening(4), [1.0] * 32)],
                                                    sub_task=SUB, left_arm_motion=PLACE, **ends("open"))
        receipt = response.data["receipt"]
        self.assertEqual((receipt["stop_reason"], receipt["policy_steps_used"]), ("motions_done", 34))
        self.assertIn("left gripper opened at policy step 31 ", receipt["stop_detail"])
        self.assertEqual([(item["gripper"], item["reason"]) for item in receipt["ignored_gripper_events"]],
                         [("closed", "other_direction")])

    def test_none_motion_is_not_ended_by_gripper_changes(self):
        script = [(closing(3), closing(6)), (opening(2), opening(5))]
        harness, policy, robot, response = self.call_policy(script, FakeMonitor(["normal", "normal", "done"]), sub_task=SUB,
                                                    left_arm_motion=AWAY, right_arm_motion="Hold the red apple steady.",
                                                    **ends())
        receipt = response.data["receipt"]
        self.assertEqual((receipt["stop_reason"], receipt["policy_steps_used"], receipt["end_events"]),
                         ("monitor_done", 72, []))
        self.assertEqual([len(action["actions"]) for action in robot.received], [24, 24, 24])
        self.assertEqual([(item["arm"], item["gripper"], item["reason"]) for item in receipt["ignored_gripper_events"]],
                         [("left", "closed", "arm_none"), ("right", "closed", "arm_none"),
                          ("left", "opened", "arm_none"), ("right", "opened", "arm_none")])
        finished = self.events(harness, "policy_delegation.finished")[-1]
        self.assertEqual(finished["gate_log"]["motions"]["ignored_events"], 4)
        # A none motion that is not the last advances on the supervisor's done.
        harness, policy, robot, response = self.call_policy(script, FakeMonitor(["done", "done"]), sub_task=SUB,
                                                    left_arm_motion=AWAY, **ends(),
                                                    next_motions=[dict(right_arm_motion=GRASP, **ends("none", "close"))])
        receipt = response.data["receipt"]
        self.assertEqual([update["trigger"] for update in receipt["atom_updates"]], ["supervisor_done"])

    def test_two_arms_close_end_at_the_second_event(self):
        both = dict(left_arm_motion=GRASP, right_arm_motion="Grasp the green pear on the table.")
        harness, policy, robot, response = self.call_policy(
            [(closing(3), closing(10)), ([0.33] * 32, [0.33] * 32)], FakeMonitor(["done"]), sub_task=SUB, **both,
            **ends("close", "close"),
            next_motions=[dict(left_arm_motion=PLACE, right_arm_motion="Place the green pear in the basket.",
                               **ends("open", "open"))])
        receipt = response.data["receipt"]
        # Left closes at row 4 and keeps executing under the grasp text; right closes at row 11: cut at 11 + 2 + 1 rows.
        self.assertEqual(len(robot.received[0]["actions"]), 14)
        update = receipt["atom_updates"][0]
        self.assertEqual((update["arm"], update["event_policy_step"], update["policy_steps"]), ("right", 11, 14))
        self.assertEqual(update["arm_events"], [dict(arm="left", gripper="closed", policy_step=4),
                                                dict(arm="right", gripper="closed", policy_step=11)])
        self.assertEqual(policy.levels[1]["atom"]["right"], "Place the green pear in the basket.")
        # Across chunks: the left arm closes in the first chunk, the right in the second.
        harness, policy, robot, response = self.call_policy(
            [(closing(3), [1.0] * 32), ([0.33] * 32, closing(5))], sub_task=SUB, **both, **ends("close", "close"))
        receipt = response.data["receipt"]
        self.assertEqual([len(action["actions"]) for action in robot.received], [24, 9])
        self.assertEqual((receipt["stop_reason"], receipt["stop_detail"]), (
            "motions_done", "left gripper closed at policy step 4, right gripper closed at policy step 30 in the last "
                            "motion (1 of 1)"))

    def test_mixed_close_and_none(self):
        # Right declared none closes first (ignored); the left close ends the motion.
        harness, policy, robot, response = self.call_policy(
            [(closing(12), closing(2))], sub_task=SUB, left_arm_motion=GRASP,
            right_arm_motion="Hold the green pear steady.", **ends("close", "none"))
        receipt = response.data["receipt"]
        self.assertEqual((receipt["stop_reason"], receipt["policy_steps_used"]), ("motions_done", 16))
        self.assertEqual([(item["arm"], item["policy_step"]) for item in receipt["end_events"]], [("left", 13)])
        self.assertEqual([(item["arm"], item["reason"]) for item in receipt["ignored_gripper_events"]],
                         [("right", "arm_none")])

    def test_admission_rejects_missing_end_events(self):
        with self.assertRaisesRegex(ValueError, "ends_on|invalid_tool_arguments"):
            self.call_policy([], sub_task=SUB, left_arm_motion=GRASP)
        with self.assertRaisesRegex(ValueError, "ends_on|invalid_tool_arguments"):
            self.call_policy([], sub_task=SUB, left_arm_motion=GRASP, **ends("closed"))
        with self.assertRaisesRegex(ValueError, "ends_on|invalid_tool_arguments"):
            self.call_policy([], sub_task=SUB, left_arm_motion=GRASP, **ends("close"),
                             next_motions=[dict(left_arm_motion=PLACE)])

    def test_schema_rejects_next_motions_in_fixed_mode(self):
        policy = GripperPolicy([])
        harness, robot = self.harness(temporary(self), policy, wall_oss=dict(L1), robot_class=CameraRobot)
        from auriga.runtime.tools.builtins import create_registry
        harness.tool_registry = create_registry((), runtime=harness)
        harness.delegate_monitor = FakeMonitor(["done"])
        with self.assertRaisesRegex(ValueError, "next_motions|invalid_tool_arguments"):
            self.delegate(harness, call="fx", sub_task=SUB, left_arm_motion=GRASP,
                          next_motions=[dict(left_arm_motion=PLACE)])
        with self.assertRaisesRegex(ValueError, "ends_on|invalid_tool_arguments"):
            self.delegate(harness, call="fx1", sub_task=SUB, left_arm_motion=GRASP, left_arm_ends_on="close")
        response = self.delegate(harness, call="fx2", sub_task=SUB, left_arm_motion=GRASP)
        receipt = response.data["receipt"]
        for key in ("atom_updates", "motions_given", "motion_reached", "motion_ends", "end_events",
                    "ignored_gripper_events"):
            self.assertNotIn(key, receipt)
        request = harness.store.read("policy_delegation_request", receipt["delegation_id"])
        self.assertNotIn("motion_ends", request["policy_task_levels"])
        self.assertNotIn("left_arm_ends_on", request["request"])
        summary = harness.store.read_state("runtime", "policy_delegation")
        self.assertNotIn("motion_advances", summary)
        self.assertNotIn("motions", summary["calls"][0])
        finished = self.events(harness, "policy_delegation.finished")[-1]
        self.assertNotIn("motions", finished["gate_log"])
        self.assertTrue(all("gripper_event" not in i for i in finished["inferences"]))


# --------------------------------------------- wall_oss.atom_l1_min_motions = 2: at least two motions, hold items
MIN2 = dict(GRIP, atom_l1_min_motions=2)
HOLD = dict(left_arm_ends_on="none", right_arm_ends_on="none")
# sha256 of json.dumps(robot_policy_delegate definition, sort_keys, ensure_ascii=False) + "\n----\n" + startup guidance,
# rendered by ``rendered(config(...))`` at feec5f5 (memory episode): atom_l1_min_motions = 1 must keep these bytes.
FEEC5F5_DIGESTS = {
    ("gripper", "every", "send"): "3bcaeb5dff5b7a72099040fdb457a63838c31f32d26da7fc94fa56933c722348",
    ("gripper", "every", "omit"): "74738211f478c14010190f18263804d7a1371eab3e485070f300478210c35979",
    ("gripper", "suited", "send"): "2f3ffae33ab7f1b972ba1cb07a315edfa350fa14afab522e0d661777010abf21",
    ("gripper", "suited", "omit"): "616d6b683993ba57d18fd66d5dcb7645b529dfc2c4eb70dc91eab8179912f009",
    ("fixed", "every", "send"): "3f86bd9aadc8374d70fc0f24697a0c2d589a2930d3fed12a2e794a1a9dd7a1af",
    ("fixed", "suited", "send"): "0d1b5bbdba14005fa9916754b0d053b3508abf14346d371e24e13ab50cbf4ea8",
}


def digest_of(cfg):
    import hashlib
    item, developer = rendered(cfg)
    blob = json.dumps(item, sort_keys=True, ensure_ascii=False) + "\n----\n" + developer
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class MinMotionsConfigCheck(unittest.TestCase):
    def test_options(self):
        settings = Config.from_dict(dict(wall_oss=GRIP)).wall_oss
        self.assertEqual((settings.atom_l1_min_motions, settings.atom_l1_hold_steps), (1, None))
        settings = Config.from_dict(dict(wall_oss=dict(MIN2, atom_l1_hold_steps=30))).wall_oss
        self.assertEqual((settings.atom_l1_min_motions, settings.atom_l1_hold_steps), (2, 30))
        for bad in (dict(L1, atom_l1_min_motions=2), dict(L1, atom_l1_hold_steps=24)):
            with self.subTest(bad=bad), self.assertRaisesRegex(
                    ConfigError, "wall_oss_atom_l1_min_motions_and_hold_steps_require_atom_level_updates_gripper"):
                Config.from_dict(dict(wall_oss=bad))
        for bad in (dict(MIN2, atom_l1_min_motions=3), dict(MIN2, atom_l1_min_motions=0), dict(MIN2, atom_l1_hold_steps=0)):
            with self.subTest(bad=bad), self.assertRaises(ConfigError):
                Config.from_dict(dict(wall_oss=bad))
        self.assertEqual(delegation._hold_steps(Config.from_dict(dict(wall_oss=MIN2)).wall_oss), 24)
        self.assertEqual(delegation_gate.atom_settings(Config.from_dict(dict(wall_oss=MIN2)).wall_oss)[5:], (2, 24))


class MinMotionsRequestCheck(unittest.TestCase):
    def test_single_motion_is_rejected(self):
        settings = Config.from_dict(dict(wall_oss=MIN2)).wall_oss
        base = dict(observation_id="o", sub_task=SUB, left_arm_motion=GRASP, **ends("close"))
        for args in (base, dict(base, next_motions=[]), dict(base, next_motions=None)):
            with self.subTest(args=args), self.assertRaisesRegex(
                    ValueError, "^next_motions_required: every call gives at least two consecutive motions; add the "
                                "motion that follows the first one in next_motions, or, when nothing follows it within "
                                "this call, a hold item"):
                delegation._request(args, settings, 1000)
        # Errors of the first motion come first.
        with self.assertRaisesRegex(ValueError, "^invalid_right_arm_ends_on: required"):
            delegation._request(dict(observation_id="o", sub_task=SUB, left_arm_motion=GRASP, left_arm_ends_on="close"),
                                settings, 1000)

    def test_hold_item(self):
        settings = Config.from_dict(dict(wall_oss=MIN2)).wall_oss
        base = dict(observation_id="o", sub_task=SUB, left_arm_motion=GRASP, **ends("close"))
        request = delegation._request(dict(base, next_motions=[HOLD]), settings, 1000)
        self.assertEqual(request["next_motions"], [dict(left_arm_motion=None, right_arm_motion=None, **ends())])
        self.assertTrue(atom_levels.is_hold(request["next_motions"][0]))
        self.assertEqual(request["max_policy_steps"], 2 * 144)
        # Both arms 'Keep still' is the same hold item; a following motion is not.
        still = dict(left_arm_motion="Keep still", right_arm_motion="keep still.", **ends())
        self.assertTrue(atom_levels.is_hold(delegation._request(dict(base, next_motions=[still]), settings, 1000)
                                            ["next_motions"][0]))
        place = dict(left_arm_motion=PLACE, **ends("open"))
        request = delegation._request(dict(base, next_motions=[place]), settings, 1000)
        self.assertFalse(atom_levels.is_hold(request["next_motions"][0]))
        self.assertEqual(len(delegation._request(dict(base, next_motions=[HOLD, place, HOLD]), settings, 1000)
                             ["next_motions"]), 3)
        for bad, pattern in (([dict(left_arm_ends_on="close", right_arm_ends_on="none")],
                              "invalid_left_arm_ends_on: an arm that keeps still ends on none"),
                             ([dict(left_arm_ends_on="none")], "invalid_right_arm_ends_on: required"),
                             ([{}], "invalid_left_arm_ends_on: required"),
                             ([dict(HOLD, sub_task=SUB)], "expected an object")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid_next_motions.*" + pattern):
                delegation._request(dict(base, next_motions=bad), settings, 1000)
        # atom_l1_min_motions = 1: an item without an arm motion is rejected as before, a single motion is allowed.
        one = Config.from_dict(dict(wall_oss=GRIP)).wall_oss
        with self.assertRaisesRegex(ValueError, "invalid_next_motions.*give left_arm_motion and/or right_arm_motion"):
            delegation._request(dict(base, next_motions=[HOLD]), one, 1000)
        self.assertEqual(delegation._request(dict(base), one, 1000)["next_motions"], [])


class MinMotionsTextCheck(unittest.TestCase):
    def test_min1_text_is_byte_identical_to_feec5f5(self):
        for (updates, use, task), expected in FEEC5F5_DIGESTS.items():
            for extra in ({}, dict(atom_l1_min_motions=1)):
                wall = dict(atom_level_updates=updates, atom_l1_use=use, atom_global_task=task, atom_memory="episode",
                            **(extra if updates == "gripper" else {}))
                with self.subTest(updates=updates, use=use, task=task, extra=extra):
                    self.assertEqual(digest_of(config(**wall)), expected)

    def test_min2_text_schema_and_examples(self):
        texts = {}
        for use in ("every", "suited"):
            for task in ("send", "omit"):
                item, developer = rendered(config(atom_l1_min_motions=2, atom_l1_use=use, atom_global_task=task,
                                                  atom_memory="episode"))
                one, one_developer = rendered(config(atom_l1_use=use, atom_global_task=task, atom_memory="episode"))
                text = item["description"]
                blob = text + developer + json.dumps(item["inputSchema"])
                with self.subTest(use=use, task=task):
                    self.assertIsNone(PLACEHOLDER.search(blob), PLACEHOLDER.search(blob))
                    self.assertNotIn("&#", blob)
                    passage = gate._render(gate._LIST_MIN2, 144, 24, 1, 0.8, hold=24)
                    self.assertIn(passage, text)
                    self.assertIn(passage, developer)
                    self.assertIn("both arms keep still for a short time (24 policy steps)", passage)
                    for phrase in ("give a single motion", "as one list by default"):
                        self.assertNotIn(phrase, text)
                        self.assertNotIn(phrase, developer)
                    # Only the list-default sentence (and the field help, schema and examples) differ from min 1.
                    self.assertEqual(developer, one_developer.replace(
                        gate._LIST_DEFAULT, passage))
                    schema = item["inputSchema"]
                    self.assertEqual(schema["required"], ["observation_id", "sub_task", "left_arm_ends_on",
                                                          "right_arm_ends_on", "next_motions"])
                    nxt = schema["properties"]["next_motions"]
                    self.assertEqual((nxt["minItems"], nxt["maxItems"], nxt["items"]["minProperties"],
                                      nxt["items"]["required"]), (1, 3, 2, ["left_arm_ends_on", "right_arm_ends_on"]))
                    self.assertTrue(nxt["description"].startswith("Required, at least one item."))
                    self.assertIn("give a hold item", nxt["description"])
                    self.assertIn("Leave out both arm motions for a hold item.",
                                  nxt["items"]["properties"]["left_arm_motion"]["description"])
                    self.assertEqual(schema["examples"], gate.EXAMPLES_L1_GRIPPER_MIN2)
                    self.assertEqual(schema["examples"][1]["next_motions"], [HOLD])
                    one_schema = one["inputSchema"]
                    self.assertNotIn("minItems", one_schema["properties"]["next_motions"])
                texts[(use, task)] = (text, developer)
        # every / suited: same passage, the use paragraphs differ as at min 1.
        every, suited = texts[("every", "send")], texts[("suited", "send")]
        self.assertEqual(suited[0], every[0].replace(gate._render(gate.USE_L1_GRIPPER, 144, 24, 1, 0.8),
                                                     gate._render(gate.USE_L1_SUITED_GRIPPER, 144, 24, 1, 0.8)))
        # The configured hold length is the number in the text.
        item, developer = rendered(config(atom_l1_min_motions=2, atom_l1_hold_steps=16))
        self.assertIn("(16 policy steps)", item["description"])
        self.assertIn("(16 policy steps)", developer)

    def test_min2_wording_rules(self):
        item, developer = rendered(config(atom_l1_min_motions=2, atom_memory="episode"))
        blob = " ".join((item["description"], developer, json.dumps(item["inputSchema"])))
        for noun in test_policy_delegation.PickPlaceV9Check.NOUNS:
            self.assertIsNone(re.search(rf"\b{noun}(e?s)?\b", blob, re.I), noun)
        for name in ("RoboDojo", "max_policy_steps", "instruction_levels", "atom_level_updates", "atom_l1_min_motions",
                     "0.8", "0.9", "%"):
            self.assertNotIn(name, gate._LIST_MIN2 + json.dumps(gate.FIELD_HELP_L1_GRIPPER_MIN2))
        for phrase in ("Every call gives at least two consecutive motions of the step",
                       "trained on demonstrations in which one motion is always followed by the next",
                       "because you continue with your own tools or the next motion depends on what you observe afterwards",
                       "the second item is a hold item", "without left_arm_motion and right_arm_motion",
                       "left_arm_ends_on and right_arm_ends_on none", "told 'Keep still' for both arms",
                       "the hold ends by itself after its steps"):
            self.assertIn(phrase, item["description"])
            self.assertIn(phrase, developer)

    def test_min2_needs_gripper(self):
        with self.assertRaisesRegex(ValueError, "atom_l1_min_motions_2_requires_atom_level_updates_gripper"):
            gate.tool_description_l1(min_motions=2)
        with self.assertRaisesRegex(ValueError, "unsupported_atom_l1_min_motions"):
            gate.developer_text_l1(updates="gripper", min_motions=3)


class MinMotionsLoopCheck(DelegationFixture):
    call_policy, events = LoopCheck.call_policy, LoopCheck.events

    def call_min2(self, script, monitor=None, wall_oss=None, **args):
        return self.call_policy(script, monitor, wall_oss=dict(atom_l1_min_motions=2, **(wall_oss or {})), **args)

    def test_admission_rejects_a_single_motion(self):
        with self.assertRaisesRegex(ValueError, "next_motions_required|invalid_tool_arguments"):
            self.call_min2([], sub_task=SUB, left_arm_motion=GRASP, **ends("close"))

    def test_grasp_then_hold_ends_after_the_hold_steps(self):
        harness, policy, robot, response = self.call_min2([(closing(10), [1.0] * 32)], FakeMonitor(["takeover"]),
                                                          sub_task=SUB, left_arm_motion=GRASP, **ends("close"),
                                                          next_motions=[HOLD])
        self.assertTrue(response.success, response.data)
        receipt = response.data["receipt"]
        # The grasp ends on its close event (row 11 + 2 settle rows), the hold runs exactly 24 steps.
        self.assertEqual([len(action["actions"]) for action in robot.received], [14, 24])
        self.assertEqual((receipt["status"], receipt["stop_reason"], receipt["stop_detail"]),
                         ("finished", "motions_done", "hold elapsed after 24 policy steps in the last motion (2 of 2)"))
        self.assertEqual(receipt["policy_steps_used"], 38)
        self.assertEqual(receipt["atom_updates"], [dict(
            policy_steps=14, atom_key=1, atom_task="Left arm: Keep still; right arm: Keep still.", motion=2,
            trigger="gripper_event", arm="left", gripper="closed", event_policy_step=11,
            arm_events=[dict(arm="left", gripper="closed", policy_step=11)], hold=True)])
        self.assertEqual((receipt["holds_given"], receipt["holds_reached"]), (1, 1))
        self.assertEqual(receipt["holds"], [dict(motion=2, start_policy_step=14, policy_steps=24, end="hold_elapsed",
                                                 done_verdicts_ignored=0)])
        self.assertEqual(receipt["motion_ends"], [dict(left="close", right="none"), dict(left="none", right="none")])
        # The policy reads the normal three levels, both arms told 'Keep still'.
        native = harness.actor_presentation.present_text(harness.latest["task_instruction"]).strip()
        self.assertEqual(policy.levels[1], dict(global_task=native, sub_task=SUB, atom=dict(left=None, right=None),
                                                atom_key=1))
        self.assertEqual(atom_levels.render(policy.levels[1]).splitlines()[-1],
                         "Atom Task: Left arm: Keep still; right arm: Keep still.")
        # No supervisor verdict was needed (the takeover scripted for a first check never ran).
        self.assertEqual(harness.delegate_monitor.calls, [])
        request = harness.store.read("policy_delegation_request", receipt["delegation_id"])
        self.assertEqual(request["policy_task_levels"]["motion_holds"], [False, True])
        finished = self.events(harness, "policy_delegation.finished")[-1]
        self.assertEqual(finished["gate_log"]["motions"], dict(given=2, reached=2, gripper_event=1, supervisor_done=0,
                                                               end_events=1, ignored_events=0, hold_elapsed=0,
                                                               holds=dict(given=1, reached=1, elapsed=1)))
        summary = harness.store.read_state("runtime", "policy_delegation")
        self.assertEqual(summary["motion_advances"], dict(gripper_event=1, supervisor_done=0, hold_elapsed=0))
        self.assertEqual(summary["motion_holds"], dict(calls_with_hold=1, given=1, reached=1, elapsed=1))
        self.assertEqual(summary["stop_reasons"], {"motions_done": 1})

    def test_hold_steps_option_and_done_verdict_during_the_hold(self):
        # 30 hold steps: 24 + 6 executed rows; the supervisor's done after the first hold chunk changes nothing.
        harness, policy, robot, response = self.call_min2([(closing(10), [1.0] * 32)], FakeMonitor(["done"]),
                                                          wall_oss=dict(atom_l1_hold_steps=30), sub_task=SUB,
                                                          left_arm_motion=GRASP, **ends("close"), next_motions=[HOLD])
        receipt = response.data["receipt"]
        self.assertEqual([len(action["actions"]) for action in robot.received], [14, 24, 6])
        self.assertEqual((receipt["stop_reason"], receipt["policy_steps_used"]), ("motions_done", 44))
        self.assertEqual(receipt["holds"], [dict(motion=2, start_policy_step=14, policy_steps=30, end="hold_elapsed",
                                                 done_verdicts_ignored=1)])
        self.assertEqual(len(harness.delegate_monitor.calls), 1)
        self.assertTrue(harness.delegate_monitor.calls[0][0]["instruction"].startswith(
            "Arm motions: Left arm: Keep still; right arm: Keep still."))

    def test_hold_in_the_middle_advances_with_hold_elapsed(self):
        script = [(closing(10), [1.0] * 32), ([0.33] * 32, [1.0] * 32), (opening(4), [1.0] * 32)]
        harness, policy, robot, response = self.call_min2(script, sub_task=SUB, left_arm_motion=GRASP, **ends("close"),
                                                          next_motions=[HOLD, dict(left_arm_motion=PLACE, **ends("open"))])
        receipt = response.data["receipt"]
        self.assertEqual([len(action["actions"]) for action in robot.received], [14, 24, 10])
        self.assertEqual([update["trigger"] for update in receipt["atom_updates"]], ["gripper_event", "hold_elapsed"])
        self.assertEqual(receipt["atom_updates"][1], dict(
            policy_steps=38, atom_key=2, atom_task="Left arm: Place the red apple in the basket; right arm: Keep still.",
            motion=3, trigger="hold_elapsed", hold_policy_steps=24))
        self.assertEqual((receipt["stop_reason"], receipt["stop_detail"]),
                         ("motions_done", "left gripper opened at policy step 45 in the last motion (3 of 3)"))
        self.assertEqual([levels.get("atom_key") for levels in policy.levels], [None, 1, 2])
        self.assertEqual((receipt["motions_given"], receipt["motion_reached"], receipt["holds_reached"]), (3, 3, 1))
        summary = harness.store.read_state("runtime", "policy_delegation")
        self.assertEqual(summary["motion_advances"], dict(gripper_event=1, supervisor_done=0, hold_elapsed=1))
        self.assertEqual(summary["calls"][0]["motions"]["holds"], dict(given=1, reached=1, elapsed=1))

    def test_gripper_changes_during_a_hold_are_ignored(self):
        script = [(closing(10), [1.0] * 32), ([0.33] * 32, closing(3))]
        harness, policy, robot, response = self.call_min2(script, sub_task=SUB, left_arm_motion=GRASP, **ends("close"),
                                                          next_motions=[HOLD])
        receipt = response.data["receipt"]
        self.assertEqual((receipt["stop_reason"], receipt["policy_steps_used"]), ("motions_done", 38))
        self.assertEqual(receipt["ignored_gripper_events"], [dict(motion=2, arm="right", gripper="closed",
                                                                  policy_step=18, reason="arm_none")])

    def test_takeover_during_the_hold_ends_the_call(self):
        harness, policy, robot, response = self.call_min2([(closing(10), [1.0] * 32)], FakeMonitor(["takeover"]),
                                                          wall_oss=dict(atom_l1_hold_steps=48), sub_task=SUB,
                                                          left_arm_motion=GRASP, **ends("close"), next_motions=[HOLD])
        receipt = response.data["receipt"]
        self.assertEqual([len(action["actions"]) for action in robot.received], [14, 24])
        self.assertEqual((receipt["stop_reason"], receipt["motion_reached"]), ("monitor_takeover", 2))
        self.assertEqual(receipt["holds"], [dict(motion=2, start_policy_step=14, policy_steps=24, end="monitor_takeover",
                                                 done_verdicts_ignored=0)])
        finished = self.events(harness, "policy_delegation.finished")[-1]
        self.assertEqual(finished["gate_log"]["motions"]["holds"], dict(given=1, reached=1, elapsed=0))

    def test_hold_not_reached(self):
        # The grasp is taken over before the hold: given 1, reached 0.
        harness, policy, robot, response = self.call_min2([], FakeMonitor(["takeover"]), sub_task=SUB,
                                                          left_arm_motion=GRASP, **ends("close"), next_motions=[HOLD])
        receipt = response.data["receipt"]
        self.assertEqual((receipt["stop_reason"], receipt["holds_given"], receipt["holds_reached"], receipt["holds"]),
                         ("monitor_takeover", 1, 0, []))

    def test_two_motions_without_hold(self):
        harness, policy, robot, response = self.call_min2([(closing(10), [1.0] * 32), (opening(4), [1.0] * 32)],
                                                          sub_task=SUB, left_arm_motion=GRASP, **ends("close"),
                                                          next_motions=[dict(left_arm_motion=PLACE, **ends("open"))])
        receipt = response.data["receipt"]
        self.assertEqual((receipt["stop_reason"], receipt["holds_given"], receipt["holds_reached"]), ("motions_done", 0, 0))
        self.assertEqual(harness.store.read_state("runtime", "policy_delegation")["motion_holds"],
                         dict(calls_with_hold=0, given=0, reached=0, elapsed=0))

    def test_min1_records_are_unchanged(self):
        harness, policy, robot, response = self.call_policy([(closing(10), [1.0] * 32)], sub_task=SUB,
                                                            left_arm_motion=GRASP, **ends("close"))
        receipt = response.data["receipt"]
        for key in ("holds_given", "holds_reached", "holds"):
            self.assertNotIn(key, receipt)
        request = harness.store.read("policy_delegation_request", receipt["delegation_id"])
        self.assertNotIn("motion_holds", request["policy_task_levels"])
        summary = harness.store.read_state("runtime", "policy_delegation")
        self.assertEqual(summary["motion_advances"], dict(gripper_event=0, supervisor_done=0))
        self.assertNotIn("motion_holds", summary)
        self.assertEqual(summary["calls"][0]["motions"], dict(given=1, reached=1, gripper_event=0, supervisor_done=0,
                                                              end_events=1, ignored_events=0))


if __name__ == "__main__":
    unittest.main()
