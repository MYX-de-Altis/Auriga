"""wall_oss.atom_level_updates = gripper at gate atom_l1_v1: a call carries the motions of one step in order and switches
to the next one when a gripper named in the current motion closes or opens on the policy's predicted rows.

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
    return [low if index < at else min(1.0, low + 0.15 * (index - at + 1)) for index in range(length)]


class DetectorCheck(unittest.TestCase):
    def test_open_to_closed(self):
        tracker = GripperTracker(dict(left=1.0, right=1.0))
        values = closing(10)   # 0.89, 0.78, 0.67 ... from row 10
        event = tracker.scan(rows(values), ["left"], 24)
        self.assertEqual(event, dict(row=11, arm="left", gripper="closed"))
        self.assertEqual(values[11] <= gripper_events.CLOSED_AT_MOST < values[10], True)
        self.assertEqual(tracker.state["left"], "closed")

    def test_closed_to_open(self):
        tracker = GripperTracker(dict(left=0.0, right=1.0))
        event = tracker.scan(rows(opening(5)), ["left"], 24)
        self.assertEqual((event["arm"], event["gripper"]), ("left", "opened"))
        self.assertGreaterEqual(rows(opening(5))[event["row"]]["left_ee_joint_state"][0], gripper_events.OPEN_AT_LEAST)
        self.assertEqual(tracker.state["left"], "open")

    def test_jitter_does_not_fire(self):
        # One- and two-row dips below the threshold, and a long stay inside the hysteresis band (0.8, 0.9).
        for values in ([1.0] * 5 + [0.7] + [1.0] * 26, [1.0] * 5 + [0.75, 0.7] + [1.0] * 25,
                       [1.0] * 5 + [0.85] * 27, [0.99, 1.01] * 16):
            tracker = GripperTracker(dict(left=1.0, right=1.0))
            self.assertIsNone(tracker.scan(rows(values), ["left"], 24), values)
            self.assertEqual(tracker.state["left"], "open")
        # Closed: brief rises above 0.9 or a stay at 0.85 do not open it.
        tracker = GripperTracker(dict(left=0.3, right=1.0))
        self.assertIsNone(tracker.scan(rows([0.3] * 5 + [0.95, 0.95] + [0.3] * 5 + [0.85] * 20), ["left"], 32))
        self.assertEqual(tracker.state["left"], "closed")

    def test_persistence_and_end_of_chunk(self):
        # Three rows needed inside the chunk; fewer only when the predicted chunk ends.
        tracker = GripperTracker(dict(left=1.0, right=1.0))
        self.assertIsNone(tracker.scan(rows([1.0] * 10 + [0.7, 0.7] + [1.0] * 20), ["left"], 24))
        tracker = GripperTracker(dict(left=1.0, right=1.0))
        self.assertEqual(tracker.scan(rows([1.0] * 30 + [0.6, 0.5]), ["left"], 32)["row"], 30)
        # An event starting after the executed rows is not reported.
        tracker = GripperTracker(dict(left=1.0, right=1.0))
        self.assertIsNone(tracker.scan(rows(closing(26)), ["left"], 24))
        self.assertEqual(tracker.state["left"], "open")

    def test_only_named_arms_fire_and_other_arms_are_followed(self):
        tracker = GripperTracker(dict(left=1.0, right=1.0))
        self.assertIsNone(tracker.scan(rows([1.0] * 32, closing(3)), ["left"], 24))
        self.assertEqual(tracker.state["right"], "closed")
        event = tracker.scan(rows([1.0] * 32, opening(4)), ["right"], 24)
        self.assertEqual((event["arm"], event["gripper"]), ("right", "opened"))

    def test_initial_state(self):
        self.assertEqual(gripper_events.classify(1.0), "open")
        self.assertEqual(gripper_events.classify(0.0), "closed")
        self.assertEqual(gripper_events.classify(0.86), "open")
        self.assertIsNone(gripper_events.classify(None))
        # Unknown at the start: the first predicted row sets the state silently.
        tracker = GripperTracker({})
        self.assertIsNone(tracker.scan(rows([0.3] * 32), ["left"], 24))
        self.assertEqual(tracker.state["left"], "closed")
        tracker = GripperTracker({})
        self.assertEqual(tracker.scan(rows(closing(6)), ["left"], 24)["gripper"], "closed")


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
        self.assertEqual(schema["required"], ["observation_id", "sub_task"])
        nxt = schema["properties"]["next_motions"]
        self.assertEqual((nxt["type"], nxt["maxItems"], nxt["items"]["minProperties"],
                          nxt["items"]["additionalProperties"]), ("array", 3, 1, False))
        self.assertEqual(sorted(nxt["items"]["properties"]), ["left_arm_motion", "right_arm_motion"])
        self.assertTrue(nxt["description"].startswith("Optional. Up to three motions of the same step"))
        self.assertIn("first motion", schema["properties"]["left_arm_motion"]["description"])
        self.assertEqual(schema["examples"], gate.EXAMPLES_L1_GRIPPER)
        text = item["description"]
        for phrase in ("for the arm motions of one step, in order", "the motions of one step per call",
                       "next_motions lists up to three following ones",
                       "Each motion ends when the gripper of an arm named in it closes or opens",
                       "the approach and the closing are one grasp motion",
                       "the carry and the release are one placing motion",
                       "what follows a release is a separate motion",
                       "the run switches to the next motion without returning to you",
                       "repeat the text of the arm that is not finished",
                       "can only be the last motion of a call", "stop_reason motions_done",
                       "The step limit applies per motion", "(and at most 144 steps)", "Keep still"):
            self.assertIn(phrase, text)
        for phrase in ("One call is one motion per arm", "for one arm motion", "one motion per call"):
            self.assertNotIn(phrase, text)
        for phrase in ("the motions of one step per call", "next_motions", "(motions_done)",
                       "(at most 144 steps per motion)", "can only be the last one"):
            self.assertIn(phrase, developer)
        self.assertNotIn("one motion per call", developer)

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
        self.assertEqual(delegation_gate.field_help("atom_l1_v1"), gate.FIELD_HELP_L1)
        self.assertEqual(delegation_gate.examples("atom_l1_v1"), gate.EXAMPLES_L1)
        with self.assertRaisesRegex(ValueError, "unsupported_atom_level_updates_at_atom_l1_v1"):
            gate.tool_description_l1(updates="supervisor")


class RequestCheck(unittest.TestCase):
    def test_next_motions_validation_and_budget(self):
        settings = Config.from_dict(dict(wall_oss=GRIP)).wall_oss
        base = dict(observation_id="o", sub_task=SUB, left_arm_motion=GRASP)
        request = delegation._request(dict(base, next_motions=[dict(left_arm_motion=PLACE),
                                                               dict(left_arm_motion=AWAY, right_arm_motion="Keep still")]),
                                      settings, 1000)
        self.assertEqual(request["next_motions"], [dict(left_arm_motion=PLACE, right_arm_motion=None),
                                                   dict(left_arm_motion=AWAY, right_arm_motion="Keep still")])
        self.assertEqual(request["max_policy_steps"], 3 * 144)
        self.assertEqual(delegation._request(dict(base), settings, 1000)["next_motions"], [])
        self.assertEqual(delegation._request(dict(base), settings, 1000)["max_policy_steps"], 144)
        # Capped by the same share of the remaining native budget.
        self.assertEqual(delegation._request(dict(base, next_motions=[dict(left_arm_motion=PLACE)] * 3), settings,
                                             300)["max_policy_steps"], 240)
        for bad, pattern in ((dict(left_arm_motion=PLACE), "expected a list"),
                             ([dict(left_arm_motion=PLACE)] * 4, "at most 3"),
                             ([dict()], "give left_arm_motion and/or right_arm_motion"),
                             ([dict(left_arm_motion=PLACE, sub_task=SUB)], "expected an object"),
                             (["Place it."], "expected an object"),
                             ([dict(left_arm_motion="  ")], "empty after trimming"),
                             ([dict(right_arm_motion="x" * 301)], "at most 300 characters")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid_next_motions.*" + pattern):
                delegation._request(dict(base, next_motions=bad), settings, 1000)
        fixed = Config.from_dict(dict(wall_oss=L1)).wall_oss
        with self.assertRaisesRegex(ValueError, "next_motions_unavailable"):
            delegation._request(dict(base, next_motions=[dict(left_arm_motion=PLACE)]), fixed, 1000)
        self.assertNotIn("next_motions", delegation._request(dict(base), fixed, 1000))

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
                                                    next_motions=[dict(left_arm_motion=PLACE)])
        self.assertTrue(response.success, response.data)
        receipt = response.data["receipt"]
        # Event at row 11 (first of three rows <= 0.8), settle 2: rows 0..13 executed, then the next motion.
        self.assertEqual(len(robot.received[0]["actions"]), 14)
        self.assertEqual(receipt["atom_updates"][0], dict(
            policy_steps=14, atom_key=1, atom_task="Left arm: Place the red apple in the basket; right arm: Keep still.",
            motion=2, trigger="gripper_event", arm="left", gripper="closed", event_policy_step=11))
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
        harness, policy, robot, response = self.call_policy(script, sub_task=SUB, left_arm_motion=GRASP,
                                                    next_motions=[dict(left_arm_motion=PLACE),
                                                                  dict(left_arm_motion=GRASP)])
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
        self.assertEqual(summary["calls"][0]["motions"], dict(given=3, reached=3, gripper_event=2, supervisor_done=0))
        finished = self.events(harness, "policy_delegation.finished")[-1]
        self.assertEqual(finished["gate_log"]["motions"]["gripper_event"], 2)
        self.assertEqual([i.get("gripper_event", {}).get("row") for i in finished["inferences"]], [6, 6, 9])

    def test_single_motion_ends_with_motions_done(self):
        harness, policy, robot, response = self.call_policy([(closing(10), [1.0] * 32)], sub_task=SUB, left_arm_motion=GRASP)
        receipt = response.data["receipt"]
        self.assertEqual((receipt["stop_reason"], receipt["policy_steps_used"], receipt["atom_updates"]),
                         ("motions_done", 14, []))

    def test_unnamed_arm_and_still_arm_do_not_fire(self):
        # The right arm closes while it keeps still: no event; the left motion runs on.
        harness, policy, robot, response = self.call_policy([([1.0] * 32, closing(2))], FakeMonitor(["normal", "done"]),
                                                    sub_task=SUB, left_arm_motion=GRASP, right_arm_motion="Keep still")
        receipt = response.data["receipt"]
        self.assertEqual((receipt["stop_reason"], receipt["atom_updates"]), ("monitor_done", []))
        self.assertEqual(len(robot.received[0]["actions"]), 24)

    def test_supervisor_done_advances_then_ends(self):
        monitor = FakeMonitor(["done", "normal", "done"])
        harness, policy, robot, response = self.call_policy([], monitor, sub_task=SUB, left_arm_motion=AWAY,
                                                    next_motions=[dict(right_arm_motion=GRASP)])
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
                                                    next_motions=[dict(left_arm_motion=PLACE)])
        receipt = response.data["receipt"]
        self.assertEqual((receipt["stop_reason"], receipt["atom_updates"], receipt["motion_reached"]),
                         ("monitor_takeover", [], 1))

    def test_initial_state_from_the_observation(self):
        # The observation reports the left gripper closed (0.0); the policy opens it at once: an 'opened' event at row 0.
        harness, policy, robot, response = self.call_policy([(opening(0, low=0.9), [1.0] * 32)], robot_class=GripperRobot,
                                                    sub_task=SUB, left_arm_motion=PLACE)
        receipt = response.data["receipt"]
        self.assertEqual((receipt["stop_reason"], receipt["policy_steps_used"]), ("motions_done", 3))
        self.assertIn("left gripper opened at policy step 0", receipt["stop_detail"])
        self.assertEqual(delegation._initial_grippers(harness), dict(left=0.0, right=None))
        # Without the observation value the first row sets the state: no event.
        harness, policy, robot, response = self.call_policy([(opening(0, low=0.9), [1.0] * 32)], FakeMonitor(["done"]),
                                                    sub_task=SUB, left_arm_motion=PLACE)
        self.assertEqual(response.data["receipt"]["stop_reason"], "monitor_done")

    def test_settle_option(self):
        harness, policy, robot, response = self.call_policy([(closing(10), [1.0] * 32)], wall_oss=dict(atom_l1_event_settle_steps=0),
                                                    sub_task=SUB, left_arm_motion=GRASP)
        self.assertEqual(len(robot.received[0]["actions"]), 12)

    def test_schema_rejects_next_motions_in_fixed_mode(self):
        policy = GripperPolicy([])
        harness, robot = self.harness(temporary(self), policy, wall_oss=dict(L1), robot_class=CameraRobot)
        from auriga.runtime.tools.builtins import create_registry
        harness.tool_registry = create_registry((), runtime=harness)
        harness.delegate_monitor = FakeMonitor(["done"])
        with self.assertRaisesRegex(ValueError, "next_motions|invalid_tool_arguments"):
            self.delegate(harness, call="fx", sub_task=SUB, left_arm_motion=GRASP,
                          next_motions=[dict(left_arm_motion=PLACE)])
        response = self.delegate(harness, call="fx2", sub_task=SUB, left_arm_motion=GRASP)
        receipt = response.data["receipt"]
        for key in ("atom_updates", "motions_given", "motion_reached"):
            self.assertNotIn(key, receipt)
        summary = harness.store.read_state("runtime", "policy_delegation")
        self.assertNotIn("motion_advances", summary)
        self.assertNotIn("motions", summary["calls"][0])
        finished = self.events(harness, "policy_delegation.finished")[-1]
        self.assertNotIn("motions", finished["gate_log"])
        self.assertTrue(all("gripper_event" not in i for i in finished["inferences"]))


if __name__ == "__main__":
    unittest.main()
