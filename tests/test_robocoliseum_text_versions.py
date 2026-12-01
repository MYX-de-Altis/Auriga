"""Season II text versions (default-off): keepalive_notice_version, s2_manipulation_guidance_version and
program_run_libraries_note."""
import re
import unittest

from auriga.core.config import Config
from auriga.robot.backends.robocoliseum import dispatch_budget, s2_guidance
from auriga.runtime.actions.robocoliseum import PROGRAM_RUN_LIBRARIES_NOTE
from robocoliseum_fixtures import FORBIDDEN_TOKENS, forbidden_tokens_in, start_workbench

TRASH = "g2op_crsemb_open_short_trash_can_and_throw_garbage"
# The keepalive clause as released before keepalive_notice_version existed.
V1_CLAUSE = ("decide the next motion promptly, inspect with read-only tools within that interval, and for a routine "
             "motion prefer robot_action mode='direct' (the same preview checks, then execution in one call) over a "
             "separate preview turn.")
TASK_WORDS = ("keycap", "keyboard", "trash", "paper", "puller", "benchmark_")


class ConfigTests(unittest.TestCase):
    def test_new_options_default_to_previous_behaviour(self):
        rc = Config().robocoliseum
        self.assertEqual((rc.keepalive_notice_version, rc.s2_manipulation_guidance_version,
                          rc.program_run_libraries_note), ("v1", "v1", False))
        for key in ("keepalive_notice_version", "s2_manipulation_guidance_version"):
            self.assertEqual(getattr(Config.from_dict({"robocoliseum": {key: "v2"}}).robocoliseum, key), "v2")
            with self.assertRaises(Exception):
                Config.from_dict({"robocoliseum": {key: "v9"}})
        with self.assertRaises(Exception):
            Config.from_dict({"robocoliseum": {"s2_manipulation_guidance_version": "v4"}})


class KeepaliveNoticeTests(unittest.TestCase):
    def test_v1_is_the_released_clause(self):
        self.assertEqual(dispatch_budget.KEEPALIVE_CLAUSES["v1"], V1_CLAUSE)
        on = dispatch_budget.instructions(110.)
        self.assertEqual(dispatch_budget.instructions(110., "v1"), on)
        self.assertIn("spends dispatches: " + V1_CLAUSE, on)
        self.assertEqual(dispatch_budget.instructions(0., "v2"), dispatch_budget.instructions())

    def test_v2_replaces_only_the_last_clause(self):
        v1 = dispatch_budget.instructions(110.)
        v2 = dispatch_budget.instructions(110., "v2")
        head = v1.split("spends dispatches: ")[0]
        self.assertTrue(v2.startswith(head + "spends dispatches: decide the next motion promptly and inspect"))
        self.assertTrue(v2.endswith(dispatch_budget.KEEPALIVE_CLAUSES["v2"]))
        for phrase in ("For free-space transit that stays well clear of the table and objects, prefer robot_action "
                       "mode='direct'", "end the approach at the pre-grasp pose, check it in a fresh view, then "
                       "close and lift", "within about 10 cm of the tabletop or the target without first inspecting "
                       "the previewed pose"):
            self.assertIn(phrase, v2)
        self.assertNotIn("routine motion", v2)

    def test_paragraph_states_dispatch_costs_only(self):
        text = dispatch_budget.instructions(85., "v2")
        self.assertIn("so a chunk cannot stop early and gripper_until_still is unavailable. Plan whole motions", text)
        self.assertEqual(forbidden_tokens_in(text, FORBIDDEN_TOKENS + ("score",)), [])


class GuidanceTests(unittest.TestCase):
    def test_v1_unchanged_and_v2_keeps_items_one_and_four(self):
        self.assertEqual(s2_guidance.instructions(), s2_guidance.instructions("v1"))
        v1, v2 = s2_guidance.instructions("v1"), s2_guidance.instructions("v2")
        items = lambda text: re.split(r" \((\d)\) ", text)  # noqa: E731
        one, two = items(v1), items(v2)
        self.assertEqual(one[0], two[0])
        self.assertEqual(one[1:3], two[1:3])  # item 1
        self.assertEqual(one[7:9], two[7:9])  # item 4
        self.assertIn("only after a fresh view confirms the part is open (lid visibly raised, drawer out)", v2)
        self.assertIn("re-approach and press again before holding", v2)
        self.assertIn("grasp and lift, then confirm the hold in a fresh view", v2)
        self.assertIn("but the grasp check comes first", v2)
        self.assertIn("a closing gripper needs about 60 rows", v2)
        self.assertIn("For thin or flat objects (coin, straw, card)", v2)
        for word in TASK_WORDS:
            self.assertNotIn(word, v2)

    def test_texts_hold_no_checker_clause(self):
        for version, text in s2_guidance.TEXTS.items():
            self.assertNotIn("{", text, version)
            self.assertIn("hold still briefly so that the object settles inside", text, version)
            self.assertEqual(forbidden_tokens_in(text, FORBIDDEN_TOKENS + ("score",)), [], version)


class LibrariesNoteTests(unittest.TestCase):
    def test_note_states_the_runtime_split(self):
        self.assertIn("numpy and scipy can be imported inside program_run", PROGRAM_RUN_LIBRARIES_NOTE)
        self.assertIn("not by python3 run through exec_command", PROGRAM_RUN_LIBRARIES_NOTE)


class TextVersionWorkbenchTests(unittest.TestCase):
    """The benchmark Workbench start path with the text-version switches."""

    def test_versions_without_their_switch_change_nothing(self):
        common = {'chunk_dispatch': True, 'keepalive_hold_s': 85}
        base, base_instructions = start_workbench(self, common, TRASH)
        record, instructions = start_workbench(self, dict(common, keepalive_notice_version='v2',
                                                          s2_manipulation_guidance_version='v2'), TRASH)
        scrub = lambda text: re.sub(r"/\S*?/run/", "<run>/", text)  # noqa: E731
        self.assertEqual(record["prompt"], base["prompt"])
        self.assertEqual(scrub(instructions), scrub(base_instructions))

    def test_v2_texts_reach_the_instructions(self):
        on = {'chunk_dispatch': True, 'keepalive_hold_s': 85, 'keepalive_notice': True,
              's2_manipulation_guidance': True, 'w34_profile': 'v4a'}
        _, v1_instructions = start_workbench(self, on, TRASH)
        _, instructions = start_workbench(self, dict(on, keepalive_notice_version='v2',
                                                     s2_manipulation_guidance_version='v2',
                                                     program_run_libraries_note=True), TRASH)
        self.assertIn("end the approach at the pre-grasp pose", instructions)
        self.assertIn("a closing gripper needs about 60 rows", instructions)
        self.assertIn(PROGRAM_RUN_LIBRARIES_NOTE, instructions)
        self.assertNotIn(PROGRAM_RUN_LIBRARIES_NOTE, v1_instructions)
        self.assertIn("for a routine motion prefer", v1_instructions)
        self.assertNotIn("for a routine motion prefer", instructions)


if __name__ == "__main__":
    unittest.main()
