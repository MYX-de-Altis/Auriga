"""Season II text versions (default-off switches): keepalive_notice_version, s2_manipulation_guidance_version and
program_run_libraries_note. Each version option keeps only the text the Season II evaluation (984582cd) ran: keepalive
notice 'v2' and manipulation guidance 'v3'."""
import re
import unittest

from auriga.core.config import Config, ConfigError
from auriga.robot.backends.robocoliseum import dispatch_budget, s2_guidance
from auriga.runtime.actions.robocoliseum import PROGRAM_RUN_LIBRARIES_NOTE
from robocoliseum_fixtures import FORBIDDEN_TOKENS, config, forbidden_tokens_in, start_workbench

TRASH = "g2op_crsemb_open_short_trash_can_and_throw_garbage"
TASK_WORDS = ("keycap", "keyboard", "trash", "paper", "puller", "benchmark_")
# The removed keepalive clause ('v1') and the removed guidance wordings ('v1' item 3 and 5) began with these.
REMOVED = ("for a routine motion prefer robot_action mode='direct'", "all in one robot_action; dropping from above the "
           "rim can bounce out", "a gripper that reached its commanded closed position holds nothing")


class ConfigTests(unittest.TestCase):
    def test_versions_default_to_the_evaluated_texts_and_the_switches_stay_off(self):
        rc = Config().robocoliseum
        self.assertEqual((rc.keepalive_notice, rc.s2_manipulation_guidance, rc.program_run_libraries_note),
                         (False, False, False))
        self.assertEqual((rc.keepalive_notice_version, rc.s2_manipulation_guidance_version), ("v2", "v3"))
        self.assertEqual(config(keepalive_notice_version="v2", s2_manipulation_guidance_version="v3").robocoliseum,
                         config().robocoliseum)

    def test_versions_the_evaluation_never_used_are_refused(self):
        # With the feature on, a removed version would select text this tree no longer has. (A snapshot that recorded
        # a retired version with the feature off reads as the kept version: test_config RetiredTextVersionReadTests.)
        for switch, key, removed in (("keepalive_notice", "keepalive_notice_version", ("v1", "v3")),
                                     ("s2_manipulation_guidance", "s2_manipulation_guidance_version",
                                      ("v1", "v2", "v4"))):
            for version in removed:
                with self.subTest(key=key, version=version), self.assertRaisesRegex(
                        ConfigError, f"invalid_config_choice:RoboColiseumConfig.{key}"):
                    config(**{switch: True, key: version})


class KeepaliveNoticeTests(unittest.TestCase):
    def test_only_the_evaluated_clause_is_kept(self):
        self.assertEqual(list(dispatch_budget.KEEPALIVE_CLAUSES), ["v2"])
        on = dispatch_budget.instructions(110.)
        self.assertEqual(dispatch_budget.instructions(110., "v2"), on)
        self.assertEqual(dispatch_budget.instructions(0., "v2"), dispatch_budget.instructions())
        self.assertTrue(on.endswith("spends dispatches: " + dispatch_budget.KEEPALIVE_CLAUSES["v2"]))
        self.assertNotIn(REMOVED[0], on)

    def test_the_clause_asks_for_a_look_near_contact(self):
        text = dispatch_budget.instructions(110.)
        self.assertIn("spends dispatches: decide the next motion promptly and inspect", text)
        for phrase in ("For free-space transit that stays well clear of the table and objects, prefer robot_action "
                       "mode='direct'", "end the approach at the pre-grasp pose, check it in a fresh view, then "
                       "close and lift", "within about 10 cm of the tabletop or the target without first inspecting "
                       "the previewed pose"):
            self.assertIn(phrase, text)
        self.assertNotIn("routine motion", text)

    def test_paragraph_states_dispatch_costs_only(self):
        text = dispatch_budget.instructions(85.)
        self.assertIn("so a chunk cannot stop early and gripper_until_still is unavailable. Plan whole motions", text)
        self.assertEqual(forbidden_tokens_in(text, FORBIDDEN_TOKENS + ("score",)), [])


class GuidanceTests(unittest.TestCase):
    def test_only_the_evaluated_text_is_kept_with_its_six_items(self):
        self.assertEqual(list(s2_guidance.TEXTS), ["v3"])
        text = s2_guidance.instructions()
        self.assertEqual(text, s2_guidance.instructions("v3"))
        self.assertEqual(re.findall(r" \((\d)\) ", text), ["1", "2", "3", "4", "5", "6"])
        self.assertIn("only after a fresh view confirms the part is open (lid visibly raised, drawer out)", text)
        self.assertIn("re-approach and press again before holding", text)
        self.assertIn("grasp and lift, then confirm the hold in a fresh view", text)
        self.assertIn("but the grasp check comes first", text)
        # The two concrete figures the module docstring states.
        self.assertIn("a closing gripper needs about 60 rows", text)
        self.assertIn("For thin or flat objects (coin, straw, card)", text)
        self.assertIn(" (6) For hang and insert goals", text)
        for phrase in TASK_WORDS + REMOVED[1:]:
            self.assertNotIn(phrase, text)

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
                                                          s2_manipulation_guidance_version='v3'), TRASH)
        scrub = lambda text: re.sub(r"/\S*?/run/", "<run>/", text)  # noqa: E731
        self.assertEqual(record["prompt"], base["prompt"])
        self.assertEqual(scrub(instructions), scrub(base_instructions))
        self.assertNotIn("end the approach at the pre-grasp pose", base_instructions)
        self.assertNotIn("Manipulation preferences", base_instructions)

    def test_the_evaluated_texts_reach_the_instructions(self):
        on = {'chunk_dispatch': True, 'keepalive_hold_s': 85, 'keepalive_notice': True,
              's2_manipulation_guidance': True, 'w34_profile': 'v4a'}
        _, without_note = start_workbench(self, on, TRASH)
        _, instructions = start_workbench(self, dict(on, program_run_libraries_note=True), TRASH)
        self.assertIn("end the approach at the pre-grasp pose", instructions)
        self.assertIn(dispatch_budget.KEEPALIVE_CLAUSES["v2"], instructions)
        self.assertIn(s2_guidance.TEXTS["v3"], instructions)
        self.assertIn(PROGRAM_RUN_LIBRARIES_NOTE, instructions)
        self.assertNotIn(PROGRAM_RUN_LIBRARIES_NOTE, without_note)
        for phrase in REMOVED:
            self.assertNotIn(phrase, instructions)


if __name__ == "__main__":
    unittest.main()
