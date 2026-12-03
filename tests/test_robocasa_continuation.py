"""RoboCasa continuation turns: the neutral text and the budgeted neutral wording of the development and official
conditions, and the v1 package's turns of the technical-report condition (robocasa.legacy_continuation).

After an actor turn ends before the native terminal a RoboCasa run sends the neutral continuation text, the recovery
context with the native-step budget of the official horizon and the budgeted neutral advice, with RoboCasa stage
previews in the tested-candidate ledger. The comparison runs the real continuation loop and Store on a scripted
episode (scripts/robocasa_continuation_render.py) against the recorded render of the development condition
(tests/fixtures/robocasa_dev_continuation.json).
"""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from auriga.apps.evaluation.episode import (BENCHMARK_CONTINUATION, NEUTRAL_CONTINUATION, ContinuationPolicy,
                                             continuation_policy)
from auriga.apps.gateway.workbench import _continuation_policy
from auriga.core.config import Config
from auriga.cortex.supervision import recovery_guidance as guidance
from auriga.cortex.supervision.actor_stall import ActorProgressTracker
from auriga.cortex.supervision.recovery_evidence import completed_turn_evidence

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/fixtures/robocasa_dev_continuation.json"
# The technical-report condition's turns: byte for byte those of revision 48f64ee's v1-parity condition.
REPORT_GOLDEN = ROOT / "tests/fixtures/robocasa_report_continuation.json"
# Lower-case words a compliant continuation turn never contains: success, completion and termination wording, the
# unfinished-task text and step-limit statements that would describe how the episode ends.
FORBIDDEN_CONTINUATION_WORDS = ("success", "succeed", "complet", "finish", "terminat", "done", "unfinished",
                                "完成", "no native-step limit", "episode ends", "ended")
# ARX/RoboDojo recovery wording with no RoboCasa counterpart: the required final return to home, the optional settling
# step limit and batch or cost-preview semantics of the unified ARX robot_action.
ARX_RECOVERY_WORDS = ("return", "home", "settl", "batch", "cost preview")


def load_render():
    spec = importlib.util.spec_from_file_location("robocasa_continuation_render",
                                                  ROOT / "scripts/robocasa_continuation_render.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def config(name):
    """configs/<name> as the gateway layers it, without a machine-local configs/auriga.local.json."""
    with mock.patch("auriga.core.config.LOCAL_CONFIG_PATH", ROOT / "configs/no-local-config.json"):
        return Config.load(ROOT / "configs" / name, environ={})


class ContinuationTurnTests(unittest.TestCase):
    def test_the_development_and_official_conditions_send_the_recorded_turns(self):
        golden = json.loads(GOLDEN.read_text())
        self.assertEqual(golden["tree"], "port")
        render = load_render()
        for name in ("robocasa-dev.json", "robocasa-official.json"):
            rendered = render.render_continuations(ROOT / "configs" / name, ignore_local_config=True)
            with self.subTest(config=name):
                self.assertEqual(rendered["tree"], "port")
                self.assertEqual(rendered["scenarios"], golden["scenarios"])          # byte for byte, every turn
        for name, expected in golden["scenarios"].items():
            with self.subTest(scenario=name):
                self.assertGreaterEqual(len(expected["turns"]), 5)

    def test_the_report_condition_sends_the_v1_turns(self):
        golden = json.loads(REPORT_GOLDEN.read_text())
        rendered = load_render().render_continuations(ROOT / "configs/robocasa-report.json", ignore_local_config=True)
        self.assertEqual(json.dumps(rendered["scenarios"]), json.dumps(golden["scenarios"]))   # every turn, key order
        turns = golden["scenarios"]["recovery_evidence"]["turns"]
        # The unfinished-task text and the recovery advice without native-step budgets (no limit is declared).
        self.assertTrue(all(turn.startswith(BENCHMARK_CONTINUATION + "\nRecovery context: ")
                            and turn.endswith(guidance.UNBUDGETED_EVIDENCE_INSTRUCTIONS) for turn in turns))
        self.assertTrue(all("action_budget" not in turn for turn in turns))
        self.assertEqual(_continuation_policy(config("robocasa-report.json")),
                         ContinuationPolicy(BENCHMARK_CONTINUATION, unbudgeted_recovery=True))

    def test_the_official_horizon_sends_the_budgeted_neutral_wording_with_the_remaining_steps(self):
        port = load_render().render_continuations(ROOT / "configs/robocasa-dev.json", ignore_local_config=True)
        turns = port["scenarios"]["recovery_evidence"]["turns"]
        bounded = port["scenarios"]["bounded_only"]["turns"]
        self.assertTrue(turns and bounded)
        budget = '"action_budget":{"native_steps_limit":750,"native_steps_remaining":747,"native_steps_used":3}'
        self.assertTrue(all(turn.startswith(NEUTRAL_CONTINUATION + "\nRecovery context: ") and budget in turn
                            and turn.endswith(guidance.NEUTRAL_BUDGETED_EVIDENCE_INSTRUCTIONS) for turn in turns))
        self.assertTrue(all(budget in turn and turn.endswith(guidance.NEUTRAL_BUDGETED_INSTRUCTIONS)
                            for turn in bounded))
        self.assertIn('"native_steps_remaining":747', turns[0].split("tested_recovery", 1)[1])
        contexts = port["scenarios"]["recovery_evidence"]["recovery_contexts"]
        self.assertEqual({context["action_budget"]["native_steps_remaining"] for context in contexts}, {747})
        for turn in turns + bounded:
            for word in FORBIDDEN_CONTINUATION_WORDS:
                self.assertNotIn(word, turn.lower())
        self.assertEqual(_continuation_policy(config("robocasa-dev.json")),
                         ContinuationPolicy(NEUTRAL_CONTINUATION, neutral_recovery=True))

    def test_neutral_recovery_wording_names_no_success_completion_or_termination(self):
        for text in (NEUTRAL_CONTINUATION, guidance.NEUTRAL_INSTRUCTIONS, guidance.NEUTRAL_EVIDENCE_INSTRUCTIONS,
                     guidance.NEUTRAL_BUDGETED_INSTRUCTIONS, guidance.NEUTRAL_BUDGETED_EVIDENCE_INSTRUCTIONS):
            for word in FORBIDDEN_CONTINUATION_WORDS:
                with self.subTest(text=text[:30], word=word):
                    self.assertNotIn(word, text.lower())
        # The budgeted wording is RoboCasa's own: no ARX final return, settling limit or batch cost.
        for text in (guidance.NEUTRAL_BUDGETED_INSTRUCTIONS, guidance.NEUTRAL_BUDGETED_EVIDENCE_INSTRUCTIONS):
            for word in ARX_RECOVERY_WORDS:
                with self.subTest(text=text[:30], word=word):
                    self.assertNotIn(word, text.lower())
            self.assertIn("native_steps_remaining", text)
        self.assertIn("return", guidance.INSTRUCTIONS)
        self.assertIn("settling", guidance.INSTRUCTIONS)
        # The other wordings do name such rules, which is why the RoboCasa one differs.
        self.assertIn("termination", guidance.INSTRUCTIONS)
        self.assertIn("success", guidance.EVIDENCE_INSTRUCTIONS)
        self.assertIn("success", guidance.UNBUDGETED_EVIDENCE_INSTRUCTIONS)


class ContinuationPolicyTests(unittest.TestCase):
    def test_the_run_config_chooses_the_policy(self):
        self.assertEqual(_continuation_policy(Config()), ContinuationPolicy())                 # RoboDojo: unchanged
        for name in ("robocasa-dev.json", "robocasa-official.json"):
            with self.subTest(config=name):
                self.assertEqual(_continuation_policy(config(name)),
                                 ContinuationPolicy(NEUTRAL_CONTINUATION, neutral_recovery=True))
        self.assertEqual(continuation_policy(object()), ContinuationPolicy())
        # RoboColiseum: the G2 text, never replaced by the home reminder (G2 has no home-pose completion rule).
        from auriga.apps.evaluation.episode import G2_CONTINUATION
        self.assertEqual(_continuation_policy(Config.from_dict({"backend": {"environment": "robocoliseum"}})),
                         ContinuationPolicy(G2_CONTINUATION, home_reminder=False))
        for text, home_reminder in ((None, False), ("x", "no")):
            with self.subTest(text=text, home_reminder=home_reminder), self.assertRaisesRegex(
                    ValueError, "invalid_continuation_policy"):
                ContinuationPolicy(text, home_reminder=home_reminder)


class UnbudgetedRecoveryWordingTests(unittest.TestCase):
    """The recovery wording without native-step budgets (generic harness API: ContinuationPolicy(unbudgeted_recovery=
    True)); no RoboCasa condition selects it."""

    def harness(self, capabilities, **budget):
        harness = mock.Mock(latest=dict(observation_id="obs1"), capabilities=capabilities)
        values = dict(native_steps_used=None, native_steps_limit=None, native_steps_remaining=None)
        harness.action_budget = lambda: dict(values, **budget)
        return harness

    def test_recovery_text_without_native_step_limit(self):
        harness = self.harness(dict(action_budget=dict(native_step_limit=None, source="robocasa_ignore_done")))
        evidence = dict(version="recovery-evidence-v1", native_steps_remaining=None, tested_candidates=[
            dict(label="stage_preview", status="unreachable", nominal_native_steps=None,
                 exceeds_episode_budget=False, native_steps_remaining=None)])
        context, prompt = guidance.recovery_guidance(harness, evidence=evidence, unbudgeted_wording=True)
        self.assertNotIn("action_budget", context)
        self.assertNotIn("native_steps_remaining", json.dumps(context))
        self.assertNotIn("budget", prompt.split("\n", 1)[1].lower())
        self.assertIn("no native-step limit", prompt)
        self.assertEqual(context["tested_recovery"]["tested_candidates"], [dict(label="stage_preview",
                                                                                status="unreachable")])
        # Without the run's selection the same backend keeps the budget wording and fields.
        context, prompt = guidance.recovery_guidance(harness, evidence=evidence)
        self.assertIn("action_budget", context)
        self.assertTrue(prompt.endswith(guidance.EVIDENCE_INSTRUCTIONS))
        # An unknown budget is not "no limit", and step-limited backends (RoboDojo) are unchanged.
        self.assertTrue(guidance.recovery_guidance(self.harness({}), unbudgeted_wording=True)[1]
                        .endswith(guidance.INSTRUCTIONS))
        limited = self.harness(dict(action_budget=dict(native_step_limit=100)), native_steps_used=5,
                               native_steps_limit=100, native_steps_remaining=95)
        context, prompt = guidance.recovery_guidance(limited, unbudgeted_wording=True)
        self.assertEqual(context["action_budget"]["native_steps_remaining"], 95)
        self.assertTrue(prompt.endswith(guidance.INSTRUCTIONS))

    def test_a_declared_limit_selects_the_budgeted_neutral_wording(self):
        declared = load_render().horizon_capabilities()
        limited = self.harness(declared, native_steps_used=40, native_steps_limit=750, native_steps_remaining=710)
        context, prompt = guidance.recovery_guidance(limited, neutral_wording=True)
        self.assertEqual(context["action_budget"], dict(native_steps_used=40, native_steps_limit=750,
                                                        native_steps_remaining=710))
        self.assertTrue(prompt.endswith(guidance.NEUTRAL_BUDGETED_INSTRUCTIONS))
        evidence = dict(version="recovery-evidence-v1", native_steps_remaining=710, tested_candidates=[
            dict(label="stage_preview", status="planned", nominal_native_steps=None, exceeds_episode_budget=False,
                 native_steps_remaining=710)])
        context, prompt = guidance.recovery_guidance(limited, evidence=evidence, neutral_wording=True)
        self.assertTrue(prompt.endswith(guidance.NEUTRAL_BUDGETED_EVIDENCE_INSTRUCTIONS))
        self.assertEqual(context["tested_recovery"]["native_steps_remaining"], 710)
        # Without a declared limit the neutral wording is unchanged.
        unlimited = self.harness(dict(action_budget=dict(native_step_limit=None, source="robocasa_ignore_done")))
        self.assertTrue(guidance.recovery_guidance(unlimited, neutral_wording=True)[1]
                        .endswith(guidance.NEUTRAL_INSTRUCTIONS))
        # The budget wording of the other conditions does not change with a declared limit.
        self.assertTrue(guidance.recovery_guidance(limited)[1].endswith(guidance.INSTRUCTIONS))
        self.assertTrue(guidance.recovery_guidance(limited, unbudgeted_wording=True)[1]
                        .endswith(guidance.INSTRUCTIONS))

    def test_declared_limit_and_advice(self):
        for capabilities, expected in ((dict(action_budget=dict(native_step_limit=None)), True),
                                       (dict(action_budget=dict(native_step_limit=300)), False),
                                       (dict(action_budget={}), False), ({}, False), (None, False)):
            with self.subTest(capabilities=capabilities):
                self.assertIs(guidance.declares_no_step_limit(capabilities), expected)
        self.assertEqual([guidance.advice(evidence=e, unbudgeted=u) for e in (False, True) for u in (False, True)],
                         [guidance.INSTRUCTIONS, guidance.UNBUDGETED_INSTRUCTIONS, guidance.EVIDENCE_INSTRUCTIONS,
                          guidance.UNBUDGETED_EVIDENCE_INSTRUCTIONS])
        for capabilities, expected in ((dict(action_budget=dict(native_step_limit=750)), True),
                                       (dict(action_budget=dict(native_step_limit=None)), False),
                                       (dict(action_budget=dict(native_step_limit=0)), False),
                                       (dict(action_budget=dict(native_step_limit=True)), False),
                                       (dict(action_budget={}), False), ({}, False), (None, False)):
            with self.subTest(capabilities=capabilities):
                self.assertIs(guidance.declares_step_limit(capabilities), expected)
        self.assertEqual([guidance.advice(evidence=e, neutral=True, budgeted=b) for e in (False, True)
                          for b in (False, True)],
                         [guidance.NEUTRAL_INSTRUCTIONS, guidance.NEUTRAL_BUDGETED_INSTRUCTIONS,
                          guidance.NEUTRAL_EVIDENCE_INSTRUCTIONS, guidance.NEUTRAL_BUDGETED_EVIDENCE_INSTRUCTIONS])
        self.assertEqual(guidance.advice(evidence=False, budgeted=True), guidance.INSTRUCTIONS)   # only with neutral


class _EvidenceStore:
    """Minimal store for completed_turn_evidence: tool calls, observations and native stage-preview events."""

    def __init__(self):
        self.calls, self.events = [], []
        self.observation = dict(observation_id="obs1", episode_id="ep", sim_step=40, robot_state_ref="artifact:s40")

    def records(self, kind):
        return {"observation": [self.observation], "tool_call": self.calls}.get(kind, [])

    def turn_preview_events(self, *, thread_id, turn_id, episode_id):
        return [e for e in self.events if e["correlation"]["turn_id"] == turn_id]

    def preview(self, turn, stages, status="unreachable", unreachable=("approach",)):
        correlation = dict(thread_id="t", turn_id=turn, tool_call_id="call-" + turn)
        self.calls.append(dict(correlation=correlation, params=dict(tool="robot_action",
                                                                    arguments=dict(mode="preview", stages=stages))))
        self.events.append(dict(type="action.stage_preview", correlation=correlation, payload=dict(
            status=status, observation_id="obs1", physics_advanced=False,
            stages=[dict(index=0, kind="grasp", reachable=status == "planned", unreachable_targets=list(unreachable))])))


class StagePreviewEvidenceTests(unittest.TestCase):
    def test_native_previews_are_tested_candidates_and_repeats_are_not_new_evidence(self):
        store, tracker = _EvidenceStore(), ActorProgressTracker(evidence_aware=True)
        grasp = [{"kind": "grasp", "position_m": [1.0, 0.0, 0.9]}]

        def turn(name):
            evidence = completed_turn_evidence(store, thread_id="t", turn_id=name, episode_id="ep", native_action_count=3)
            return evidence, tracker.observe(thread_id="t", turn_id=name, episode_id="ep", native_action_count=3,
                                             evidence=evidence)
        turn("base")
        store.preview("p1", grasp)
        evidence, first = turn("p1")
        self.assertEqual(len(evidence["candidates"]), 1)
        self.assertEqual((evidence["candidates"][0]["status"], evidence["candidates"][0]["reason"]),
                         ("unreachable", "unreachable:stage_0.approach"))
        self.assertEqual(first["idle_count"], 0)
        store.preview("p2", grasp)
        _, repeat = turn("p2")
        self.assertEqual(repeat["idle_count"], 1)                 # identical preview at the same state: no credit
        store.preview("p3", [dict(grasp[0], position_m=[0.9, 0.0, 0.9])], status="planned", unreachable=())
        _, changed = turn("p3")
        self.assertEqual(changed["idle_count"], 0)

    def test_only_a_physics_free_robot_action_preview_counts(self):
        store = _EvidenceStore()
        store.preview("p", [{"kind": "grasp", "position_m": [1.0, 0.0, 0.9]}])
        store.events[-1]["payload"]["physics_advanced"] = True
        self.assertEqual(completed_turn_evidence(store, thread_id="t", turn_id="p", episode_id="ep",
                                                 native_action_count=3)["candidates"], [])
        store.events[-1]["payload"]["physics_advanced"] = False
        store.calls[-1]["params"]["arguments"]["mode"] = "execute"
        self.assertEqual(completed_turn_evidence(store, thread_id="t", turn_id="p", episode_id="ep",
                                                 native_action_count=3)["candidates"], [])

    def test_the_store_selects_stage_previews_of_the_completed_turn(self):
        from auriga.core.storage.store import Store
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory), dict(run_id="r", episode_id="ep", env_instance_id="env", env_generation=1))
            try:
                for turn in ("t1", "t2"):
                    store.event("action.stage_preview", dict(status="planned"), dict(thread_id="th", turn_id=turn),
                                world_kind="internal")
                rows = store.turn_preview_events(thread_id="th", turn_id="t2", episode_id="ep")
                self.assertEqual([(row["type"], row["correlation"]["turn_id"]) for row in rows],
                                 [("action.stage_preview", "t2")])
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
