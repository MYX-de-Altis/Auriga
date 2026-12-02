"""The episode summary names the run's protocol as its manifest does (factory.run_provenance), and that protocol
names the authority of an ended native terminal that declares none (scoring.terminal_authority): RoboDojo
robodojo_environment, RoboCasa robocasa_environment, RoboColiseum robocoliseum_environment. Summaries written by the
evaluated RoboColiseum Season II revision 59e0cb8 (runtime_protocol robodojo-native-v1) and by intermediate revisions
(robocoliseum-corobot-request-v1) still classify with robodojo_environment, as they were."""
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest

from auriga.apps.evaluation.episode import episode_summary, runtime_protocol
from auriga.apps.library.scoring import classify_episode_result, terminal_authority
from auriga.core.storage.store import Store
from auriga.robot.backends import factory

IDENTITY = dict(run_id="synthetic-summary", episode_id="episode", env_instance_id="environment", env_generation=1)
CAPABILITIES = dict(robodojo={}, robocasa=dict(data_origin="robocasa_runtime", runtime_protocol="robocasa-native-v1"),
                    robocoliseum=dict(data_origin="geniesim_corobot", runtime_protocol="robocoliseum-corobot-request-v1"))
# The official episode end as the RoboColiseum bridge records it (no authority of its own).
ENDED = dict(ended=True, reason="native_episode_ended", source="official_episode_done", native_action_count=12)


def harness(environment, **extra):
    return SimpleNamespace(config=SimpleNamespace(backend=SimpleNamespace(environment=environment)),
                           capabilities=CAPABILITIES.get(environment, {}), action_count=1, **extra)


def season2_authority(terminal):
    """scoring.classify_episode_result's rule at 59e0cb8 (the evaluated RoboColiseum Season II revision)."""
    return terminal.get("authority", "robodojo_environment") if terminal.get("ended") is True else "harness"


class SummaryProvenanceTests(unittest.TestCase):
    def summary(self, environment, terminal):
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory), dict(IDENTITY))
            try:
                store.set_state("runtime", "native_episode", terminal)
                session = SimpleNamespace(thread_id="thread", turn_result={"status": "completed"}, model="m",
                                          provider="p", price_card=None, backend_kind="codex")
                result = episode_summary(store, store.identity, session,
                                         harness(environment, wait_stop_reason="native_episode_ended"),
                                         benchmark=True, final_status="completed", started_at=time.monotonic())
                return result, store.read_state("runtime", "native_episode")
            finally:
                store.close()

    def test_summary_runtime_protocol_is_the_manifest_provenance(self):
        for environment, expected in (("robodojo", "robodojo-native-v1"), ("robocasa", "robocasa-native-v1"),
                                      ("robocoliseum", "robocoliseum-native-v1")):
            with self.subTest(environment=environment):
                self.assertEqual(runtime_protocol(harness(environment)), expected)
                self.assertEqual(expected, factory.run_provenance(environment, CAPABILITIES[environment])[1])
                summary, _ = self.summary(environment, dict(ENDED))
                self.assertEqual(summary["runtime_protocol"], expected)
        # Without a configuration the capabilities decide, with RoboDojo's default.
        self.assertEqual(runtime_protocol(SimpleNamespace(capabilities={"runtime_protocol": "robocasa-native-v1"})),
                         "robocasa-native-v1")
        self.assertEqual(runtime_protocol(SimpleNamespace()), "robodojo-native-v1")

    def test_terminal_authority_follows_the_runtime_protocol(self):
        for environment, expected in (("robodojo", "robodojo_environment"), ("robocasa", "robocasa_environment"),
                                      ("robocoliseum", "robocoliseum_environment")):
            with self.subTest(environment=environment):
                summary, stored = self.summary(environment, dict(ENDED))
                self.assertEqual(summary["termination_authority"], expected)
                self.assertEqual(stored, ENDED)                       # the run's own record is unchanged
                self.assertEqual(summary["native_episode"], ENDED)    # and so is the summary's copy
        # A terminal that names its own authority keeps it in every environment.
        for environment in ("robodojo", "robocasa", "robocoliseum"):
            with self.subTest(declared=environment):
                summary, _ = self.summary(environment, dict(ENDED, authority="other_environment"))
                self.assertEqual(summary["termination_authority"], "other_environment")
                self.assertEqual(summary["native_episode"], dict(ENDED, authority="other_environment"))

    def test_scored_robocoliseum_failures_keep_their_outcome_and_archived_authority(self):
        evaluation = dict(benchmark=True, valid_episode=True, task_success=False, normalized_score=0.25,
                          termination_reason="native_episode_ended", cleanup_status="completed",
                          infrastructure_error=None)
        cases = (("new", "robocoliseum-native-v1", "robocoliseum_environment"),
                 ("59e0cb8", "robodojo-native-v1", season2_authority(ENDED)),          # the evaluated revision
                 ("intermediate", "robocoliseum-corobot-request-v1", season2_authority(ENDED)))
        for name, protocol, authority in cases:
            with self.subTest(summary=name):
                result = classify_episode_result(dict(evaluation, runtime_protocol=protocol,
                                                      native_episode=dict(ENDED)), "completed")
                # The authority is a label only: the outcome and score are those of the 59e0cb8 classification.
                self.assertEqual((result["primary_outcome"], result["scored_episode"], result["task_success"]),
                                 ("scored_failure", True, False))
                self.assertEqual((result["termination_authority"], result["failure_reason"]["authority"]),
                                 (authority,) * 2)
                self.assertEqual(terminal_authority(dict(runtime_protocol=protocol), ENDED), authority)
        self.assertEqual(season2_authority(ENDED), "robodojo_environment")


if __name__ == "__main__":
    unittest.main()
