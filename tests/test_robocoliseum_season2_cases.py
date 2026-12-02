"""Season II local case builder (auriga/apps/robocoliseum/season2.py).

The fixture holds ten jobs (one per robot) of a 150-job reference list: instances 0, 1 and 2 of the 50 Season II
tasks, as an external launcher wrote them, with the fields this tree no longer has (all at their off values) left
out. The builder must choose the same robot and render the same ``robocoliseum`` section for each of them; the only
difference is the rows timeout that the Newton and MuJoCo profiles gained after that list was written
(default_timeout_policy 'rows').
"""
from copy import deepcopy
import contextlib
import io
import json
from pathlib import Path
import unittest

from auriga.apps.robocoliseum import season2
from auriga.apps.robocoliseum.protocol import CONDITIONS, validate_case
from auriga.core.config import Config

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "tests/fixtures/robocoliseum/season2-local-jobs.jsonl"
# Profile keys added after the reference list was written (the Newton and MuJoCo rows timeout).
LATER = {"g2_crsb_wuji_newton": {"default_timeout_policy": "rows", "timeout_s_per_row": 2.0},
         "g2_crsb_wuji_mujoco": {"default_timeout_policy": "rows", "timeout_s_per_row": 1.0}}


class TaskListTests(unittest.TestCase):
    def test_the_task_list_has_the_50_season2_tasks(self):
        tasks = season2.load_tasks()
        self.assertEqual(len(tasks), 50)
        self.assertEqual(len({item["short"] for item in tasks}), 50)
        families = {item["family"] for item in tasks}
        self.assertEqual(families, {"crsemb", "finemanip", "wbc", "dexmanip"})
        for item in tasks:
            with self.subTest(task=item["task"]):
                embodiment = season2.embodiment_for(item["task"], item["runtime"])
                self.assertIn(embodiment, json.loads(season2.PROFILES.read_text())["profiles"])

    def test_the_plan_covers_three_instances_of_every_task(self):
        jobs = season2.plan(season2.load_tasks(), [0, 1, 2], model="m")
        self.assertEqual(len(jobs), 150)
        self.assertEqual(len({job["name"] for job in jobs}), 150)
        self.assertTrue(all(job["overrides"]["submission_compliance"] for job in jobs))
        self.assertTrue(all(job["overrides"][season2.WAIVER] for job in jobs))
        self.assertFalse(any(season2.WAIVER in job["overrides"]
                             for job in season2.plan(season2.load_tasks()[:2], [0], model="m", waiver=False)))


class PublishedJobsTests(unittest.TestCase):
    def test_the_builder_reproduces_the_published_jobs(self):
        jobs = [json.loads(line) for line in JOBS.read_text().splitlines()]
        self.assertEqual(len(jobs), 10)
        tasks = {item["task"]: item for item in season2.load_tasks()}
        for job in jobs:
            with self.subTest(task=job["task"], instance=job["instance"]):
                mine, = season2.plan([tasks[job["task"]]], [job["instance"]], model=job["model"])
                self.assertEqual((mine["task"], mine["sub"], mine["emb"], mine["instance"], mine["model"]),
                                 (job["task"], job["sub"], job["emb"], job["instance"], job["model"]))
                self.assertEqual(mine["overrides"], dict(job["overrides"], **LATER.get(job["emb"], {})))


class CaseTests(unittest.TestCase):
    def test_the_policy_document_loads_under_compliance_with_the_case_model(self):
        job, = season2.plan([season2.load_tasks()[0]], [1], model="served-model-1")
        document = season2.policy_document(job, auriga_root=ROOT, genie_root="/genie")
        self.assertEqual(document["model"]["name"], "served-model-1")
        self.assertFalse(document["features"]["sandbox_enabled"])
        config = Config.from_dict(document)
        self.assertTrue(config.robocoliseum.submission_compliance)
        self.assertEqual(config.robocoliseum.control_binding,
                         str(ROOT / "third_party/robocoliseum/native-control-G2_omnipicker.json"))
        self.assertEqual(config.robocoliseum.ik_sdk, "/genie/source/geniesim_benchmark/src/geniesim_benchmark/"
                                                     "utils/IK-SDK")

    def test_the_case_may_name_its_model_but_no_other_budget(self):
        import test_robocoliseum_evaluation as fixtures
        case = fixtures.make_case(ROOT)
        case["policy"]["config_snapshot"] = {"robocoliseum": {}}
        validate_case(case, check_paths=False)
        case["budgets"]["model"] = "served-model-1"
        validate_case(case, check_paths=False)
        for change in ({"reasoning_effort": "low"}, {"episode_wall_limit_s": 60}, {"model": "bad model"},
                       {"extra": 1}):
            bad = deepcopy(case)
            bad["budgets"].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "frozen_method_configuration"):
                validate_case(bad, check_paths=False)
        self.assertEqual(CONDITIONS["auriga"]["model"], "gpt-6-astra")  # the default when a case names none

    def test_plan_only_prints_the_plan(self):
        with contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(season2.main(["--plan-only", "--task", "g2op-hang", "--instances", "0,2",
                                           "--model", "served-model-1"]), 0)
        jobs = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual([job["name"] for job in jobs], ["s2-g2op-hang-i0", "s2-g2op-hang-i2"])
        self.assertEqual({job["model"] for job in jobs}, {"served-model-1"})


if __name__ == "__main__":
    unittest.main()
