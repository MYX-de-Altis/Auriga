"""RoboCasa actor startup text (auriga/cortex/context/robocasa_guidance.py): the observation contract, domain guidance
and execution contract, and the shared actor instructions they plug into (the development and technical-report
conditions' startup payloads are pinned byte for byte by test_robocasa_identity_render), and the technical-report
condition's frozen texts within its startup golden."""
import json
from pathlib import Path
import unittest

from auriga.cortex.context import actor_instructions
from auriga.cortex.context import robocasa_guidance as guidance

# Words the texts never contain: task predicates, the success check, the episode end, a non-official camera. (The
# execution contract keeps the client API's own 'success' field and the rule that tool success is not physical success.)
NEVER = ("task_progress", "success_criteria", "_check_success", "terminal condition", "ends automatically", "navview",
         "not available for this backend")


REPORT_STARTUP = Path(__file__).with_name("fixtures") / "robocasa_report_startup.json"


class ReportTextTests(unittest.TestCase):
    """The technical-report condition's frozen startup texts (robocasa.legacy_observation_contract)."""

    def test_the_report_texts_are_the_startup_golden_bytes(self):
        instructions = json.loads(REPORT_STARTUP.read_text())["developer_instructions"]
        # The condition (request budget 100, object table on) appends the guidance after the ARX execution text.
        self.assertIn("\n\n" + guidance.report_guidance(request_limit=100, object_table=True) + "\n", instructions)
        self.assertIn("## Observation contract\n" + guidance.REPORT_OBSERVATION_CONTRACT + "\n\n## Run handoff policy",
                      instructions)

    def test_the_report_guidance_states_the_budget_the_task_feedback_and_the_episode_end(self):
        text = guidance.report_guidance(request_limit=180)
        self.assertIn("the episode has 180 model requests in total", text)
        self.assertIn("Each result includes task_progress (live success predicates); the episode ends automatically "
                      "when the task's _check_success() passes.", text)
        self.assertNotIn("object_table", text)
        self.assertEqual(guidance.report_guidance(request_limit=180, object_table=True),
                         text + "\n" + guidance.REPORT_OBJECT_TABLE_RULE)
        for limit in (None, 0, 1.5, True):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "native_guidance_requires_request_limit"):
                guidance.report_guidance(request_limit=limit)
        # The known defect is kept as measured: the contract says robot_action is unavailable.
        self.assertTrue(guidance.REPORT_OBSERVATION_CONTRACT.endswith("robot_action is not available for this backend."))


class GuidanceTextTests(unittest.TestCase):
    def test_guidance_states_the_run_budget_and_the_rules_of_the_published_tools(self):
        self.assertEqual(guidance.BENCHMARK_NAME, "RoboCasa365")
        plain = guidance.guidance(request_limit=100)
        self.assertIn("the episode allows 100 model responses in total", plain)
        for absent in NEVER + ("success", "target_px", "back_project_batch", "object_table", "harness source"):
            self.assertNotIn(absent, plain)
        self.assertIn("from the images and the measured robot state: tool results report what the robot did", plain)
        full = guidance.guidance(request_limit=100, world_points=True, object_table=True)
        self.assertIn(guidance.WORLD_POINT_RULE, full)
        self.assertIn("give a move/grasp/place/press stage target_px", full)
        self.assertIn("from the images, the measured robot state and the world points", full)
        self.assertTrue(full.endswith(guidance.OBJECT_TABLE_RULE))
        for absent in NEVER + ("success",):
            self.assertNotIn(absent, full)
        for limit in (None, 0, 1.5, True):
            with self.subTest(limit=limit), self.assertRaisesRegex(ValueError, "native_guidance_requires_request_limit"):
                guidance.guidance(request_limit=limit)

    def test_the_task_rules_sentence_lists_the_camera_images_first(self):
        # The rules state visible evidence (the sink's water stream, the burner flames, the coffee stream), so the
        # camera images head the evidence the sentence names.
        self.assertEqual(guidance.task_rules_rule(object_table=True, world_points=True),
                         "\n- Before ending a turn as complete, check every listed task success condition against "
                         "measured evidence (camera images, object_table, back_project_batch and the measured robot "
                         "state), and act on any condition that is not clearly met.")
        self.assertIn("evidence (camera images and the measured robot state)", guidance.task_rules_rule())
        self.assertIn("evidence (camera images, object_table and the measured robot state)",
                      guidance.task_rules_rule(object_table=True))
        options = dict(request_limit=100, object_table=True, world_points=True)
        plain = guidance.guidance(**options)
        self.assertEqual(guidance.guidance(**options, task_rules=True),
                         plain + guidance.task_rules_rule(object_table=True, world_points=True))

    def test_the_contract_names_what_the_run_delivers(self):
        plain = guidance.observation_contract(("agentview", "agentview_right", "wrist"))
        self.assertIn("RGB from the agentview, agentview_right and wrist cameras, the measured end-effector pose, "
                      "mobile-base pose, torso height and gripper finger opening", plain)
        self.assertIn("robot_action runs this backend's native stage programs", plain)
        self.assertIn("No object, fixture, contact or task state is delivered", plain)
        for absent in NEVER + ("success", "world point", "depth", "calibration"):
            self.assertNotIn(absent, plain)
        reads = ("back_project_batch", "query_world_map", "robot_action target_px", "object_table")
        points = guidance.observation_contract(("agentview",), world_points=reads)
        self.assertIn("RGB from the agentview camera, the measured end-effector pose, mobile-base pose, torso height and "
                      "gripper finger opening", points)
        self.assertIn("World points (world metres) are computed by the robot from each camera's rendered depth image and "
                      "that camera's intrinsics and pose at the same control step; they reach you only through "
                      "back_project_batch, query_world_map, robot_action target_px and object_table, and the depth images "
                      "and camera parameters are not delivered.", points)
        calibrated = guidance.observation_contract(("agentview",), world_points=reads[:1], calibration=True)
        self.assertIn("Each observation also carries each camera's intrinsics and world pose", calibrated)
        self.assertIn("and the depth images themselves are not delivered.", calibrated)
        # Without a first observation there are no published cameras to name.
        for cameras in ((), ("",), (None,)):
            with self.subTest(cameras=cameras), self.assertRaisesRegex(ValueError, "requires_published_cameras"):
                guidance.observation_contract(cameras)

    def test_world_point_tools_follow_the_published_catalog(self):
        def action(fields):
            return dict(name="robot_action", inputSchema=dict(properties=dict(stages=dict(items=dict(
                properties={name: {} for name in fields})))))
        self.assertEqual(guidance.world_point_tools({"robot_action": action(["kind"])}), ())
        catalog = {"object_table": {}, "query_world_map": {}, "back_project_batch": {},
                   "robot_action": action(["kind", "target_px"])}
        self.assertEqual(guidance.world_point_tools(catalog), guidance.WORLD_POINT_TOOLS)


class ExecutionContractTests(unittest.TestCase):
    def render(self, **options):
        return actor_instructions.instructions("CONTRACT", None, task=guidance.TASK_INSTRUCTIONS,
                                               execution=guidance.EXECUTION_INSTRUCTIONS, harness_source=False,
                                               **options)

    def test_the_robocasa_contract_replaces_the_arx_text_and_the_handoff_policy(self):
        text = self.render()
        self.assertTrue(text.startswith(guidance.TASK_INSTRUCTIONS + "\n## Task plan and current concerns\n"))
        self.assertTrue(text.endswith("\n## Observation contract\nCONTRACT"))
        for absent in ("## Run handoff policy", "## Motion planning", "## Coordinates and timing", "link6", "ARX",
                       "both arms", "plan_id", "geometry_query", "robot_wait", "grip_guard_preset", "Harness implementation",
                       "program action reviews") + NEVER:
            self.assertNotIn(absent, text)
        self.assertIn("robot_action is the only physical tool", text)
        self.assertIn("program_run cannot call robot_action", text)
        self.assertIn(actor_instructions.OPERATION_MEMORY_INSTRUCTIONS, text)
        # The shell sentence follows the sandbox mode, without the source pointer in either mode.
        self.assertIn("inside your sandbox.\nInstall Python packages with python3 -m pip;", text)
        local = self.render(source_root="/run/private/actor-source")
        self.assertIn("in your working directory.\nCode runs without OS sandbox isolation.", local)
        self.assertNotIn("/run/private/actor-source", local)
        self.assertNotIn("## Reusable experience", self.render(operation_memory=False))

    def test_the_shared_text_is_unchanged_by_default(self):
        default = actor_instructions.instructions("CONTRACT", "HANDOFF")
        self.assertTrue(default.startswith(actor_instructions.TASK_INSTRUCTIONS))
        self.assertIn(actor_instructions.INSTRUCTIONS, default)
        self.assertTrue(default.endswith("\n## Observation contract\nCONTRACT\n\n## Run handoff policy\nHANDOFF"))
        local = actor_instructions.instructions("C", "H", source_root="/src")
        self.assertIn("Read the public Harness implementation under /src.\n", local)
        self.assertNotIn("Read the public Harness implementation",
                         actor_instructions.instructions("C", "H", source_root="/src", harness_source=False))
        self.assertNotIn(actor_instructions.HARNESS_SOURCE_SENTENCE,
                         actor_instructions.instructions("C", "H", harness_source=False))


if __name__ == "__main__":
    unittest.main()
