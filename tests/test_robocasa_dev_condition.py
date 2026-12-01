"""configs/robocasa-dev.json, the development condition: the compliant worker under the official horizon with the
public task rules, the step receipts and estimates and the executor's motion and carry-safety switches.

Each package has its own tests (test_robocasa_task_rules, test_robocasa_carry_safety, test_robocasa_step_economy), the
file's settings are pinned in test_config RoboCasaConfigFileTests and its startup payload in
test_robocasa_identity_render DevPayloadTests. Here: the worker receives the horizon and every executor switch of the
condition, the robot_action contract states carry safety after the step economy (api_version 2.2), and a program with
carry safety's stage field runs through the Workbench on the fixture kitchen under the official horizon and the public
task rules, where a stage field the contract does not publish is refused. CPU only.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

from auriga.robot.backends.robocasa import worker
from test_config import robocasa_file

CONDITION = 'robocasa-dev.json'
EXECUTOR_FLAGS = ['--stage-step-receipts', '--preview-step-estimates', '--speed-control', '--step-economy',
                  '--carry-safety']


class DevConditionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_the_worker_receives_the_horizon_and_every_executor_switch(self):
        from auriga.robot.backends.factory import create_backend
        config = robocasa_file(CONDITION, self.root).with_overrides(
            {'backend': {'root': str(self.root), 'python': sys.executable}, 'run': {'task': 'OpenDrawer', 'seed': 2}})
        command = create_backend(config=config, run_dir=self.root / 'w').command()
        self.assertEqual(command[command.index('--horizon') + 1], 'official')
        self.assertEqual(command[-len(EXECUTOR_FLAGS) - 1:], ['--object-table'] + EXECUTOR_FLAGS)
        parsed = worker.parse_args(command[command.index('-m') + 2:])
        self.assertEqual((parsed.horizon, parsed.object_table, parsed.stage_step_receipts, parsed.preview_step_estimates,
                          parsed.speed_control, parsed.step_economy, parsed.carry_safety),
                         ('official', True, True, True, True, True, True))

    def test_the_contract_states_carry_safety_after_the_step_economy(self):
        from auriga.apps.gateway.workbench import _robocasa_tool_specs
        from auriga.runtime.tools.plugins import robocasa as plugin
        action = next(spec for spec in _robocasa_tool_specs(robocasa_file(CONDITION, self.root), None)
                      if spec.name == 'robot_action')
        self.assertEqual(action.api_version, '2.2')
        description = action.definition['description']
        positions = [description.index(text) for text in ('Step economy is on', plugin.carry_safety_description())]
        self.assertEqual(positions, sorted(positions))
        # The step parts as speed control, step economy and carry safety change them.
        self.assertIn(plugin.stage_steps_text(True, True, True), description)
        fields = action.definition['inputSchema']['properties']['stages']['items']['properties']
        self.assertLessEqual({'speed_preset', 'speed_scale', 'accept_insecure_grasp'}, set(fields))
        self.assertEqual(list(fields['stall_guard']['properties']), ['window_steps', 'min_progress_m'])
        # chunk_deg: carry safety's rule for a held object.
        self.assertIn('Carry safety: a twist that starts', fields['chunk_deg']['description'])


class Python310WorkerTests(unittest.TestCase):
    """The worker subprocess under the RoboCasa interpreter (Python 3.10) with the condition's executor switches, behind
    the real backend and Harness: the flags reach it, and carry safety's stage field passes its check."""

    @classmethod
    def setUpClass(cls):
        from test_robocasa_backend import python310
        cls.python, reason = python310()
        if reason:
            raise unittest.SkipTest(reason)

    def test_the_executor_switches_reach_the_worker(self):
        from test_robocasa_backend import FixtureWorker, stage_action
        switches = dict(stage_step_receipts=True, preview_step_estimates=True, speed_control=True, step_economy=True,
                        carry_safety=True)
        fixture = FixtureWorker(self, python=self.python, robocasa=switches)
        harness = fixture.harness()
        self.assertEqual((fixture.command[0], fixture.command[-len(EXECUTOR_FLAGS):]), (self.python, EXECUTOR_FLAGS))
        receipt = harness.execute(stage_action(harness, "py310-dev", [
            {"kind": "move_relative", "delta_m": [0.0, 0.0, 0.05]},
            {"kind": "wait", "steps": 2, "accept_insecure_grasp": True}]))["receipt"]
        self.assertEqual(receipt["status"], "completed")
        result = receipt["primitive_result"]
        self.assertEqual(result["ignored_fields"], [dict(stage=1, field="accept_insecure_grasp",
                                                         reason="applies only to base")])
        self.assertEqual(sum(row["native_steps"] for row in result["stages"]), receipt["executed_native_steps"])


class DevWorkbenchTests(unittest.IsolatedAsyncioTestCase):
    def workbench(self, *args, **kwargs):
        from test_robocasa_workbench import WorkbenchHookTests
        return WorkbenchHookTests.workbench(self, *args, **kwargs)

    async def test_a_program_with_carry_safetys_field_runs_under_the_horizon_and_the_public_task_rules(self):
        from auriga.cortex.context.public_task_rules import robocasa_public_task_rules
        from test_robocasa_workbench import WorkbenchHookTests
        workbench, _, prompt, manifest = await WorkbenchHookTests.start(self, CONDITION)
        harness = workbench.harness
        rules = robocasa_public_task_rules('OpenDrawer')
        self.assertEqual(prompt.count(rules['text']), 1)
        self.assertEqual(manifest['public_task_rules'], rules)
        self.assertEqual(harness.capabilities['action_budget']['native_step_limit'], 750)
        self.assertEqual(harness.robot.command[-len(EXECUTOR_FLAGS):], EXECUTOR_FLAGS)
        tools = {tool['name']: tool for tool in manifest['tool_catalog']['tools']}
        self.assertEqual(tools['robot_action']['api_version'], '2.2')
        correlation = dict(thread_id='thread', turn_id='turn', tool_call_id='plan')
        self.assertTrue(harness.invoke('task_plan', {'operation': 'submit', 'plan': 'move', 'ledger': []}, correlation,
                                       role='actor').success)
        # The tool schema refuses a stage field the contract does not publish (stall_guard.max_steps) before anything
        # moves.
        from auriga.core.tool_errors import ToolInputError
        with self.assertRaises(ToolInputError) as raised:
            harness.invoke('robot_action', {'stages': [{'kind': 'move_relative', 'delta_m': [0.0, 0.0, 0.05],
                                                        'stall_guard': {'max_steps': 10}}]},
                           dict(correlation, tool_call_id='refused'), role='actor')
        self.assertEqual(raised.exception.code, 'invalid_tool_arguments')
        self.assertIn('/stages/0/stall_guard', raised.exception.field_path)
        self.assertEqual(harness.robot.adapter.native_steps, 0)
        # Carry safety's stage field passes the tool schema, the handler and the worker: accept_insecure_grasp ignored
        # on a wait, as on any stage kind it does not act on.
        stages = [{'kind': 'move_relative', 'delta_m': [0.0, 0.0, 0.05]},
                  {'kind': 'wait', 'steps': 2, 'accept_insecure_grasp': True}]
        receipt = harness.invoke('robot_action', {'stages': stages}, dict(correlation, tool_call_id='act'),
                                 role='actor').data['receipt']
        self.assertEqual(receipt['status'], 'completed')
        result = receipt['primitive_result']
        self.assertEqual(result['ignored_fields'], [dict(stage=1, field='accept_insecure_grasp',
                                                         reason='applies only to base')])
        self.assertEqual(sum(row['native_steps'] for row in result['stages']), receipt['executed_native_steps'])
        self.assertEqual(receipt['action_budget']['native_steps_remaining'], 750 - receipt['executed_native_steps'])


if __name__ == '__main__':
    unittest.main()
