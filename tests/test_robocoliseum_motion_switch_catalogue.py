"""Cross-switch regressions for the G2 motion switches: the tool catalogue with every switch off and with the
motion options on together."""
import unittest

from auriga.robot.backends.robocoliseum.contract import wait_definition as base_wait_definition
from auriga.robot.backends.robocoliseum.wait_contract import WAIT_DESCRIPTION
from auriga.runtime.actions import robocoliseum as g2_tool
from test_robocoliseum_motion_extensions import IntegrationCase

ALL_ON = dict(ik_seeds='multi', ik_alternatives=True)


class CatalogueTests(IntegrationCase):
    def test_all_switches_off_keep_both_tool_definitions(self):
        harness = self.make_harness(self)
        action = harness.tool_registry.spec('robot_action', role='actor').definition
        wait = harness.tool_registry.spec('robot_wait', role='actor').definition
        self.assertEqual(action, g2_tool.definition(None))
        self.assertEqual(wait, base_wait_definition(harness.config.robocoliseum.action_timeout_s,
                                                    WAIT_DESCRIPTION))

    def test_all_switches_on_expose_every_option_once(self):
        harness = self.make_harness(self, **ALL_ON)
        schema = harness.tool_registry.spec('robot_action', role='actor').definition['inputSchema']
        for name in ('ik_seeds', 'max_alternatives', 'alternative_z_offsets_m', 'alternative_tilt_deg',
                     'alternative_yaw_deg'):
            self.assertIn(name, schema['properties'])
        for name in ('path', 'line_max_step_m', 'eef_reference'):
            self.assertNotIn(name, schema['properties'])
        self.assertNotIn('until_still', schema['properties']['stages']['items']['properties'])
        wait = harness.tool_registry.spec('robot_wait', role='actor').definition['inputSchema']
        self.assertNotIn('checks', wait['properties'])


if __name__ == "__main__":
    unittest.main()
