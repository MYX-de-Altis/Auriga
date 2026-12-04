"""wall_oss.atom_l1_use: 'every' keeps the atom_l1_v1 actor text, 'suited' swaps the use paragraph only."""
import re
import unittest

from auriga.cortex.context import atom_delegation_gate as gate
from auriga.cortex.context import delegation_gate


class AtomL1UseText(unittest.TestCase):
    def test_default_is_every_and_unchanged(self):
        self.assertEqual(gate.tool_description_l1(), gate.tool_description_l1(use="every"))
        self.assertEqual(gate.developer_text_l1(), gate.developer_text_l1(use="every"))
        self.assertIn(gate._render(gate.USE_L1, 2000, 24, 1, 0.8), gate.tool_description_l1())
        self.assertNotIn("loose end tolerance", gate.tool_description_l1())
        self.assertNotIn("loose end tolerance", gate.developer_text_l1())

    def test_suited_swaps_only_the_use_paragraph(self):
        for global_task in gate.GLOBAL_TASK_MODES:
            every = gate.tool_description_l1(global_task=global_task)
            suited = gate.tool_description_l1(global_task=global_task, use="suited")
            self.assertEqual(suited, every.replace(gate.USE_L1, gate.USE_L1_SUITED))
            self.assertNotIn("Hand over every motion", suited)
            self.assertIn("Every call sends", suited)
            dev = gate.developer_text_l1(global_task=global_task, use="suited")
            self.assertIn("where the policy is suited", dev)
            self.assertNotIn("Hand over every motion", dev)
            self.assertNotIn("{", dev)
            self.assertIn(gate.DEVELOPER_L1_SENT[global_task], dev)

    def test_suited_names_no_benchmark_task(self):
        words = set(re.findall(r"[a-z]+", (gate.USE_L1_SUITED + gate.DEVELOPER_L1_SUITED).lower()))
        for word in ("mug", "toast", "pen", "tube", "charger", "coin", "tower", "screw", "bottle", "bowl"):
            self.assertNotIn(word, words)
            self.assertNotIn(word + "s", words)

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            gate.tool_description_l1(use="sometimes")
        with self.assertRaises(ValueError):
            gate.developer_text_l1(use="sometimes")

    def test_gate_dispatch_reads_the_fifth_setting(self):
        suited = delegation_gate.tool_description("atom_l1_v1", atom=(32, "episode", "fixed", "send", "suited"))
        self.assertEqual(suited, gate.tool_description_l1(use="suited"))
        self.assertEqual(delegation_gate.tool_description("atom_l1_v1", atom=(32, "episode", "fixed", "send")),
                         gate.tool_description_l1())

        class Settings:
            replan_steps = 24
            atom_l1_monitor_every_chunks = 1
            atom_memory = "episode"
            atom_level_updates = "fixed"
            atom_global_task = "send"
            atom_l1_use = "suited"
        self.assertEqual(delegation_gate.atom_settings(Settings())[4], "suited")
        del Settings.atom_l1_use
        self.assertEqual(delegation_gate.atom_settings(Settings())[4], "every")


if __name__ == "__main__":
    unittest.main()
