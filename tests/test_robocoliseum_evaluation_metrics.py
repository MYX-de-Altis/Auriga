"""Model labels, token usage, tool calls and native rows stay separate."""
from pathlib import Path
import tempfile
import unittest

from auriga.apps.robocoliseum.metrics import read_metrics


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_native_validation_has_zero_calls_and_no_requested_model(self):
        result = read_metrics({"native_validation": {"kind": "motion"}, "condition": "auriga",
                               "budgets": {"model": "gpt-6-astra"}}, self.root)
        self.assertEqual(result["model_calls"], 0)
        self.assertIsNone(result["requested_model"])
        self.assertEqual(result["reported_models"], [])

    def test_missing_telemetry_does_not_invent_zero_usage(self):
        result = read_metrics({"condition": "auriga", "budgets": {"model": "gpt-6-astra"}}, self.root)
        self.assertFalse(result["telemetry_available"])
        self.assertIsNone(result["model_response_count"])
        self.assertEqual(result["requested_model"], "gpt-6-astra")
        self.assertNotIn("token_usage", result)


if __name__ == "__main__":
    unittest.main()
