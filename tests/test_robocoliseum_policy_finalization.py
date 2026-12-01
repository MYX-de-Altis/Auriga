"""A terminal simulator must not kill the policy before it writes results."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

from auriga.apps.robocoliseum.runner import finish_policy_after_native


class PolicyFinalizationTests(unittest.TestCase):
    def test_policy_writes_result_after_native_exit_without_signal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'result.json'
            code = 'import json,time,sys;from pathlib import Path;print("ready",flush=True);time.sleep(.05);Path(sys.argv[1]).write_text(json.dumps({"completed":True}))'
            process = subprocess.Popen([sys.executable, '-c', code, str(path)], stdout=subprocess.PIPE, text=True)
            try:
                self.assertEqual(process.stdout.readline().strip(), 'ready')
                self.assertFalse(path.exists())
                result = finish_policy_after_native({'condition': 'auriga'}, process)
                self.assertEqual(result['status'], 'exited')
                self.assertEqual(result['exit_code'], 0)
                self.assertTrue(json.loads(path.read_text())['completed'])
            finally:
                process.stdout.close()
                if process.poll() is None:
                    process.kill(); process.wait()

    def test_unknown_condition_is_not_made_to_wait_for_process_exit(self):
        process = Mock(); process.poll.return_value = None
        result = finish_policy_after_native({'condition': 'other'}, process)
        self.assertEqual(result['status'], 'persistent_policy_server')
        process.wait.assert_not_called()

    def test_timeout_is_delivery_failure_not_a_fabricated_success(self):
        for case in ({'condition': 'auriga'}, {'condition': 'auriga', 'native_validation': True}):
            process = Mock(); process.poll.return_value = None
            process.wait.side_effect = subprocess.TimeoutExpired('policy', 30)
            result = finish_policy_after_native(case, process)
            self.assertEqual(result['status'], 'delivery_timeout')
            self.assertIsNone(result['exit_code'])
            process.wait.assert_called_once_with(timeout=30)

    def test_already_exited_failure_keeps_actual_exit_code(self):
        process = Mock(); process.poll.return_value = 1; process.returncode = 1
        result = finish_policy_after_native({'condition': 'auriga'}, process)
        self.assertEqual(result['exit_code'], 1)
        process.wait.assert_not_called()


if __name__ == "__main__":
    unittest.main()
