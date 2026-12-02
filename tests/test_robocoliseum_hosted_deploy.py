"""Operator scripts of the hosted image (deploy/robocoliseum-hosted): route labels and host directories.

A route label selects only environment variable names (<LABEL>_BASE_URL, <LABEL>_API_KEY; primary: OPENAI_API_KEY)
and is recorded as model_route; AURIGA_JOBS_DIR and AURIGA_HOSTED_DIR (defaults ~/jobs, ~/hosted) place the operator
files. The scripts run here with stand-ins for python and id on PATH and with an exported `cd` function, so nothing
is started: no docker, systemd, model or job.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy/robocoliseum-hosted"
SCRIPTS = ("entrypoint.sh", "start_job.sh", "supervise_job.sh")
BASH = shutil.which("bash")


def route_vars(label):
    """(exit code, output) of the route_vars function of entrypoint.sh for ``label``."""
    body = re.search(r"^route_vars\(\) \{.*?^\}$", (DEPLOY / "entrypoint.sh").read_text(), re.S | re.M).group(0)
    done = subprocess.run([BASH, "-c", body + '\nroute_vars "$1"', "route_vars", label], capture_output=True,
                          text=True)
    return done.returncode, done.stdout.strip()


def stub(directory, name, text):
    path = Path(directory) / name
    path.write_text("#!/bin/sh\n" + text)
    path.chmod(0o755)


@unittest.skipUnless(BASH, "needs bash")
class RouteLabelTests(unittest.TestCase):
    def test_the_scripts_parse_and_share_one_route_mapping(self):
        for name in SCRIPTS + ("prepare_context.sh",):
            done = subprocess.run([BASH, "-n", str(DEPLOY / name)], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, name + done.stderr)
        bodies = {re.search(r"^route_vars\(\) \{.*?^\}$", (DEPLOY / name).read_text(), re.S | re.M).group(0)
                  for name in SCRIPTS}
        self.assertEqual(len(bodies), 1)

    def test_a_label_names_its_variables_and_only_labels_are_accepted(self):
        self.assertEqual(route_vars("relay1"), (0, "RELAY1_BASE_URL RELAY1_API_KEY"))
        self.assertEqual(route_vars("relay2"), (0, "RELAY2_BASE_URL RELAY2_API_KEY"))
        self.assertEqual(route_vars("primary"), (0, "PRIMARY_BASE_URL OPENAI_API_KEY"))
        self.assertEqual(route_vars("vendor_b2"), (0, "VENDOR_B2_BASE_URL VENDOR_B2_API_KEY"))
        # Labels become variable names, file names (<label>.key) and --failover-route fields (':'-separated).
        for label in ("", "Relay1", "1relay", "relay-1", "relay1:x", "a b", "$(id)", "relay1/..", "_x"):
            self.assertEqual(route_vars(label)[0], 1, label)

    def entrypoint(self, tmp, **environ):
        bin_dir = Path(tmp) / "bin"
        bin_dir.mkdir(exist_ok=True)
        stub(bin_dir, "python", 'printf "%s\\n" "$@"\n')
        stub(bin_dir, "id", "echo 1000\n")
        env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "HOME": str(tmp),
               "BASH_FUNC_cd%%": f'() {{ builtin cd "{tmp}"; }}', **environ}
        return subprocess.run([BASH, str(DEPLOY / "entrypoint.sh"), "agent", "--downlink-mbps", "20"], env=env,
                              capture_output=True, text=True, timeout=60)

    def test_the_entry_point_passes_the_label_and_its_variables_to_the_agent(self):
        with tempfile.TemporaryDirectory() as tmp:
            done = self.entrypoint(tmp, RELAY1_BASE_URL="http://127.0.0.1:9/v1")  # the default route, as before
            self.assertEqual(done.returncode, 0, done.stderr)
            args = done.stdout.split("\n")
            for flag, value in (("--endpoint-env", "RELAY1_BASE_URL"), ("--api-key-env", "RELAY1_API_KEY"),
                                ("--api-key-file", "/job/model.key"), ("--model-route", "relay1")):
                self.assertEqual(args[args.index(flag) + 1], value, flag)
            self.assertNotIn("--failover-route", args)
            self.assertEqual(args[-3:-1], ["--downlink-mbps", "20"])
            done = self.entrypoint(tmp, AURIGA_MODEL_ROUTE="vendor_b2", VENDOR_B2_BASE_URL="http://127.0.0.1:9/v1",
                                   AURIGA_FAILOVER_ROUTES="primary", PRIMARY_BASE_URL="http://127.0.0.1:8/v1")
            self.assertEqual(done.returncode, 0, done.stderr)
            args = done.stdout.split("\n")
            self.assertEqual(args[args.index("--endpoint-env") + 1], "VENDOR_B2_BASE_URL")
            self.assertEqual(args[args.index("--api-key-env") + 1], "VENDOR_B2_API_KEY")
            self.assertEqual(args[args.index("--model-route") + 1], "vendor_b2")
            self.assertEqual(args[args.index("--failover-route") + 1],
                             "primary:PRIMARY_BASE_URL:OPENAI_API_KEY:/job/failover-primary.key")
            refused = self.entrypoint(tmp, AURIGA_MODEL_ROUTE="Relay-1", RELAY1_BASE_URL="http://127.0.0.1:9/v1")
            self.assertEqual((refused.returncode, refused.stdout), (64, ""))
            self.assertIn("AURIGA_MODEL_ROUTE must be a route label", refused.stderr)
            missing = self.entrypoint(tmp, AURIGA_MODEL_ROUTE="vendor_b2")
            self.assertEqual(missing.returncode, 64)
            self.assertIn("set -e VENDOR_B2_BASE_URL=", missing.stderr)


@unittest.skipUnless(BASH, "needs bash")
class OperatorDirectoryTests(unittest.TestCase):
    def run_script(self, name, args, tmp, **environ):
        env = {"PATH": "/usr/bin:/bin", "HOME": str(Path(tmp) / "home"), "AURIGA_OPERATOR_ROOT": str(tmp),
               "AURIGA_PYTHON": "/usr/bin/false", "AURIGA_CHECKOUT": str(tmp), **environ}
        return subprocess.run([BASH, str(DEPLOY / name), *args], env=env, capture_output=True, text=True, timeout=60)

    def test_usage_prints_the_documented_variables(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, needed in (("start_job.sh", 3), ("supervise_job.sh", 2)):
                done = self.run_script(name, [], tmp)
                self.assertEqual(done.returncode, 64, name)
                text = done.stdout + done.stderr
                self.assertIn("AURIGA_HOSTED_DIR (default ~/hosted)", text, name)
                self.assertTrue(all(line.startswith("#") for line in text.splitlines()), name)  # the header only
            self.assertIn("AURIGA_JOBS_DIR (default ~/jobs)", self.run_script("start_job.sh", [], tmp).stdout)

    def test_start_job_reads_the_configured_jobs_directory_and_checks_its_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs = Path(tmp) / "state"
            jobs.mkdir()
            done = self.run_script("start_job.sh", ["abc", "tag", "relay1"], tmp, AURIGA_JOBS_DIR=str(jobs))
            self.assertEqual(done.returncode, 64)
            self.assertIn(f"job prefix abc matches 0 state files in {jobs}", done.stderr)
            done = self.run_script("start_job.sh", ["abc", "tag", "Relay1"], tmp, AURIGA_JOBS_DIR=str(jobs))
            self.assertEqual(done.returncode, 64)
            self.assertIn("ROUTE must be a route label", done.stderr)
            for variable, value in (("AURIGA_HOSTED_DIR", "hosted"), ("AURIGA_JOBS_DIR", f"{tmp}/with space")):
                done = self.run_script("start_job.sh", ["abc", "tag", "relay1"], tmp, **{variable: value})
                self.assertEqual(done.returncode, 64, variable)
                self.assertIn(variable, done.stderr)
            # Default: ~/jobs.
            done = self.run_script("start_job.sh", ["abc", "tag", "relay1"], tmp)
            self.assertIn(f"state files in {Path(tmp) / 'home/jobs'}", done.stderr)

    def test_supervise_job_logs_under_the_configured_hosted_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            hosted = Path(tmp) / "operator-hosted"
            done = self.run_script("supervise_job.sh", ["job1", "tag", "Bad,relay1"], tmp,
                                   AURIGA_HOSTED_DIR=str(hosted))
            self.assertEqual(done.returncode, 64)
            self.assertIn("unknown route Bad", (hosted / "supervise-job1.log").read_text())
            done = self.run_script("supervise_job.sh", ["job1", "tag", "Bad"], tmp)  # default ~/hosted
            self.assertEqual(done.returncode, 64)
            self.assertIn("unknown route Bad", (Path(tmp) / "home/hosted/supervise-job1.log").read_text())


if __name__ == "__main__":
    unittest.main()
