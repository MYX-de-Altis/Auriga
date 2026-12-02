"""The queue's fail-closed sandbox preflight (auriga/apps/evaluation/sandbox_preflight.py).

The check order, the host-fix messages and the probe parsing run on every host with the host probes stubbed. The
probes themselves run without a sandbox as negative controls (they must report what they can read). The real
boundary checks run only where the host provides them (``bubblewrap_user_namespaces``, ``program_isolation``) and
skip with the reason elsewhere; ``AURIGA_REQUIRE_SANDBOX_TESTS=1`` turns those skips into failures.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import agent_sandbox_golden_fixture as golden
from auriga.apps.evaluation import sandbox_preflight as preflight
from auriga.apps.evaluation.sandbox_preflight import SandboxPreflightError
from auriga.core.config import Config
from auriga.cortex.session.agent_sandbox import AgentSandbox
from support.host_capabilities import bubblewrap_user_namespaces, program_isolation, require
from test_config import robocasa_file

SANDBOXED = {"features": {"sandbox_enabled": True}}


def fake_bwrap(directory, output):
    path = Path(directory) / "bin" / "bwrap"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\necho '{output}'\n")
    path.chmod(0o755)
    return path


class PreflightOrderTests(unittest.TestCase):
    """Checks 1-4 with stubbed host probes; boundaries stubbed to record that they ran."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bwrap = fake_bwrap(self.root, "bubblewrap 0.11.1")
        self.config = Config.from_dict({"features": {"sandbox_enabled": True, "sandbox_bwrap": str(self.bwrap),
                                                     "sandbox_package_egress": False}})

    def run_checks(self, config=None, *, user_namespace=True, abi=1, groups=None, strict=True,
                   host_tools=("sudo", "setpriv")):
        calls = self.calls = []
        patches = [
            mock.patch.object(AgentSandbox, "_find_python_runtime", return_value=Path("/usr/bin/python3")),
            mock.patch("auriga.cortex.session.system_runtime.system_runtime_mounts", return_value=()),
            mock.patch.object(AgentSandbox, "_probe_user_namespace",
                              side_effect=lambda bwrap, *args: calls.append(("user_namespace", bwrap))
                              or user_namespace),
            # The rootful fallback's host tools (AgentSandbox.prepare looks up sudo and setpriv the same way).
            mock.patch.object(AgentSandbox, "_find_host_tool",
                              side_effect=lambda name: calls.append(("host_tool", name))
                              or (f"/usr/bin/{name}" if name in host_tools else None)),
            mock.patch("auriga.runtime.programs.isolation.landlock_abi", return_value=abi),
            mock.patch.object(preflight, "_actor_boundary",
                              side_effect=lambda config, paths, hidden, rootful_fallback: calls.append(
                                  ("actor", hidden) if not rootful_fallback else ("actor_rootful", hidden))
                              or dict(paths_checked=7, nested_user_namespace="refused")),
            mock.patch.object(preflight, "_program_boundary",
                              side_effect=lambda paths, hidden: calls.append(("program", hidden))
                              or dict(paths_checked=6, network_isolation="seccomp_socket_denial")),
        ]
        if groups is not None:
            patches.append(mock.patch.object(preflight.os, "getgroups", return_value=groups))
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        hidden = [self.root]
        return preflight.sandbox_preflight(config or self.config, hidden_paths=hidden, strict=strict), calls

    def test_passing_host_reports_every_check(self):
        report, calls = self.run_checks()
        self.assertEqual(calls, [("user_namespace", str(self.bwrap)), ("actor", [self.root]),
                                 ("program", [self.root])])
        self.assertEqual(report, dict(status="passed", kernel=os.uname().release, bwrap=str(self.bwrap),
                                      bwrap_version="0.11.1", strict=True, user_namespace=True,
                                      rootful_fallback=False, landlock_abi=1, package_egress=False,
                                      actor_boundary=dict(paths_checked=7, nested_user_namespace="refused"),
                                      program_boundary=dict(paths_checked=6,
                                                            network_isolation="seccomp_socket_denial")))

    def test_bubblewrap_must_exist_and_report_at_least_0_8(self):
        for output in ("bubblewrap 0.4.0", "bubblewrap 0.6.1", "not a version"):
            with self.subTest(output=output):
                fake_bwrap(self.root, output)
                with self.assertRaises(SandboxPreflightError) as raised:
                    self.run_checks()
                self.assertEqual(raised.exception.check, "bubblewrap")
                self.assertIn("features.sandbox_bwrap", str(raised.exception))
                self.assertIn("needs >= 0.8", str(raised.exception))
                self.assertEqual(self.calls, [])                  # nothing else ran
        missing = self.config.with_overrides({"features": {"sandbox_bwrap": str(self.root / "missing/bwrap")}})
        with self.assertRaises(SandboxPreflightError) as raised:
            self.run_checks(missing)
        self.assertEqual(raised.exception.check, "bubblewrap")
        self.assertIn("agent_sandbox_configured_bubblewrap_not_executable", str(raised.exception))

    def test_user_namespace_failure_names_the_host_fix(self):
        for groups, named in (([os.getgid()], None), ([os.getgid(), 4999], "[4999]")):
            with self.subTest(groups=groups):
                with self.assertRaises(SandboxPreflightError) as raised:
                    self.run_checks(user_namespace=False, groups=groups)
                message = str(raised.exception)
                self.assertTrue(message.startswith("sandbox_preflight_failed:user_namespace: "), message)
                for fix in ("kernel.unprivileged_userns_clone=1", "kernel.apparmor_restrict_unprivileged_userns=0",
                            "no-new-privileges:true", "apparmor=unconfined", "systempaths=unconfined"):
                    self.assertIn(fix, message)
                self.assertEqual("supplementary groups [4999]" in message, named is not None)
                self.assertEqual([name for name, _ in self.calls], ["user_namespace"])

    def test_strict_admission_never_consults_the_rootful_fallback(self):
        with self.assertRaises(SandboxPreflightError) as raised:
            self.run_checks(user_namespace=False)
        self.assertEqual(raised.exception.check, "user_namespace")
        self.assertEqual(self.calls, [("user_namespace", str(self.bwrap))])     # sudo and setpriv were not looked up

    def test_compatible_admission_accepts_the_rootful_fallback(self):
        # A sandboxed case outside a compliance condition (e.g. RoboDojo) runs where AgentSandbox.prepare would fall
        # back to sudo -n bwrap + setpriv: an old bubblewrap or supplementary groups no longer stop the queue.
        for output, version in (("bubblewrap 0.6.1", "0.6.1"), ("not a version", None)):
            with self.subTest(output=output):
                fake_bwrap(self.root, output)
                report, calls = self.run_checks(user_namespace=False, strict=False, groups=[os.getgid(), 4999])
                self.assertEqual(calls, [("user_namespace", str(self.bwrap)), ("host_tool", "sudo"),
                                         ("host_tool", "setpriv"), ("actor_rootful", [self.root]),
                                         ("program", [self.root])])
                self.assertEqual((report["strict"], report["user_namespace"], report["rootful_fallback"],
                                  report["bwrap_version"]), (False, False, True, version))

    def test_compatible_admission_keeps_the_unprivileged_sandbox_where_it_runs(self):
        report, calls = self.run_checks(strict=False)
        self.assertEqual([name for name, _ in calls], ["user_namespace", "actor", "program"])
        self.assertEqual((report["strict"], report["user_namespace"], report["rootful_fallback"]), (False, True, False))

    def test_compatible_admission_needs_the_fallback_tools(self):
        for available, missing in ((("setpriv",), "sudo"), (("sudo",), "setpriv"), ((), "sudo and setpriv")):
            with self.subTest(missing=missing):
                with self.assertRaises(SandboxPreflightError) as raised:
                    self.run_checks(user_namespace=False, strict=False, host_tools=available)
                self.assertEqual(raised.exception.check, "user_namespace")
                self.assertIn(f"the rootful fallback needs {missing}, which this host does not provide",
                              raised.exception.detail)
                self.assertIn("sudo -n allowed to run bubblewrap", raised.exception.fix)
                self.assertNotIn("actor", [name for name, _ in self.calls])

    def test_landlock_is_required_before_any_boundary_probe(self):
        with self.assertRaises(SandboxPreflightError) as raised:
            self.run_checks(abi=0)
        self.assertEqual(raised.exception.check, "landlock")
        self.assertIn("lsm= list", raised.exception.fix)
        self.assertEqual([name for name, _ in self.calls], ["user_namespace"])

    def test_a_config_without_the_sandbox_is_not_checked(self):
        with self.assertRaisesRegex(ValueError, "sandbox_preflight_requires_sandbox_enabled"):
            preflight.sandbox_preflight(Config.from_dict({}))

    def test_bubblewrap_version_parser(self):
        self.assertEqual(preflight.bubblewrap_version(fake_bwrap(self.root / "a", "bubblewrap 0.11.1")), (0, 11, 1))
        self.assertEqual(preflight.bubblewrap_version(fake_bwrap(self.root / "b", "bubblewrap 0.8")), (0, 8, 0))
        self.assertIsNone(preflight.bubblewrap_version(fake_bwrap(self.root / "c", "1.2.3")))
        self.assertIsNone(preflight.bubblewrap_version(self.root / "missing"))


class AdmissionTests(unittest.TestCase):
    def test_compliance_conditions_are_strict_and_other_sandboxed_cases_compatible(self):
        with tempfile.TemporaryDirectory() as directory:
            # The three RoboCasa reproduction conditions (policy_observations_v2) and the Season II submission
            # configuration keep the unprivileged-only admission they were evaluated with.
            for name in ("robocasa-dev.json", "robocasa-official.json", "robocasa-sequential-dev.json",
                         "robocoliseum-submission-s2.json"):
                with self.subTest(name=name):
                    config = robocasa_file(name, directory)
                    self.assertTrue(config.features.sandbox_enabled)
                    self.assertTrue(preflight.strict_admission(config))
        self.assertFalse(preflight.strict_admission(Config.from_dict(SANDBOXED)))
        self.assertFalse(preflight.strict_admission(Config.from_dict(
            {"backend": {"environment": "robocasa", "robot_model_id": "panda-omron"}, **SANDBOXED})))


class HiddenPathTests(unittest.TestCase):
    def test_queue_hides_sources_runs_memory_backend_and_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("checkout", "runs", "memory", "simulator", "assets", "codex-home", "env/bin"):
                (root / name).mkdir(parents=True)
            config = Config.from_dict({"backend": {"environment": "robocasa", "robot_model_id": "panda-omron",
                                                   "root": str(root / "simulator"),
                                                   "python": str(root / "env/bin/python")},
                                       "robocasa": {"assets_path": str(root / "assets")},
                                       "model": {"codex_home": str(root / "codex-home")}, **SANDBOXED})
            cases = [dict(cwd=str(root / "checkout"), run_dir=str(root / "runs/case-a"),
                          grasp_memory_dir=str(root / "memory/case-a")),
                     dict(cwd=str(root / "checkout"), run_dir=str(root / "runs/case-b"))]
            hidden = preflight.queue_hidden_paths(cases, root / "queues/new", [config])
        for name in ("checkout", "runs", "memory", "simulator", "assets", "codex-home", "env"):
            self.assertEqual(hidden.count(root / name), 1, name)
        self.assertNotIn(root / "queues", hidden)                  # absent paths are skipped
        self.assertIn(Path(sys.prefix), hidden)
        self.assertIn(Path(preflight.__file__).resolve().parents[3], hidden)   # this checkout
        self.assertEqual(preflight.environment_paths(config), [root / "assets"])

    def test_robocoliseum_ik_and_control_files_are_hidden(self):
        # Every set path-valued RoboColiseum setting (option(path=True)) of the configured environment.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ("ik_sdk", "ik_solver_config", "control_binding", "ik_urdf")
            for name in names:
                (root / name).mkdir()
            config = Config.from_dict({"backend": {"environment": "robocoliseum"},
                                       "robocoliseum": {name: str(root / name) for name in names}, **SANDBOXED})
            self.assertEqual(preflight.environment_paths(config), [root / name for name in names])
            hidden = preflight.queue_hidden_paths([], root / "queues/new", [config])
            for name in names:
                self.assertEqual(hidden.count(root / name), 1, name)
            partial = Config.from_dict({"backend": {"environment": "robocoliseum"},
                                        "robocoliseum": {"ik_sdk": str(root / "ik_sdk")}, **SANDBOXED})
            self.assertEqual(preflight.environment_paths(partial), [root / "ik_sdk"])
        self.assertEqual(preflight.environment_paths(Config.from_dict(SANDBOXED)), [])     # RoboDojo: none


class BoundaryProbeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="pf-", dir="/tmp")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.paths = preflight._probe_layout(self.root / "probe")
        self.hidden = self.root / "host-secret"
        self.hidden.mkdir()
        (self.hidden / "credentials").write_text("synthetic host secret")

    def test_targets_below_no_mount_must_be_absent_and_ancestors_list_only_mount_components(self):
        mounts = [Path("/a/b/actor"), Path("/a/b/private/home"), Path("/a/ipc"), Path("/usr/bin/python3")]
        absent, skeleton = preflight._split_targets(
            [Path("/a"), Path("/a/b"), Path("/a/b/private"), Path("/a/other"), Path("/usr"), Path("/a/b/actor"),
             Path("/a/other")], mounts)
        self.assertEqual(absent, ["/a/other"])
        self.assertEqual(skeleton, {"/a": ["b", "ipc"], "/a/b": ["actor", "private"], "/a/b/private": ["home"],
                                    "/usr": ["bin"]})

    def test_actor_probe_reports_what_an_unsandboxed_process_sees(self):
        # Negative control: without a namespace every planted path is visible and the skeleton lists extra entries.
        spec = dict(absent=[str(path) for path in self.paths["planted"]] + [str(self.hidden)],
                    skeleton={str(self.paths["root"] / "runs"): ["own"]}, workspace=str(self.paths["actor"]))
        result = subprocess.run([sys.executable, "-I", "-S", "-c", preflight.ACTOR_PROBE, json.dumps(spec)],
                                capture_output=True, text=True, timeout=30)
        report = json.loads(result.stdout)
        self.assertEqual(report["visible"], spec["absent"])
        self.assertEqual(report["unexpected_entries"], {str(self.paths["root"] / "runs"): ["other"]})
        self.assertTrue(report["workspace_writable"])
        self.assertIn(report["nested_user_namespace"], ("allowed", "refused"))

    def planned_actor_boundary(self, report, **keywords):
        """``_actor_boundary`` on a planned (not started) AgentSandbox; the probe returns ``report``."""
        commands = []

        def run(command, **kwargs):
            commands.append(command)
            if isinstance(report, str):
                return subprocess.CompletedProcess(command, 1, "", report)
            return subprocess.CompletedProcess(command, 0, json.dumps(report) + "\n", "")
        config = Config.from_dict({"features": {"sandbox_enabled": True, "sandbox_package_egress": False}})
        with golden.planning_host(self.root, AgentSandbox), \
                mock.patch.object(preflight.os, "getuid", return_value=golden.UID), \
                mock.patch.object(preflight, "_run", side_effect=run):
            try:
                return preflight._actor_boundary(config, self.paths, [self.hidden], **keywords), commands
            finally:
                self.assertEqual(len(commands), 1)

    def test_actor_boundary_sends_the_episode_layout_and_accepts_a_clean_report(self):
        clean = dict(visible=[], unexpected_entries={}, workspace_writable=True, nested_user_namespace="refused")
        result, (command,) = self.planned_actor_boundary(clean)
        spec = json.loads(command[-1])
        probe = self.paths["root"]
        # The sandbox's system python3 (the planning host's stand-in) runs the probe after the bwrap prefix.
        self.assertEqual(command[-6:-1], [str(self.root / "host/bin/python3"), "-I", "-S", "-c", preflight.ACTOR_PROBE])
        self.assertEqual(set(spec["absent"]), {str(path) for path in self.paths["planted"]} | {str(self.hidden)})
        self.assertEqual(spec["skeleton"], {str(probe): ["ipc", "runs"], str(probe / "runs"): ["own"],
                                            str(probe / "runs/own"): ["actor", "private"],
                                            str(probe / "runs/own/private"): ["codex-home"]})
        self.assertEqual(spec["workspace"], str(self.paths["actor"]))
        self.assertEqual(result, dict(paths_checked=len(spec["absent"]) + 4, nested_user_namespace="refused"))

    def test_actor_boundary_fails_closed_on_every_leak(self):
        clean = dict(visible=[], unexpected_entries={}, workspace_writable=True, nested_user_namespace="refused")
        for report, expected in (
                (dict(clean, visible=[str(self.hidden)]), "exposed " + str(self.hidden)),
                (dict(clean, unexpected_entries={"/runs": ["other"]}), "exposed /runs lists other"),
                (dict(clean, workspace_writable=False), "could not write its own workspace"),
                (dict(clean, nested_user_namespace="allowed"), "created a nested user namespace"),
                ("bwrap: setting up uid map: Permission denied", "did not run in the sandbox")):
            with self.subTest(expected=expected):
                with self.assertRaises(SandboxPreflightError) as raised:
                    self.planned_actor_boundary(report)
                self.assertEqual(raised.exception.check, "actor_boundary")
                self.assertIn(expected, raised.exception.detail)

    def test_rootful_fallback_records_nested_user_namespaces_but_still_requires_the_boundary(self):
        clean = dict(visible=[], unexpected_entries={}, workspace_writable=True, nested_user_namespace="allowed")
        result, _ = self.planned_actor_boundary(clean, rootful_fallback=True)
        self.assertEqual(result["nested_user_namespace"], "allowed")
        for report, expected in (
                (dict(clean, visible=[str(self.hidden)]), "exposed " + str(self.hidden)),
                (dict(clean, workspace_writable=False), "could not write its own workspace"),
                ("sudo: a password is required", "sudo -n must run bubblewrap without a password")):
            with self.subTest(expected=expected):
                with self.assertRaises(SandboxPreflightError) as raised:
                    self.planned_actor_boundary(report, rootful_fallback=True)
                self.assertIn(expected, raised.exception.detail)

    def test_program_probe_reports_reads_without_isolation(self):
        # Negative control on any host: the same launcher and runtime with isolation off must be caught reading.
        from auriga.runtime.programs import runner
        policy, runtime = runner.isolation_policy, runner.program_runtime
        unisolated = lambda *args, **kwargs: dict(policy(*args, **kwargs), sandbox_enabled=False)
        # The runtime without its libseccomp grant, so the control also runs where ldconfig cannot resolve it.
        plain_runtime = lambda root, **kwargs: runtime(root, sandbox_enabled=False)
        with mock.patch.object(runner, "isolation_policy", side_effect=unisolated), \
                mock.patch.object(runner, "program_runtime", side_effect=plain_runtime):
            with self.assertRaises(SandboxPreflightError) as raised:
                preflight._program_boundary(self.paths, [self.hidden])
        self.assertEqual(raised.exception.check, "program_boundary")
        self.assertIn(str(self.paths["planted"][0]), raised.exception.detail)
        self.assertIn(str(self.hidden), raised.exception.detail)

    @require(program_isolation, "the preflight's bounded program runs under the Landlock + seccomp program sandbox")
    def test_program_probe_is_denied_reads_sockets_and_namespaces(self):
        report = preflight._program_boundary(self.paths, [self.hidden])
        self.assertEqual(report["paths_checked"], len(self.paths["planted"]) + 1)
        self.assertIn(report["network_isolation"], ("seccomp_socket_denial", "landlock_tcp_and_seccomp_socket_denial"))


@require(bubblewrap_user_namespaces, "the preflight starts its probe in a real bubblewrap user namespace")
@require(program_isolation, "the preflight's bounded program runs under the Landlock + seccomp program sandbox")
class RealHostPreflightTests(unittest.TestCase):
    def test_capable_host_passes_every_check(self):
        with tempfile.TemporaryDirectory() as directory:
            secret = Path(directory) / "other-episode"
            secret.mkdir()
            (secret / "summary.json").write_text("{}")
            for egress in (True, False):
                with self.subTest(egress=egress):
                    config = Config.from_dict({"features": {"sandbox_enabled": True,
                                                            "sandbox_package_egress": egress}})
                    report = preflight.sandbox_preflight(config, hidden_paths=[secret, Path(directory)])
                    self.assertEqual((report["status"], report["user_namespace"], report["package_egress"]),
                                     ("passed", True, egress))
                    self.assertGreaterEqual(report["landlock_abi"], 1)
                    self.assertEqual(report["actor_boundary"]["nested_user_namespace"], "refused")


if __name__ == "__main__":
    unittest.main()
