"""robocoliseum.submission_compliance (auriga/core/submission_compliance.py).

The official route-inference protocol keeps checker requirements, task evaluation, live score progress and step
budgets local to evaluation. These tests check the mode's requirements (closed file access, fresh per-episode state,
no launcher task notes, the keepalive bound), that the shipped submission configuration and profiles load, that the
model texts kept on the evaluated path are byte-identical to the evaluated revision, and that the rendered start
payload (task prompt, developer instructions and tool definitions) of every Season II task name contains none of a
short list of generic checker, scoring and step-budget words. The full byte identity is checked by
scripts/s2_identity_render.py.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

from auriga.core.config import Config, ConfigError, _merge
from robocoliseum_fixtures import FORBIDDEN_TOKENS, forbidden_tokens_in

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def _load_render_script():
    spec = importlib.util.spec_from_file_location("s2_identity_render", ROOT / "scripts/s2_identity_render.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RENDER = _load_render_script()

def base_document():
    return json.loads((CONFIGS / "robocoliseum-submission-s2.json").read_text())


def profiles():
    return json.loads((CONFIGS / "robocoliseum-submission-s2-profiles.json").read_text())["profiles"]


def profile_overrides(name, document=None):
    """The render overrides of one shipped profile: base robocoliseum section plus that profile's overlay (or
    ``document``'s section alone), without the deployment bindings the render fixture supplies itself (paths, host,
    port, SAM)."""
    rc = (dict(document["robocoliseum"]) if document is not None
          else _merge(base_document()["robocoliseum"], profiles()[name]["robocoliseum"]))
    for key in ("host", "port", "sam_endpoint", "ik_solver_config", "control_binding"):
        rc.pop(key, None)
    return rc


def forbidden_substrings():
    """Generic words that must not occur in a compliant render (case-insensitive; robocoliseum_fixtures)."""
    return FORBIDDEN_TOKENS


class OptionTests(unittest.TestCase):
    def test_launcher_task_notes_are_rejected(self):
        with self.assertRaisesRegex(ConfigError, "submission_compliance_forbids:run.task_notes"):
            Config.from_dict(_merge(base_document(), {"run": {"task_notes": "x", "task_notes_source": "operator"}}))

    def test_sandbox_and_memories_are_required(self):
        with self.assertRaises(ConfigError) as caught:
            Config.from_dict(_merge(base_document(), {"features": {"sandbox_enabled": False},
                                                      "model": {"native_memories": True}}))
        self.assertEqual(str(caught.exception), "submission_compliance_requires:"
                         "features.sandbox_enabled=true,model.native_memories=false")
        for override in ({"features": {"sandbox_enabled": False}}, {"model": {"native_memories": True}}):
            with self.subTest(override=override), self.assertRaisesRegex(ConfigError, "submission_compliance_requires:"):
                Config.from_dict(_merge(base_document(), override))
        # Off, neither is required (the defaults are sandbox off, native memories on).
        Config.from_dict(_merge(base_document(), {"features": {"sandbox_enabled": False},
                                                  "model": {"native_memories": True},
                                                  "robocoliseum": {"submission_compliance": False}}))

    def test_keepalive_hold_is_bounded_by_the_hosted_answer_budget(self):
        from auriga.core.submission_compliance import HOSTED_ANSWER_BUDGET_S
        self.assertEqual(HOSTED_ANSWER_BUDGET_S, 85.)
        Config.from_dict(_merge(base_document(), {"robocoliseum": {"keepalive_hold_s": 85}}))
        with self.assertRaisesRegex(ConfigError, "submission_compliance_keepalive_hold_s_above:85"):
            Config.from_dict(_merge(base_document(), {"robocoliseum": {"keepalive_hold_s": 110}}))
        Config.from_dict(_merge(base_document(), {"robocoliseum": {"keepalive_hold_s": 110,
                                                                   "submission_compliance": False}}))
        for name, profile in profiles().items():
            rc = _merge(base_document()["robocoliseum"], profile["robocoliseum"])
            self.assertLessEqual(rc["keepalive_hold_s"], HOSTED_ANSWER_BUDGET_S, name)

    def test_archived_launcher_notes_are_refused_on_resume(self):
        from auriga.core.submission_compliance import archived_notes_violations
        self.assertEqual(archived_notes_violations(None), [])
        self.assertEqual(archived_notes_violations({"text": "generic", "config": {
            "default_enabled": True, "custom_text": None, "custom_source": None}}), [])
        self.assertEqual(archived_notes_violations({"text": "x", "config": {
            "custom_text": "x", "custom_source": "operator"}}), ["run.task_notes", "run.task_notes_source"])

    def test_switch_is_off_by_default(self):
        self.assertFalse(Config().robocoliseum.submission_compliance)


class ShippedConfigTests(unittest.TestCase):
    def test_the_season2_config_loads_with_compliance_on(self):
        config = Config.load(CONFIGS / "robocoliseum-submission-s2.json", environ={})
        self.assertTrue(config.robocoliseum.submission_compliance)

    def test_every_profile_loads_over_the_season2_base(self):
        names = set(profiles())
        self.assertEqual(names, {"g2_omnipicker", "g1_omnipicker", "arx", "agilex", "g2_crsb_90d",
                                 "g2_crsb_90d_wbc_chassis", "g2_crsb_wuji", "g2_crsb_wuji_libuipc",
                                 "g2_crsb_wuji_newton", "g2_crsb_wuji_mujoco"})
        for name in sorted(names):
            with self.subTest(profile=name):
                document = _merge(base_document(), {"robocoliseum": profiles()[name]["robocoliseum"]})
                config = Config.from_dict(document, base=CONFIGS)
                self.assertTrue(config.robocoliseum.submission_compliance)


class RunnerTests(unittest.TestCase):
    """The local runner launches a compliant template with the case's model and nothing read from the case."""

    def test_compliant_template_launches_with_the_case_model(self):
        import test_robocoliseum_evaluation as fixtures
        from auriga.apps.robocoliseum.runner import policy_command
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            case = fixtures.make_case(root)
            run = root / "run"
            run.mkdir()
            control = root / "control.json"
            control.write_text('{"version":1}')
            sdk = root / "sdk"
            sdk.mkdir()
            (sdk / "g2_solver.yaml").write_text("solver: original\n")
            (sdk / "G2_NO_GRIPPER.urdf").write_text("<robot/>\n")
            case["deployment_files"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                                        for path in (control, sdk / "g2_solver.yaml", sdk / "G2_NO_GRIPPER.urdf")}
            case["policy"]["command"] = [sys.executable, "-m", "auriga.apps.gateway", "--config", "{config_file}"]

            def launch(robocoliseum):
                template = root / "auriga-config.json"
                template.write_text(json.dumps({
                    "features": {"sandbox_enabled": True}, "model": {"native_memories": False},
                    "robocoliseum": dict(control_binding=str(control), ik_sdk=str(sdk), submission_compliance=True,
                                         **robocoliseum)}))
                case["policy"].update(config=str(template), config_snapshot=json.loads(template.read_text()),
                                      config_sha256=hashlib.sha256(template.read_bytes()).hexdigest())
                return policy_command(case, run, {})

            launch({})
            written = json.loads((run / "policy-config.json").read_text())
            self.assertTrue(written["robocoliseum"]["submission_compliance"])
            self.assertEqual(written["model"]["name"], case["budgets"]["model"])
            (run / "policy-config.json").unlink()
            case["budgets"]["model"] = "served-model-1"
            launch({})
            self.assertEqual(json.loads((run / "policy-config.json").read_text())["model"]["name"], "served-model-1")
            (run / "policy-config.json").unlink()
            with self.assertRaisesRegex(ConfigError, "submission_compliance_keepalive_hold_s_above"):
                launch({"keepalive_hold_s": 110})
            self.assertFalse((run / "policy-config.json").exists())


class TextIdentityTests(unittest.TestCase):
    """The compliant model texts are byte-identical to the evaluated revision (sha256 of its compliant variants)."""

    EXPECTED = {
        "dispatch:0:v1": "0b2601af9832cde3b68493b71dd2d0b6efbe9ee10c9ff565b0683eb6819753e7",
        "dispatch:85:v1": "fd9ef6268d941dff034526e6b23ce8298f11123df11963a703a4be4692a2175b",
        "dispatch:85:v2": "713f54d72996b484e138a3fd792cef909ab890be7abbf28f42e2344a9b6fbb5e",
        "dispatch:45:v2": "bc4068e48187ec95e0cce5eda76a501755164a8bd674cc9b958cedd8789de15e",
        "physics": "a6a38beadbfd42777ead81d0ad3421efa4d8e0d22ed74250da5a58ad01837816",
        "s2_guidance:v1": "8faaf61bebcab1c7e1dacc083ae8967ff70215b86e9e7be00e8436ba36fc4950",
        "s2_guidance:v2": "f24d7bf8c68625aba1f2ccbe10f9c4d7c4497eb5632ed818e995a271293a0be7",
        "s2_guidance:v3": "59078e0317934f07720b24543408e4cd9393af2e01f07ade106dec068944854c",
        "robot_wait": "9415fc9d6223501057b47654fc88ddd5d64fab05cd0a1f26b3f56f045e1ad700",
    }

    def test_texts_match_the_evaluated_revision(self):
        from auriga.robot.backends.robocoliseum import dispatch_budget, s2_guidance, wait_contract
        sha = lambda text: hashlib.sha256(text.encode()).hexdigest()  # noqa: E731
        found = {f"dispatch:{hold:g}:{version}": sha(dispatch_budget.instructions(hold, version))
                 for hold, version in ((0., "v1"), (85., "v1"), (85., "v2"), (45., "v2"))}
        found["physics"] = sha(dispatch_budget.physics_note())
        found.update({f"s2_guidance:{version}": sha(s2_guidance.instructions(version))
                      for version in ("v1", "v2", "v3")})
        config = Config.load(CONFIGS / "robocoliseum-submission-s2.json", environ={})
        found["robot_wait"] = sha(json.dumps(wait_contract.wait_definition(config), sort_keys=True))
        self.assertEqual(found, self.EXPECTED)
        for version in ("v1", "v2", "v3"):
            text = s2_guidance.instructions(version)
            self.assertEqual(forbidden_tokens_in(text), [], version)
            self.assertIn("(1) Choose the wrist orientation", text)
        self.assertEqual(forbidden_tokens_in(dispatch_budget.physics_note()), [])
        self.assertEqual(forbidden_tokens_in(wait_contract.WAIT_DESCRIPTION), [])


def render_profile(task, profile, *, memory_records=False, document=None, features=None, rc=None, backend=None):
    """Prompt, developer instructions, tool definitions and the full robot_capabilities read of a benchmark session
    start (the Workbench start path of scripts/s2_identity_render.py) under the shipped Season II base (its features
    and model sections) plus ``profile``, with that robot's payload. ``memory_records`` puts a file into the
    per-episode grasp memory directory first. ``document`` replaces the Season II base.
    ``features``, ``rc`` and ``backend`` are merged over the rendered sections (file-access modes)."""
    import asyncio
    import re
    from auriga.apps.gateway.workbench import Workbench
    from auriga.robot.backends.robocoliseum import RobotBackend
    from auriga.robot.backends.robocoliseum.protocol import Bridge

    class Reached(Exception):
        pass
    payload, kinematics, robot_model_id = RENDER.robot_fixture(profile)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        memory = root / "memory"
        if memory_records:
            memory.mkdir()
            (memory / "events.sqlite").write_bytes(b"earlier episode")
        overrides = profile_overrides(profile, document)
        document = document if document is not None else base_document()
        config = Config.from_dict({"backend": {"environment": "robocoliseum", "robot_model_id": robot_model_id,
                                               **(backend or {})},
            "run": {"task": task, "benchmark": True, "run_dir": str(root / "run")},
            "features": dict(document["features"], grasp_memory_dir=str(memory), **(features or {})),
            "model": document["model"], "robocoliseum": dict(overrides, **(rc or {}))})
        payload["params"]["prompt"] = "Complete the task."
        payload["params"]["segments"] = ["Pick up the object.", "Place it at the target."]  # public step texts
        bridge = Bridge()
        bridge.connect()
        backend = RobotBackend(config=config, run_dir=root / "robot", bridge=bridge, kinematics=kinematics)
        bridge.receive(payload)  # after the backend set the profile's ee_type and gripper wire
        try:
            workbench = Workbench(root / "run", robot=backend, config=config)
        except BaseException:
            backend.close()
            raise
        captured = {}

        def session_start(tools, instructions, *rest):
            captured.update(tools=tools, instructions=instructions)
            raise Reached()
        workbench.session.start = session_start
        try:
            try:
                asyncio.run(workbench.start("", benchmark=True))
            except Reached:
                pass
            record = [item for item in workbench.store.records("configuration") if "prompt" in item][0]
            capabilities = workbench.harness.actor_output.present(workbench.harness.invoke(
                "robot_capabilities", {"detail": "full"}, {"tool_call_id": "compliance-full"}, role="actor"))
            capabilities = "\n".join(item.get("text", "") for item in capabilities["contentItems"])
            raw_capabilities = deepcopy(workbench.harness.capabilities)
        finally:
            workbench.store.close()
            backend.close()
        scrub = lambda text: re.sub(re.escape(str(root)), "<root>", text)  # noqa: E731
        return dict(prompt=scrub(record["prompt"]), instructions=scrub(captured["instructions"]),
                    tools=json.loads(scrub(json.dumps(captured["tools"], sort_keys=True, default=repr))),
                    capabilities=scrub(capabilities), raw_capabilities=raw_capabilities,
                    file_access=workbench.submission_file_access)


# Native Wuji runtimes need a native robot tree (newton: local FK) or a native socket; their only profile-specific
# model text is the robot note, checked directly. Their tasks render under the Isaac Wuji profile.
NATIVE_WUJI = ("g2_crsb_wuji_libuipc", "g2_crsb_wuji_newton", "g2_crsb_wuji_mujoco")


class RenderTests(unittest.TestCase):
    """Every Season II task name of the identity gate renders without a forbidden substring under the shipped
    base configuration (G2 OmniPicker) and under the profile of its own robot."""

    @classmethod
    def setUpClass(cls):
        cls.forbidden = forbidden_substrings()
        cls.renders = {}
        for task in RENDER.TASKS:
            family = RENDER.family_profile(task)
            for profile in sorted({"g2_omnipicker", "g2_crsb_wuji" if family in NATIVE_WUJI else family}):
                cls.renders[(task, profile)] = render_profile(task, profile)

    def test_every_season2_task_name_of_the_gate(self):
        # 66 spellings: the 50 Season II tasks under their gate and Genie 3.6 preset names, the sending_food alias
        # and one Season I control.
        self.assertEqual(len(set(RENDER.TASKS)), 66)
        for prefix in ("g2op_crsemb_", "g1_crsemb_", "arxone_crsemb_", "agilex_crsemb_", "g2crsb90d_finemanip_",
                       "g2crsb90d_wbc_", "g2crsbwuji_dexmanip_"):
            self.assertTrue(any(task.startswith(prefix) for task in RENDER.TASKS), prefix)

    def test_no_forbidden_text_in_any_render(self):
        self.assertGreaterEqual(len(self.renders), len(set(RENDER.TASKS)))
        for (task, profile), render in sorted(self.renders.items()):
            payload = "\n".join([render["prompt"], render["instructions"], render["capabilities"],
                                 json.dumps(render["tools"], sort_keys=True, ensure_ascii=False)])
            with self.subTest(task=task, profile=profile):
                self.assertEqual(forbidden_tokens_in(payload, self.forbidden), [])

    def test_budget_line_sets_no_step_limit(self):
        for (task, profile), render in self.renders.items():
            budget = render["prompt"].split("Current native execution budget: ", 1)[1].split("\n", 1)[0]
            self.assertIn('"native_steps_limit":null', budget, (task, profile))

    def test_native_wuji_robot_notes(self):
        from auriga.robot.backends.robocoliseum.embodiments.wuji import note
        for profile in NATIVE_WUJI:
            document = _merge(base_document(), {"robocoliseum": profiles()[profile]["robocoliseum"]})
            text = " ".join(note(Config.from_dict(document, base=CONFIGS).robocoliseum).split())
            self.assertIn("native", text)
            self.assertEqual(forbidden_tokens_in(text, self.forbidden), [], profile)

    def test_renders_use_the_shipped_features(self):
        render = self.renders[("g2op_crsemb_hang_cups_on_cup_tree", "g2_omnipicker")]
        # features.sandbox_enabled: the instructions name no host path to the source snapshot.
        self.assertNotIn("actor-source", render["instructions"])
        self.assertIn("robot_capabilities", render["capabilities"] + json.dumps(render["tools"]))
        for (task, profile), render in self.renders.items():
            with self.subTest(task=task, profile=profile):
                self.assertEqual(forbidden_tokens_in(json.dumps(render["raw_capabilities"], sort_keys=True,
                                                                default=repr), self.forbidden), [])
                self.assertIsNone(render["raw_capabilities"]["requires_pause_physics_during_inference"])

    def test_auxiliary_prompts(self):
        # The two auxiliary model calls: features.self_briefing (on in the shipped features) sends its fixed texts
        # plus the task text and rules already in the rendered prompt; the evidence agent (visual review, off in the
        # shipped features) its base instructions.
        from auriga.cortex.context import self_briefing
        from auriga.cortex.session import codex_evidence_agent
        self.assertIsNone(Config.from_dict(base_document()).features.visual_review_model)
        text = " ".join([self_briefing.BASE_INSTRUCTIONS, self_briefing.DEVELOPER_INSTRUCTIONS,
                         self_briefing.PROMPT, self_briefing.SECTION_HEADING, codex_evidence_agent.BASE_INSTRUCTIONS])
        self.assertEqual(forbidden_tokens_in(text, self.forbidden), [])

    def test_fresh_grasp_memory_is_required(self):
        with self.assertRaisesRegex(ValueError, "submission_compliance_requires_fresh_grasp_memory"):
            render_profile("g2op_crsemb_hang_cups_on_cup_tree", "g2_omnipicker", memory_records=True)

    def test_allowed_texts_are_still_rendered(self):
        render = self.renders[("g2op_crsemb_hang_cups_on_cup_tree", "g2_omnipicker")]
        self.assertIn("Dispatch budget (chunk dispatch is on)", render["instructions"])
        self.assertIn("Manipulation preferences (Season II", render["instructions"])
        self.assertIn("Physics while you think", render["instructions"])
        self.assertIn("Step descriptions sent by the simulator", render["prompt"])
        wbc = self.renders[("g2crsb90d_wbc_open_the_door", "g2_crsb_90d_wbc_chassis")]
        self.assertIn("Mobile base (robot_base_move)", wbc["instructions"])


# Optional operational settings (default off), each on alone over the shipped base: the configuration loads under
# compliance and the rendered start payload holds no forbidden text. The model route failover changes no
# model-visible byte.
SWITCHES = {
    "mujoco_timeout": dict(rc=dict(timeout_s_per_row=2.5)),
}
SWITCH_TASKS = (("g2op_crsemb_write_uppercase_letter_with_pen", "g2_omnipicker"),
                ("arxone_crsemb_keyboard_keycap_swap", "arx"),
                ("g1_crsemb_open_short_trash_can_and_throw_garbage", "g1_omnipicker"),
                ("g2crsb90d_finemanip_install_bearing_shaft_seat5mm", "g2_crsb_90d"),
                ("g2crsb90d_wbc_open_the_roller_shutter", "g2_crsb_90d_wbc_chassis"),
                ("g2crsbwuji_dexmanip_take_the_scissors", "g2_crsb_wuji"))


class SwitchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.forbidden = forbidden_substrings()

    def test_each_switch_loads_under_compliance(self):
        for name, switch in SWITCHES.items():
            document = _merge(base_document(), {"robocoliseum": switch.get("rc", {}),
                                                "features": switch.get("features", {})})
            with self.subTest(switch=name):
                config = Config.from_dict(document, base=CONFIGS)
                self.assertTrue(config.robocoliseum.submission_compliance)
        document = _merge(base_document(), {"model": {"route_failover": {
            "routes": ["relay2:RELAY2_BASE_URL:RELAY2_API_KEY"], "primary": "relay1"}}})
        self.assertEqual(Config.from_dict(document, base=CONFIGS).model.route_failover.parsed()[0]["name"], "relay2")

    def test_each_switch_renders_no_forbidden_text(self):
        for name, switch in SWITCHES.items():
            for task, profile in SWITCH_TASKS:
                render = render_profile(task, profile, rc=switch.get("rc"), features=switch.get("features"))
                payload = "\n".join([render["prompt"], render["instructions"], render["capabilities"],
                                     json.dumps(render["tools"], sort_keys=True, ensure_ascii=False)])
                with self.subTest(switch=name, task=task):
                    self.assertEqual(forbidden_tokens_in(payload, self.forbidden), [])


if __name__ == "__main__":
    unittest.main()
