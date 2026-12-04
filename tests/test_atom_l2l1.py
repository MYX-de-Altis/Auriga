"""wall_oss.atom_global_task = omit at gate atom_l1_v1: StellarVLA-Atom reads only the Sub Task (L2) and the Atom Task
(L1); every infer request still carries the native task text as its instruction and adds omit_global_task.

CPU only: config validation, the actor-facing text of both modes (send unchanged from 6ad097a), the policy client
command line and argparse, and the observation dict built by AtomSession against a fake client (no server). The
delegation loop with this option is checked in test_atom_l1_gate; the stdio bridge against the in-process Atom stand-in
is skipped where msgpack, msgpack_numpy or websockets are absent.
"""
import contextlib
import hashlib
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from auriga.core.config import Config, ConfigError
from auriga.cortex.context import atom_delegation_gate, delegation_gate
from auriga.runtime.policy import atom_levels, delegate_policy
from auriga.runtime.policy.delegate_policy import XPolicyLabProcessPolicy
from auriga.runtime.policy.policy_workers import xpolicylab_ws_client as ws
from auriga.runtime.policy.policy_workers.xpolicylab_ws_client import AtomSession
from auriga.runtime.tools.definitions import public_definitions

HAVE_DEPENDENCIES = all(importlib.util.find_spec(name) for name in ("msgpack", "msgpack_numpy", "websockets"))
if HAVE_DEPENDENCIES:
    from xpolicylab_fake_server import FakeAtomServer

L1 = dict(adapter="atom", gate="atom_l1_v1", instruction_levels="model_choice", replan_steps=24,
          call_budget_max_steps=144, monitor_base_url="http://monitor.invalid/v1", monitor_key_file="/nonexistent/key")
NATIVE = "Put the fruits into the basket."
SUB = "Put the red apple into the basket."
LEFT = "Grasp the red apple on the table."
LEVELS = dict(global_task=NATIVE, sub_task=SUB, atom=dict(left=LEFT, right=None))

# sha256 of the robot_policy_delegate description and the startup guidance rendered at 6ad097a (before the option
# existed) for L1 + server_url ws://h:1 + features.wall_oss, by atom_memory. 'send' must reproduce them byte for byte.
BASELINE_6AD097A = {
    "episode": ("bc3a7957290044b527a34cb40d207b182daf0936ca38fb8fdb3882d4083f5082",
                "65bd0d01440a773f26dee9fc6c8a9e33b7a28d0766fcb96a4b4c704c9a60ef11"),
    "delegation": ("7dce4b0ee928b02295eaacf3ec72220e92d138db58c8bb5f4b48149fb2f5f937",
                   "59dfe63faaa098cd82b836bd5814896e95bd7965752a63ecff700589825261e9"),
}

SEND_SENTENCES = ("recent head-camera images and three text levels.",
                  "Every call sends all three levels. The task instruction is added for you; you give sub_task",
                  "the task instruction is always sent with them, so the policy reads all three levels it was trained on.")
OMIT_SENTENCES = ("recent head-camera images and two text levels.",
                  "Every call sends two levels. The policy does not receive the task instruction, so the sub_task has to "
                  "name the object and the destination by itself; you give sub_task",
                  "the task instruction is not sent, so the policy reads only these two levels and the sub_task has to "
                  "name the object and the destination by itself.")


def config(**wall_oss):
    return Config.from_dict(dict(features=dict(wall_oss=True), wall_oss=dict(L1, server_url="ws://h:1", **wall_oss)))


def rendered(cfg):
    """The delegate tool definition and startup guidance exactly as runtime/tools/builtins.create_registry builds them."""
    settings = cfg.wall_oss
    monitor = (delegation_gate.monitor_steps(settings), settings.monitor_takeover_consecutive,
               settings.call_budget_fraction)
    item = {entry["name"]: entry for entry in public_definitions(
        wall_oss_gate=settings.gate, wall_oss_call_budget=delegation_gate.published_budget(settings),
        wall_oss_monitor=monitor, wall_oss_atom=delegation_gate.atom_settings(settings))}["robot_policy_delegate"]
    return item, delegation_gate.developer_instructions(cfg)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ConfigCheck(unittest.TestCase):
    def test_default_is_send_and_omit_needs_atom_l1(self):
        self.assertEqual(Config.from_dict({}).wall_oss.atom_global_task, "send")
        self.assertEqual(Config.from_dict(dict(wall_oss=L1)).wall_oss.atom_global_task, "send")
        self.assertEqual(Config.from_dict(dict(wall_oss=dict(L1, atom_global_task="omit"))).wall_oss.atom_global_task,
                         "omit")
        Config.from_dict(dict(wall_oss=dict(L1, atom_global_task="omit", atom_memory="episode")))
        levels_gate = dict(L1, gate="atom_levels_v1")
        for bad in (dict(levels_gate, atom_global_task="omit"),
                    dict(adapter="atom", gate="atom_l3l2_v1", atom_global_task="omit"),
                    dict(adapter="atom", gate="pickplace_v9", atom_global_task="omit"),
                    dict(adapter="atom", atom_global_task="omit"),
                    dict(atom_global_task="omit")):
            with self.subTest(bad=bad), self.assertRaisesRegex(
                    ConfigError, "wall_oss_atom_global_task_omit_requires_adapter_atom_and_gate_atom_l1_v1"):
                Config.from_dict(dict(wall_oss=bad))
        with self.assertRaises((ConfigError, ValueError)):
            Config.from_dict(dict(wall_oss=dict(L1, atom_global_task="drop")))


class TextCheck(unittest.TestCase):
    def test_send_is_identical_to_6ad097a(self):
        for memory, (_, guidance) in BASELINE_6AD097A.items():
            default_item, default_dev = rendered(config(atom_memory=memory, atom_l1_monitor_every_chunks=1))
            send_item, send_dev = rendered(config(atom_memory=memory, atom_global_task="send", atom_l1_monitor_every_chunks=1))
            with self.subTest(memory=memory):
                self.assertEqual(default_item["description"], send_item["description"])
                self.assertEqual(digest(default_dev), guidance)
                self.assertEqual(digest(send_dev), guidance)
                self.assertIn("omit_global_task", default_item["inputSchema"]["properties"])
        # Callers that pass the older 3-tuple keep the send text.
        three = {entry["name"]: entry for entry in public_definitions(
            wall_oss_gate="atom_l1_v1", wall_oss_atom=(24, "episode", "fixed"))}["robot_policy_delegate"]
        four = {entry["name"]: entry for entry in public_definitions(
            wall_oss_gate="atom_l1_v1", wall_oss_atom=(24, "episode", "fixed", "send"))}["robot_policy_delegate"]
        self.assertEqual(three["description"], four["description"])

    def test_omit_changes_only_the_sentences_about_what_is_sent(self):
        for memory in ("episode", "delegation"):
            send_item, send_dev = rendered(config(atom_memory=memory))
            omit_item, omit_dev = rendered(config(atom_memory=memory, atom_global_task="omit"))
            send_text, omit_text = send_item["description"] + send_dev, omit_item["description"] + omit_dev
            for sentence in SEND_SENTENCES:
                self.assertIn(sentence, send_text)
                self.assertNotIn(sentence, omit_text)
            for sentence in OMIT_SENTENCES:
                self.assertIn(sentence, omit_text)
                self.assertNotIn(sentence, send_text)
            swapped = send_text
            for old, new in zip(SEND_SENTENCES, OMIT_SENTENCES):
                swapped = swapped.replace(old, new)
            self.assertEqual(swapped, omit_text)
            # Schema (with its field help and examples) is word-for-word the same.
            self.assertEqual(send_item["inputSchema"], omit_item["inputSchema"])
            self.assertIn("examples", omit_item["inputSchema"])
            for phrase in ("Global Task", "all three levels", "is added for you", "always sent"):
                self.assertNotIn(phrase, omit_text)

    def test_text_helpers(self):
        self.assertEqual(atom_delegation_gate.tool_description_l1(144, 24, 1, 0.8, "episode"),
                         atom_delegation_gate.tool_description_l1(144, 24, 1, 0.8, "episode", "send"))
        self.assertEqual(atom_delegation_gate.developer_text_l1(144, 24, 1, 0.8, "episode"),
                         atom_delegation_gate.developer_text_l1(144, 24, 1, 0.8, "episode", "send"))
        for function in (atom_delegation_gate.tool_description_l1, atom_delegation_gate.developer_text_l1):
            with self.assertRaisesRegex(ValueError, "unsupported_atom_global_task"):
                function(144, 24, 1, 0.8, "episode", "drop")
        self.assertEqual(delegation_gate.atom_settings(config(atom_global_task="omit").wall_oss)[3], "omit")
        self.assertEqual(delegation_gate.atom_settings(config().wall_oss)[3], "send")

    def test_receipt_block_leaves_out_the_global_task_line(self):
        wired = atom_levels.wire(NATIVE, dict(sub_task=SUB, left_arm_motion=LEFT, right_arm_motion=None))
        self.assertEqual(atom_levels.render(wired).splitlines()[0], "Global Task: " + NATIVE)
        self.assertEqual(atom_levels.render(wired, omit_global_task=True).splitlines(),
                         ["Sub Task: Put the red apple into the basket.",
                          "Atom Task: Left arm: Grasp the red apple on the table; right arm: Keep still."])


class CommandLineCheck(unittest.TestCase):
    def command(self, **kwargs):
        seen = []

        def popen(command, **_):
            seen.append(command)
            raise RuntimeError("stop_before_spawn")

        with tempfile.TemporaryDirectory() as directory:
            policy = XPolicyLabProcessPolicy("ws://h:1", python="/usr/bin/python3", start=False,
                                             log_path=Path(directory) / "client.log", **kwargs)
            with mock.patch.object(delegate_policy.subprocess, "Popen", popen):
                with self.assertRaisesRegex(RuntimeError, "stop_before_spawn"):
                    policy.start()
            policy.close()
        return seen[0]

    def test_flag_only_when_omitting(self):
        send = self.command(adapter="atom", instruction_levels="model_choice")
        self.assertEqual(send[-4:], ["--adapter", "atom", "--instruction-levels", "model_choice"])
        self.assertNotIn("--atom-global-task", send)
        self.assertEqual(self.command(adapter="atom", instruction_levels="model_choice", atom_global_task="send"), send)
        omit = self.command(adapter="atom", instruction_levels="model_choice", atom_global_task="omit")
        self.assertEqual(omit, send + ["--atom-global-task", "omit"])
        self.assertNotIn("--atom-global-task", self.command())
        for bad in (dict(atom_global_task="omit"), dict(adapter="atom", atom_global_task="drop")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "atom_global_task"):
                XPolicyLabProcessPolicy("ws://h:1", start=False, log_path="unused.log", **bad)

    def test_argparse_reaches_the_session(self):
        class Client:
            hello = dict(server="stand-in", capabilities=["omit_global_task", "explicit_recent_v1"], policy_meta={})
            server_instance_id = "sid"
            capabilities = frozenset(["omit_global_task", "explicit_recent_v1"])
            policy_meta = {}

            def __init__(self, *args, **kwargs):
                pass

            def close(self):
                pass

        def run(*extra):
            sessions, out = [], io.StringIO()
            with mock.patch.object(ws, "XPolicyLabClient", Client), \
                    mock.patch.object(ws, "serve", lambda session, *_: sessions.append(session)), \
                    contextlib.redirect_stdout(out):
                code = ws.main(["--stdio", "--server-url", "ws://h:1", "--adapter", "atom", *extra])
            self.assertEqual(code, 0, out.getvalue())
            return sessions[0], out.getvalue()

        session, ready = run("--instruction-levels", "model_choice")
        self.assertFalse(session.omit_global_task)
        self.assertNotIn("atom_global_task", ready)
        session, ready = run("--instruction-levels", "model_choice", "--atom-global-task", "omit")
        self.assertTrue(session.omit_global_task)
        self.assertIn('"atom_global_task": "omit"', ready)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            ws.main(["--stdio", "--server-url", "ws://h:1", "--adapter", "atom", "--atom-global-task", "drop"])


class FakeAtomClient:
    """Records each infer observation and answers like the Atom server (no network)."""

    def __init__(self):
        self.observations = []

    def reset(self):
        return dict(version=1, atom_index=None, atoms=[], recent=[])

    def request(self, kind, payload, step=None):
        observation = payload["observation"]
        self.observations.append(observation)
        memory = observation["atom_memory_v1"]
        row = dict(left_ee_pose=[0.1, 0.2, 0.9, 1, 0, 0, 0], right_ee_pose=[0.1, -0.2, 0.9, 1, 0, 0, 0],
                   left_ee_joint_state=[0.5], right_ee_joint_state=[0.5])
        return dict(payload=dict(actions=[dict(row) for _ in range(24)], atom_memory_v1=dict(
            version=1, atom_index=memory["atom_index"], atom_frame_ids=[a["sim_frame"] for a in memory["atoms"]],
            recent_frames=15, recent_stride=4)))


def images():
    return {camera: np.full((2, 2, 3), index, dtype=np.uint8) for index, camera in enumerate(ws.POLICY_CAMERAS)}


STATE = dict(left_ee_pose=np.array([0.1, 0.2, 0.9, 1, 0, 0, 0.]), right_ee_pose=np.array([0.1, -0.2, 0.9, 1, 0, 0, 0.]),
             left_ee_joint_state=np.array([1.0]), right_ee_joint_state=np.array([0.0]))


class ObservationCheck(unittest.TestCase):
    def infer(self, task_levels=LEVELS, **kwargs):
        client = FakeAtomClient()
        session = AtomSession(client, replan_steps=24, instruction_levels="model_choice", **kwargs)
        session.reset(task_id="task", context_key="c1")
        session.add_frames([np.zeros((2, 2, 3), dtype=np.uint8)], [0])
        result = session.infer(images(), STATE, "rendered", None, task_levels)
        return client.observations[0], result

    def test_send_requests_are_unchanged(self):
        for kwargs in ({}, dict(global_task="send")):
            observation, result = self.infer(**kwargs)
            self.assertEqual(set(observation), {"vision", "state", "instruction", "task_id", "sim_frame", "atom_index",
                                                "atom_memory_v1", "sub_tasks", "atom_task"})
            self.assertEqual((observation["instruction"], observation["sub_tasks"], observation["atom_task"]),
                             (NATIVE, [SUB], dict(left=LEFT, right=None)))
            self.assertEqual(result["task_levels"], dict(l3=NATIVE, l2=[SUB], l1=dict(left=LEFT, right=None)))

    def test_omit_keeps_the_native_instruction_and_adds_the_flag(self):
        observation, result = self.infer(global_task="omit")
        self.assertIs(observation["omit_global_task"], True)
        self.assertEqual((observation["instruction"], observation["sub_tasks"], observation["atom_task"]),
                         (NATIVE, [SUB], dict(left=LEFT, right=None)))
        self.assertEqual(result["task_levels"], dict(l3=None, l2=[SUB], l1=dict(left=LEFT, right=None),
                                                     global_task_omitted=True, instruction_sent=NATIVE))
        # Only an Atom Task is still one level.
        observation, _ = self.infer(dict(global_task=NATIVE, atom=dict(left=LEFT, right=None)), global_task="omit")
        self.assertIs(observation["omit_global_task"], True)

    def test_omit_needs_another_level_and_model_choice(self):
        with self.assertRaisesRegex(ValueError, "omit_global_task_requires_a_sub_task_or_atom_task"):
            self.infer(dict(global_task=NATIVE), global_task="omit")
        for levels in ("l3", "l3_l2"):
            with self.subTest(levels=levels), self.assertRaisesRegex(ValueError, "atom_global_task_omit_requires"):
                AtomSession(FakeAtomClient(), instruction_levels=levels, global_task="omit")
        with self.assertRaisesRegex(ValueError, "atom_global_task_omit_requires"):
            AtomSession(FakeAtomClient(), instruction_levels="model_choice", global_task="drop")


@unittest.skipUnless(HAVE_DEPENDENCIES, "msgpack, msgpack_numpy and websockets are policy-client dependencies")
class StdioBridgeCheck(unittest.TestCase):
    def test_omit_reaches_the_server(self):
        server = FakeAtomServer()
        self.addCleanup(server.close)
        with tempfile.TemporaryDirectory() as directory:
            policy = XPolicyLabProcessPolicy(server.url, python=sys.executable, timeout_s=5, replan_steps=24,
                                             log_path=Path(directory) / "client.log", adapter="atom",
                                             instruction_levels="model_choice", atom_global_task="omit")
            try:
                self.assertEqual(policy.metadata["atom_global_task"], "omit")
                policy.reset(task_id="task", context_key="ctx-0")
                path = Path(directory) / "c0.npz"
                np.savez(path, head=np.stack([np.zeros((2, 2, 3), np.uint8)]), sim_steps=np.asarray([0]),
                         **{"final_" + c: v for c, v in images().items()},
                         **{"state_" + k: v for k, v in STATE.items()})
                result = policy.infer([path], "rendered", None, task_levels=LEVELS)
                self.assertEqual(server.errors, [])
                self.assertIs(server.observations[-1]["omit_global_task"], True)
                self.assertEqual(server.observations[-1]["instruction"], NATIVE)
                self.assertEqual(result["task_levels"]["l3"], None)
            finally:
                policy.close()


if __name__ == "__main__":
    unittest.main()
