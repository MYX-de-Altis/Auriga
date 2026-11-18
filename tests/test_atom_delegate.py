"""StellarVLA-Atom behind robot_policy_delegate (wall_oss.adapter = atom), CPU only.

The client side against an in-process stand-in of the Atom server (tests/xpolicylab_fake_server.py FakeAtomServer),
the instruction-to-task-level mapping, the stdio bridge, and the delegation loop forwarding the native task text.
"""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

from auriga.core.config import Config, ConfigError
from auriga.runtime.policy import delegation
from test_policy_delegation import DelegationFixture, FakePolicy, temporary

HAVE_DEPENDENCIES = all(importlib.util.find_spec(name) for name in ("msgpack", "msgpack_numpy", "websockets"))

if HAVE_DEPENDENCIES:
    from xpolicylab_fake_server import FakeAtomServer
    from test_xpolicylab_client import STATE, images, write_capture
    from auriga.runtime.policy.policy_workers.xpolicylab_ws_client import AtomSession, XPolicyLabClient
    from auriga.runtime.policy.delegate_policy import XPolicyLabProcessPolicy

from auriga.runtime.policy.policy_workers.xpolicylab_ws_client import atom_task_levels

NATIVE = "Put the fruits into the basket."
STEP = "Put the red apple into the basket."


class TaskLevelCheck(unittest.TestCase):
    def test_l3_l2_sends_native_task_as_l3_and_the_delegated_command_as_l2(self):
        self.assertEqual(atom_task_levels(STEP, NATIVE, "l3_l2"), (NATIVE, [STEP]))

    def test_l3_l2_sends_only_l3_when_the_command_is_the_native_task_or_it_is_unknown(self):
        self.assertEqual(atom_task_levels(NATIVE, NATIVE, "l3_l2"), (NATIVE, []))
        self.assertEqual(atom_task_levels(" put the fruits into the BASKET ", NATIVE, "l3_l2"),
                         ("put the fruits into the BASKET", []))
        self.assertEqual(atom_task_levels(STEP, None, "l3_l2"), (STEP, []))
        self.assertEqual(atom_task_levels(STEP, "  ", "l3_l2"), (STEP, []))

    def test_l3_sends_the_delegated_command_alone(self):
        self.assertEqual(atom_task_levels(STEP, NATIVE, "l3"), (STEP, []))

    def test_rejects_empty_instruction_and_unknown_mode(self):
        with self.assertRaises(ValueError):
            atom_task_levels(" ", NATIVE, "l3_l2")
        with self.assertRaises(ValueError):
            atom_task_levels(STEP, NATIVE, "l3_l2_l1")


class ConfigKeyCheck(unittest.TestCase):
    def test_adapter_and_instruction_levels(self):
        settings = Config().wall_oss
        self.assertEqual((settings.adapter, settings.instruction_levels), ("wallx", "l3_l2"))
        atom = Config.from_dict(dict(wall_oss=dict(adapter="atom", instruction_levels="l3"))).wall_oss
        self.assertEqual((atom.adapter, atom.instruction_levels), ("atom", "l3"))
        for bad in (dict(adapter="pi05"), dict(instruction_levels="l1")):
            with self.assertRaises(ConfigError):
                Config.from_dict(dict(wall_oss=bad))


@unittest.skipUnless(HAVE_DEPENDENCIES, "msgpack, msgpack_numpy and websockets are policy-client dependencies")
class AtomSessionCheck(unittest.TestCase):
    def session(self, levels="l3_l2"):
        server = FakeAtomServer()
        self.addCleanup(server.close)
        client = XPolicyLabClient(server.url, evaluation_id="eval-1", trial_id="trial-1", timeout_s=5.0)
        self.addCleanup(client.close)
        session = AtomSession(client, replan_steps=24, instruction_levels=levels)
        session.reset(task_id="classify_objects", context_key="ctx-1")
        return server, session

    def test_v1_infer_messages_memory_frames_and_task_levels(self):
        server, session = self.session()
        session.add_frames([images(0)["cam_head"]])
        first = session.infer(images(0), STATE, STEP, NATIVE)
        session.add_frames([images(k % 200)["cam_head"] for k in range(1, 25)])
        second = session.infer(images(1), STATE, STEP, NATIVE)
        session.add_frames([images(3)["cam_head"]] * 48)
        third = session.infer(images(2), STATE, STEP, NATIVE)
        self.assertEqual(server.errors, [])
        self.assertEqual([f["message_type"] for f in server.frames], ["hello", "reset", "infer", "infer", "infer"])
        for frame in server.frames[2:]:
            self.assertEqual(set(frame["payload"]), {"observation"})
        obs = server.observations
        self.assertEqual([o["sim_frame"] for o in obs], [0, 24, 72])
        self.assertEqual([o["atom_index"] for o in obs], [0, 0, 0])
        self.assertEqual([o["atom_memory_v1"]["atom_index"] for o in obs], [None, 0, 0])
        self.assertEqual([[f["sim_frame"] for f in o["atom_memory_v1"]["recent"]] for o in obs],
                         [[], [0, 4, 8, 12, 16, 20], list(range(12, 72, 4))])
        # The delegation start frame is the one atom: kept and sent back, never a long-term memory frame.
        self.assertEqual([[f["sim_frame"] for f in o["atom_memory_v1"]["atoms"]] for o in obs], [[], [0], [0]])
        for o in obs:
            self.assertEqual((o["instruction"], o["sub_tasks"]), (NATIVE, [STEP]))
            self.assertNotIn("atom_task", o)
        self.assertEqual((first["chunk_length"], second["sim_frame"], third["memory_frame_ids"]), (32, 24, [0]))
        self.assertEqual(third["task_levels"], dict(l3=NATIVE, l2=[STEP], l1=None))
        # Only the atom frame and the short-term window stay buffered.
        self.assertEqual(min(f for f in session.frames if f > 0), 13)

    def test_l3_mode_and_native_delegation_send_no_subtask(self):
        server, session = self.session(levels="l3")
        session.add_frames([images(0)["cam_head"]])
        session.infer(images(0), STATE, STEP, NATIVE)
        self.assertEqual(server.observations[0]["instruction"], STEP)
        self.assertNotIn("sub_tasks", server.observations[0])

    def test_short_chunk_and_bad_memory_reply_are_errors(self):
        server, session = self.session()
        session.replan_steps = 33
        session.add_frames([images(0)["cam_head"]])
        with self.assertRaisesRegex(ValueError, "at_least_33"):
            session.infer(images(0), STATE, STEP, NATIVE)


@unittest.skipUnless(HAVE_DEPENDENCIES, "msgpack, msgpack_numpy and websockets are policy-client dependencies")
class AtomBridgeCheck(unittest.TestCase):
    def test_stdio_bridge_with_atom_adapter(self):
        server = FakeAtomServer()
        self.addCleanup(server.close)
        with tempfile.TemporaryDirectory() as directory:
            policy = XPolicyLabProcessPolicy(server.url, python=sys.executable, timeout_s=5, replan_steps=24,
                                             log_path=Path(directory) / "client.log", adapter="atom",
                                             instruction_levels="l3_l2")
            try:
                self.assertEqual((policy.metadata["policy_adapter"], policy.metadata["instruction_levels"]),
                                 ("Atom", "l3_l2"))
                policy.reset(task_id="classify_objects", context_key="ctx-5")
                first = write_capture(directory, "first", [images()["cam_head"]])
                result = policy.infer([first], STEP, NATIVE)
                self.assertEqual((result["sim_frame"], result["chunk_length"]), (0, 32))
                chunk = write_capture(directory, "chunk", [images(3)["cam_head"]] * 24)
                result = policy.infer([chunk], STEP, NATIVE)
                self.assertEqual((result["sim_frame"], result["recent_frame_ids"]), (24, [0, 4, 8, 12, 16, 20]))
                self.assertEqual(server.errors, [])
                self.assertEqual(server.observations[-1]["sub_tasks"], [STEP])
            finally:
                policy.close()


class RecordingPolicy(FakePolicy):
    def infer(self, capture_paths, instruction, task_instruction="<not passed>"):
        self.task_instructions = getattr(self, "task_instructions", []) + [task_instruction]
        return super().infer(capture_paths, instruction)


class AtomDelegationCheck(DelegationFixture):
    def test_atom_adapter_forwards_native_task_text_and_keeps_actor_record_unchanged(self):
        policy = RecordingPolicy()
        harness, _ = self.harness(temporary(self), policy, wall_oss=dict(adapter="atom", replan_steps=24))
        response = self.delegate(harness, instruction=STEP, max_policy_steps=48)
        self.assertTrue(response.success, response.data)
        native = harness.latest["task_instruction"]
        self.assertEqual(policy.task_instructions, [native, native])
        public = response.data["request"]
        self.assertNotIn("policy_task_instruction", public)
        self.assertNotIn("instruction_levels", public)
        record = harness.store.read("policy_delegation_request", public["delegation_id"])
        self.assertEqual(record["policy"], delegation.ATOM_POLICY_IDENTITY)
        self.assertEqual(record["policy_task_levels"], dict(instruction_levels="l3_l2", task_instruction=native))

    def test_wallx_adapter_call_is_unchanged(self):
        policy = RecordingPolicy()
        harness, _ = self.harness(temporary(self), policy)
        response = self.delegate(harness, instruction=STEP, max_policy_steps=16)
        self.assertTrue(response.success, response.data)
        self.assertEqual(policy.task_instructions, ["<not passed>"])
        record = harness.store.read("policy_delegation_request", response.data["request"]["delegation_id"])
        self.assertEqual(record["policy"], delegation.POLICY_IDENTITY)
        self.assertNotIn("policy_task_levels", record)


if __name__ == "__main__":
    unittest.main()
