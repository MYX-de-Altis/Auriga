"""StellarVLA-Atom client: actor-chosen task levels (model_choice) and memory across calls (atom_memory episode).

CPU only. The memory planning runs without a server; the wire checks use the in-process Atom stand-in and, like
test_atom_client, are skipped where msgpack, msgpack_numpy or websockets are absent.
"""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from auriga.runtime.policy.policy_workers.xpolicylab_ws_client import AtomSession, chosen_task_levels

HAVE_DEPENDENCIES = all(importlib.util.find_spec(name) for name in ("msgpack", "msgpack_numpy", "websockets"))
if HAVE_DEPENDENCIES:
    from xpolicylab_fake_server import FakeAtomServer
    from test_xpolicylab_client import STATE, images
    from auriga.runtime.policy.policy_workers.xpolicylab_ws_client import XPolicyLabClient
    from auriga.runtime.policy.delegate_policy import XPolicyLabProcessPolicy

NATIVE = "Put the fruits into the basket."
LEVELS = dict(global_task=NATIVE, sub_task="Put the red apple into the basket",
              atom=dict(left="Move the left arm towards the red apple", right=None))


def head(clock):
    """A head frame that encodes its clock (pixel value), so a test can tell which frame was shown."""
    return np.full((2, 2, 3), clock % 251, dtype=np.uint8)


class NoServer:
    def reset(self):
        return dict(version=1, atom_index=None, atoms=[], recent=[])


def start_atom(session):
    """What infer does before planning: a call start (or an atom_key change) begins a new atom."""
    if session.new_call:
        if not session.atom_starts or session.atom_starts[-1] != session.clock:
            session.atom_starts.append(session.clock)
        session.atom_index += 1
        session.new_call = False


def run_call(session, first_step, chunks, memory="episode", key="run/ep/1"):
    """One delegation: reset, the start capture (one frame), then ``chunks`` chunks of 24 steps; returns the plans."""
    session.reset(task_id="task", memory=memory, episode_key=key)
    session.add_frames([head(first_step)], [first_step])
    plans = []
    for k in range(chunks):
        start_atom(session)
        plans.append(session.plan())
        steps = list(range(first_step + 1 + 24 * k, first_step + 25 + 24 * k))
        session.add_frames([head(s) for s in steps], steps)
    return plans


def ids(plan):
    now, recent, long_term, current = plan
    return now, [i for i, _ in recent], [i for i, _ in long_term], current[0]


class LevelsCheck(unittest.TestCase):
    def test_chosen_levels_validation(self):
        self.assertEqual(chosen_task_levels(LEVELS), (NATIVE, [LEVELS["sub_task"]], LEVELS["atom"]))
        self.assertEqual(chosen_task_levels(dict(global_task=NATIVE)), (NATIVE, [], None))
        for bad in (None, dict(global_task=" "), dict(LEVELS, sub_task=" "), dict(LEVELS, atom=dict(left="x")),
                    dict(LEVELS, atom=dict(left=" ", right=None))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                chosen_task_levels(bad)


class EpisodeMemoryPlanCheck(unittest.TestCase):
    def session(self):
        return AtomSession(NoServer(), replan_steps=24, instruction_levels="model_choice")

    def test_fresh_call_numbers_frames_from_zero(self):
        plans = run_call(self.session(), 100, 4)
        self.assertEqual([ids(p) for p in plans],
                         [(0, [], [], 0), (24, list(range(0, 24, 4)), [], 0), (48, list(range(0, 48, 4)), [], 0),
                          (72, list(range(12, 72, 4)), [], 0)])

    def test_contiguous_call_keeps_real_recent_frames_and_the_previous_atom(self):
        session = self.session()
        run_call(session, 100, 4)
        plans = run_call(session, 196, 2)  # starts on the native step where the first call ended
        self.assertTrue(session.continued)
        self.assertEqual(session.atom_starts, [0, 96])
        self.assertEqual(ids(plans[0]), (96, list(range(36, 96, 4)), [0], 96))
        # The frame shown at clock c is the one recorded at native step 100 + c.
        now, recent, long_term, current = plans[0]
        self.assertEqual([session_frame for session_frame, _ in long_term], [0])

    def test_jump_starts_a_segment_with_the_hand_back_frame_as_an_atom_and_renumbers(self):
        session = self.session()
        run_call(session, 100, 4)
        run_call(session, 196, 2)
        plans = run_call(session, 400, 4)  # the actor moved the robot from step 244 to 400
        self.assertEqual(session.atom_starts, [0, 96, 144, 145])
        self.assertEqual(session.segment_start, 145)
        # R < 15: now = 4R + 3, recent at 3.., the latest three earlier atom starts at 0, 1, 2.
        self.assertEqual(ids(plans[0]), (3, [], [0, 1, 2], 3))
        self.assertEqual(ids(plans[1]), (27, list(range(3, 27, 4)), [0, 1, 2], 3))
        self.assertEqual([clock for _, clock in plans[1][2]], [0, 96, 144])
        self.assertEqual([clock for _, clock in plans[1][1]], list(range(145, 169, 4)))
        # A full window: clock numbers unchanged, up to 10 earlier atoms.
        more = run_call(session, 497, 2)
        now, recent, long_term, current = ids(more[0])
        self.assertEqual((len(recent), long_term[-1] < recent[0]), (15, True))

    def test_unknown_or_other_episode_or_delegation_mode_starts_fresh(self):
        session = self.session()
        run_call(session, 100, 2)
        run_call(session, 148, 1, key="run/ep/2")
        self.assertEqual((session.continued, session.atom_starts), (False, [0]))
        run_call(session, 172, 1, memory="delegation", key="run/ep/2")
        self.assertEqual((session.continued, session.atom_starts), (False, [0]))
        session.reset(task_id="task", memory="episode", episode_key="run/ep/2")
        self.assertFalse(session.continued)  # the previous call ran with delegation memory
        session.add_frames([head(0)])
        start_atom(session)
        session.reset(task_id="task", memory="episode", episode_key="run/ep/2")
        session.add_frames([head(1)])  # native step unknown: treated as a jump
        start_atom(session)
        self.assertEqual((session.continued, session.segment_start, session.atom_starts), (True, 1, [0, 1]))

    def test_partial_window_with_an_uneven_segment_leaves_fewer_slots(self):
        session = self.session()
        run_call(session, 100, 1)
        session.reset(task_id="task", memory="episode", episode_key="run/ep/1")
        session.add_frames([head(s) for s in range(300, 302)], [300, 301])  # 2 frames into a new segment
        start_atom(session)
        now, recent, long_term, current = ids(session.plan())
        # d = 1 frame beyond the (empty) stride window: two slots at most.
        self.assertEqual((now, recent, long_term, current), (3, [], [0, 1], 3))


@unittest.skipUnless(HAVE_DEPENDENCIES, "msgpack, msgpack_numpy and websockets are policy-client dependencies")
class AtomLevelsWireCheck(unittest.TestCase):
    def test_model_choice_levels_and_episode_memory_over_the_wire(self):
        server = FakeAtomServer()
        self.addCleanup(server.close)
        client = XPolicyLabClient(server.url, evaluation_id="eval-1", trial_id="trial-1", timeout_s=5.0)
        self.addCleanup(client.close)
        session = AtomSession(client, replan_steps=24, instruction_levels="model_choice")
        session.reset(task_id="classify_objects", context_key="c1", memory="episode", episode_key="run/ep/1")
        session.add_frames([head(10)], [10])
        session.infer(images(0), STATE, "rendered", None, LEVELS)
        session.add_frames([head(s) for s in range(11, 35)], list(range(11, 35)))
        session.infer(images(1), STATE, "rendered", None, LEVELS)
        session.reset(task_id="classify_objects", context_key="c2", memory="episode", episode_key="run/ep/1")
        session.add_frames([head(90)], [90])  # jump
        third = session.infer(images(2), STATE, "rendered", None, dict(global_task=NATIVE))
        self.assertEqual(server.errors, [])
        obs = server.observations
        self.assertEqual(obs[0]["instruction"], NATIVE)
        self.assertEqual(obs[0]["sub_tasks"], [LEVELS["sub_task"]])
        self.assertEqual(obs[0]["atom_task"], dict(left=LEVELS["atom"]["left"], right=None))
        self.assertNotIn("sub_tasks", obs[2])
        self.assertNotIn("atom_task", obs[2])
        self.assertEqual([o["atom_index"] for o in obs], [0, 0, 1])
        # Third request (explicit_recent_v1): real native frame IDs (10, 34, 90), zero fake 4R+3 renumbering!
        atoms = obs[2]["atom_memory_v1"]["atoms"]
        self.assertEqual(obs[2]["atom_memory_v1"]["recent_mode"], "explicit")
        self.assertEqual([a["sim_frame"] for a in atoms], [10, 34, 90])
        self.assertEqual([int(a["face_view"][0, 0, 0]) for a in atoms], [10, 34, 90])
        self.assertEqual((obs[2]["sim_frame"], obs[2]["atom_memory_v1"]["recent"]), (90, []))
        self.assertEqual((third["atom_index"], third["long_term_frames"], third["episode_continued"]), (1, [10, 34], True))
        self.assertEqual(third["task_levels"], dict(l3=NATIVE, l2=[], l1=None))

    def test_stdio_bridge_forwards_memory_and_task_levels(self):
        server = FakeAtomServer()
        self.addCleanup(server.close)
        with tempfile.TemporaryDirectory() as directory:
            policy = XPolicyLabProcessPolicy(server.url, python=sys.executable, timeout_s=5, replan_steps=24,
                                             log_path=Path(directory) / "client.log", adapter="atom",
                                             instruction_levels="model_choice")
            try:
                self.assertEqual(policy.metadata["instruction_levels"], "model_choice")
                for n, (key, step) in enumerate((("run/ep/1", 5), ("run/ep/1", 77))):
                    policy.reset(task_id="classify_objects", context_key=f"ctx-{n}", memory="episode", episode_key=key)
                    path = Path(directory) / f"c{n}.npz"
                    np.savez(path, head=np.stack([head(step)]), sim_steps=np.asarray([step]),
                             **{"final_" + c: v for c, v in images().items()},
                             **{"state_" + k: v for k, v in STATE.items()})
                    result = policy.infer([path], "rendered", None, task_levels=LEVELS)
                self.assertEqual((result["atom_index"], result["episode_continued"], result["long_term_frames"]),
                                 (1, True, [5]))
                self.assertEqual(server.errors, [])
                self.assertEqual(server.observations[-1]["atom_task"]["left"], LEVELS["atom"]["left"])
            finally:
                policy.close()


if __name__ == "__main__":
    unittest.main()
