"""Shared RoboColiseum test fixtures: a G2 config, a started Harness over the in-memory Bridge, and a Workbench
benchmark start that stops at the session start (no simulator, model, GPU or network)."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import time
import unittest

from auriga.apps.gateway.workbench import Workbench
from auriga.core.config import Config
from auriga.core.storage.store import Store
from auriga.robot.backends.robocoliseum import RobotBackend
from auriga.robot.backends.robocoliseum.protocol import Bridge
from auriga.runtime.harness import Harness
from test_robocoliseum_backend import Kinematics
from test_robocoliseum_protocol import request


# Generic checker, scoring and step-budget words that no compliant model text contains (matched case-insensitively).
FORBIDDEN_TOKENS = ("checker", "task check", "task_check", "step budget", "problems.json", "llm_task", "baseline",
                    "bonus")


def forbidden_tokens_in(text, tokens=FORBIDDEN_TOKENS):
    """The tokens of ``tokens`` that occur in ``text`` (case-insensitive, whitespace collapsed)."""
    folded = " ".join(text.split()).lower()
    return [token for token in tokens if token.lower() in folded]


def config(**robocoliseum):
    return Config.from_dict({'backend': {'environment': 'robocoliseum', 'robot_model_id': 'G2_omnipicker'},
        'features': {'observation_profile': 'rgbd_proprio_calibrated_v1', 'external_perception': False,
                     'object_table': False, 'scene3d': False, 'completion_guidance': 'none', 'default_task_notes': False},
        'robocoliseum': robocoliseum})


class HarnessCase(unittest.TestCase):
    def harness(self, **robocoliseum):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        selected = config(**robocoliseum)
        bridge = Bridge(); bridge.connect(); bridge.receive(request())
        backend = RobotBackend(config=selected, run_dir=Path(directory.name)/'robot', bridge=bridge, kinematics=Kinematics())
        store = Store(Path(directory.name)/'store', dict(run_id='r', episode_id='ep', env_instance_id='env', env_generation=1))
        self.addCleanup(store.close); self.addCleanup(backend.close)
        harness = Harness(store, backend, config=selected)
        backend.on_episode_end = harness._native_progress
        harness.start()
        return harness

    def drive(self, harness, tool, args, identifier, right_jaw=lambda row: -.5, terminal_at=None, stop_at=None):
        """Run one tool call while a fake native loop confirms rows; row k (1-based) reports right_jaw(k)."""
        bridge, wires = harness.robot.bridge, []
        with ThreadPoolExecutor() as pool:
            future = pool.submit(harness.invoke, tool, args, {'tool_call_id': identifier}, role='actor')
            while not future.done():
                if bridge._pending is None:
                    time.sleep(.0005)
                    continue
                wires.append(bridge.next_command()['result'])
                bridge.mark_sent()
                if stop_at is not None and len(wires) == stop_at:
                    break  # Leave this row unacknowledged (fault injection).
                incoming = request(done=terminal_at is not None and len(wires) == terminal_at)
                incoming['params']['states']['gripper_states'] = [-.5, right_jaw(len(wires))]
                bridge.receive(incoming)
            return future.result(timeout=20), wires


class _Reached(Exception):
    pass


def start_workbench(test, robocoliseum, task="g2op_manip_sorting_packages", payload=None):
    """(task prompt record, developer instructions) of a benchmark Workbench start under ``robocoliseum``."""
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    root = Path(directory.name)
    selected = Config.from_dict({'backend': {'environment': 'robocoliseum', 'robot_model_id': 'G2_omnipicker'},
        'run': {'task': task, 'benchmark': True, 'run_dir': str(root / 'run')},
        'features': {'observation_profile': 'rgbd_proprio_calibrated_v1', 'external_perception': False,
                     'self_briefing': False, 'object_table': False, 'scene3d': False,
                     'completion_guidance': 'none', 'default_task_notes': False},
        'robocoliseum': robocoliseum})
    payload = payload if payload is not None else request()
    payload['params']['prompt'] = 'Sort packages'
    bridge = Bridge(); bridge.connect(); bridge.receive(payload)
    backend = RobotBackend(config=selected, run_dir=root / 'robot', bridge=bridge, kinematics=Kinematics())
    test.addCleanup(backend.close)
    workbench = Workbench(root / 'run', robot=backend, config=selected)
    test.addCleanup(workbench.store.close)
    captured = {}

    def session_start(tools, instructions, *rest):
        captured['instructions'] = instructions
        raise _Reached()
    workbench.session.start = session_start
    with test.assertRaises(_Reached):
        asyncio.run(workbench.start("", benchmark=True))
    records = [record for record in workbench.store.records("configuration") if "prompt" in record]
    test.assertEqual(len(records), 1)
    return records[0], captured['instructions']
