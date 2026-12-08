"""Raw/cached parity, including stochastic replay on separate Atom and Judge devices."""
import json
import os
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from .test_mc import L2, OBS, layer_fixture
from .train import main, read_capture, read_manifest
from .utils import AtomKVForward, record_raw_decision
from .wallx import (begin_pass, cached_single_step_input, export_policy_expert, finish_candidate,
                    integrate_flow, observe_kv)


def euler(step, initial, times, *, method):
    assert method == "euler"
    path = [initial]
    for t, end in zip(times[:-1], times[1:]):
        path.append(path[-1] + (end - t) * step(t, path[-1]))
    return torch.stack(path)


class FixturePolicy:
    def __init__(self, device):
        self.device = device
        self.layer = layer_fixture()
        module = nn.Module().eval()
        module.model = SimpleNamespace(language_model=SimpleNamespace(layers=[SimpleNamespace(
            layer_type="linear_attention"), self.layer]))
        self.model = SimpleNamespace(model_type="qwen3_5", model=module)
        self.calls = 0
        self.cached = False
        self.intervals = 3

    def policy_meta(self):
        return {"refiner_enabled": False}

    def server_capabilities(self):
        return ["omit_global_task"]

    def update_obs(self, observation):
        self.current = observation

    @torch.inference_mode()
    def get_action(self):
        self.calls += 1
        image = self.current["vision"]["cam_head"]["color"]
        assert isinstance(image, np.ndarray) and image.dtype == np.uint8
        x = torch.randn(1, 2, 3, device=self.device) + int(image[0, 0, 0])
        self.evaluations = []

        def velocity(t, action):
            self.evaluations.append(action.detach().clone())
            condition = action[:, 0] + t
            k = action.reshape(1, 1, 3, 2)
            begin_pass(condition, None)
            observe_kv(self.layer.self_attn, k, k + 1)
            self.expected = dict(condition=condition[0].cpu(), kv=[(k[0].cpu(), (k[0] + 1).cpu())])
            return action * 0.5 + t

        times = torch.linspace(0, 1, self.intervals + 1, device=x.device)
        if self.cached:
            if self.intervals == 1:
                x = cached_single_step_input(x, times)
            x = x + (times[1] - times[0]) * velocity(times[0], x)
        if not self.cached or self.intervals > 1:
            x = integrate_flow(euler, velocity, x, times, cached=self.cached)[-1]
        finish_candidate(x)
        self.expected["candidate"] = x[0].cpu()
        return {"actions": x}


class RawReplayTests(unittest.TestCase):
    def test_cli_passes_boolean_to_train(self):
        required = ["--manifest", "manifest.jsonl", "--expert-file", "expert.pt", "--out", "run"]
        for flags, expected in (([], False), (["--no-direct-kv"], True), (["--no-direct-kv", "true"], True),
                                (["--no-direct-kv=false"], False)):
            with self.subTest(flags=flags), patch("atom_confidence.train.train") as train:
                main(required + flags)
                self.assertIs(train.call_args.kwargs["no_direct_kv"], expected)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main(required + ["--no-direct-kv", "sometimes"])
        with self.assertRaisesRegex(ValueError, "boolean"):
            read_manifest(Path("unused"), "test-policy", no_direct_kv="false")

    def test_replay_and_train_without_cached_records(self):
        atom_device = torch.device(os.getenv("ATOM_TEST_DEVICE", "cpu"))
        judge_device = torch.device(os.getenv("JUDGE_TEST_DEVICE", "cpu"))
        policy = FixturePolicy(atom_device)
        expert = export_policy_expert(policy, policy_id="test-policy")
        runner = AtomKVForward(policy, expert, atom_device)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = {}
            for i, (split, index) in enumerate((("train", 0), ("train", 1), ("val", 0))):
                path = root / f"raw-{i}.pt"
                identity = dict(episode_id=split, subtask_id="s1", index=index)
                obs = dict(OBS, vision={"cam_head": {"color": np.full((2, 2, 3), i, dtype=np.uint8)}})
                record_raw_decision(policy, expert, obs, 15, device=atom_device, path=path, **identity)
                raw = torch.load(path, weights_only=True)
                self.assertEqual(raw["format"], "atom-l2-request-v2")
                self.assertNotIn("executed_candidate", raw)
                self.assertNotIn("candidate", raw)
                self.assertEqual(len(policy.evaluations), 3)
                torch.testing.assert_close(raw["entering_action"], policy.evaluations[-1].cpu())
                baseline = dict(policy.expected, **identity, subtask=L2, format="atom-l2-decision-v1",
                                policy_id=expert["policy_id"], layer_ids=expert["layer_ids"],
                                refiner=False, remaining_steps=15)
                cached_path = root / f"cache-{split}-{index}.pt"
                torch.save(baseline, cached_path)
                cached = read_capture(cached_path, split, "s1", L2, index)
                cpu_rng = torch.get_rng_state()
                gpu_rng = torch.cuda.get_rng_state(atom_device) if atom_device.type == "cuda" else None
                sample = runner.read_raw(path, split, "s1", L2, index)
                self.assertEqual(len(policy.evaluations), 1)
                self.assertTrue(torch.equal(cpu_rng, torch.get_rng_state()))
                if gpu_rng is not None:
                    self.assertTrue(torch.equal(gpu_rng, torch.cuda.get_rng_state(atom_device)))
                self.assertEqual(set(cached), set(sample))
                for key in ("candidate", "condition", "kv"):
                    torch.testing.assert_close(sample[key], cached[key], rtol=0, atol=0)
                row = rows.setdefault(split, dict(episode_id=split, case_id=split, subtask_id="s1", subtask=L2,
                                                  split=split, policy_id="test-policy", controller="atom_only",
                                                  scored_subtask=True, subtask_success=(split == "train"), decisions=[]))
                row["decisions"].append(dict(raw_record=path.name, index=index))
            manifest = root / "manifest.jsonl"
            manifest.write_text("\n".join(map(json.dumps, rows.values())), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing record"):
                read_manifest(manifest, "test-policy")
            torch.save(expert, root / "expert.pt")
            args = ["--manifest", str(manifest), "--expert-file", str(root / "expert.pt"), "--device",
                    str(judge_device), "--epochs", "1", "--batch-size", "2", "--rank", "2", "--seed", "7"]
            before = policy.calls
            with patch.object(AtomKVForward, "from_config", return_value=runner) as load_atom, \
                    patch.object(policy, "update_obs", wraps=policy.update_obs) as observations:
                main(args + ["--out", str(root / "raw"), "--no-direct-kv", "--atom-config", "fixture",
                             "--atom-device", str(atom_device)])
            load_atom.assert_called_once()
            self.assertEqual(policy.calls - before, 3)
            requests = [call.args[0] for call in observations.call_args_list]
            self.assertEqual([obs["instruction"] for obs in requests], [L2] * 3)
            self.assertCountEqual([int(obs["vision"]["cam_head"]["color"][0, 0, 0]) for obs in requests], [0, 1, 2])

            for split, row in rows.items():
                for decision in row["decisions"]:
                    decision.pop("raw_record")
                    decision["record"] = f"cache-{split}-{decision['index']}.pt"
            manifest.write_text("\n".join(map(json.dumps, rows.values())), encoding="utf-8")
            with patch.object(AtomKVForward, "from_config") as load_atom:
                main(args + ["--out", str(root / "cached")])
            load_atom.assert_not_called()
            self.assertEqual(policy.calls - before, 3)
            for run, no_direct_kv in (("raw", True), ("cached", False)):
                checkpoint = torch.load(root / run / "best.pt", map_location="cpu", weights_only=True)
                self.assertIs(checkpoint["metrics"]["no_direct_kv"], no_direct_kv)
            raw = torch.load(path, weights_only=True)
            self.assertNotIn("kv", raw)
            # Existing requests still replay the complete trajectory and check the old reference.
            raw["format"] = "atom-l2-request-v1"
            for key in ("entering_action", "flow_times", "flow_route"):
                raw.pop(key)
            raw["executed_candidate"] = cached["candidate"].clone()
            torch.save(raw, path)
            runner.read_raw(path, "val", "s1", L2, 0)
            self.assertEqual(len(policy.evaluations), 3)
            raw["executed_candidate"] += 1
            torch.save(raw, path)
            with self.assertRaisesRegex(ValueError, "differs from the executed"):
                runner.read_raw(path, "val", "s1", L2, 0)
            with self.assertRaisesRegex(ValueError, "identity"):
                runner.read_raw(path, "val", "s1", "a different L2", 0)

    def test_cached_prefill_and_single_step(self):
        policy = FixturePolicy(torch.device("cpu"))
        policy.cached = True
        expert = export_policy_expert(policy, policy_id="test-policy")
        runner = AtomKVForward(policy, expert, "cpu")
        obs = dict(OBS, vision={"cam_head": {"color": np.zeros((2, 2, 3), dtype=np.uint8)}})
        with TemporaryDirectory() as tmp:
            for n in (1, 2, 5):
                policy.intervals = n
                path = Path(tmp) / f"{n}.pt"
                reply = record_raw_decision(policy, expert, obs, 9, device="cpu", path=path,
                                            episode_id="ep", subtask_id="s", index=n)
                latent = policy.evaluations[-1]
                expected = policy.expected
                raw = torch.load(path, weights_only=True)
                torch.testing.assert_close(raw["entering_action"], latent)
                self.assertEqual(raw["entering_action"].untyped_storage().nbytes(),
                                 latent.numel() * latent.element_size())
                sample = runner.read_raw(path, "ep", "s", L2, n)
                self.assertEqual(len(policy.evaluations), min(2, n))
                torch.testing.assert_close(sample["candidate"], reply["actions"][0], rtol=0, atol=0)
                torch.testing.assert_close(sample["kv"], expected["kv"], rtol=0, atol=0)
                torch.testing.assert_close(sample["condition"], expected["condition"], rtol=0, atol=0)
            policy.cached = False
            with self.assertRaisesRegex(ValueError, "route or time grid"):
                runner.read_raw(path, "ep", "s", L2, n)
            policy.cached = True
            raw["entering_action"][0, 0, 0] = float("nan")
            torch.save(raw, path)
            with self.assertRaisesRegex(ValueError, "entering_action"):
                runner.read_raw(path, "ep", "s", L2, n)
