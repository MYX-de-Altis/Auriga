"""CPU-only JiL contract tests on the repository's synthetic one-layer Atom fixture."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from threading import Barrier
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from . import train as mc_training
from .jil_data import Attempt, Chunk, RawReplay, read_index, split_layouts
from .jil_engine import Recipe, Trainer, scheduled_lr
from .jil_metrics import evaluate
from .jil_td import (Workers, batches, frozen_copy, lambda_returns, out_of_fold, scalar,
                     train_batch, update_ema)
from .judge import load_judge, MCJudge
from .test_raw_replay import FixturePolicy, raw_observation
from .train_jil import check_paths, parse_args
from .utils import AtomKVForward, record_raw_decision
from .wallx import export_policy_expert


def attempt(ep, sid, layout, n, success):
    return Attempt(layout, tuple(Chunk(ep, sid, "move", i, Path(ep)/str(i), 20, 1,
                                       success, layout) for i in range(n)))


class TestReturns(unittest.TestCase):
    def test_cli_mc_and_ema_are_independent(self):
        def recipe(*flags):
            return parse_args(["--data", "mc", "--atom-config", "config", "--out", "out", *flags])[1]
        plain = recipe("--mode", "mc")
        self.assertFalse(plain.use_ema)
        self.assertEqual(plain.mc_epochs, 5)
        enabled = recipe("--mode", "mc", "--use-ema", "--ema-decay", ".95", "--epochs", "3")
        self.assertEqual((enabled.use_ema, enabled.ema, enabled.mc_epochs), (True, .95, 3))
        for mode in ("ema", "self", "cross"):
            self.assertTrue(recipe("--mode", mode, "--ema", ".99").use_ema)
            self.assertFalse(recipe("--mode", mode, "--no-ema").use_ema)
            self.assertFalse(recipe("--mode", mode, "--use-ema", "false").use_ema)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            recipe("--mode", "mc", "--use-ema", "--no-ema")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            recipe("--mode", "mc", "--init-mc", "all.pt")

    def test_robocasa_schedule(self):
        recipe = Recipe("cross", schedule="robocasa", atom_batch_size=32)
        for i in (0, 1, 49, 50, 299, 599):
            lr = .001 * min(1., (i+1)/50) * (.5 * (1 + math.cos(math.pi * i/600)) * .95 + .05)
            self.assertAlmostEqual(scheduled_lr(i+1, 600, recipe), lr, places=15)

    def test_ema_experiment_preserves_mc_shuffle(self):
        rows = [attempt("a", "a", "l", 11, False), attempt("b", "b", "k", 5, True)]
        order = [c for a in rows for c in a.chunks]
        reference = order.copy()
        rng, baseline = random.Random(0), random.Random(0)
        for _ in range(5):
            baseline.shuffle(reference)
            plan = list(batches(rows, 3, rng, order=order))
            self.assertEqual(reference, [c for b in plan for c in b.chunks])

    def test_six_logical_workers_match_serial_including_idle_ranks(self):
        # Simulate all_reduce in memory, without a process group or network sockets.
        world = 6
        slots, barrier = [None] * world, Barrier(world, timeout=10)

        class Local(Workers):
            def __init__(self, rank):
                self.device, self.rank, self.world = "cpu", rank, world

            def sum(self, tensor):
                slots[self.rank] = tensor.clone()
                barrier.wait()
                tensor.copy_(torch.stack(slots).sum(0))
                barrier.wait()
                return tensor

        class Tiny(nn.Linear):
            def forward(self, expert, chunk):
                return super().forward(torch.tensor([float(chunk.index)])).squeeze()

        template = Tiny(1, 1)
        replay = SimpleNamespace(samples=iter)
        rows = [attempt("ep", "a", "hash", 6, False)]
        batch = next(batches(rows, 3, random.Random(0), 6))

        def one(w):
            model = deepcopy(template)
            ema = frozen_copy(model)
            result = train_batch(batch, w.local(batch.chunks, replay), w, model, ema, {},
                                 torch.optim.SGD(model.parameters(), lr=.01), decay=.99, lam=.8)
            return result, model.state_dict(), ema.state_dict()

        reference = one(Workers("cpu"))
        with ThreadPoolExecutor(world) as pool:
            for result in pool.map(one, map(Local, range(world))):
                torch.testing.assert_close(reference[1:], result[1:])
                for k, v in result[0].items():
                    self.assertAlmostEqual(reference[0][k], v, places=6)

        def mc_worker(w):
            model = deepcopy(template)
            updates = list(mc_training.mc_epoch(model, {}, torch.optim.SGD(model.parameters(), lr=.01),
                                                 list(rows[0].chunks), 5, iter, lambda _: .01, workers=w))
            return model.state_dict(), updates

        expected, steps = mc_worker(Workers("cpu"))
        with ThreadPoolExecutor(world) as pool:
            for actual, results in pool.map(mc_worker, map(Local, range(world))):
                torch.testing.assert_close(expected, actual)
                self.assertEqual([s[1] for s in results], [5, 1])
                for a, b in zip(results, steps, strict=True):
                    self.assertAlmostEqual(a[3]["train_bce"], b[3]["train_bce"], places=6)

    def test_recurrence_and_endpoints(self):
        q = [.95, .9, .85, .2, .06]
        self.assertEqual(lambda_returns(q, True, 1), [1.] * 5)
        self.assertEqual(lambda_returns(q, False, 0), q[1:] + [0.])
        self.assertEqual(lambda_returns([.4], True, .8), [1.])
        torch.testing.assert_close(torch.tensor(lambda_returns(q, False, .8)),
                                   torch.tensor([.347744, .20968, .0496, .012, 0.]))
        for y in (True, False):
            torch.testing.assert_close(torch.tensor(lambda_returns(q[:2], y, .8, bootstrap=.85)),
                                       torch.tensor([.86, .85]))
        for bad in ([], [float("nan")], [1.1]):
            with self.assertRaises(ValueError):
                lambda_returns(bad, True, .8)

    def test_windows_and_uneven_six_way_shards(self):
        rows = [attempt("a", "x", "l", 17, False), attempt("a", "y", "l", 5, True),
                attempt("b", "z", "k", 1, False)]
        for size in (1, 7, 32):
            plan = list(batches(rows, size, random.Random(5), 4))
            seen = []
            for b in plan:
                self.assertLessEqual(b.n, size)
                self.assertEqual(sorted(i for r in range(6) for i in range(r, b.n, 6)), list(range(b.n)))
                scores = [0.25] * len(b.chunks)
                targets = b.targets(scores, .8)
                seen.extend(b.chunks[:b.n])
                for i, j, k in b.traces:
                    c = b.chunks[i]
                    seq = next(a.chunks for a in rows if a.chunks[0].sid == c.sid)
                    self.assertEqual(tuple(b.chunks[i:j]), seq[c.index:c.index+j-i])
                    if k is None:
                        self.assertEqual(b.chunks[j-1], seq[-1])
                        self.assertEqual(targets[j-1], float(c.success))
                    else:
                        self.assertEqual(b.chunks[k], seq[c.index+j-i])
                        self.assertEqual(targets[j-1], .25)
                self.assertEqual(len(set(b.chunks)), len(b.chunks))
            self.assertCountEqual(seen, [c for a in rows for c in a.chunks])

    def test_ema_update_and_logit_guard(self):
        model = nn.Linear(1, 1)
        ema = frozen_copy(model)
        original = model.weight.detach().clone()
        with torch.no_grad():
            model.weight.add_(5)
        update_ema(ema, model, .99)
        torch.testing.assert_close(ema.weight, original + .05)
        self.assertFalse(ema.training or ema.weight.requires_grad)
        for z in (torch.tensor(float("inf")), torch.tensor([1.])):
            with self.assertRaises(ValueError):
                scalar(lambda *_: z, {}, {})

    def test_out_of_fold_excludes_same_scene_and_uses_full_returns(self):
        train = [attempt("a", "s", "same", 3, True), attempt("b", "t", "same", 2, False),
                 attempt("c", "u", "other", 2, False)]
        mapping = split_layouts(train, 0)
        self.assertNotEqual(mapping["same"], mapping["other"])
        with self.assertRaises(ValueError):
            split_layouts(train[:2], 0)
        seen = []

        class Teacher(nn.Module):
            def __init__(self, trained_fold):
                super().__init__()
                self.fold = trained_fold

            def forward(self, expert, chunk):
                seen.append((self.fold, mapping[chunk.layout]))
                return torch.logit(torch.tensor(.8 if self.fold else .2))

        teachers = [Teacher(f).eval() for f in (0, 1)]
        labels = out_of_fold(train, mapping, teachers, {}, SimpleNamespace(samples=iter), Workers("cpu"), .8)
        self.assertEqual(len(seen), 7)
        self.assertTrue(all(f != layout for f, layout in seen))
        for a in train:
            q = .2 if mapping[a.layout] else .8
            for n, c in enumerate(reversed(a.chunks)):
                self.assertAlmostEqual(labels[c], q * (1 - .8**n) + float(c.success) * .8**n, places=6)

    def test_output_and_initialization_guards(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = ["--data", str(root / "mc"), "--atom-config", str(root / "a.json")]
            for out in ("mc", "mc/nested", "."):
                args, _ = parse_args(base + ["--mode", "ema", "--out", str(root / out)])
                with self.assertRaises(ValueError):
                    check_paths(args)
            args, _ = parse_args(base + ["--mode", "ema", "--out", str(root / "run"), "--resume"])
            with self.assertRaises(ValueError):
                check_paths(args)
            with self.assertRaisesRegex(ValueError, "standalone"):
                Trainer(Recipe("cross"), root, {}, None, None, {}, [], [], init_mc=Path("unsafe.pt"))


class TestNoKV(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "mc"
        self.data.mkdir()
        torch.manual_seed(1)
        policy = self.policy = FixturePolicy("cpu")
        expert = self.expert = export_policy_expert(policy, policy_id="fixture")
        expert["file_sha256"] = "fixture"
        self.reader = AtomKVForward(policy, expert, "cpu")
        self.replay = RawReplay(self.reader, dict(policy_id="fixture", checkpoint_sha256="weights"),
                                self.root / "scratch")
        self.w = Workers("cpu")
        self.rows = []
        for ep, sid, layout, split, start, n, y in (
                ("a", "s1", "first", "train", 0, 3, False), ("a", "s2", "first", "train", 3, 1, True),
                ("b", "s1", "second", "train", 0, 3, True), ("c", "s1", "second", "val", 0, 1, True),
                ("d", "s1", "novel", "val", 0, 2, False)):
            decisions = []
            obs = raw_observation()
            for i in range(start, start + n):
                path = self.data / ep / f"chunk_{i:04d}" / "raw.pt"
                record_raw_decision(policy, expert, obs, 12, device="cpu", path=path,
                                    episode_id=ep, subtask_id=sid, index=i)
                raw = torch.load(path, weights_only=True)
                raw.update(checkpoint_sha256="weights", sampler_seed=0, model_seed=0, sim_seed=0,
                           layout_sha256=layout)
                torch.save(raw, path)
                decisions.append(dict(index=i, remaining_steps=12, executed_steps=1, raw_record=str(path)))
            self.rows.append(dict(episode_id=ep, case_id=ep, subtask_id=sid, layout_sha256=layout, split=split,
                                  policy_id="fixture", controller="atom_only", scored_subtask=True,
                                  subtask=obs["instruction"], subtask_success=y, decisions=decisions))
        self.meta, self.train, self.val = self.freeze()

    def freeze(self):
        data = "\n".join(map(json.dumps, self.rows)).encode()
        (self.data / "manifest.jsonl").write_bytes(data)
        meta = dict(sha256=sha256(data).hexdigest(), ready=True, pending=0, overlap_val=["c"],
                    expert=dict(policy_id="fixture"), splits=dict(train=dict(l2=3, chunks=7),
                                                                  val=dict(l2=2, chunks=3)))
        (self.data / "manifest.json").write_text(json.dumps(meta))
        return read_index(self.data, "fixture")

    def trainer(self, mode, name, *, use_ema=None, mc_epochs=1, **kwargs):
        recipe = Recipe(mode, batch_size=3, window=2, mc_epochs=mc_epochs, td_epochs=1,
                        final_epochs=1, ema_epochs=1, save_every=1, use_ema=use_ema)
        return Trainer(recipe, self.root / name, self.expert, self.replay, self.w, self.meta,
                       self.train, self.val, action_shape=(2, 3), **kwargs)

    def test_bad_manifest_and_no_kv_only(self):
        d = self.rows[0]["decisions"][1]
        for key, bad in (("index", 5), ("executed_steps", 0), ("raw_record", ""), ("terminal", True)):
            with patch.dict(d, {key: bad}), self.assertRaises(ValueError):
                self.freeze()
        with patch.dict(self.rows[1], layout_sha256="other"), self.assertRaises(ValueError):
            self.freeze()
        c = self.train[0].chunks[0]
        raw = torch.load(c.path, weights_only=True)
        raw["model_seed"] = 4
        torch.save(raw, c.path)
        with self.assertRaisesRegex(ValueError, "provenance"):
            self.replay.load(c)

    def test_atom_prefetch_crosses_updates_without_reordering(self):
        chunks = [c for a in self.train for c in a.chunks]
        self.replay.batch_size = 5
        def batch(reader, items):
            return [reader.replay_request(raw, c.path) for c, raw in items]
        with patch(RawReplay.__module__ + ".native_batch", side_effect=batch):
            outputs = list(self.replay.samples(iter(chunks)))
        self.assertEqual([(s["episode_id"], s["index"]) for s in outputs],
                         [(c.episode, c.index) for c in chunks])
        self.assertEqual(dict(self.replay.raw_batches), {5: 1, 2: 1})
        with patch(RawReplay.__module__ + ".native_batch", side_effect=lambda r, v: batch(r, v)[::-1]):
            with self.assertRaisesRegex(ValueError, "order"):
                list(self.replay.samples(chunks))

    def test_oom_split_keeps_every_chunk(self):
        self.replay.batch_size = 4
        def batch(reader, items):
            if len(items) > 2:
                raise torch.cuda.OutOfMemoryError("synthetic")
            return [reader.replay_request(raw, c.path) for c, raw in items]
        with patch(RawReplay.__module__ + ".native_batch", side_effect=batch), redirect_stdout(StringIO()):
            chunks = [c for a in self.train for c in a.chunks]
            outputs = list(self.replay.samples(chunks))
        self.assertEqual(self.replay.batch_size, 2)
        self.assertEqual(len(outputs), 7)
        self.assertEqual(dict(self.replay.raw_batches), {2: 3, 1: 1})

    def test_teacher_and_learner_share_replay_and_ema_has_no_grad(self):
        model = MCJudge(self.expert, [2, 3])
        ema = frozen_copy(model)
        b = next(batches(self.train[:1], 2, random.Random(0), 3))
        self.assertEqual((b.n, len(b.chunks)), (2, 3))
        old = model.j0.detach().clone()
        calls = self.policy.calls
        stats = train_batch(b, self.w.local(b.chunks, self.replay), self.w, model, ema, self.expert,
                            torch.optim.AdamW(model.parameters(), lr=.01), decay=.99, lam=.8)
        self.assertEqual(self.policy.calls - calls, 3)
        self.assertGreater(stats["target_mean"], 0.)
        self.assertEqual(stats["y_mean"], 0.)
        self.assertFalse(torch.equal(model.j0, old))
        for group in (model.adapters, model.readout):
            self.assertTrue(any(p.grad.abs().sum().item() for p in group.parameters()))
        self.assertTrue(all(p.grad is None for p in ema.parameters()))
        torch.testing.assert_close(ema.j0, old.lerp(model.j0.detach(), .01))
        calls = self.policy.calls
        report = evaluate(model, ema, self.expert, self.val, {"c"}, self.replay, self.w)
        self.assertEqual(self.policy.calls - calls, 3)
        for key in ("online", "ema"):
            self.assertEqual(report[key]["val_scores"], 3)
            self.assertEqual(report[key]["nonoverlapping_layouts"]["val_scores"], 2)
            self.assertEqual(report[key]["val_l2_count"], 2)
        self.assertTrue(model.training and not ema.training)

    def test_mc_uses_original_loop_with_identical_weights_and_no_td(self):
        atom = self.root / "atom.json"
        atom.write_text(json.dumps(dict(policy_id="fixture")))
        with (redirect_stdout(StringIO()), redirect_stderr(StringIO()),
              patch.object(mc_training, "oss_checkpoint_root", return_value=self.root),
              patch.object(mc_training, "load_expert", return_value=self.expert),
              patch.object(AtomKVForward, "from_config", return_value=self.reader)):
            mc_training.train(manifest=self.data / "manifest.jsonl", expert_file=self.data / "expert.pt",
                              out="baseline", device="cpu", epochs=2, batch_size=3, lr=.001, rank=16,
                              alpha=32., seed=0, no_direct_kv=True, atom_config=atom)
        baseline = torch.load(self.root / "baseline/latest.pt", weights_only=True)
        with (redirect_stdout(StringIO()),
              patch.object(mc_training, "mc_epoch", wraps=mc_training.mc_epoch) as loop,
              patch(Trainer.__module__ + ".train_batch", side_effect=AssertionError("JiL step in MC")),
              patch(Trainer.__module__ + ".batches", side_effect=AssertionError("TD window in MC"))):
            for enabled in (False, True):
                run = self.trainer("mc", f"original-{enabled}", use_ema=enabled, mc_epochs=2)
                run.run()
                folder = run.root / "final"
                state = torch.load(folder / "resume.pt", weights_only=True)
                torch.testing.assert_close(baseline["state"], state["online"], rtol=0, atol=0)
                self.assertEqual(state["step"], 6)
                self.assertEqual("ema" in state, enabled)
                self.assertEqual(bool(list(folder.glob("*-ema.pt"))), enabled)
                report = json.loads((folder / "validation-6.json").read_bytes())
                self.assertEqual("ema" in report, enabled)
                self.assertAlmostEqual(report["online"]["val_bce"], baseline["metrics"]["val_bce"], places=6)
                self.assertFalse((run.root / "oof.pt").exists())
                if enabled:
                    self.assertFalse(torch.equal(state["online"]["j0"], state["ema"]["j0"]))
            self.assertEqual(loop.call_count, 4)
        with redirect_stdout(StringIO()):
            self.trainer("self", "from-mc", init_mc=folder / "best-online.pt").run()

    def test_no_ema_trains_td_without_any_shadow_weights(self):
        with (redirect_stdout(StringIO()),
              patch(Trainer.__module__ + ".frozen_copy", side_effect=AssertionError("unexpected EMA")),
              patch(Trainer.__module__ + ".update_ema", side_effect=AssertionError("unexpected EMA")),
              patch(train_batch.__module__ + ".update_ema", side_effect=AssertionError("unexpected EMA"))):
            for mode in ("mc", "self", "cross"):
                run = self.trainer(mode, "plain-" + mode, use_ema=False)
                run.run()
                self.assertFalse(list(run.root.rglob("*-ema.pt")))
                self.assertTrue((run.root / "final/best-online.pt").exists())
                for path in run.root.rglob("resume.pt"):
                    state = torch.load(path, weights_only=True)
                    self.assertNotIn("ema", state)
                    self.assertEqual(set(state["best"]), {"online"})
                if mode == "cross":
                    self.assertTrue((run.root / "oof.pt").exists())
                    for fold in (0, 1):
                        self.assertTrue((run.root / f"fold-{fold}/latest-online.pt").exists())
                    calls = self.policy.calls
                    run.run(resume=True)
                    self.assertEqual(self.policy.calls, calls)

    def test_mc_resume_preserves_order_and_requires_same_ema_mode(self):
        original = self.trainer("mc", "reference", mc_epochs=2)
        run = self.trainer("mc", "interrupted", mc_epochs=2)
        real = mc_training.mc_epoch

        def interrupted(*args, **kwargs):
            for update in real(*args, **kwargs):
                yield update
                if update[0] == 1:
                    raise RuntimeError("interrupt MC")

        with redirect_stdout(StringIO()):
            original.run()
            with patch.object(mc_training, "mc_epoch", interrupted), self.assertRaisesRegex(RuntimeError, "interrupt"):
                run.run()
            with self.assertRaisesRegex(ValueError, "original recipe"):
                self.trainer("mc", "interrupted", use_ema=True, mc_epochs=2).run(resume=True)
            run.run(resume=True)
        a, b = [torch.load(t.root / "final/resume.pt", weights_only=True) for t in (original, run)]
        for key in ("online", "optimizer"):
            torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)

    def test_fixture_modes_and_serving_checkpoint(self):
        with redirect_stdout(StringIO()):
            for mode in ("ema", "self", "cross"):
                run = self.trainer(mode, mode)
                run.run()
                self.assertTrue((run.root / "COMPLETE.json").is_file())
                for key in ("online", "ema"):
                    path = run.root / "final" / f"best-{key}.pt"
                    judge = load_judge(path, self.expert, "cpu", judge_model="mc")
                    ck = torch.load(path, weights_only=True)
                    self.assertEqual(ck["jil"]["weights"], key)
                    self.assertEqual(ck["metrics"]["val_scores"], 3)
                    self.assertIsInstance(judge, MCJudge)
            labels = torch.load(run.root / "oof.pt", weights_only=True)["labels"]
            self.assertEqual(len(labels), 7)
            self.assertEqual([labels[i] for i in (2, 3, 6)], [0., 1., 1.])
            self.assertFalse((self.data / "resume.pt").exists())

    def test_resume_mid_td_matches_uninterrupted(self):
        import importlib
        engine = importlib.import_module(Trainer.__module__)
        reference = self.trainer("self", "reference")
        interrupted = self.trainer("self", "interrupted")
        original = engine.train_batch
        count = 0

        def fail(*args, **kwargs):
            nonlocal count
            count += 1
            if count == 5:
                raise RuntimeError("synthetic interruption")
            return original(*args, **kwargs)

        with redirect_stdout(StringIO()):
            reference.run()
            with patch.object(engine, "train_batch", fail), self.assertRaisesRegex(RuntimeError, "synthetic"):
                interrupted.run()
            with self.assertRaisesRegex(ValueError, "original recipe"):
                self.trainer("ema", "interrupted").run(resume=True)
            interrupted.run(resume=True)
        states = [torch.load(t.root / "final" / "resume.pt", weights_only=True)
                  for t in (reference, interrupted)]
        for key in ("online", "ema", "optimizer"):
            torch.testing.assert_close(states[0][key], states[1][key], atol=0, rtol=0)

    def test_cross_resume_reuses_bound_oof_and_rejects_corruption(self):
        run = self.trainer("cross", "cross")
        original = run.stage

        def stop_at_final(name, *args, **kwargs):
            if name == "final":
                raise RuntimeError("stop before student")
            return original(name, *args, **kwargs)

        with redirect_stdout(StringIO()), patch.object(run, "stage", stop_at_final):
            with self.assertRaisesRegex(RuntimeError, "before student"):
                run.run()
        path = run.root / "oof.pt"
        good = path.read_bytes()
        bad = torch.load(path, weights_only=True)
        bad["labels"][0] = 1.5
        torch.save(bad, path)
        with self.assertRaisesRegex(ValueError, "OOF cache"):
            run.run(resume=True)
        path.write_bytes(good)
        calls = self.policy.calls
        with redirect_stdout(StringIO()):
            run.run(resume=True)
        self.assertEqual(self.policy.calls - calls, 7 + 3)  # student train and paired validation only

    def test_self_can_seed_from_compatible_scalar_mc(self):
        run = self.trainer("self", "init")
        model = MCJudge(self.expert, [2, 3])
        ck = run.export(model, "online", dict(steps=1), 1, 1, .001, {})
        del ck["jil"]
        path = self.data / "baseline.pt"
        torch.save(ck, path)
        run = self.trainer("self", "seeded", init_mc=path)
        with redirect_stdout(StringIO()):
            run.run()
        state = torch.load(run.root / "final" / "resume.pt", weights_only=True)
        self.assertEqual(state["step"], 3)  # TD only, no extra MC warmup
        torch.save(dict(ck, manifest_sha256="other"), path)
        with self.assertRaisesRegex(ValueError, "manifest"):
            self.trainer("self", "bad", init_mc=path).run()
