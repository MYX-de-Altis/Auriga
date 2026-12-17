"""Stage orchestration for the no-KV scalar Judge. No collection, scheduler or network calls."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from hashlib import sha256
import json
import math
import random
import time

import torch
import torch.distributed as dist

from . import train as mc_training
from .jil_data import split_layouts
from .jil_metrics import evaluate
from .jil_td import batches, frozen_copy, out_of_fold, train_batch, update_ema
from .judge import MCJudge, load_judge
from .policy import file_sha256
from .train import learning_rate_at, save_checkpoint


@dataclass(frozen=True)
class Recipe:
    mode: str
    ema: float = .99
    lam: float = .8
    mc_epochs: int | None = None
    td_epochs: int = 3
    final_epochs: int = 4
    ema_epochs: int = 5
    batch_size: int = 32
    window: int = 8
    lr: float = 1e-3
    weight_decay: float = 0.
    seed: int = 0
    validate_every: int = 1000
    save_every: int = 100
    schedule: str = "scalar"
    atom_batch_size: int = 1
    use_ema: bool | None = None

    def __post_init__(self):
        if self.use_ema is None:
            object.__setattr__(self, "use_ema", self.mode != "mc")
        if type(self.use_ema) is not bool:
            raise ValueError("use_ema must be a boolean")
        if self.mc_epochs is None:
            object.__setattr__(self, "mc_epochs", 5 if self.mode == "mc" else 1)
        if self.schedule not in ("scalar", "robocasa") or not 1 <= self.atom_batch_size <= 32:
            raise ValueError("Require scalar/robocasa schedule and 1..32 Atom requests per card")
        if self.mode not in ("mc", "ema", "self", "cross"):
            raise ValueError("Choose mc, ema, self or cross")
        if not 0 <= self.ema < 1 or not 0 <= self.lam <= 1:
            raise ValueError("EMA must be in [0,1) and lambda in [0,1]")
        if not 0 < self.lr < math.inf or not 0 <= self.weight_decay < math.inf:
            raise ValueError("Invalid learning rate or weight decay")
        if min(self.mc_epochs, self.td_epochs, self.final_epochs, self.ema_epochs, self.window,
               self.batch_size, self.validate_every, self.save_every) < 1:
            raise ValueError("Epochs, window, batch size and intervals must be positive")


def scheduled_lr(step, total, recipe):
    if recipe.schedule == "scalar":
        return learning_rate_at(step, total, recipe.lr)
    # RoboCasa50 indexes cosine from zero, while its warmup multiplier is one-based.
    progress = min(1., (step - 1) / max(1, total))
    return recipe.lr * min(1., step / 50) * (.95 * .5 * (1 + math.cos(math.pi * progress)) + .05)


def write_json(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def restore_mc(path, expert, manifest, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if (ck.get("format") != "atom-l2-mc-v1" or ck.get("manifest_sha256") != manifest
            or ck.get("expert_sha256") != expert["file_sha256"]
            or ("jil" in ck and ck["jil"]["recipe"]["mode"] != "mc")):
        raise ValueError("Expected a stable scalar MC checkpoint from this manifest and expert")
    return load_judge(path, expert, device, judge_model="mc")


class Trainer:
    def __init__(self, recipe, root, expert, replay, workers, meta, train, val, *,
                 init_mc=None, action_shape=(32, 26), provenance=None):
        if init_mc is not None and recipe.mode != "self":
            raise ValueError("Only the standalone self-TD experiment may start from a full MC checkpoint")
        self.r, self.root, self.expert = recipe, root, expert
        self.replay, self.workers, self.meta = replay, workers, meta
        self.train, self.val, self.init_mc = train, val, init_mc
        self.shape = list(action_shape)
        self.weight_names = ("online", "ema") if recipe.use_ema else ("online",)
        self.teacher_key = self.weight_names[-1]
        self.folds = split_layouts(train, recipe.seed) if recipe.mode == "cross" else {}
        self.identity = dict(version=1, recipe=asdict(recipe), action_shape=self.shape, rank=16, alpha=32.,
                             policy_id=expert["policy_id"], expert_sha256=expert["file_sha256"],
                             manifest_sha256=meta["sha256"], world=workers.world, folds=self.folds,
                             init_sha256=file_sha256(init_mc) if init_mc else None, provenance=provenance)
        self.run_id = digest(self.identity)

    def run(self, *, resume=False):
        info = self.root / "jil-run.json"
        if not self.workers.rank:
            if resume:
                if json.loads(info.read_bytes()) != self.identity:
                    raise ValueError("Resume requires the original recipe, inputs, scene folds and code")
            else:
                self.root.mkdir(parents=True, exist_ok=False)
                write_json(info, self.identity)
        self.workers.barrier()
        if digest(json.loads(info.read_bytes())) != self.run_id:
            raise ValueError("Worker input mismatch")
        fixed = None
        if self.r.mode == "mc":
            mc, td = self.r.mc_epochs, 0
        elif self.r.mode == "cross":
            teachers = {}
            for fold in (0, 1):
                subset = [a for a in self.train if self.folds[a.layout] == fold]
                teachers[fold] = self.stage(f"fold-{fold}", subset, self.r.mc_epochs, self.r.td_epochs,
                                            teacher_only=True)
            fixed = self.cross_targets(teachers)
            del teachers
            mc, td = 0, self.r.final_epochs
        elif self.r.mode == "self":
            mc, td = (0 if self.init_mc else self.r.mc_epochs), self.r.td_epochs
        else:
            mc, td = self.r.ema_epochs, 0
        self.stage("final", self.train, mc, td, fixed=fixed)
        if not self.workers.rank:
            for name in self.weight_names:
                load_judge(self.root / "final" / f"best-{name}.pt", self.expert, "cpu", judge_model="mc")
            write_json(self.root / "COMPLETE.json", dict(run_id=self.run_id, time=time.time()))
        self.workers.barrier()

    def cross_targets(self, teachers):
        path = self.root / "oof.pt"
        binding = dict(run_id=self.run_id,
                       teachers=[file_sha256(self.root / f"fold-{f}" / f"latest-{self.teacher_key}.pt")
                                 for f in (0, 1)])
        chunks = [c for a in self.train for c in a.chunks]
        if path.exists():
            ck = torch.load(path, map_location="cpu", weights_only=True)
            values = ck["labels"]
            if (ck["binding"] != binding or digest(values) != ck["label_sha256"]
                    or len(values) != len(chunks) or not all(0 <= v <= 1 for v in values)):
                raise ValueError("Invalid OOF cache or changed teacher")
            fixed = dict(zip(chunks, values, strict=True))
        else:
            fixed = out_of_fold(self.train, self.folds, teachers, self.expert, self.replay, self.workers, self.r.lam)
            values = [fixed[c] for c in chunks]
            if not self.workers.rank:
                save_checkpoint(dict(binding=binding, labels=values, label_sha256=digest(values)), path)
        self.workers.barrier()
        return fixed

    def jil_updates(self, plan, skip, base, total, model, ema, optimizer, fixed):
        w, r = self.workers, self.r
        local = (c for batch in plan[skip:] for c in batch.chunks[w.rank::w.world])
        stream = self.replay.samples(local)
        for index in range(skip, len(plan)):
            batch = plan[index]
            lr = scheduled_lr(base + index + 1, total, r)
            for group in optimizer.param_groups:
                group["lr"] = lr
            samples = ((i, next(stream)) for i in range(w.rank, len(batch.chunks), w.world))
            stats = train_batch(batch, samples, w, model, ema, self.expert, optimizer,
                                decay=r.ema, lam=r.lam, fixed=fixed)
            yield index, batch.n, lr, stats
        if next(stream, None) is not None:
            raise RuntimeError("Unused replay entries")

    def stage(self, name, rows, warmup, td, *, teacher_only=False, fixed=None):
        w, r = self.workers, self.r
        folder = self.root / name
        if not w.rank:
            folder.mkdir(exist_ok=True)
        w.barrier()
        torch.manual_seed(r.seed)
        model = MCJudge(self.expert, self.shape, rank=16, alpha=32.).to(w.device)
        if self.init_mc is not None:
            initial = restore_mc(self.init_mc, self.expert, self.meta["sha256"], w.device)
            if initial.config != model.config or file_sha256(self.init_mc) != self.identity["init_sha256"]:
                raise ValueError("MC initialization changed or scalar configuration mismatch")
            model.load_state_dict(initial.state_dict())
            del initial
        if w.world > 1:
            for p in model.parameters():
                dist.broadcast(p.data, src=0)
        ema = frozen_copy(model) if r.use_ema else None
        heads = {"online": model}
        if ema is not None:
            heads["ema"] = ema
        optimizer = torch.optim.AdamW(model.parameters(), lr=r.lr, weight_decay=r.weight_decay,
                                      betas=(.9, .99 if r.schedule == "robocasa" else .999))
        count = sum(len(a.chunks) for a in rows)
        steps = math.ceil(count / r.batch_size)
        total = (warmup + td) * steps
        state_path = folder / "resume.pt"
        binding = dict(stage=name, run_id=self.run_id, steps=total,
                       oof_sha256=file_sha256(self.root / "oof.pt") if fixed is not None else None)
        best = dict.fromkeys(heads, -1.)
        start = 0
        if state_path.exists():
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            if state["binding"] != binding or not 0 <= state["step"] <= total:
                raise ValueError("Incompatible JiL stage resume")
            start, best = state["step"], state["best"]
            if ("ema" in state) != r.use_ema or set(best) != heads.keys():
                raise ValueError("Checkpoint weight set does not match EMA setting")
            for key, head in heads.items():
                head.load_state_dict(state[key])
            optimizer.load_state_dict(state["optimizer"])
            del state
        if start == total:
            return heads[self.teacher_key].eval().requires_grad_(False) if teacher_only else None
        # A crash between two checkpoints can leave extra progress lines beyond resume.step.
        log = folder / "loss.jsonl"
        if not w.rank and log.exists():
            lines = []
            for line in log.read_bytes().splitlines():
                try:
                    if json.loads(line)["step"] <= start:
                        lines.append(line)
                except json.JSONDecodeError:
                    break
            tmp = log.with_suffix(".jsonl.tmp")
            tmp.write_bytes(b"".join(line + b"\n" for line in lines))
            tmp.replace(log)
        rng = random.Random(r.seed)
        order = [c for a in rows for c in a.chunks]
        start_time = time.perf_counter()
        seen = 0
        for epoch in range(1, warmup + td + 1):
            base = (epoch - 1) * steps
            skip = max(0, start - base)
            phase = "mc" if epoch <= warmup else "cross" if fixed is not None else "self"
            # Replay cheap order generation on resume, without touching old observations.
            if r.mode == "mc":
                rng.shuffle(order)
                if skip >= steps:
                    continue
                updates = mc_training.mc_epoch(
                    model, self.expert, optimizer, order, r.batch_size, self.replay.samples,
                    lambda i: scheduled_lr(base + i + 1, total, r), skip=skip, workers=w)
            else:
                plan = list(batches(rows, r.batch_size, rng, r.window if phase == "self" else 0, order=order))
                if skip >= steps:
                    continue
                updates = self.jil_updates(plan, skip, base, total, model, ema, optimizer, fixed)
            for index, n, lr, stats in updates:
                if r.mode == "mc" and ema is not None:
                    update_ema(ema, model, r.ema)
                step = base + index + 1
                seen += n
                end = index == steps - 1
                validate = not teacher_only and (end or step % r.validate_every == 0)
                if not w.rank and (step == 1 or step % 10 == 0 or end or validate):
                    elapsed = time.perf_counter() - start_time
                    progress = dict(time=time.time(), stage=name, phase=phase, epoch=epoch, step=step,
                                    total=total, lr=lr, chunks=(epoch-1)*count + index*r.batch_size + n,
                                    atom_batches_rank0=dict(self.replay.raw_batches),
                                    chunks_per_second=seen/elapsed if elapsed > 0 else None, **stats)
                    print("TRAIN", json.dumps(progress), flush=True)
                    write_json(self.root / "progress.json", progress)
                    with log.open("a", encoding="utf-8") as f:
                        print(json.dumps(progress, allow_nan=False), file=f)
                if validate:
                    report = evaluate(model, ema, self.expert, self.val, set(self.meta["overlap_val"]),
                                      self.replay, w)
                    if not w.rank:
                        write_json(folder / f"validation-{step}.json", report)
                        print("VALIDATION", step, json.dumps(report), flush=True)
                        for key, head in heads.items():
                            ck = self.export(head, key, binding, epoch, step, lr, report[key])
                            save_checkpoint(ck, folder / f"latest-{key}.pt")
                            accuracy = report[key]["val_accuracy_at_0_5"]
                            if accuracy > best[key]:
                                best[key] = accuracy
                                save_checkpoint(ck, folder / f"best-{key}.pt")
                            if end:
                                save_checkpoint(ck, folder / f"epoch-{epoch}-{key}.pt")
                if step == 1 or step % r.save_every == 0 or end or validate:
                    if not w.rank:
                        if teacher_only and step == total:
                            key = self.teacher_key
                            ck = self.export(heads[key], key, binding, epoch, step, lr, None)
                            save_checkpoint(ck, folder / f"latest-{key}.pt")
                        weights = {key: head.state_dict() for key, head in heads.items()}
                        save_checkpoint(dict(binding=binding, step=step, best=best, **weights,
                                             optimizer=optimizer.state_dict()), state_path)
                    w.barrier()
        return heads[self.teacher_key].eval().requires_grad_(False) if teacher_only else None

    def export(self, model, key, binding, epoch, step, lr, metrics):
        expert = self.expert
        return dict(format="atom-l2-judge-ema-v1" if key == "ema" else "atom-l2-mc-v1", judge_model="mc",
                    policy_id=expert["policy_id"], expert_sha256=expert["file_sha256"],
                    layer_ids=expert["layer_ids"], refiner=expert["refiner"], config=model.config,
                    state=model.state_dict(), global_step=step, total_steps=binding["steps"],
                    seed=self.r.seed, epoch=epoch, lr=lr, metrics=metrics, manifest_sha256=self.meta["sha256"],
                    selection_metric="val_accuracy_at_0_5" if metrics else None, decision_threshold=.5,
                    target_spec=dict(kind="l2_outcome_v1", success_labels=True, per="chunk"),
                    jil=dict(**binding, weights=key, recipe=asdict(self.r)))
