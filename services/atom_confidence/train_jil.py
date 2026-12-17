"""Train an isolated JiL-style scalar L2 Judge on a frozen Shenzhen no-KV MC index."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import fields
import datetime
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist

from .cli_args import _parse_bool
from .jil_data import RawReplay, read_index
from .jil_engine import Recipe, Trainer, write_json
from .jil_td import Workers, scalar
from .judge import MCJudge, load_expert
from .policy import file_sha256
from .utils import AtomKVForward


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", required=True, choices=("mc", "ema", "self", "cross"),
                   help="mc: original MC loop; ema: legacy JiL MC control; self/cross: JiL TD")
    smoothing = p.add_mutually_exclusive_group()
    smoothing.add_argument("--use-ema", type=_parse_bool, nargs="?", const=True, default=None,
                           metavar="{true,false}", help="EMA weights (default off for mc, on for JiL)")
    smoothing.add_argument("--no-ema", dest="use_ema", action="store_false", default=None,
                           help="Skip EMA allocation, updates, metrics and snapshots")
    p.add_argument("--ema", "--ema-decay", type=float, default=.99,
                   help="Decay when EMA is enabled (default 0.99)")
    epochs = p.add_mutually_exclusive_group()
    epochs.add_argument("--mc-epochs", type=int, help="MC epochs (default 5 for mc, 1 for TD warmup)")
    epochs.add_argument("--epochs", type=int, help="Alias for --mc-epochs in mc mode")
    p.add_argument("--data", required=True, type=Path, help="Read-only MC directory with frozen manifest and expert")
    p.add_argument("--atom-config", required=True, type=Path, help="Same atom.json as the original no-KV job")
    p.add_argument("--out", required=True, type=Path, help="New JiL output directory outside the MC directory")
    p.add_argument("--scratch", type=Path, help="Optional node-local raw prefetch cache, outside both directories")
    p.add_argument("--resume", action="store_true", help="Continue an interrupted JiL run with identical inputs")
    p.add_argument("--init-mc", type=Path, help="Self only. Replace MC warmup with a fixed scalar MC checkpoint")
    for field in fields(Recipe):
        if field.name not in {"mode", "use_ema", "ema", "mc_epochs"}:
            p.add_argument("--" + field.name.replace("_", "-"), type=type(field.default), default=field.default,
                           help=f"Default {field.default}")
    args = p.parse_args(argv)
    if args.epochs is not None:
        if args.mode != "mc":
            p.error("--epochs is only valid for --mode mc")
        args.mc_epochs = args.epochs
    recipe = Recipe(**{f.name: getattr(args, f.name) for f in fields(Recipe)})
    if args.init_mc and args.mode != "self":
        p.error("--init-mc is only allowed for standalone self-TD")
    return args, recipe


def check_paths(args):
    data, out = args.data.resolve(), args.out.resolve()
    dirs = [data, out] + ([args.scratch.resolve()] if args.scratch else [])
    for i, a in enumerate(dirs):
        for b in dirs[:i]:
            if a.is_relative_to(b) or b.is_relative_to(a):
                raise ValueError("MC data, JiL output and scratch must be separate directories")
    if (out / "COMPLETE.json").exists():
        raise FileExistsError("This run is complete")
    if args.resume:
        if not (out / "jil-run.json").is_file():
            raise ValueError("Can only resume a JiL run")
    elif out.exists():
        raise FileExistsError("Use a new JiL output path or explicitly resume")
    if args.scratch:
        for protected in (args.atom_config, args.init_mc):
            if protected and protected.resolve().is_relative_to(args.scratch.resolve()):
                raise ValueError("Scratch must be separate from the model inputs")


@contextmanager
def single_writer(out, workers):
    # Linux cluster. Lock a sibling so an existing MC directory never receives even a lock file.
    if workers.rank:
        yield
        return
    import fcntl
    out.parent.mkdir(parents=True, exist_ok=True)
    with (out.parent / f".{out.name}.jil.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def setup_reader(config, expert, device):
    # Same optional-refiner dispatch as the 118_100000 no-KV MC job.
    from wall_x._vendor.harrix.infer import model_wrapper
    previous = model_wrapper.verify_loaded

    def verify(model, checkpoint_keys, missing_keys, config):
        return previous(model, checkpoint_keys, missing_keys, config) if config.enabled else 0

    model_wrapper.verify_loaded = verify
    try:
        reader = AtomKVForward.from_config(config, expert, device)
    finally:
        model_wrapper.verify_loaded = previous
    if any(p.requires_grad for p in reader.policy.model.model.parameters()):
        raise ValueError("Expected a frozen Atom")
    return reader


@torch.no_grad()
def verify_batch(workers, replay, train, expert):
    """Check fresh train-only requests against scalar replay before the first optimizer step."""
    rng = random.Random(717 + workers.rank)
    selected = rng.sample(train, replay.batch_size)
    chunks = [rng.choice(a.chunks) for a in selected]
    chunks[0] = max(selected, key=lambda a: len(a.chunks)).chunks[-1]
    torch.manual_seed(0)
    head = MCJudge(expert, [32, 26]).to(workers.device).eval()
    tested = [0, len(chunks) // 2, len(chunks) - 1]
    scalar_rows = {i: replay.reader.replay_request(replay.load(chunks[i]), chunks[i].path) for i in tested}
    errors = torch.zeros(4, device=workers.device)
    for i, sample in enumerate(replay.samples(chunks)):
        if i not in scalar_rows:
            continue
        ref = scalar_rows[i]
        qdiff = (scalar(head, expert, sample).sigmoid() - scalar(head, expert, ref).sigmoid()).abs()
        diffs = []
        for k in ("candidate", "condition"):
            x, y = ref[k].to(workers.device).float(), sample[k].to(workers.device).float()
            if x.shape != y.shape:
                raise ValueError(f"Atom batch {k} shape mismatch")
            diffs.append((x - y).square().mean().sqrt())
        rel = []
        for u, v in zip(ref["kv"], sample["kv"], strict=True):
            for a, b in zip(u, v, strict=True):
                if a.shape != b.shape:
                    raise ValueError("Atom batch KV shape mismatch")
                x, y = a.to(workers.device).float(), b.to(workers.device).float()
                rel.append((x - y).norm()/x.norm().clamp_min(1e-8))
        errors = torch.maximum(errors, torch.stack([qdiff, *diffs, torch.stack(rel).max()]))
    if workers.world > 1:
        dist.all_reduce(errors, op=dist.ReduceOp.MAX)
    report = dict(zip(("max_q_abs", "max_action_rmse", "max_condition_rmse", "max_kv_rel"), errors.tolist()))
    report.update(pairs=len(scalar_rows)*workers.world, rank0_batches=dict(replay.raw_batches))
    if workers.rank == 0:
        print("ATOM_REPLAY_CHECK", json.dumps(report), flush=True)
    if not (errors <= errors.new_tensor([.03, .01, .005, .20])).all().item():
        raise ValueError(f"Batched replay check failed: {report}")
    return report


def execute(args, recipe, workers):
    atom = json.loads(args.atom_config.read_bytes())
    if not atom.get("checkpoint_sha256"):
        raise ValueError("Missing frozen Atom checkpoint SHA")
    meta, train, val = read_index(args.data, atom["policy_id"])
    expert = load_expert(args.data / "frozen_expert.pt", workers.device, expected_policy_id=atom["policy_id"])
    if expert["refiner"] or len(expert["layer_ids"]) != 8:
        raise ValueError("Expected the 100k 8-layer expert without refiner")
    reader = setup_reader(args.atom_config, expert, workers.device)
    scratch = args.scratch / "jil-raw" / meta["sha256"] if args.scratch else None
    replay = RawReplay(reader, atom, scratch, recipe.atom_batch_size)
    if recipe.atom_batch_size > 1:
        report = verify_batch(workers, replay, train, expert)
        if not workers.rank:
            write_json(args.out.parent / (args.out.name + "-replay-check.json"), report)
        torch.cuda.empty_cache()
    source = Path(__file__).parent
    provenance = dict(atom_config_sha256=file_sha256(args.atom_config),
                      checkpoint_sha256=atom["checkpoint_sha256"],
                      code={p.name: file_sha256(p) for p in source.glob("*.py") if not p.name.startswith("test_")})
    trainer = Trainer(recipe, args.out, expert, replay, workers, meta, train, val,
                      init_mc=args.init_mc, provenance=provenance)
    trainer.run(resume=args.resume)


def main(argv=None):
    args, recipe = parse_args(argv)
    check_paths(args)
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible is not None else list(map(str, range(world)))
    if (world != int(os.environ.get("LOCAL_WORLD_SIZE", 1)) or len(devices) != world
            or len(set(devices)) != world or not all(devices)):
        raise ValueError("Need one node with exactly one visible GPU per worker")
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[rank]
    if args.scratch:
        for key in ("TRITON_CACHE_DIR", "XDG_CACHE_HOME", "TORCHINDUCTOR_CACHE_DIR", "CUDA_CACHE_PATH"):
            path = args.scratch / "jil-runtime" / f"{rank}-{key}"
            path.mkdir(parents=True, exist_ok=True)
            os.environ[key] = str(path)
    torch.cuda.set_device(0)
    if world > 1:
        dist.init_process_group("nccl", timeout=datetime.timedelta(minutes=60), device_id=torch.device("cuda:0"))
    try:
        random.seed(recipe.seed)
        np.random.seed(recipe.seed)
        torch.manual_seed(recipe.seed)
        torch.cuda.manual_seed_all(recipe.seed)
        workers = Workers("cuda:0")
        with single_writer(args.out, workers):
            execute(args, recipe, workers)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
