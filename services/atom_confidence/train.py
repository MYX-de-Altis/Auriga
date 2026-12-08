"""Train a read-only judgment token on terminal outcomes of individual Atom L2 attempts."""
from __future__ import annotations

import argparse
import json
import math
import random
from time import perf_counter
from pathlib import Path
from typing import NamedTuple

import torch
from torch.nn import functional as F

from .cli_args import add_no_direct_kv_argument
from .judge import MCJudge, load_expert


class Decision(NamedTuple):
    path: Path
    episode_id: str
    subtask_id: str
    subtask: str
    index: int
    success: bool


def read_manifest(path, policy_id, *, no_direct_kv=False):
    """One scored L2 attempt per line. Keep the parent episode and case in one split."""
    if type(no_direct_kv) is not bool:
        raise ValueError("no_direct_kv must be a boolean")
    splits = {"train": [], "val": []}
    attempts, groups, episodes, paths, decision_ids = set(), {}, {}, set(), set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        ep, group, split = row["episode_id"], row["case_id"], row["split"]
        sid, prompt = row.get("subtask_id"), row.get("subtask")
        if not all(isinstance(key, str) and key.strip() for key in (ep, group, sid, prompt)):
            raise ValueError("L2 manifest requires episode_id, case_id, subtask_id and subtask text")
        if (ep, sid) in attempts:
            raise ValueError(f"{ep}/{sid}: duplicate L2 attempt")
        if (split not in splits or groups.setdefault(group, split) != split
                or episodes.setdefault(ep, group) != group):
            raise ValueError(f"invalid split or case leakage: {group}")
        attempts.add((ep, sid))
        if (row["policy_id"] != policy_id or row["controller"] != "atom_only"
                or row.get("scored_subtask") is not True or type(row.get("subtask_success")) is not bool):
            raise ValueError(f"{ep}/{sid}: need a confirmed pure-Atom L2 outcome")
        if not isinstance(row["decisions"], list) or not row["decisions"]:
            raise ValueError(f"{ep}: no executed decisions")
        last = -1
        for decision in row["decisions"]:
            if not isinstance(decision, dict):
                raise ValueError("L2 decisions require an episode-wide index and record path")
            idx = decision.get("index")
            if type(idx) is not int or idx <= last or (ep, idx) in decision_ids:
                raise ValueError(f"{ep}/{sid}: invalid or reused decision index")
            field = "raw_record" if no_direct_kv else "record"
            record = decision.get(field)
            if not isinstance(record, str) or not record.strip():
                raise ValueError(f"{ep}/{sid}: missing {field} path for decision {idx}")
            file = (path.parent / record).resolve()
            if file in paths or not file.is_file():
                raise ValueError(f"{ep}: reused or missing capture: {file}")
            last = idx
            decision_ids.add((ep, idx))
            paths.add(file)
            splits[split].append(Decision(file, ep, sid, prompt, idx, row["subtask_success"]))
    for split, decisions in splits.items():
        if not decisions:
            raise ValueError(f"empty {split} split")
    return splits


def read_capture(path, episode_id, subtask_id, subtask, index):
    """Read one decision and verify its identity without passing labels to the backend."""
    sample = torch.load(path, map_location="cpu", weights_only=True)
    identity = tuple(sample.get(k) for k in ("format", "episode_id", "subtask_id", "subtask", "index"))
    expected = ("atom-l2-decision-v1", episode_id, subtask_id, subtask, index)
    if identity != expected:
        raise ValueError(f"L2 capture identity/prompt/order mismatch: {path}")
    return sample


def decision_reader(*, no_direct_kv, atom_config, expert, device):
    if type(no_direct_kv) is not bool:
        raise ValueError("no_direct_kv must be a boolean")
    if not no_direct_kv:
        return read_capture
    if not atom_config:
        raise ValueError("raw decision replay requires atom_config")
    from .utils import AtomKVForward
    return AtomKVForward.from_config(atom_config, expert, device).read_raw


def read_sample(entry, reader=read_capture):
    return reader(entry.path, entry.episode_id, entry.subtask_id, entry.subtask, entry.index)


@torch.no_grad()
def validate(model, expert, entries, reader=read_capture):
    sums, attempts = [0.0, 0.0], {}
    for entry in entries:
        logit = model(expert, read_sample(entry, reader))
        if not torch.isfinite(logit).item():
            raise ValueError(f"non-finite validation logit: {entry.path}")
        target = float(entry.success)
        prob = logit.sigmoid().item()
        sums[0] += F.binary_cross_entropy_with_logits(logit, logit.new_tensor(target)).item()
        sums[1] += (prob - target) ** 2
        attempts.setdefault((entry.episode_id, entry.subtask_id), []).append((prob, target))
    # Each L2 attempt has equal weight across calibration bins.
    bins = [[0., 0.] for _ in range(10)]
    for decisions in attempts.values():
        for prob, target in decisions:
            cell = bins[min(int(prob * 10), 9)]
            cell[0] += prob / len(decisions)
            cell[1] += target / len(decisions)
    return dict(val_bce=sums[0] / len(entries), val_brier=sums[1] / len(entries),
                val_subtask_weighted_ece=sum(abs(p-y) for p, y in bins) / len(attempts),
                val_decisions=len(entries), val_subtasks=len(attempts),
                val_successful_subtasks=sum(decisions[0][1] == 1 for decisions in attempts.values()))


def train(*, manifest, expert_file, out, device, epochs, batch_size, lr, rank, alpha, seed,
          no_direct_kv=False, atom_config=None, atom_device=None):
    if min(epochs, batch_size) < 1 or not math.isfinite(lr) or lr <= 0:
        raise ValueError("epochs, batch size and learning rate must be positive")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    expert = load_expert(expert_file, device)
    splits = read_manifest(manifest, expert["policy_id"], no_direct_kv=no_direct_kv)
    reader = decision_reader(no_direct_kv=no_direct_kv, atom_config=atom_config, expert=expert, device=atom_device or device)
    rng.shuffle(splits["train"])
    start_time = perf_counter()
    first_sample = read_sample(splits["train"][0], reader)
    shape = list(first_sample["candidate"].shape)
    judge = MCJudge(expert, shape, rank=rank, alpha=alpha).to(device)
    optimizer = torch.optim.AdamW(judge.parameters(), lr=lr, weight_decay=0.)
    out.mkdir(parents=True, exist_ok=False)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        entries = splits["train"]
        if epoch > 1:
            rng.shuffle(entries)
            start_time = perf_counter()
        judge.train()
        for start in range(0, len(entries), batch_size):
            batch = entries[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            # A capture can be large. Accumulate the same mean BCE without padding KV across episodes.
            for entry in batch:
                sample = first_sample if first_sample is not None else read_sample(entry, reader)
                first_sample = None
                logit = judge(expert, sample)
                loss = F.binary_cross_entropy_with_logits(logit, logit.new_tensor(float(entry.success)))
                (loss / len(batch)).backward()
            torch.nn.utils.clip_grad_norm_(judge.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)
        train_seconds = perf_counter() - start_time
        metrics = validate(judge.eval(), expert, splits["val"], reader)
        metrics.update(no_direct_kv=no_direct_kv, train_seconds=train_seconds,
                       train_decisions_per_second=len(entries) / train_seconds)
        print(json.dumps(dict(epoch=epoch, **metrics)), flush=True)
        if metrics["val_bce"] < best:
            best = metrics["val_bce"]
            checkpoint = dict(format="atom-l2-mc-v1", policy_id=expert["policy_id"], layer_ids=expert["layer_ids"],
                              refiner=expert["refiner"], config=judge.config, state=judge.state_dict(),
                              epoch=epoch, metrics=metrics, seed=seed)
            tmp = out / "best.pt.tmp"
            torch.save(checkpoint, tmp)
            tmp.replace(out / "best.pt")
    return out / "best.pt"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--expert-file", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="new run directory")
    parser.add_argument("--device", default="cuda")
    add_no_direct_kv_argument(parser)
    parser.add_argument("--atom-config", type=Path, help="JSON with policy_id and native RoboDojo policy options")
    parser.add_argument("--atom-device", help="frozen Atom device in raw mode; defaults to --device")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=32.)
    parser.add_argument("--seed", type=int, default=0)
    train(**vars(parser.parse_args(argv)))


if __name__ == "__main__":
    main()
