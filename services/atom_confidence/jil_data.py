"""Read the frozen scalar-MC index, retaining complete L2 attempts and episode-wide indices."""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import gc
from itertools import islice
import json
import os
from pathlib import Path
import random
import shutil
from tempfile import NamedTemporaryFile
import time
import torch

from .jil_batch import replay as native_batch
from .utils import load_raw_request


@dataclass(frozen=True)
class Chunk:
    episode: str
    sid: str
    prompt: str
    index: int
    path: Path
    budget: int
    executed: int
    success: bool
    layout: str


@dataclass(frozen=True)
class Attempt:
    layout: str
    chunks: tuple[Chunk, ...]


def read_index(root, policy_id):
    """The collector's frozen compact manifest has one complete, scored attempt per line."""
    meta = json.loads((root / "manifest.json").read_bytes())
    raw = (root / "manifest.jsonl").read_bytes()
    if (meta["ready"] is not True or meta["pending"] or sha256(raw).hexdigest() != meta["sha256"]
            or meta["expert"]["policy_id"] != policy_id):
        raise ValueError("Incomplete or changed frozen MC input")
    splits = {"train": [], "val": []}
    attempts, cases, episodes, indices, paths = set(), {}, {}, set(), set()
    for row in map(json.loads, raw.splitlines()):
        ep, sid, case, split = (row[k] for k in ("episode_id", "subtask_id", "case_id", "split"))
        layout, prompt, y = row["layout_sha256"], row["subtask"], row["subtask_success"]
        if (not all(isinstance(v, str) and v.strip() for v in (ep, sid, case, layout, prompt))
                or split not in splits or cases.setdefault(case, (split, layout)) != (split, layout)
                or episodes.setdefault(ep, case) != case or (ep, sid) in attempts):
            raise ValueError(f"Duplicate L2 or inconsistent scene/split: {ep}/{sid}")
        attempts.add((ep, sid))
        if (row["policy_id"] != policy_id or row["controller"] != "atom_only" or not row["decisions"]
                or row["scored_subtask"] is not True or type(y) is not bool):
            raise ValueError(f"Need an executed pure-Atom L2 with a true outcome: {ep}/{sid}")
        chunks = []
        for i, d in enumerate(row["decisions"]):
            idx, budget, executed = d["index"], d["remaining_steps"], d["executed_steps"]
            terminal = i == len(row["decisions"]) - 1
            if (any(type(v) is not int for v in (idx, budget, executed)) or idx < 0
                    or (ep, idx) in indices or (chunks and idx != chunks[-1].index + 1)
                    or not 1 <= executed <= min(16, budget)
                    or d.get("terminal", terminal) is not terminal or d.get("y", y) != y):
                raise ValueError(f"Broken L2 decision sequence: {ep}/{sid}/{idx}")
            if not isinstance(d.get("raw_record"), str) or not d["raw_record"].strip():
                raise ValueError(f"Missing raw_record: {ep}/{sid}/{idx}")
            path = root / d["raw_record"]
            if path in paths:
                raise ValueError(f"Reused raw record: {path}")
            paths.add(path)
            indices.add((ep, idx))
            chunks.append(Chunk(ep, sid, prompt, idx, path, budget, executed, y, layout))
        splits[split].append(Attempt(layout, tuple(chunks)))
    for split, rows in splits.items():
        counts = meta["splits"][split]
        if not rows or len(rows) != counts["l2"] or sum(len(a.chunks) for a in rows) != counts["chunks"]:
            raise ValueError(f"Unexpected {split} manifest counts")
    layouts = {a.layout for a in splits["train"]}
    overlap = {a.chunks[0].episode for a in splits["val"] if a.layout in layouts}
    if set(meta["overlap_val"]) != overlap:
        raise ValueError("Validation overlap differs from the frozen split")
    return meta, splits["train"], splits["val"]


def split_layouts(train, seed):
    """Greedily balance chunk counts, never separating replicas of the same scene."""
    sizes = Counter()
    for a in train:
        sizes[a.layout] += len(a.chunks)
    if len(sizes) < 2:
        raise ValueError("Cross-fitting requires at least two distinct training layouts")
    layouts = sorted(sizes)
    random.Random(seed).shuffle(layouts)
    totals = [0, 0]
    mapping = {}
    for layout in sorted(layouts, key=sizes.get, reverse=True):
        fold = int(totals[1] < totals[0])
        totals[fold] += sizes[layout]
        mapping[layout] = fold
    return mapping


class RawReplay:
    """Only raw requests may be cached on local scratch. KV lives for one batch at most."""

    def __init__(self, reader, atom, cache=None, batch_size=1):
        self.reader = reader
        self.atom = atom
        self.cache = cache
        self.batch_size = batch_size
        self.raw_batches = Counter()

    def load(self, c):
        path = c.path
        if self.cache:
            digest = sha256(str(c.path).encode()).hexdigest()
            path = self.cache / digest[:2] / (digest + ".pt")
        for retry in range(4):
            try:
                if self.cache and (retry or not path.is_file()):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                        tmp = Path(handle.name)
                    try:
                        shutil.copyfile(c.path, tmp)
                        os.replace(tmp, path)
                    finally:
                        tmp.unlink(missing_ok=True)
                raw = load_raw_request(path, c.episode, c.sid, c.prompt, c.index, policy_id=self.atom["policy_id"])
                break
            except (OSError, EOFError, RuntimeError):
                if retry == 3:
                    raise
                time.sleep(2 ** retry)
        obs = raw["observation"]
        if (raw["format"] != "atom-l2-request-v2" or raw["remaining_steps"] != c.budget
                or raw["checkpoint_sha256"] != self.atom["checkpoint_sha256"]
                or raw.get("layout_sha256", c.layout) != c.layout
                or any(raw[k] != 0 for k in ("model_seed", "sampler_seed", "sim_seed"))
                or obs["omit_global_task"] is not True or list(obs["sub_tasks"]) != [c.prompt]):
            raise ValueError(f"Wrong Atom latent, prompt, budget, seed or provenance: {c.path}")
        return raw

    def _prefetch(self, chunks):
        # Prefetch only the raw CPU records. Atom owns RNG restoration and runs on one thread.
        it = iter(chunks)
        with ThreadPoolExecutor(8 if self.batch_size > 1 else 3) as pool:
            pending = deque()
            def enqueue():
                c = next(it, None)
                if c is not None:
                    pending.append((c, pool.submit(self.load, c)))
            for _ in range(max(6, self.batch_size * 2)):
                enqueue()
            while pending:
                c, future = pending.popleft()
                enqueue()
                yield c, future.result()

    def _batch(self, items):
        try:
            if len(items) == 1:
                c, raw = items[0]
                result = [self.reader.replay_request(raw, c.path)]
            else:
                result = native_batch(self.reader, items)
        except RuntimeError as exc:
            if len(items) == 1 or not (isinstance(exc, torch.cuda.OutOfMemoryError) or
                any(s in str(exc).lower() for s in ("cuda out of memory", "cublas_status_alloc_failed",
                                                   "cudnn_status_alloc_failed"))):
                raise
        else:
            self.raw_batches[len(items)] += 1
            for (c, _), sample in zip(items, result, strict=True):
                if (c.episode, c.sid, c.index, c.prompt, c.budget) != tuple(
                        sample[k] for k in ("episode_id", "subtask_id", "index", "subtask", "remaining_steps")):
                    raise ValueError("Atom batch order or budget changed")
                yield sample
            return
        # Exit the exception scope before retrying to release the failed forward graph.
        gc.collect()
        torch.cuda.empty_cache()
        mid = len(items) // 2
        self.batch_size = min(self.batch_size, mid)
        print("ATOM_OOM_SPLIT", len(items), "new maximum", self.batch_size, flush=True)
        yield from self._batch(items[:mid])
        yield from self._batch(items[mid:])

    def samples(self, chunks):
        # This iterator spans multiple optimizer updates. Only frozen Atom runs ahead.
        pending = self._prefetch(chunks)
        while items := list(islice(pending, self.batch_size)):
            yield from self._batch(items)
