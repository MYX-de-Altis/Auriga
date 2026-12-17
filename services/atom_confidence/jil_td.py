"""JiL policy evaluation for a fixed Atom. All time indices are chunk indices within one L2."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math

import torch
import torch.distributed as dist
from torch.nn import functional as F

from .jil_data import Chunk


def lambda_returns(qbar, outcome, lam, *, bootstrap=None):
    """Return one detached soft label per learner item. bootstrap is the *next* chunk, never scored."""
    if not qbar or not 0 <= lam <= 1 or type(outcome) is not bool:
        raise ValueError("Need a nonempty L2 window, binary outcome and lambda in [0,1]")
    g = float(outcome) if bootstrap is None else float(bootstrap)
    if not 0 <= g <= 1 or not all(0 <= q <= 1 for q in qbar):
        raise ValueError("Invalid teacher probability")
    result = [g] * len(qbar)
    for i in range(len(qbar) - 2, -1, -1):
        g = (1 - lam) * float(qbar[i + 1]) + lam * g
        result[i] = g
    return result


def frozen_copy(model):
    return deepcopy(model).eval().requires_grad_(False)


@torch.no_grad()
def update_ema(teacher, model, decay):
    if not 0 <= decay < 1:
        raise ValueError("EMA decay must be in [0,1)")
    for shadow, online in zip(teacher.parameters(), model.parameters(), strict=True):
        shadow.lerp_(online, 1 - decay)
    for shadow, online in zip(teacher.buffers(), model.buffers(), strict=True):
        shadow.copy_(online)


@dataclass
class Batch:
    chunks: list[Chunk]
    n: int                          # first n train, remaining entries are bootstrap-only
    traces: list[tuple[int, int, int | None]]  # [start, end), optional index of next chunk

    def targets(self, probabilities, lam):
        labels = []
        for start, end, nxt in self.traces:
            labels.extend(lambda_returns(probabilities[start:end], self.chunks[start].success, lam,
                                         bootstrap=None if nxt is None else probabilities[nxt]))
        if len(labels) != self.n:
            raise ValueError("Incomplete TD target batch")
        return labels


def batches(train, size, rng, window=0, *, order=None):
    """Shuffle chunks for fixed labels, contiguous windows for self-TD. Visit every decision once."""
    if not window:
        # The scalar MC reference shuffles the *previous* epoch's order in place.
        chunks = order if order is not None else [c for a in train for c in a.chunks]
        rng.shuffle(chunks)
        for i in range(0, len(chunks), size):
            row = chunks[i:i + size]
            yield Batch(row, len(row), [])
        return
    spans = [(a.chunks, i, min(i + window, len(a.chunks))) for a in train
             for i in range(0, len(a.chunks), window)]
    rng.shuffle(spans)
    # A window split by a global batch boundary also needs a next-state bootstrap.
    items, extra, traces = [], [], []
    for seq, start, stop in spans:
        while start < stop:
            end = min(start + size - len(items), stop)
            offset = len(items)
            items.extend(seq[start:end])
            nxt = None
            if end < len(seq):
                nxt = len(extra)
                extra.append(seq[end])
            traces.append((offset, len(items), nxt))
            start = end
            if len(items) == size:
                yield _batch(items, extra, traces)
                items, extra, traces = [], [], []
    if items:
        yield _batch(items, extra, traces)


def _batch(items, extra, traces):
    n = len(items)
    indices = {c: i for i, c in enumerate(items)}
    # When adjacent windows land together reuse the same next-state replay.
    for c in extra:
        indices.setdefault(c, len(indices))
    return Batch(list(indices), n, [(a, b, None if i is None else indices[extra[i]]) for a, b, i in traces])


def scalar(model, expert, sample):
    z = model(expert, sample).float()
    if z.ndim != 0 or not torch.isfinite(z).item():
        raise ValueError("Expected one finite Judge logit before sigmoid")
    return z


class Workers:
    """One frozen Atom per worker. Synchronize scalar predictions, never the KV tensors."""

    def __init__(self, device):
        self.device = device
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.world = dist.get_world_size() if dist.is_initialized() else 1

    def sum(self, tensor):
        if self.world > 1:
            dist.all_reduce(tensor)
        return tensor

    def barrier(self):
        if self.world > 1:
            dist.barrier()

    def local(self, chunks, replay):
        indices = range(self.rank, len(chunks), self.world)
        return zip(indices, replay.samples(chunks[self.rank::self.world]), strict=True)

    def sync_gradients(self, model, n):
        params = list(model.parameters())
        flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
        self.sum(flat).div_(n)
        for p, part in zip(params, flat.split([p.numel() for p in params]), strict=True):
            p.grad = part.view_as(p)
        return torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True).item()


def train_batch(batch, samples, workers, model, ema, expert, optimizer, *, decay, lam, fixed=None):
    """One globally normalized step. Each local replay is shared by the online and target heads."""
    optimizer.zero_grad(set_to_none=True)
    if batch.traces:
        if fixed is not None:
            raise ValueError("Self-TD cannot also use fixed targets")
        scores = torch.zeros(len(batch.chunks), device=workers.device)
        cached = []
        teacher = model if ema is None else ema
        was_training = teacher.training
        teacher.eval()
        try:
            with torch.no_grad():
                for i, sample in samples:
                    scores[i] = scalar(teacher, expert, sample).sigmoid()
                    if i < batch.n:
                        cached.append((i, sample))
        finally:
            teacher.train(was_training)
        targets = batch.targets(workers.sum(scores).tolist(), lam)
        samples = cached
    else:
        targets = [float(c.success) if fixed is None else fixed[c] for c in batch.chunks]

    stats = torch.zeros(5, device=workers.device, dtype=torch.float64)
    for i, sample in samples:
        z = scalar(model, expert, sample)
        loss = F.binary_cross_entropy_with_logits(z, z.new_tensor(targets[i]))
        loss.backward()
        stats[0] += loss.detach()
        stats[1] += z.detach().sigmoid()
        stats[2] += targets[i]
        stats[3] += int(batch.chunks[i].success)
        stats[4] += 1
    bce, q, target, y, n = workers.sum(stats).tolist()
    if n != batch.n or not math.isfinite(bce):
        raise ValueError("Invalid global batch")
    grad = workers.sync_gradients(model, batch.n)
    optimizer.step()
    if ema is not None:
        update_ema(ema, model, decay)
    return dict(train_bce=bce/n, q_mean=q/n, target_mean=target/n, y_mean=y/n, grad_norm=grad)


@torch.no_grad()
def out_of_fold(train, folds, teachers, expert, replay, workers, lam):
    """Use each frozen fold teacher only on unseen train layouts. One full return per L2."""
    labels = {}
    for fold in (0, 1):
        teacher = teachers[1 - fold]
        if teacher.training or any(p.requires_grad for p in teacher.parameters()):
            raise ValueError("A cross-fit teacher must be frozen")
        attempts = [a for a in train if folds[a.layout] == fold]
        chunks = [c for a in attempts for c in a.chunks]
        scores = torch.zeros(len(chunks), device=workers.device)
        for i, sample in workers.local(chunks, replay):
            scores[i] = scalar(teacher, expert, sample).sigmoid()
        q = workers.sum(scores).tolist()
        start = 0
        for a in attempts:
            end = start + len(a.chunks)
            values = lambda_returns(q[start:end], a.chunks[-1].success, lam)
            labels.update(zip(a.chunks, values, strict=True))
            start = end
    if len(labels) != sum(len(a.chunks) for a in train):
        raise ValueError("Missing or repeated cross-fitted labels")
    return labels
