"""Paired evaluation. Both heads see identical raw replays and only true L2 outcomes."""
import torch
from torch.nn import functional as F

from .jil_td import scalar


def metrics(logits, chunks):
    if not chunks:
        return None
    truth = torch.tensor([c.success for c in chunks])
    y = truth.double()
    q = logits.double().sigmoid()
    pred = q >= 0.5
    tp, tn = int((pred & truth).sum()), int((~pred & ~truth).sum())
    fp, fn = int((pred & ~truth).sum()), int((~pred & truth).sum())
    # Equal-width calibration bins, including exact 1.0 in the last bin.
    error = torch.zeros(10, dtype=torch.float64)
    error.scatter_add_(0, (q * 10).long().clamp_max(9), q - y)
    l2 = {}
    for c, score in zip(chunks, q.tolist(), strict=True):
        key = (c.episode, c.sid)
        l2[key] = (c.success, min(score, l2.get(key, (None, 1.))[1]))
    return dict(val_scores=len(chunks), val_bce=F.binary_cross_entropy_with_logits(logits.double(), y).item(),
                val_brier=(q - y).square().mean().item(), val_ece_10=error.abs().sum().item()/len(chunks),
                val_accuracy_at_0_5=(tp+tn)/len(chunks), tp=tp, tn=tn, fp=fp, fn=fn,
                val_success_recall_at_0_5=tp/(tp+fn) if tp+fn else None,
                val_failure_recall_at_0_5=tn/(tn+fp) if tn+fp else None,
                val_l2_count=len(l2),
                val_l2_accuracy_at_0_3=sum((p >= 0.3) == y for y, p in l2.values())/len(l2))


@torch.no_grad()
def evaluate(model, ema, expert, val, overlap, replay, workers):
    chunks = [c for a in val for c in a.chunks]
    heads = {"online": model}
    if ema is not None:
        heads["ema"] = ema
    values = torch.zeros((len(heads), len(chunks)), device=workers.device)
    was_training = model.training
    model.eval()
    try:
        for i, sample in workers.local(chunks, replay):
            for j, head in enumerate(heads.values()):
                values[j, i] = scalar(head, expert, sample)
    finally:
        model.train(was_training)
    keep = [i for i, c in enumerate(chunks) if c.episode not in overlap]
    reports = {}
    for name, logits in zip(heads, workers.sum(values).cpu(), strict=True):
        reports[name] = metrics(logits, chunks)
        reports[name]["nonoverlapping_layouts"] = metrics(logits[keep], [chunks[i] for i in keep])
    return reports
