"""Evaluation — owner: A.

predict:         run model on a loader -> (y_true, y_pred, shift) over real utterances only
compute_metrics: weighted-F1 (main), macro-F1, accuracy, per-class F1, confusion matrix, shift accuracy
Week 2: CLI `python -m src.evaluate --ckpt ... --split test [--drop_personality]`.
"""
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from src.utils import to_device

EMOTIONS = ["neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"]


@torch.no_grad()
def predict(model, loader, device, max_batches=None, drop_personality=False):
    model.eval()
    ys, ps, shifts = [], [], []
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        batch = to_device(batch, device)
        if drop_personality:
            batch["has_personality"] = torch.zeros_like(batch["has_personality"])
        logits = model(batch)["emotion_logits"]
        m = batch["utt_mask"]
        ys.append(batch["emotion"][m].cpu())
        ps.append(logits[m].argmax(-1).cpu())
        shifts.append(batch["shift"][m].cpu())
    return torch.cat(ys).numpy(), torch.cat(ps).numpy(), torch.cat(shifts).numpy()


def compute_metrics(y, p, shift=None):
    labels = list(range(len(EMOTIONS)))
    res = {
        "weighted_f1": float(f1_score(y, p, average="weighted", labels=labels, zero_division=0)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=labels, zero_division=0)),
        "accuracy": float(accuracy_score(y, p)),
        "per_class_f1": dict(zip(EMOTIONS, f1_score(y, p, average=None, labels=labels, zero_division=0).tolist())),
        "confusion_matrix": confusion_matrix(y, p, labels=labels).tolist(),
    }
    if shift is not None and (shift == 1).any():
        res["shift_accuracy"] = float(accuracy_score(y[shift == 1], p[shift == 1]))
    return res