"""Losses — owner: A.

focal_loss: emotion loss, logits (B, N, C) + target (B, N) with -100 = ignore -> scalar.
            'ce' in config = focal with gamma 0 (class-weighted CE).
shift_loss: BCEWithLogits on shift logits (B, N) + target (B, N) with -1 = ignore -> scalar.
compute_loss: total loss from model output + batch, driven by cfg["loss"].
"""
import torch.nn.functional as F


def focal_loss(logits, target, alpha=None, gamma=2.0):
    """Mean over labelled utterances |U| (not over sum of alpha)."""
    logp = F.log_softmax(logits.float(), dim=-1)                 # (B, N, C)
    valid = target != -100                                        # (B, N)
    t = target.clamp(min=0)                                       # -100 -> 0 so it can index
    logp_t = logp.gather(-1, t.unsqueeze(-1)).squeeze(-1)         # (B, N) log p of true class
    loss = -((1 - logp_t.exp()) ** gamma) * logp_t
    if alpha is not None:
        loss = loss * alpha[t]
    return (loss * valid).sum() / valid.sum().clamp(min=1)


def shift_loss(logits, target):
    """Mean BCE over utterances with a known shift label (0 or 1); -1 (first turn of a speaker, padding) is ignored."""
    valid = target >= 0
    loss = F.binary_cross_entropy_with_logits(logits.float(), target.clamp(min=0).float(), reduction="none")
    return (loss * valid).sum() / valid.sum().clamp(min=1)


def compute_loss(out, batch, loss_cfg, alpha):
    gamma = loss_cfg["gamma"] if loss_cfg["type"] == "focal" else 0.0
    loss = focal_loss(out["emotion_logits"], batch["emotion"], alpha, gamma)
    if out.get("shift_logits") is not None:
        loss = loss + loss_cfg["shift_weight"] * shift_loss(out["shift_logits"], batch["shift"])
    return loss
