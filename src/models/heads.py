"""Output heads — owner: A.

Block 6a (EmotionHead): c (B, N, d_model) -> emotion logits (B, N, num_classes)
Block 6b (ShiftHead):   c (B, N, d_model), prev_idx (B, N), e_p (B, N, d_model) -> shift logits (B, N)
"""
import torch
from torch import nn


class EmotionHead(nn.Module):
    def __init__(self, d_model: int = 256, hidden: int = 256, num_classes: int = 7, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, c):
        return self.net(c)


class ShiftHead(nn.Module):
    """Predicts whether utterance i changes emotion w.r.t. the previous utterance of the same speaker.

    Input features: [c_i; c_prev; |c_i - c_prev|; e_p] = 4 * d_model (1024 for d_model 256).
    c_prev is gathered with prev_idx.clamp(min=0): utterances without a previous one
    (prev_idx = -1) point at slot 0, but they have shift = -1 and are ignored by the loss.
    e_p is the personality vector of block 4b, or zeros when personality is off.
    """

    def __init__(self, d_model: int = 256, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 * d_model, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, c, prev_idx, e_p):
        """c: (B, N, d), prev_idx: (B, N) long with -1 = none, e_p: (B, N, d) -> logits (B, N)."""
        idx = prev_idx.clamp(min=0).unsqueeze(-1).expand_as(c)     # (B, N, d)
        c_prev = torch.gather(c, 1, idx)                            # (B, N, d)
        e_p = e_p.to(c.dtype)
        feats = torch.cat([c, c_prev, (c - c_prev).abs(), e_p], dim=-1)   # (B, N, 4d)
        return self.net(feats).squeeze(-1)
