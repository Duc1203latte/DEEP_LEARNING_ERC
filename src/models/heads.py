"""Output heads — owner: A.

Block 6a (EmotionHead): c (B, N, d_model) -> emotion logits (B, N, num_classes)
Block 6b (ShiftHead):   week 2
"""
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