"""Fusion (block 3) — owner: B.

TODO(team, needs confirmation from kiến trúc doc): the "concat" fusion
formula below (LayerNorm(Linear([h_t; mean-pool(A)]))) is a best guess —
README section 7.6 only specifies that mean-pool(A) = 0 when audio is
missing, not the exact combination with h_t. Confirm against the doc in
README section 1 before using concat-fusion results (ablation rows 2-3).
"""

import torch
import torch.nn as nn
from torch import Tensor

from src.models.attention import MultiHeadAttention


class Fusion(nn.Module):
    """config key: model.fusion (gated | concat), model.fusion_heads"""

    def __init__(self, d_model: int = 256, num_heads: int = 4, mode: str = "gated"):
        super().__init__()
        if mode not in ("gated", "concat"):
            raise ValueError(f"unknown fusion mode: {mode}")
        self.mode = mode
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.gate = nn.Linear(d_model * 2, d_model)
        self.proj = nn.Linear(d_model * 2, d_model)
        self.norm = nn.LayerNorm(d_model)
        # Ablation 2 (model.use_text=false): query học được thay h_t, vector học được khi thiếu audio.
        self.q0 = nn.Parameter(torch.zeros(1, 1, d_model))
        self.e_noaudio = nn.Parameter(torch.zeros(1, 1, d_model))

    def forward(self, A: Tensor, frame_mask: Tensor, has_audio: Tensor, h_t: Tensor = None) -> Tensor:
        """
        A:          (B, N, Fp, d_model) - từ audio encoder
        frame_mask: (B, N, Fp) bool, True = khung audio thật (output của AudioEncoder)
        has_audio:  (B, N) bool
        h_t:        (B, N, d_model) từ text encoder, hoặc None khi model.use_text=false
                    (ablation dòng 2 - README "Quyết định đã chốt" mục 1)
        returns:    x, (B, N, d_model)
        """
        B, N, Fp, d_model = A.shape

        if h_t is None:
            query = self.q0.expand(B * N, 1, d_model)
            key_value = A.reshape(B * N, Fp, d_model)
            key_mask = frame_mask.reshape(B * N, Fp)

            a, _ = self.attn(query, key_value, key_value, mask=key_mask[:, None, None, :])
            a = a.reshape(B, N, d_model)

            no_audio = self.e_noaudio.expand(B, N, d_model)
            a = torch.where(has_audio.unsqueeze(-1), a, no_audio)
            return self.norm(a)

        if self.mode == "gated":
            query = h_t.reshape(B * N, 1, d_model)
            key_value = A.reshape(B * N, Fp, d_model)
            key_mask = frame_mask.reshape(B * N, Fp)

            a, _ = self.attn(query, key_value, key_value, mask=key_mask[:, None, None, :])
            a = a.reshape(B, N, d_model)

            g = torch.sigmoid(self.gate(torch.cat([h_t, a], dim=-1)))
            g = g * has_audio.unsqueeze(-1).to(g.dtype)  # thiếu âm thanh: g = 0 (README mục 5, khối 3)
            x = self.norm(h_t + g * a)
        else:  # concat
            mask_f = frame_mask.unsqueeze(-1).to(A.dtype)  # (B,N,Fp,1)
            denom = mask_f.sum(dim=2).clamp(min=1.0)  # (B,N,1)
            pooled = (A * mask_f).sum(dim=2) / denom  # (B,N,d_model)
            pooled = pooled * has_audio.unsqueeze(-1).to(pooled.dtype)  # mean-pool(A) = 0 (README mục 7.6)
            x = self.norm(self.proj(torch.cat([h_t, pooled], dim=-1)))
        return x
