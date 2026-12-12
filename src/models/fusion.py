"""Fusion (block 3) — owner: B."""

import torch
import torch.nn as nn
from torch import Tensor

from src.models.attention import MultiHeadAttention


class Fusion(nn.Module):
    """config key: model.fusion (gated | concat), model.fusion_heads"""

    def __init__(self, d_model: int = 256, num_heads: int = 4, mode: str = "gated", text_dropout: float = 0.0):
        super().__init__()
        if mode not in ("gated", "concat"):
            raise ValueError(f"unknown fusion mode: {mode}")
        self.mode = mode
        self.text_dropout = text_dropout
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.gate = nn.Linear(d_model * 2, d_model)
        self.proj = nn.Linear(d_model * 2, d_model)
        self.norm = nn.LayerNorm(d_model)
        # Ablation 2 (model.use_text=false): query học được thay h_t, vector học được khi thiếu audio.
        self.q0 = nn.Parameter(torch.zeros(1, 1, d_model))
        self.e_noaudio = nn.Parameter(torch.zeros(1, 1, d_model))
        # Modality dropout (train-time only): with p=text_dropout, hide h_t for a random subset
        # of utterances so the gate can't just learn g=0 and ride on text alone (gate/modality
        # collapse - MELD's text dominance makes this the easy local minimum otherwise).
        self.e_notext = nn.Parameter(torch.zeros(1, 1, d_model))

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

        if self.training and self.text_dropout > 0:
            keep = torch.rand(B, N, 1, device=h_t.device) >= self.text_dropout
            h_t = torch.where(keep, h_t, self.e_notext.expand(B, N, d_model))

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
            x = self.proj(torch.cat([h_t, pooled], dim=-1))  # không LayerNorm (doc kiến trúc: chỉ Linear 512->256)
        return x
