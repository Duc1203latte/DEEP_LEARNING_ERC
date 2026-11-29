"""Fusion (block 3) — owner: B.

TODO(team): `_StubMultiHeadAttention` below is a temporary stand-in for
`src/models/attention.py` (owner: C). Replace the call site in `Fusion`
once that module exists, then delete the stub.

TODO(team, needs confirmation from kiến trúc doc): the "concat" fusion
formula below (LayerNorm(Linear([h_t; mean-pool(A)]))) is a best guess —
README section 7.6 only specifies that mean-pool(A) = 0 when audio is
missing, not the exact combination with h_t. Confirm against the doc in
README section 1 before using concat-fusion results (ablation rows 2-3).
"""

import torch
import torch.nn as nn
from torch import Tensor


class _StubMultiHeadAttention(nn.Module):
    """Minimal multi-head cross-attention, scaled by sqrt(d_head) per README 7.6."""

    def __init__(self, d_model: int = 256, num_heads: int = 4):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, query: Tensor, key: Tensor, value: Tensor, key_padding_mask: Tensor = None) -> Tensor:
        """
        query:            (B, Nq, d_model)
        key, value:       (B, Nk, d_model)
        key_padding_mask: (B, Nk) bool, True = vị trí thật (không bị che)
        returns:          (B, Nq, d_model)
        """
        B, Nq, D = query.shape
        Nk = key.shape[1]
        H, Dh = self.num_heads, self.d_head

        q = self.q_proj(query).view(B, Nq, H, Dh).transpose(1, 2)  # (B,H,Nq,Dh)
        k = self.k_proj(key).view(B, Nk, H, Dh).transpose(1, 2)  # (B,H,Nk,Dh)
        v = self.v_proj(value).view(B, Nk, H, Dh).transpose(1, 2)  # (B,H,Nk,Dh)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (Dh ** 0.5)  # (B,H,Nq,Nk)
        if key_padding_mask is not None:
            mask = key_padding_mask[:, None, None, :]  # (B,1,1,Nk)
            scores = scores.float().masked_fill(~mask, float("-inf"))
        attn = torch.softmax(scores.float(), dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0).to(v.dtype)  # câu hết hạn/không audio -> toàn bộ hàng bị che

        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, Nq, D)
        return self.out_proj(out)


class Fusion(nn.Module):
    """config key: model.fusion (gated | concat), model.fusion_heads"""

    def __init__(self, d_model: int = 256, num_heads: int = 4, mode: str = "gated"):
        super().__init__()
        if mode not in ("gated", "concat"):
            raise ValueError(f"unknown fusion mode: {mode}")
        self.mode = mode
        self.attn = _StubMultiHeadAttention(d_model, num_heads)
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

            a = self.attn(query, key_value, key_value, key_padding_mask=key_mask)
            a = a.reshape(B, N, d_model)

            no_audio = self.e_noaudio.expand(B, N, d_model)
            a = torch.where(has_audio.unsqueeze(-1), a, no_audio)
            return self.norm(a)

        if self.mode == "gated":
            query = h_t.reshape(B * N, 1, d_model)
            key_value = A.reshape(B * N, Fp, d_model)
            key_mask = frame_mask.reshape(B * N, Fp)

            a = self.attn(query, key_value, key_value, key_padding_mask=key_mask)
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
