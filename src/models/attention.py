"""Multi-head attention dùng cho khối 3 và khối 5"""

import math
import torch
import torch.nn as nn
from src.models.common import masked_softmax

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int = 256, num_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.scale = 1.0 / math.sqrt(self.d_head)

        #Mỗi phép chiếu là một Linear chung cho cả 4 head, sau đó mới tách head
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        #Tách head: BxLxd_model -> BxHxLxd_head
        batch, length, _ = x.shape
        return x.view(batch, length, self.num_heads, self.d_head).transpose(1,2)

    def forward(
            self,
            query: torch.Tensor,
            key: torch.Tensor,
            value: torch.Tensor,
            mask: torch.Tensor | None = None,
            attn_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, len_q, _ = query.shape
        q = self._split_heads(self.w_q(query)) #BxHxLqxd_head
        k = self._split_heads(self.w_k(key))   #BxHxLkxd_head
        v = self._split_heads(self.w_v(value)) #BxHxLkxd_head

        #Điểm của từng cặp (query i, key j)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if attn_bias is not None:
            scores = scores + attn_bias
        if mask is None:
            weights = torch.softmax(scores.float(), dim = -1).to(scores.dtype)
        else:
            weights = masked_softmax(scores, mask, dim = -1)
        out = torch.matmul(self.dropout(weights), v) #tổng có trọng số: BxHxLqxd_head
        out = out.transpose(1,2).reshape(batch, len_q, -1)
        return self.w_o(out), weights
