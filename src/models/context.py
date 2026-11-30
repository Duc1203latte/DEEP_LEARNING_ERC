import torch
import torch.nn as nn
from src.models.attention import MultiHeadAttention

class ContextLayer(nn.Module):
    def __init__(
            self,
            d_model: int = 256,
            num_heads: int = 4,
            ffn_dim: int = 512,
            dropout: float = 0.1,
            max_dist: int = 10,
            use_bias: bool = True,
    ):
        super().__init__()
        self.use_bias = use_bias
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
            nn.Dropout(dropout), 
        )
        if use_bias:
            self.b_spk = nn.Parameter(torch.zeros(num_heads, 2))
            self.b_dist = nn.Parameter(torch.zeros(num_heads, max_dist+1))

    def build_bias(self, same_speaker: torch.Tensor, dist: torch.Tensor) -> torch.Tensor | None:
        if not self.use_bias:
            return None
        spk = self.b_spk[:, same_speaker.long()]
        spk = spk.permute(1,0,2,3)
        dst = self.b_dist[:, dist].unsqueeze(0)
        return spk + dst

    def forward(self, x, mask, same_speaker, dist):
        bias = self.build_bias(same_speaker, dist)
        h = self.norm1(x)
        attn_out, weights = self.attn(h,h,h, mask=mask, attn_bias=bias)
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x, weights

class ContextTransformer(nn.Module):
    def __init__(
        self,
        d_model: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        ffn_dim: int = 512,
        dropout: float = 0.1,
        max_dist: int = 10,
        use_bias: bool = True,
    ):
        super().__init__()
        self.max_dist = max_dist
        self.layers = nn.ModuleList(
            [ContextLayer(d_model, num_heads, ffn_dim, dropout, max_dist, use_bias) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(d_model)

    def build_inputs(self, speaker: torch.Tensor, utt_mask: torch.Tensor):
        n = speaker.shape[1]
        idx = torch.arange(n, device=speaker.device)
        causal = idx[None, :] <= idx[:, None]  # N×N, [i, j] = True nếu j <= i
        mask = causal[None, None] & utt_mask[:, None, None, :]  # B×1×N×N
        same_speaker = speaker[:, :, None] == speaker[:, None, :]  # B×N×N
        dist = (idx[:, None] - idx[None, :]).clamp(0, self.max_dist)  # N×N
        return mask, same_speaker, dist

    def forward(self, x, speaker, utt_mask, return_attn: bool = False):
        mask, same_speaker, dist = self.build_inputs(speaker, utt_mask)
        attns = []
        for layer in self.layers:
            x, weights = layer(x, mask, same_speaker, dist)
            if return_attn:
                attns.append(weights)
        c = self.final_norm(x)
        c = c.masked_fill(~utt_mask.unsqueeze(-1), 0.0)  # câu đệm về 0 cho sạch
        return c, (attns if return_attn else None)