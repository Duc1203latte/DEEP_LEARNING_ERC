"""Block 1: Text encoder — owner: A.

TextEncoder (model.text.encoder: glove)
  Input:  tokens (B, N, T) long, token_mask (B, N, T) bool, utt_mask (B, N) bool
  Output: h_t (B, N, 2*hidden) = (B, N, 256), zeros at padded utterances
          alpha (B, N, T) word attention weights (for visualisation)

FeatureTextEncoder (model.text.encoder: features, B2)
  Input:  text_feat (B, N, D) float, precomputed utterance vectors (fine-tuned RoBERTa <s>, D = 768), utt_mask (B, N)
  Output: h_t (B, N, d_model), zeros at padded utterances
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.models.common import gather_real, masked_softmax, scatter_real


class TextEncoder(nn.Module):
    def __init__(self, embedding_matrix, hidden: int = 128, emb_dropout: float = 0.3):
        super().__init__()
        emb = torch.as_tensor(embedding_matrix, dtype=torch.float32)       # (V, 300) GloVe
        self.embedding = nn.Embedding.from_pretrained(emb, freeze=False, padding_idx=0)
        self.dropout = nn.Dropout(emb_dropout)
        self.gru = nn.GRU(emb.size(1), hidden, batch_first=True, bidirectional=True)
        d = 2 * hidden
        self.att_proj = nn.Linear(d, d)        # additive attention: v^T tanh(W w_k)
        self.att_v = nn.Linear(d, 1, bias=False)

    def forward(self, tokens, token_mask, utt_mask):
        B, N, T = tokens.shape
        tok, idx = gather_real(tokens, utt_mask)            # (M, T), only real utterances
        mask, _ = gather_real(token_mask, utt_mask)         # (M, T)
        lengths = mask.sum(-1).clamp(min=1)

        x = self.dropout(self.embedding(tok))               # (M, T, 300)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        w, _ = pad_packed_sequence(out, batch_first=True, total_length=T)   # (M, T, 256)

        score = self.att_v(torch.tanh(self.att_proj(w))).squeeze(-1)       # (M, T)
        alpha = masked_softmax(score, mask)                                 # padded words -> 0
        h = torch.bmm(alpha.unsqueeze(1).to(w.dtype), w).squeeze(1)         # (M, 256)

        return scatter_real(h, idx, B, N), scatter_real(alpha, idx, B, N)

class FeatureTextEncoder(nn.Module):
    """LayerNorm(D) -> Dropout -> Linear(D, d_model). The RoBERTa that made the vectors is not part of this network."""

    def __init__(self, in_dim: int = 768, d_model: int = 256, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(in_dim, d_model)

    def forward(self, text_feat, utt_mask):
        h = self.proj(self.dropout(self.norm(text_feat)))
        return h * utt_mask.unsqueeze(-1).to(h.dtype)
