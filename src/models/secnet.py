"""SECNet — owner: A.

Input:  batch dict from collate_fn (tokens, token_mask, utt_mask, ...)
Output: {"emotion_logits": (B, N, num_classes), "shift_logits": (B, N) or None}

Week 1: text-only path (ablation row 1 = block 1 + 6a).
Week 2: add audio/fusion (B), speaker/personality/context (C), shift head (6b).
"""
from torch import nn

from src.models.heads import EmotionHead
from src.models.text_encoder import TextEncoder


class SECNet(nn.Module):
    def __init__(self, cfg, embedding_matrix):
        super().__init__()
        m = cfg["model"]
        todo = [k for k in ("use_audio", "use_speaker", "use_context", "use_shift", "use_personality") if m[k]]
        if todo or not m["use_text"]:
            raise NotImplementedError(f"Week-1 SECNet only supports text-only; unsupported flags: {todo}")

        self.text_encoder = TextEncoder(embedding_matrix, m["text"]["hidden"], m["text"]["emb_dropout"])
        self.norm = nn.LayerNorm(m["d_model"])   # same as fusion's no-audio path: x = LayerNorm(h_t)
        self.emotion_head = EmotionHead(m["d_model"], m["heads"]["hidden"], m["num_classes"], m["heads"]["dropout"])

    def forward(self, batch):
        h_t, _ = self.text_encoder(batch["tokens"], batch["token_mask"], batch["utt_mask"])
        c = self.norm(h_t)
        return {"emotion_logits": self.emotion_head(c), "shift_logits": None}