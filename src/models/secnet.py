"""SECNet — owner: A (assembles blocks from A, B and C).

Input:  batch dict from collate_fn (see README section 3.3)
Output: {"emotion_logits": (B, N, num_classes), "shift_logits": (B, N) or None}

Every block is switched by a flag in cfg["model"] so ablation rows need no code change:
  use_text / use_audio  block 1 / blocks 2+3 (use_text false = row 2, learned query in fusion)
  text.encoder          glove (tokens -> BiGRU) | features (batch["text_feat"], B2: fine-tuned RoBERTa vectors)
  fusion                gated | concat (block 3)
  use_speaker           block 4, speaker embedding added to x
  use_personality       block 4b (personality_mode big5 | onehot), e_p added to x
  use_context, use_bias block 5 and its speaker/distance bias
  use_shift             block 6b + shift loss
Train-time input dropout (only when self.training): audio_dropout sets has_audio = False,
personality_dropout sets has_personality = False, independently per utterance.
"""
import torch
from torch import nn

from src.models.audio_encoder import AudioEncoder
from src.models.context import ContextTransformer
from src.models.fusion import Fusion
from src.models.heads import EmotionHead, ShiftHead
from src.models.speaker import PersonalityEncoder, SpeakerEmbedding
from src.models.text_encoder import FeatureTextEncoder, TextEncoder


class SECNet(nn.Module):
    def __init__(self, cfg, embedding_matrix):
        super().__init__()
        m = cfg["model"]
        if not (m["use_text"] or m["use_audio"]):
            raise ValueError("need at least one modality: use_text or use_audio")
        self.m = m
        d = m["d_model"]

        if m["use_text"]:
            t = m["text"]
            self.text_mode = t.get("encoder", "glove")          # old checkpoints have no key: GloVe
            if self.text_mode == "glove":
                self.text_encoder = TextEncoder(embedding_matrix, t["hidden"], t["emb_dropout"])
            elif self.text_mode == "features":
                self.text_encoder = FeatureTextEncoder(t["feat_dim"], d, t["feat_dropout"])
            else:
                raise ValueError(f"unknown model.text.encoder: {self.text_mode}")
        if m["use_audio"]:
            a = m["audio"]
            self.audio_encoder = AudioEncoder(a["n_mels"], tuple(a["channels"]), a["hidden"])
            self.fusion = Fusion(d, m["fusion_heads"], m["fusion"], m.get("fusion_text_dropout", 0.0))
        else:
            self.norm = nn.LayerNorm(d)   # text only: same as fusion's no-audio path, x = LayerNorm(h_t)

        s = m["speaker"]
        if m["use_speaker"]:
            self.speaker_emb = SpeakerEmbedding(s["max_speakers"], d)
        if m["use_personality"]:
            self.personality = PersonalityEncoder(
                m["personality_mode"], s["personality_dim"], s["num_global_speakers"] - 1, s["personality_hidden"], d)
        else:
            self.register_buffer("e_p_zero", torch.zeros(d), persistent=False)   # shift head input when 4b is off

        if m["use_context"]:
            c = m["context"]
            self.context = ContextTransformer(d, c["num_layers"], c["num_heads"], c["ffn_dim"], c["dropout"],
                                              c["max_dist"], m["use_bias"])

        h = m["heads"]
        self.emotion_head = EmotionHead(d, h["hidden"], m["num_classes"], h["dropout"])
        if m["use_shift"]:
            self.shift_head = ShiftHead(d, h["hidden"], h["dropout"])

    def _drop(self, flags, p):
        """Train-time input dropout: each True flag becomes False with probability p."""
        if not self.training or p <= 0:
            return flags
        return flags & (torch.rand(flags.shape, device=flags.device) >= p)

    def forward(self, batch):
        m = self.m
        utt_mask = batch["utt_mask"]

        h_t = None
        if m["use_text"]:
            if self.text_mode == "glove":
                h_t, _ = self.text_encoder(batch["tokens"], batch["token_mask"], utt_mask)   # (B, N, d)
            else:
                h_t = self.text_encoder(batch["text_feat"], utt_mask)                       # (B, N, d)

        if m["use_audio"]:
            has_audio = self._drop(batch["has_audio"], m["audio_dropout"])
            A, frame_mask = self.audio_encoder(batch["audio"], batch["audio_mask"], has_audio, utt_mask)
            x = self.fusion(A, frame_mask, has_audio, h_t=h_t)                            # (B, N, d)
        else:
            x = self.norm(h_t)

        if m["use_speaker"]:
            x = x + self.speaker_emb(batch["speaker"])

        if m["use_personality"]:
            has_p = self._drop(batch["has_personality"], m["personality_dropout"])
            e_p = self.personality(batch["personality"], batch["speaker_global"], has_p)   # (B, N, d)
            x = x + e_p
        else:
            e_p = self.e_p_zero.expand(*utt_mask.shape, -1)

        if m["use_context"]:
            c, _ = self.context(x, batch["speaker"], utt_mask)                            # (B, N, d)
        else:
            c = x

        out = {"emotion_logits": self.emotion_head(c), "shift_logits": None}
        if m["use_shift"]:
            out["shift_logits"] = self.shift_head(c, batch["prev_idx"], e_p)
        return out
