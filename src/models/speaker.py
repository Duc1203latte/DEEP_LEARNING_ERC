"""Khối 4: speaker embedding"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class SpeakerEmbedding(nn.Module):
    def __init__(self, max_speakers: int = 10, d_model: int = 256):
        super().__init__()
        self.max_speakers = max_speakers
        self.embedding = nn.Embedding(max_speakers, d_model)

    def forward(self, speaker: torch.Tensor) -> torch.Tensor:
        return self.embedding(speaker.clamp(0, self.max_speakers - 1))

class PersonalityEncoder(nn.Module):
    def __init__(
            self,
            mode: str = "big5",
            personality_dim: int = 5,
            num_main_character: int = 6,
            hidden: int = 64,
            d_model: int = 256,
    ):
        super().__init__()
        if mode not in ("big5", "onehot"):
            raise ValueError(f"unknow personality mode: {mode}")
        self.mode = mode
        self.num_main_character = num_main_character
        in_dim = personality_dim if mode == "big5" else num_main_character
        self.mlp = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, d_model))
        self.e_unknown = nn.Parameter(torch.zeros(d_model))

    def forward(
            self, 
            personality: torch.Tensor,
            speaker_global: torch.Tensor,
            has_personality: torch.Tensor,
    ) -> torch.Tensor:
        if self.mode == "big5":
            feats = personality.float()
            known = has_personality
        else:
            is_main = speaker_global < self.num_main_character
            idx = speaker_global.clamp(0, self.num_main_character - 1)
            feats = F.one_hot(idx, self.num_main_character).float()
            known = has_personality & is_main

        feats = feats.masked_fill(~known.unsqueeze(-1), 0.0)
        e_known = self.mlp(feats)  # B×N×d_model
        e_unknown = self.e_unknown.to(e_known.dtype).expand_as(e_known)
        return torch.where(known.unsqueeze(-1), e_known, e_unknown)