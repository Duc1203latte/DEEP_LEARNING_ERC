"""Audio encoder (block 2) — owner: B."""

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.models.common import gather_real, scatter_real


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class AudioEncoder(nn.Module):
    """Block 2: per-utterance log-mel -> BiGRU sequence of 256-dim vectors.

    config key: model.audio (n_mels, channels, hidden)
    """

    def __init__(self, n_mels: int = 80, channels=(32, 64, 64), hidden: int = 128):
        super().__init__()
        # Raw log-mel has no normalization before this point; BatchNorm2d(1) gives the CNN
        # a zero-mean/unit-variance input per mel bin, same role as CMVN in speech pipelines.
        self.input_norm = nn.BatchNorm2d(1)
        chans = [1, *channels]
        self.cnn = nn.Sequential(*[_conv_block(chans[i], chans[i + 1]) for i in range(len(channels))])

        num_pools = len(channels)
        if n_mels % (2 ** num_pools) != 0:
            raise ValueError(f"n_mels={n_mels} must be divisible by 2**{num_pools}")
        self.downsample = 2 ** num_pools  # time (and freq) shrink factor of the CNN
        self.out_dim = 2 * hidden
        freq_after = n_mels // (2 ** num_pools)
        self.proj = nn.Linear(channels[-1] * freq_after, 256)
        self.gru = nn.GRU(256, hidden, bidirectional=True, batch_first=True)

    def forward(self, audio: Tensor, audio_mask: Tensor, has_audio: Tensor, utt_mask: Tensor):
        """
        audio:      (B, N, F, n_mels) float, F is already padded to a multiple of 8
        audio_mask: (B, N, F) bool, True = khung thật
        has_audio:  (B, N) bool
        utt_mask:   (B, N) bool, False = câu đệm

        returns:
            A:          (B, N, F//8, 256), 0 tại câu đệm hoặc câu thiếu âm thanh
            frame_mask: (B, N, F//8) bool, True = khung (đã pool) là thật
        """
        B, N, F, _ = audio.shape
        valid = utt_mask & has_audio  # (B, N)
        if not valid.any():  # không câu nào có âm thanh (vd. audio_dropout): pack_padded_sequence không nhận tensor rỗng
            Fp = F // self.downsample
            return audio.new_zeros(B, N, Fp, self.out_dim), torch.zeros(B, N, Fp, dtype=torch.bool, device=audio.device)

        x_real, idx = gather_real(audio, valid)  # (M, F, n_mels)
        lengths_flat = audio_mask.sum(dim=-1).reshape(B * N)
        lengths_real = lengths_flat[idx]  # (M,), số khung thật trước khi pool

        x_real = x_real.unsqueeze(1)  # (M, 1, F, n_mels)
        x_real = self.input_norm(x_real)
        x_real = self.cnn(x_real)  # (M, C, F//8, n_mels//8)
        M, C, Fp, Mp = x_real.shape
        x_real = x_real.permute(0, 2, 1, 3).reshape(M, Fp, C * Mp)  # (M, F//8, C * n_mels//8)
        x_real = self.proj(x_real)  # (M, F//8, 256)

        # độ dài thật sau pool: ceil(len / 8), theo mục 7.6 README
        pooled_lengths = torch.clamp((lengths_real.float() / (F // Fp)).ceil().long(), min=1, max=Fp)
        packed = pack_padded_sequence(x_real, pooled_lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, _ = self.gru(packed)
        x_real, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=Fp)  # (M, F//8, 256)

        frame_idx = torch.arange(Fp, device=audio.device).unsqueeze(0)  # (1, F//8)
        frame_mask_real = frame_idx < pooled_lengths.unsqueeze(1)  # (M, F//8)

        A = scatter_real(x_real, idx, B, N)
        frame_mask = scatter_real(frame_mask_real, idx, B, N)
        return A, frame_mask
