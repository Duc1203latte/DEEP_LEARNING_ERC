"""Audio encoder (block 2) — owner: B.

TODO(team): `gather_real` / `scatter_real` below are a temporary stub for the
shared pack/scatter helper described in README section 8 ("Encoder chỉ chạy
trên câu thật"). Replace the calls with the real `src/models/common.py`
version once the team agrees on its API, then delete the stub.
"""

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


def gather_real(x: Tensor, mask: Tensor):
    """Flatten the (B, N) utterance grid and keep only rows where mask is True.

    x:    (B, N, *rest)
    mask: (B, N) bool
    returns:
        x_real: (M, *rest) - only the valid utterances, M <= B*N
        idx:    (M,) long  - flat index into B*N for each row, used by scatter_real
    """
    B, N = mask.shape
    x_flat = x.reshape(B * N, *x.shape[2:])
    mask_flat = mask.reshape(B * N)
    idx = mask_flat.nonzero(as_tuple=True)[0]
    x_real = x_flat[idx]
    return x_real, idx


def scatter_real(x_real: Tensor, idx: Tensor, B: int, N: int) -> Tensor:
    """Inverse of gather_real: place x_real back at their original (B, N) positions.

    x_real: (M, *rest)
    idx:    (M,) long, as returned by gather_real
    returns: (B, N, *rest), filled with 0 at positions not in idx
    """
    out_flat = x_real.new_zeros(B * N, *x_real.shape[1:])
    out_flat[idx] = x_real
    return out_flat.reshape(B, N, *x_real.shape[1:])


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
        chans = [1, *channels]
        self.cnn = nn.Sequential(*[_conv_block(chans[i], chans[i + 1]) for i in range(len(channels))])

        num_pools = len(channels)
        if n_mels % (2 ** num_pools) != 0:
            raise ValueError(f"n_mels={n_mels} must be divisible by 2**{num_pools}")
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

        x_real, idx = gather_real(audio, valid)  # (M, F, n_mels)
        lengths_flat = audio_mask.sum(dim=-1).reshape(B * N)
        lengths_real = lengths_flat[idx]  # (M,), số khung thật trước khi pool

        x_real = x_real.unsqueeze(1)  # (M, 1, F, n_mels)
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
