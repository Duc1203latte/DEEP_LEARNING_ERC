"""Shape tests for B's blocks: audio encoder (block 2) and fusion (block 3).

TODO(team): once tests/conftest.py has a shared fake-batch fixture, replace
_fake_audio_batch / _fake_fusion_inputs below with it.
"""

import pytest
import torch

from src.models.audio_encoder import AudioEncoder
from src.models.fusion import Fusion


def _fake_audio_batch(B=2, N=3, F=16, n_mels=80, seed=0):
    g = torch.Generator().manual_seed(seed)
    audio = torch.randn(B, N, F, n_mels, generator=g)
    audio_mask = torch.zeros(B, N, F, dtype=torch.bool)
    has_audio = torch.ones(B, N, dtype=torch.bool)
    utt_mask = torch.ones(B, N, dtype=torch.bool)

    # mỗi câu một độ dài khác nhau để test packing; length=0 -> has_audio=False
    lengths = torch.tensor([[10, 7, 16], [5, 0, 12]])
    for b in range(B):
        for n in range(N):
            length = lengths[b, n].item()
            audio_mask[b, n, :length] = True
            if length == 0:
                has_audio[b, n] = False

    utt_mask[1, 2] = False  # câu đệm (hội thoại 1 ngắn hơn hội thoại 0)
    return audio, audio_mask, has_audio, utt_mask


def test_audio_encoder_shape():
    torch.manual_seed(0)
    B, N, F, n_mels, hidden = 2, 3, 16, 80, 128
    audio, audio_mask, has_audio, utt_mask = _fake_audio_batch(B, N, F, n_mels)

    encoder = AudioEncoder(n_mels=n_mels, channels=(32, 64, 64), hidden=hidden)
    A, frame_mask = encoder(audio, audio_mask, has_audio, utt_mask)

    assert A.shape == (B, N, F // 8, 2 * hidden)
    assert frame_mask.shape == (B, N, F // 8)
    assert torch.isfinite(A).all()

    # câu đệm và câu thiếu âm thanh phải bị zero-fill, frame_mask toàn False
    assert torch.all(A[1, 2] == 0) and not frame_mask[1, 2].any()  # utt_mask=False
    assert torch.all(A[1, 1] == 0) and not frame_mask[1, 1].any()  # has_audio=False

    # câu thật phải có ít nhất 1 khung thật
    assert frame_mask[0, 0].any()


def _fake_fusion_inputs(B=2, N=3, Fp=2, d_model=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    h_t = torch.randn(B, N, d_model, generator=g)
    A = torch.randn(B, N, Fp, d_model, generator=g)
    frame_mask = torch.ones(B, N, Fp, dtype=torch.bool)
    has_audio = torch.ones(B, N, dtype=torch.bool)

    has_audio[1, 1] = False
    frame_mask[1, 1] = False  # khớp với output thật của AudioEncoder khi has_audio=False
    A[1, 1] = 0
    return h_t, A, frame_mask, has_audio


@pytest.mark.parametrize("mode", ["gated", "concat"])
def test_fusion_shape(mode):
    torch.manual_seed(0)
    B, N, Fp, d_model = 2, 3, 2, 256
    h_t, A, frame_mask, has_audio = _fake_fusion_inputs(B, N, Fp, d_model)

    fusion = Fusion(d_model=d_model, num_heads=4, mode=mode)
    x = fusion(h_t, A, frame_mask, has_audio)

    assert x.shape == (B, N, d_model)
    assert torch.isfinite(x).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cần GPU để kiểm tra bộ nhớ/AMP")
def test_audio_fusion_amp_gpu_memory():
    device = torch.device("cuda")
    torch.manual_seed(0)
    B, N, F, n_mels, hidden, d_model = 8, 24, 64, 80, 128, 256

    audio, audio_mask, has_audio, utt_mask = _fake_audio_batch(B, N, F, n_mels)
    audio, audio_mask = audio.to(device), audio_mask.to(device)
    has_audio, utt_mask = has_audio.to(device), utt_mask.to(device)
    h_t = torch.randn(B, N, d_model, device=device)

    encoder = AudioEncoder(n_mels=n_mels, hidden=hidden).to(device)
    fusion = Fusion(d_model=d_model, num_heads=4, mode="gated").to(device)

    torch.cuda.reset_peak_memory_stats(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        A, frame_mask = encoder(audio, audio_mask, has_audio, utt_mask)
        x = fusion(h_t, A, frame_mask, has_audio)

    assert x.shape == (B, N, d_model)
    assert torch.isfinite(x.float()).all()
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    print(f"[AMP check] peak GPU memory: {peak_mb:.1f} MB")
