"""Integration check: real collate_fn (D) -> AudioEncoder + Fusion (B).

Builds fake raw dialogue dicts in the shape of {split}_dialogues.pkl
(README section 3.2) instead of hand-rolled tensors, to catch any
mismatch between B's modules and the real data pipeline early.
"""

import torch

from src.dataset import collate_fn
from src.models.audio_encoder import AudioEncoder
from src.models.fusion import Fusion


def _fake_dialogue(dialogue_id, n_utts, token_lens, audio_lens, speaker_global, has_personality):
    g = torch.Generator().manual_seed(dialogue_id)
    audio = [
        torch.randn(audio_lens[j], 80, generator=g) if audio_lens[j] > 0 else torch.empty(0, 80)
        for j in range(n_utts)
    ]
    return {
        "dialogue_id": dialogue_id,
        "utt_ids": list(range(n_utts)),
        "token_ids": [list(range(1, token_lens[j] + 1)) for j in range(n_utts)],
        "speaker_local": [j % 2 for j in range(n_utts)],
        "speaker_global": speaker_global,
        "emotion_id": [j % 7 for j in range(n_utts)],
        "sentiment_id": [0] * n_utts,
        "shift": [-1 if j == 0 else 0 for j in range(n_utts)],
        "has_audio": [length > 0 for length in audio_lens],
        "audio": audio,
        "personality": [[0.5] * 5 if has_personality[j] else [0.0] * 5 for j in range(n_utts)],
        "has_personality": has_personality,
    }


def _fake_batch():
    item1 = _fake_dialogue(
        dialogue_id=0, n_utts=3, token_lens=[3, 2, 1], audio_lens=[10, 5, 0],
        speaker_global=[0, 1, 6], has_personality=[True, True, False],
    )
    item2 = _fake_dialogue(
        dialogue_id=1, n_utts=2, token_lens=[4, 1], audio_lens=[16, 3],
        speaker_global=[2, 3], has_personality=[True, False],
    )
    return collate_fn([item1, item2])


def test_collate_output_matches_audio_encoder_input():
    batch = _fake_batch()
    B, N = batch["utt_mask"].shape
    Fp_expected = batch["audio"].shape[2] // 8

    encoder = AudioEncoder(n_mels=80, channels=(32, 64, 64), hidden=128)
    A, frame_mask = encoder(batch["audio"], batch["audio_mask"], batch["has_audio"], batch["utt_mask"])

    assert A.shape == (B, N, Fp_expected, 256)
    assert frame_mask.shape == (B, N, Fp_expected)
    assert torch.isfinite(A).all()

    # item2 chỉ có 2 câu thật (item1 dài hơn, 3 câu) -> utt_mask[1, 2] = False, câu đệm
    assert not batch["utt_mask"][1, 2]
    assert torch.all(A[1, 2] == 0)  # câu đệm phải bị zero


def test_collate_output_matches_fusion_input_all_modes():
    torch.manual_seed(0)
    batch = _fake_batch()
    B, N = batch["utt_mask"].shape
    d_model = 256

    encoder = AudioEncoder(n_mels=80, hidden=128)
    A, frame_mask = encoder(batch["audio"], batch["audio_mask"], batch["has_audio"], batch["utt_mask"])
    h_t = torch.randn(B, N, d_model)

    for mode in ("gated", "concat"):
        fusion = Fusion(d_model=d_model, num_heads=4, mode=mode)
        x = fusion(A, frame_mask, batch["has_audio"], h_t=h_t)
        assert x.shape == (B, N, d_model)
        assert torch.isfinite(x).all()

    # ablation dòng 2 (audio-only): h_t=None
    fusion = Fusion(d_model=d_model, num_heads=4, mode="gated")
    x = fusion(A, frame_mask, batch["has_audio"], h_t=None)
    assert x.shape == (B, N, d_model)
    assert torch.isfinite(x).all()
