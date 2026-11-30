"""Kiểm thử khối 4 (SpeakerEmbedding) và khối 4b (PersonalityEncoder)."""

import pytest
import torch
from src.models.speaker import PersonalityEncoder, SpeakerEmbedding

D_MODEL = 256

def test_speaker_embedding_shape_and_same_speaker_same_vector():
    emb = SpeakerEmbedding(10, D_MODEL)
    speaker = torch.tensor([[0, 1, 0, 2, 3, 2]])  # hội thoại 139 của train
    out = emb(speaker)
    assert out.shape == (1, 6, D_MODEL)
    assert torch.equal(out[0, 0], out[0, 2])  # cùng Phoebe -> cùng vector
    assert not torch.equal(out[0, 0], out[0, 1])  # người khác -> vector khác

def test_speaker_embedding_clamps_out_of_range():
    emb = SpeakerEmbedding(10, D_MODEL)
    out = emb(torch.tensor([[-1, 9, 12]]))  # -1 (câu đệm) và 12 (quá giới hạn) không được lỗi
    assert torch.equal(out[0, 1], out[0, 2])  # 12 bị chặn về 9

@pytest.fixture
def batch():
    # 2 hội thoại x 3 câu
    personality = torch.rand(2, 3, 5)
    personality[0, 1] = float("nan")  # câu không có tính cách có thể chứa rác/NaN
    speaker_global = torch.tensor([[5, 6, 2], [0, 1, 6]])  # Phoebe, khác, Monica / Rachel, Ross, khác
    has_personality = torch.tensor([[True, False, True], [True, True, False]])
    return personality, speaker_global, has_personality

def test_big5_shape_and_unknown_rows(batch):
    torch.manual_seed(0)
    enc = PersonalityEncoder("big5", d_model=D_MODEL)
    unk = torch.randn(D_MODEL)
    enc.e_unknown.data.copy_(unk)  # đặt e_unknown khác 0 để dễ kiểm tra
    e_p = enc(*batch)
    assert e_p.shape == (2, 3, D_MODEL)
    assert torch.equal(e_p[0, 1], unk)  # câu không có tính cách -> e_unknown
    assert torch.equal(e_p[1, 2], unk)
    assert not torch.equal(e_p[0, 0], unk)

def test_big5_nan_in_unknown_rows_does_not_leak(batch):
    enc = PersonalityEncoder("big5", d_model=D_MODEL)
    e_p = enc(*batch)
    assert torch.isfinite(e_p).all()
    e_p.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in enc.parameters())

def test_onehot_other_speaker_is_unknown(batch):
    personality, speaker_global, _ = batch
    enc = PersonalityEncoder("onehot", d_model=D_MODEL)
    enc.e_unknown.data.normal_()
    has_all = torch.ones(2, 3, dtype=torch.bool)  # kể cả khi cờ = True
    e_p = enc(personality, speaker_global, has_all)
    assert torch.equal(e_p[0, 1], enc.e_unknown.data)  # speaker_global = 6 -> e_unknown
    assert not torch.equal(e_p[0, 0], e_p[0, 2])  # Phoebe khác Monica

def test_personality_dropout_flag_gives_unknown(batch):
    # secnet tắt cờ has_personality khi dropout -> phải ra e_unknown
    personality, speaker_global, _ = batch
    enc = PersonalityEncoder("big5", d_model=D_MODEL)
    e_p = enc(personality, speaker_global, torch.zeros(2, 3, dtype=torch.bool))
    assert torch.equal(e_p, enc.e_unknown.data.expand(2, 3, D_MODEL))

def test_invalid_mode_raises():
    with pytest.raises(ValueError):
        PersonalityEncoder("abc")
