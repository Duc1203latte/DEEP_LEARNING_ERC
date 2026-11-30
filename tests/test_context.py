"""Kiểm thử khối 5: ContextTransformer tự viết (mặt nạ nhân quả, mặt nạ đệm, bias)."""

import pytest
import torch
import torch.nn as nn

from src.models.context import ContextTransformer

D_MODEL, HEADS, LAYERS = 256, 4, 2

@pytest.fixture
def batch():
    # hội thoại 0: hội thoại 139 của train (6 câu); hội thoại 1: 3 câu thật + 3 câu đệm
    torch.manual_seed(0)
    x = torch.randn(2, 6, D_MODEL)
    speaker = torch.tensor([[0, 1, 0, 2, 3, 2], [0, 1, 0, 0, 0, 0]])
    utt_mask = torch.tensor([[True] * 6, [True] * 3 + [False] * 3])
    return x, speaker, utt_mask

@pytest.fixture
def model():
    torch.manual_seed(0)
    return ContextTransformer(D_MODEL, LAYERS, HEADS, 512, 0.1, 10, use_bias=True).eval()

def test_output_shape_and_padding_zero(model, batch):
    c, attns = model(*batch)
    assert c.shape == (2, 6, D_MODEL)
    assert attns is None
    assert torch.all(c[1, 3:] == 0)  # câu đệm về 0

def test_causal_future_does_not_change_past(model, batch):
    x, speaker, utt_mask = batch
    c1, _ = model(x, speaker, utt_mask)
    x2 = x.clone()
    x2[0, 3] = torch.randn(D_MODEL)  # đổi câu 3 của hội thoại 0
    c2, _ = model(x2, speaker, utt_mask)
    assert torch.allclose(c1[0, :3], c2[0, :3], atol=1e-5)  # câu 0..2 không đổi
    assert not torch.allclose(c1[0, 3], c2[0, 3])

def test_padding_does_not_change_real_utterances(model, batch):
    x, speaker, utt_mask = batch
    c1, _ = model(x, speaker, utt_mask)
    x2, spk2 = x.clone(), speaker.clone()
    x2[1, 3:] = torch.randn(3, D_MODEL) * 100  # đổi nội dung câu đệm
    spk2[1, 3:] = 7  # đổi cả mã người nói của câu đệm
    c2, _ = model(x2, spk2, utt_mask)
    assert torch.allclose(c1[1, :3], c2[1, :3], atol=1e-5)

def test_no_nan_forward_backward_and_bias_gets_grad(batch):
    torch.manual_seed(0)
    model = ContextTransformer(D_MODEL, LAYERS, HEADS, use_bias=True)
    c, _ = model(*batch)
    assert torch.isfinite(c).all()
    c.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    for layer in model.layers:
        assert layer.b_spk.grad is not None and layer.b_spk.grad.abs().sum() > 0
        assert layer.b_dist.grad is not None and layer.b_dist.grad.abs().sum() > 0

def test_zero_bias_equals_model_without_bias(model, batch):
    # bias khởi tạo 0 -> giống hệt bản use_bias = False có cùng trọng số
    plain = ContextTransformer(D_MODEL, LAYERS, HEADS, 512, 0.1, 10, use_bias=False).eval()
    missing, unexpected = plain.load_state_dict(model.state_dict(), strict=False)
    assert not missing and all("b_spk" in k or "b_dist" in k for k in unexpected)
    c1, _ = model(*batch)
    c2, _ = plain(*batch)
    assert torch.allclose(c1, c2, atol=1e-6)

def test_bias_changes_output_after_update(model, batch):
    c1, _ = model(*batch)
    model.layers[0].b_spk.data[:, 1] = 3.0  # tăng mạnh bias "cùng người nói"
    c2, _ = model(*batch)
    assert not torch.allclose(c1, c2)

def test_each_layer_has_its_own_bias():
    model = ContextTransformer(D_MODEL, LAYERS, HEADS, max_dist=10, use_bias=True)
    n_bias = sum(p.numel() for n, p in model.named_parameters() if "b_spk" in n or "b_dist" in n)
    assert n_bias == LAYERS * HEADS * (2 + 11)  # 104
    assert model.layers[0].b_spk is not model.layers[1].b_spk

def test_build_inputs_same_speaker_and_distance(model):
    speaker = torch.tensor([[0, 1, 0, 2, 3, 2]])
    utt_mask = torch.ones(1, 6, dtype=torch.bool)
    mask, same, dist = model.build_inputs(speaker, utt_mask)
    assert same[0, 2, 0] and same[0, 5, 3]  # Phoebe-Phoebe, Monica-Monica
    assert not same[0, 1, 0]
    assert dist[5, 3] == 2 and dist[5, 5] == 0
    assert not mask[0, 0, 2, 3] and mask[0, 0, 3, 2]  # nhân quả

    long_spk = torch.zeros(1, 15, dtype=torch.long)
    _, _, d = model.build_inputs(long_spk, torch.ones(1, 15, dtype=torch.bool))
    assert d[14, 0] == 10 and d[14, 4] == 10 and d[14, 5] == 9  # chặn ở K = 10

def test_return_attn_is_causal(model, batch):
    _, attns = model(*batch, return_attn=True)
    assert len(attns) == LAYERS
    for w in attns:
        assert w.shape == (2, HEADS, 6, 6)
        upper = torch.triu(torch.ones(6, 6, dtype=torch.bool), diagonal=1)
        assert torch.all(w[..., upper] == 0)  # không nhìn câu tương lai
        assert torch.all(w[1, :, :, 3:] == 0)  # không nhìn câu đệm

def test_does_not_use_builtin_transformer(model):
    banned = (nn.MultiheadAttention, nn.TransformerEncoder, nn.TransformerEncoderLayer)
    assert not any(isinstance(m, banned) for m in model.modules())

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_runs_under_amp(batch):
    model = ContextTransformer(D_MODEL, LAYERS, HEADS).cuda()
    x, speaker, utt_mask = (t.cuda() for t in batch)
    with torch.autocast("cuda", dtype=torch.float16):
        c, _ = model(x, speaker, utt_mask)
    assert torch.isfinite(c).all()
    c.float().sum().backward()
