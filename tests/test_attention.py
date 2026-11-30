"""Kiểm thử masked_softmax và MultiHeadAttention"""

import pytest
import torch
import torch.nn as nn
from src.models.attention import MultiHeadAttention
from src.models.common import masked_softmax

D_MODEL, HEADS = 256, 4

@pytest.fixture
def mha():
    torch.manual_seed(0)
    return MultiHeadAttention(D_MODEL, HEADS, dropout=0.0).eval()

def test_masked_softmax_ignores_masked_positions():
    # vị trí bị che có xác suất 0, tổng xác suất vẫn bằng 1
    scores = torch.tensor([[1.0, 2.0, 3.0]])
    mask = torch.tensor([[True, True, False]])
    probs = masked_softmax(scores, mask)
    assert probs[0, 2] == 0
    assert torch.allclose(probs.sum(-1), torch.ones(1))

def test_masked_softmax_fully_masked_row_is_zero_not_nan():
    # hàng bị che toàn bộ (vd. câu không có âm thanh) phải ra 0, không ra NaN
    scores = torch.randn(2, 4)
    mask = torch.tensor([[True, True, False, False], [False, False, False, False]])
    probs = masked_softmax(scores, mask)
    assert not torch.isnan(probs).any()
    assert torch.all(probs[1] == 0)

def test_output_shapes(mha):
    # query và key dài khác nhau để không nhầm Lq với Lk
    q, kv = torch.randn(2, 5, D_MODEL), torch.randn(2, 7, D_MODEL)
    out, w = mha(q, kv, kv)
    assert out.shape == (2, 5, D_MODEL)
    assert w.shape == (2, HEADS, 5, 7)

def test_masked_keys_get_zero_weight(mha):
    kv = torch.randn(2, 6, D_MODEL)
    key_mask = torch.tensor([[True] * 6, [True] * 3 + [False] * 3])  # B×Lk
    _, w = mha(kv, kv, kv, mask=key_mask[:, None, None, :])  # -> B×1×1×Lk
    assert torch.all(w[1, :, :, 3:] == 0)
    assert torch.allclose(w.sum(-1), torch.ones(2, HEADS, 6))

def test_padded_keys_do_not_change_output(mha):
    # đổi giá trị ở vị trí đệm thì output phải giữ nguyên
    q = torch.randn(1, 2, D_MODEL)
    kv = torch.randn(1, 5, D_MODEL)
    mask = torch.tensor([True, True, True, False, False])[None, None, None, :]
    out1, _ = mha(q, kv, kv, mask=mask)
    kv2 = kv.clone()
    kv2[:, 3:] = torch.randn(1, 2, D_MODEL) * 100  # chỉ đổi các vị trí đệm
    out2, _ = mha(q, kv2, kv2, mask=mask)
    assert torch.allclose(out1, out2, atol=1e-5)

def test_causal_mask_blocks_future(mha):
    x = torch.randn(1, 5, D_MODEL)
    causal = torch.tril(torch.ones(5, 5, dtype=torch.bool))  # Lq×Lk, broadcast cho mọi B, H
    out1, _ = mha(x, x, x, mask=causal)
    x2 = x.clone()
    x2[:, 3] = torch.randn(D_MODEL)  # đổi câu thứ 3
    out2, _ = mha(x2, x2, x2, mask=causal)
    assert torch.allclose(out1[:, :3], out2[:, :3], atol=1e-5)  # câu 0..2 không đổi
    assert not torch.allclose(out1[:, 3], out2[:, 3])  # câu 3 phải đổi

def test_fully_masked_row_no_nan_forward_and_backward():
    # mô phỏng câu không có âm thanh: cả forward lẫn backward đều không ra NaN
    torch.manual_seed(0)
    mha = MultiHeadAttention(D_MODEL, HEADS)
    q = torch.randn(2, 1, D_MODEL, requires_grad=True)
    kv = torch.randn(2, 4, D_MODEL)
    mask = torch.tensor([[True, True, False, False], [False] * 4])[:, None, None, :]
    out, w = mha(q, kv, kv, mask=mask)
    assert not torch.isnan(out).any() and not torch.isnan(w).any()
    out.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in mha.parameters() if p.grad is not None)
    assert torch.isfinite(q.grad).all()

def test_zero_bias_equals_no_bias(mha):
    # bias khởi tạo 0 phải cho kết quả giống hệt Transformer thường
    x = torch.randn(2, 4, D_MODEL)
    out1, _ = mha(x, x, x)
    out2, _ = mha(x, x, x, attn_bias=torch.zeros(1, HEADS, 4, 4))
    assert torch.allclose(out1, out2, atol=1e-6)

def test_bias_shifts_attention(mha):
    x = torch.randn(1, 3, D_MODEL)
    bias = torch.zeros(1, HEADS, 3, 3)
    bias[..., 0] = -1e4  # bias rất âm ở khóa 0 -> gần như không nhìn khóa 0
    _, w = mha(x, x, x, attn_bias=bias)
    assert torch.all(w[..., 0] < 1e-3)

def test_query_length_one_like_fusion(mha):
    # mô phỏng cách khối 3 (fusion) gọi: 1 vector văn bản hỏi chuỗi khung âm thanh
    h_t = torch.randn(3, 1, D_MODEL)
    frames = torch.randn(3, 10, D_MODEL)
    frame_mask = torch.arange(10)[None, :] < torch.tensor([[10], [4], [1]])  # B×F', tạo từ độ dài
    out, w = mha(h_t, frames, frames, mask=frame_mask[:, None, None, :])
    assert out.shape == (3, 1, D_MODEL)
    assert torch.all(w[2, :, :, 1:] == 0)

def test_does_not_use_builtin_attention(mha):
    # chứng minh không dùng nn.MultiheadAttention (yêu cầu của giảng viên)
    assert not any(isinstance(m, nn.MultiheadAttention) for m in mha.modules())

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_runs_under_amp():
    # chạy dưới float16 (AMP) trên GPU không ra NaN/inf
    mha = MultiHeadAttention(D_MODEL, HEADS).cuda()
    x = torch.randn(2, 6, D_MODEL, device="cuda")
    mask = torch.tril(torch.ones(6, 6, dtype=torch.bool, device="cuda"))
    bias = torch.zeros(1, HEADS, 6, 6, device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        out, w = mha(x, x, x, mask=mask, attn_bias=bias)
    assert torch.isfinite(out).all() and torch.isfinite(w).all()