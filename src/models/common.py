"""Các hàm xử lý mặt nạ dùng chung trong mọi khối của mạng"""

import torch

def masked_softmax(scores: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    dtype = scores.dtype
    scores = scores.float().masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores, dim=dim)
    probs = torch.nan_to_num(probs, nan = 0.0) #hàng toàn -inf cho NaN -> đổi thành 0
    return probs.to(dtype) #trả về kiểu ban đầu


def gather_real(x: torch.Tensor, mask: torch.Tensor):
    """x: (B, N, *rest), mask: (B, N) bool -> (M, *rest), idx (M,) into the flattened B*N grid."""
    B, N = mask.shape
    idx = mask.reshape(B * N).nonzero(as_tuple=True)[0]
    return x.reshape(B * N, *x.shape[2:])[idx], idx


def scatter_real(x_real: torch.Tensor, idx: torch.Tensor, B: int, N: int) -> torch.Tensor:
    """Inverse of gather_real: (M, *rest) -> (B, N, *rest), zeros elsewhere."""
    out = x_real.new_zeros(B * N, *x_real.shape[1:])
    out[idx] = x_real
    return out.reshape(B, N, *x_real.shape[1:])
