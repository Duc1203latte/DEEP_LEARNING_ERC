"""Các hàm xử lý mặt nạ dùng chung trong mọi khối của mạng"""

import torch

def masked_softmax(scores: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    dtype = scores.dtype
    scores = scores.float().masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores, dim=dim)
    probs = torch.nan_to_num(probs, nan = 0.0) #hàng toàn -inf cho NaN -> đổi thành 0
    return probs.to(dtype) #trả về kiểu ban đầu
