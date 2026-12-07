"""Shape/mask tests for A's modules: text encoder (block 1), focal loss, SECNet row 1."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.losses import focal_loss
from src.models.secnet import SECNet
from src.models.text_encoder import TextEncoder
from src.utils import load_config

VOCAB, EMB = 50, 300


def fake_batch():
    """2 dialogues x 3 slots x 5 words: dialogue 0 has 3 real utterances
    (5 words, 1 word, 3 words); dialogue 1 has 1 real utterance + 2 padded slots."""
    lengths = [[5, 1, 3], [2, 0, 0]]
    B, N, T = 2, 3, 5
    token_mask = torch.zeros(B, N, T, dtype=torch.bool)
    for b in range(B):
        for n in range(N):
            token_mask[b, n, : lengths[b][n]] = True
    tokens = torch.randint(2, VOCAB, (B, N, T)) * token_mask    # padded words -> 0 (<pad>)
    utt_mask = token_mask.any(-1)
    emotion = torch.randint(0, 7, (B, N)).masked_fill(~utt_mask, -100)
    return {"tokens": tokens, "token_mask": token_mask, "utt_mask": utt_mask, "emotion": emotion}


def test_text_encoder_shape_and_masks():
    torch.manual_seed(0)
    enc = TextEncoder(np.random.randn(VOCAB, EMB).astype("float32"))
    batch = fake_batch()
    h, alpha = enc(batch["tokens"], batch["token_mask"], batch["utt_mask"])

    assert h.shape == (2, 3, 256)
    assert alpha.shape == (2, 3, 5)
    utt_mask, token_mask = batch["utt_mask"], batch["token_mask"]
    assert torch.all(h[~utt_mask] == 0)                       # padded utterances -> zero vector
    assert torch.all(alpha[~token_mask] == 0)                 # padded words get no attention
    assert torch.allclose(alpha[utt_mask].sum(-1), torch.ones(int(utt_mask.sum())))
    assert torch.allclose(alpha[0, 1], torch.tensor([1.0, 0, 0, 0, 0]))   # 1-word sentence


def test_text_encoder_backward_and_embedding():
    matrix = np.random.randn(VOCAB, EMB).astype("float32")
    enc = TextEncoder(matrix)
    assert enc.embedding.padding_idx == 0                     # <pad> row is never updated
    assert torch.equal(enc.embedding.weight.data, torch.from_numpy(matrix))   # initialised from GloVe
    batch = fake_batch()
    h, _ = enc(batch["tokens"], batch["token_mask"], batch["utt_mask"])
    h.sum().backward()
    assert enc.embedding.weight.grad.abs().sum() > 0          # embedding is trainable (freeze=False)


def test_focal_gamma0_equals_cross_entropy():
    torch.manual_seed(0)
    logits, target = torch.randn(2, 4, 7), torch.randint(0, 7, (2, 4))
    target[1, 2:] = -100
    ref = F.cross_entropy(logits.reshape(-1, 7), target.reshape(-1), ignore_index=-100)
    assert torch.allclose(focal_loss(logits, target, gamma=0.0), ref, atol=1e-6)


def test_focal_ignores_padding_and_reduces_easy_examples():
    logits = torch.tensor([[[5.0, 0, 0, 0, 0, 0, 0], [0.0, 0, 0, 0, 0, 0, 0]]])
    target = torch.tensor([[0, -100]])
    assert focal_loss(logits, target, gamma=2.0) < focal_loss(logits, target, gamma=0.0)
    logits2 = logits.clone()
    logits2[0, 1] = torch.randn(7) * 10                       # changing a padded slot changes nothing
    assert torch.allclose(focal_loss(logits, target), focal_loss(logits2, target))


def test_secnet_row1_forward_backward():
    cfg = load_config("configs/ablation/01_text_only.yaml")
    model = SECNet(cfg, np.random.randn(VOCAB, EMB).astype("float32"))
    batch = fake_batch()
    out = model(batch)
    assert out["emotion_logits"].shape == (2, 3, 7)
    assert out["shift_logits"] is None
    focal_loss(out["emotion_logits"], batch["emotion"], gamma=0.0).backward()


def test_secnet_rejects_no_modality():
    cfg = load_config("configs/base.yaml")
    cfg["model"]["use_text"] = cfg["model"]["use_audio"] = False
    with pytest.raises(ValueError):
        SECNet(cfg, np.random.randn(VOCAB, EMB).astype("float32"))