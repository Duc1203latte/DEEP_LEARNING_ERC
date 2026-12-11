"""B2: precomputed utterance vectors (fine-tuned RoBERTa) as block 1 input."""
import numpy as np
import torch

from src.dataset import collate_fn, reduce_text_feature
from src.models.text_encoder import FeatureTextEncoder
from src.models.secnet import SECNet
from src.utils import load_config

D = 768


def dialogue(n, audio_lens, seed):
    g = torch.Generator().manual_seed(seed)
    speakers = [j % 2 for j in range(n)]
    return {
        "dialogue_id": seed, "utt_ids": list(range(n)),
        "token_ids": [[2, 3, 4]] * n, "speaker_local": speakers, "speaker_global": [0, 6] * (n // 2) + [0] * (n % 2),
        "emotion_id": torch.randint(0, 7, (n,), generator=g).tolist(), "sentiment_id": [0] * n,
        "shift": [-1, -1] + [1] * (n - 2),
        "has_audio": [k > 0 for k in audio_lens], "audio": [torch.randn(k, 80, generator=g) for k in audio_lens],
        "personality": [[0.5] * 5] * n, "has_personality": [False] * n,
        "text_feat": [torch.randn(D, generator=g).half() for _ in range(n)],
    }


def batch():
    return collate_fn([dialogue(4, [16, 0, 9, 30], seed=1), dialogue(2, [12, 20], seed=2)])


def test_reduce_text_feature():
    v = torch.arange(10.0).reshape(5, 2)
    assert torch.equal(reduce_text_feature(v, "mean"), torch.tensor([4.0, 5.0]))
    assert torch.equal(reduce_text_feature(v, 3), torch.tensor([6.0, 7.0]))
    assert torch.equal(reduce_text_feature(torch.ones(2), "mean"), torch.ones(2))     # train: out-of-fold, kept


def test_collate_text_feat():
    b = batch()
    assert b["text_feat"].shape == (2, 4, D) and b["text_feat"].dtype == torch.float32
    assert (b["text_feat"][1, 2:] == 0).all()                                          # padded utterances
    assert (b["text_feat"][0].abs().sum(-1) > 0).all()


def test_feature_text_encoder_masks_padding():
    enc = FeatureTextEncoder(D, 256, 0.1).eval()
    b = batch()
    h = enc(b["text_feat"], b["utt_mask"])
    assert h.shape == (2, 4, 256)
    assert (h[1, 2:] == 0).all() and torch.isfinite(h).all()


def test_secnet_with_text_features():
    torch.manual_seed(0)
    cfg = load_config("configs/secnet_roberta.yaml")
    model = SECNet(cfg, np.random.randn(10, 300).astype("float32"))
    assert not hasattr(model.text_encoder, "embedding")                                # no GloVe/BiGRU in B2 block 1
    b = batch()
    out = model(b)
    assert out["emotion_logits"].shape == (2, 4, 7) and torch.isfinite(out["emotion_logits"]).all()
    out["emotion_logits"][b["utt_mask"]].sum().backward()
    assert model.text_encoder.proj.weight.grad.abs().sum() > 0


def test_ensemble_scores_average_fold_vectors():
    from src.evaluate import emotion_scores
    torch.manual_seed(0)
    cfg = load_config("configs/secnet_roberta.yaml")
    model = SECNet(cfg, np.random.randn(10, 300).astype("float32")).eval()
    b = batch()
    folds = torch.stack([b["text_feat"] + k for k in range(5)], dim=2)          # (B, N, 5, D)
    with torch.no_grad():
        probs = emotion_scores(model, {**b, "text_feat": folds})
        manual = torch.stack([model({**b, "text_feat": folds[:, :, k]})["emotion_logits"].softmax(-1)
                              for k in range(5)]).mean(0)
    assert probs.shape == (2, 4, 7) and torch.allclose(probs, manual, atol=1e-6)
    assert reduce_text_feature(torch.ones(5, 3), "ensemble").shape == (5, 3)
