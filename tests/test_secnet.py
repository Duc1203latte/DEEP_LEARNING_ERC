"""Week-2 tests: full SECNet for every ablation config, shift head (6b), shift loss, train-time input dropout.

Batches come from the real collate_fn so the model sees exactly the keys and padding of training.
"""
import copy
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from src.dataset import collate_fn
from src.losses import compute_loss, shift_loss
from src.models.heads import ShiftHead
from src.models.secnet import SECNet
from src.utils import load_config

VOCAB, EMB = 50, 300
CONFIGS = sorted(Path("configs/ablation").glob("*.yaml"))


def dialogue(did, speakers, speaker_global, token_lens, audio_lens, seed=0):
    """One raw dialogue in the format of {split}_dialogues.pkl + MELDDataset.__getitem__."""
    g = torch.Generator().manual_seed(seed)
    n = len(speakers)
    emotion = torch.randint(0, 7, (n,), generator=g).tolist()
    shift, last = [], {}
    for j, s in enumerate(speakers):                       # same rule as the data: -1 on a speaker's first turn
        shift.append(-1 if s not in last else int(emotion[j] != emotion[last[s]]))
        last[s] = j
    known = [gid < 6 for gid in speaker_global]
    return {
        "dialogue_id": did, "utt_ids": list(range(n)),
        "token_ids": [torch.randint(2, VOCAB, (k,), generator=g).tolist() for k in token_lens],
        "speaker_local": speakers, "speaker_global": speaker_global,
        "emotion_id": emotion, "sentiment_id": [0] * n, "shift": shift,
        "has_audio": [k > 0 for k in audio_lens],
        "audio": [torch.randn(k, 80, generator=g) for k in audio_lens],
        "personality": [torch.rand(5, generator=g).tolist() if k else [0.0] * 5 for k in known],
        "has_personality": known,
    }


def items():
    """Dialogue 0: 5 turns, one without audio, one speaker outside the 6 main characters.
    Dialogue 1: 2 turns -> 3 padded slots."""
    return [
        dialogue(0, [0, 1, 0, 2, 1], [0, 3, 0, 6, 3], [4, 1, 6, 3, 2], [21, 7, 0, 40, 13], seed=1),
        dialogue(1, [0, 1], [5, 6], [3, 5], [16, 30], seed=2),
    ]


def build(cfg_path, **model_overrides):
    torch.manual_seed(0)
    cfg = load_config(cfg_path)
    cfg["model"].update(model_overrides)
    return SECNet(cfg, np.random.randn(VOCAB, EMB).astype("float32")), cfg


@pytest.mark.parametrize("cfg_path", CONFIGS, ids=lambda p: p.stem)
def test_every_ablation_config_trains(cfg_path):
    model, cfg = build(cfg_path)
    m = cfg["model"]
    assert hasattr(model, "text_encoder") == m["use_text"]
    assert hasattr(model, "audio_encoder") == m["use_audio"]
    assert hasattr(model, "context") == m["use_context"]
    assert hasattr(model, "personality") == m["use_personality"]
    assert hasattr(model, "shift_head") == m["use_shift"]

    batch = collate_fn(items())
    model.train()
    out = model(batch)
    B, N = batch["utt_mask"].shape
    assert out["emotion_logits"].shape == (B, N, 7)
    assert (out["shift_logits"] is not None) == m["use_shift"]
    if m["use_shift"]:
        assert out["shift_logits"].shape == (B, N)

    alpha = torch.rand(7) + 0.5 if cfg["loss"]["use_class_weights"] else None
    loss = compute_loss(out, batch, cfg["loss"], alpha)
    loss.backward()
    assert torch.isfinite(loss)
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert model.emotion_head.net[0].weight.grad.abs().sum() > 0


def test_shift_head_gathers_previous_turn_of_same_speaker():
    d = 4
    head = ShiftHead(d_model=d)
    head.net = nn.Identity()                       # expose the 4d input features
    c = torch.arange(5.0).view(1, 5, 1).expand(1, 5, d)  # c[n] = n
    prev_idx = torch.tensor([[-1, -1, 0, -1, 1]])
    e_p = torch.full((1, 5, d), 7.0)
    feats = head(c, prev_idx, e_p)                 # (1, 5, 4d)
    assert feats[0, :, d].tolist() == [0, 0, 0, 0, 1]          # c_prev (prev -1 -> slot 0, ignored by loss)
    assert feats[0, 4, 2 * d].item() == 3                       # |c_4 - c_1|
    assert torch.all(feats[..., 3 * d:] == 7)                   # e_p passed through


def test_shift_loss_ignores_unknown_and_matches_bce():
    logits = torch.tensor([[2.0, -1.0, 0.5, 3.0]])
    target = torch.tensor([[1, 0, -1, -1]])
    ref = F.binary_cross_entropy_with_logits(logits[0, :2], target[0, :2].float())
    assert torch.allclose(shift_loss(logits, target), ref)
    logits2 = logits.clone()
    logits2[0, 2:] = -50.0
    assert torch.allclose(shift_loss(logits2, target), ref)


def test_compute_loss_adds_weighted_shift_term():
    model, cfg = build("configs/base.yaml")
    batch = collate_fn(items())
    model.eval()
    out = model(batch)
    total = compute_loss(out, batch, cfg["loss"], None)
    no_shift = compute_loss({**out, "shift_logits": None}, batch, cfg["loss"], None)
    expected = cfg["loss"]["shift_weight"] * shift_loss(out["shift_logits"], batch["shift"])
    assert torch.allclose(total - no_shift, expected, atol=1e-6)


@pytest.mark.parametrize("cfg_path", ["configs/base.yaml", "configs/ablation/09_personality_big5.yaml"])
def test_output_is_causal_and_independent_of_other_dialogues(cfg_path):
    model, _ = build(cfg_path)
    model.eval()
    with torch.no_grad():
        full = model(collate_fn(items()))
        alone = model(collate_fn(items()[:1]))           # dialogue 0 without the second dialogue
        changed = items()
        changed[0]["token_ids"][4] = [7, 8, 9]            # change only the last turn of dialogue 0
        later = model(collate_fn(changed))
    n0 = 5
    assert torch.allclose(full["emotion_logits"][0, :n0], alone["emotion_logits"][0, :n0], atol=1e-5)
    assert torch.allclose(full["emotion_logits"][0, :4], later["emotion_logits"][0, :4], atol=1e-5)
    assert not torch.allclose(full["emotion_logits"][0, 4], later["emotion_logits"][0, 4])


def test_input_dropout_only_in_training():
    batch = collate_fn(items())
    model, _ = build("configs/ablation/09_personality_big5.yaml", audio_dropout=1.0, personality_dropout=1.0)
    off = copy.deepcopy(batch)
    off["has_audio"] = torch.zeros_like(off["has_audio"])
    off["has_personality"] = torch.zeros_like(off["has_personality"])

    for mod in model.modules():                         # keep train-mode code paths, remove other randomness
        if isinstance(mod, nn.Dropout):
            mod.p = 0.0
    model.train()
    with torch.no_grad():
        dropped = model(batch)["emotion_logits"]
        manual = model(off)["emotion_logits"]
    assert torch.allclose(dropped, manual, atol=1e-5)    # p = 1 drops every utterance's audio and personality

    model.eval()
    with torch.no_grad():
        kept = model(batch)["emotion_logits"]
        manual = model(off)["emotion_logits"]
    assert not torch.allclose(kept, manual)              # no input dropout at eval time


def test_drop_personality_only_matters_with_personality():
    batch = collate_fn(items())
    off = copy.deepcopy(batch)
    off["has_personality"] = torch.zeros_like(off["has_personality"])
    for cfg_path, should_change in (("configs/base.yaml", False), ("configs/ablation/09_personality_big5.yaml", True)):
        model, _ = build(cfg_path)
        model.eval()
        with torch.no_grad():
            same = torch.allclose(model(batch)["emotion_logits"], model(off)["emotion_logits"])
        assert same != should_change
