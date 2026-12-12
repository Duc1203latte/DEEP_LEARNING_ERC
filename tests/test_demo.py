"""Demo: shared preprocessing (= training data), sliding window, emotion model on fake utterances, Tuan's segmentation."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from demo.pipeline import EMOTIONS, EmotionModel, windows
from demo.preprocess_video import align_words, merge_words
from src.models.secnet import SECNet
from src.preprocess import clean_text, logmel, normalize_logmel, token_ids, tokenize
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "meld_processed"
AUDIO_CFG = {"SAMPLE_RATE": 16000, "N_MELS": 80, "N_FFT": 512, "WIN_LENGTH": 400, "HOP_LENGTH": 160, "MAX_TOKENS": 50,
             "CENTER": True, "PAD_MODE": "constant", "WINDOW": "hann", "POWER": 2.0, "MEL_HTK": False,
             "MEL_NORM": "slaney", "FMIN": 0.0, "FMAX": 8000.0, "EPS": 1e-10}


# ---------- shared preprocessing ----------

def test_tokenize_contractions_and_punctuation():
    assert tokenize("I don't know, he's HERE!") == ["i", "do", "n't", "know", ",", "he", "'s", "here", "!"]
    assert tokenize("We'll see...") == ["we", "'ll", "see", "..."]
    assert clean_text("  It’s   “fine”… ") == "It's \"fine\"..."


def test_token_ids_truncate_then_unknown():
    vocab = {"<pad>": 0, "<unk>": 1, "hi": 2}
    assert token_ids("hi zzz hi", vocab) == [2, 1, 2]
    assert token_ids("hi " * 60, vocab, max_tokens=50) == [2] * 50
    assert token_ids("", vocab) == []


@pytest.mark.skipif(not (DATA / "dev_utterances.csv").exists(), reason="needs the full data/meld_processed")
def test_text_preprocessing_reproduces_training_data():
    import pandas as pd

    vocab = json.loads((DATA / "vocab.json").read_text(encoding="utf-8"))
    df = pd.read_csv(DATA / "dev_utterances.csv")
    for original, clean, ids in zip(df.text_original, df.text_clean, df.token_ids):
        assert clean_text(original) == clean
        assert token_ids(original, vocab) == json.loads(ids)


def test_logmel_shape_and_normalisation():
    sr = 16000
    signal = np.random.default_rng(0).normal(0, 0.1, sr).astype(np.float32)      # 1 s
    feats = logmel(signal, sr, AUDIO_CFG)
    assert feats.shape == (1 + sr // 160, 80) and feats.dtype == np.float32     # center=True adds one frame
    x = normalize_logmel(feats, feats.mean(0), feats.std(0))
    assert x.dtype == torch.float16 and abs(float(x.float().mean())) < 1e-2
    with pytest.raises(ValueError):
        logmel(signal, 8000, AUDIO_CFG)


# ---------- sliding window ----------

@pytest.mark.parametrize("n", [0, 1, 24, 25, 50, 61])
def test_windows_predict_each_utterance_once(n):
    spans = windows(n, 24, 12)
    predicted = [i for _, p0, end in spans for i in range(p0, end)]
    assert predicted == list(range(n))
    for c0, p0, end in spans:
        assert c0 <= p0 < end and end - c0 <= 24
        assert p0 - c0 == min(p0, 12) or n <= 24     # 12 earlier utterances of context once available


# ---------- emotion model on fake utterances ----------

@pytest.fixture()
def tiny_model(tmp_path):
    """GloVe SECNet with random weights + a minimal data root, saved like src.train saves best.pt."""
    torch.manual_seed(0)
    vocab = {"<pad>": 0, "<unk>": 1, "oh": 2, "my": 3, "god": 4, "no": 5}
    (tmp_path / "vocab.json").write_text(json.dumps(vocab))
    np.save(tmp_path / "embedding_matrix.npy", np.random.default_rng(0).normal(size=(len(vocab), 300)).astype(np.float32))
    meta = {"CONFIG": AUDIO_CFG, "audio_train_statistics": {"mean": [-8.0] * 80, "std": [2.0] * 80}}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    cfg = load_config(ROOT / "configs" / "base.yaml")
    cfg["data"]["root"] = str(tmp_path)
    model = SECNet(cfg, np.load(tmp_path / "embedding_matrix.npy"))
    torch.save({"model": model.state_dict(), "config": cfg, "epoch": 1}, tmp_path / "best.pt")
    return tmp_path


def fake_utterances(n):
    rng = np.random.default_rng(1)
    texts = ["Oh my God!", "No.", "oh no no", "My God, my God."]
    return [{"text": texts[i % 4], "speaker": f"SPEAKER_0{i % 3}",
             "audio": rng.normal(0, 0.05, int(16000 * (0.3 + 0.1 * (i % 5)))).astype(np.float32) if i != 4 else None}
            for i in range(n)]


def test_emotion_model_outputs(tiny_model):
    m = EmotionModel(tiny_model / "best.pt", device="cpu")
    out = m.predict(fake_utterances(6))
    assert len(out) == 6
    for o in out:
        assert o["emotion"] in EMOTIONS and abs(sum(o["probs"].values()) - 1) < 1e-4
        assert o["confidence"] == max(o["probs"].values())
    assert out[4]["has_audio"] is False and out[4]["n_frames"] == 0        # audio None -> has_audio False
    assert out[0]["shift_prob"] is None and out[3]["shift_prob"] is not None  # first turn of a speaker: no shift
    assert m.predict([]) == []


def test_sliding_window_matches_full_pass_where_context_is_identical(tiny_model):
    """Block 5 is causal: utterances predicted from a window that starts at 0 must equal one full pass."""
    utts = fake_utterances(30)
    full = EmotionModel(tiny_model / "best.pt", device="cpu", window=100, stride=100).predict(utts)
    win = EmotionModel(tiny_model / "best.pt", device="cpu", window=24, stride=12).predict(utts)
    for i in range(24):      # windows (0,0,12) and (0,12,24) start at 0
        assert np.allclose(list(full[i]["probs"].values()), list(win[i]["probs"].values()), atol=1e-5)
    assert all(win[i]["window"] == 2 for i in range(24, 30))


# ---------- Tuan's step 4 (word alignment and utterance merging) ----------

def test_alignment_overlap_gap_and_blank():
    words = [{"start": 0, "end": 1, "text": " Hello"}, {"start": 2, "end": 3, "text": "world!"}, {"start": 4, "end": 5, "text": " "}]
    turns = [{"start": 0, "end": 1, "speaker": "A"}, {"start": 0.5, "end": 1.5, "speaker": "B"}]
    aligned = align_words(words, turns)
    assert len(aligned) == 2 and aligned[0]["speaker"] == "A" and aligned[0]["ambiguous_speaker"]
    assert aligned[1]["speaker"] == "UNKNOWN" and aligned[1]["unassigned_speaker"]


def test_merge_preserves_every_word_and_duration_limit():
    words = [{"start": i, "end": i + 0.8, "text": str(i), "speaker": "A" if i < 12 else "B",
              "ambiguous_speaker": False, "unassigned_speaker": False} for i in range(20)]
    merged = merge_words(words, 9.99, 0.7, 1.5)
    assert " ".join(s["text"] for s in merged).split() == [str(i) for i in range(20)]
    assert all(s["end"] - s["start"] <= 9.99 for s in merged)
    assert merged[-1]["speaker"] == "B"


def test_short_same_speaker_sentences_merge():
    words = [{"start": 0, "end": 0.4, "text": "Hi!", "speaker": "A", "ambiguous_speaker": False, "unassigned_speaker": False},
             {"start": 0.5, "end": 1.1, "text": "Hello.", "speaker": "A", "ambiguous_speaker": False, "unassigned_speaker": False}]
    assert len(merge_words(words, 10, 0.7, 1.5)) == 1
