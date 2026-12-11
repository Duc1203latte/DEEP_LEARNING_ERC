"""Shared preprocessing: the exact text and audio transforms used to build data/meld_processed.

Copied from the data-preparation package (MELD_SECNet/src/meld_preprocess/text.py and audio.py in the Drive
delivery) so that the demo turns new speech into the same inputs the network was trained on:

  clean_text(s) -> str                       ftfy fix, NFC, curly quotes -> straight, collapse spaces (= text_clean)
  tokenize(s) -> list[str]                   lowercase; punctuation kept; 's 're 've 'll 'd 'm n't split off
  token_ids(s, vocab, max_tokens) -> list    tokens[:max_tokens] -> vocab ids, unknown -> <unk> = 1
  logmel(signal, sr, cfg) -> (F, 80) float32 librosa mel power 2, natural log(max(S, EPS)), frames x mels
  normalize_logmel(feats, mean, std) -> (F, 80) float16 tensor, train-split mean/std from meta.json

cfg is meta.json["CONFIG"] (SAMPLE_RATE, N_FFT, HOP_LENGTH, ...). Nothing here is fitted on the demo input.
"""
import re
import unicodedata

import numpy as np
import torch

TOKEN_PATTERN = re.compile(
    r"(?:[^\W\d_]+\.){2,}|\d+(?:[.,]\d+)*|[^\W_]+(?:'[^\W_]+)*|\.{3}|[^\w\s]|_", re.UNICODE
)
_SUFFIX = re.compile(r"('s|'re|'ve|'ll|'d|'m)$")
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "…": "..."})


def clean_text(value: str) -> str:
    import ftfy   # imported here so that importing this module stays light

    value = ftfy.fix_text(value.replace("\xc2’", "'").replace("\xe2€™", "'"))
    value = unicodedata.normalize("NFC", value)
    value = value.translate(_QUOTES)
    return " ".join(value.split())


def tokenize(text: str) -> list[str]:
    """Lowercase, preserve punctuation/Unicode; Treebank-like GloVe contractions."""
    result = []
    for token in TOKEN_PATTERN.findall(clean_text(text).lower()):
        suffixes = []
        while (suffix := _SUFFIX.search(token)) and suffix.start() > 0:
            suffixes.insert(0, suffix.group())
            token = token[: suffix.start()]
        if token.endswith("n't") and len(token) > 3:
            result.extend([token[:-3], "n't"])
        else:
            result.append(token)
        result.extend(suffixes)
    return result


def token_ids(text: str, vocab: dict, max_tokens: int = 50) -> list[int]:
    """Training truncates to MAX_TOKENS before the vocabulary lookup; unknown words map to <unk> (1)."""
    unk = vocab["<unk>"]
    return [vocab.get(t, unk) for t in tokenize(text)[:max_tokens]]


def logmel(signal: np.ndarray, sr: int, cfg: dict) -> np.ndarray:
    """(samples,) float32 mono at cfg SAMPLE_RATE -> (frames, N_MELS) float32, not yet normalised or cropped."""
    import librosa

    if sr != cfg["SAMPLE_RATE"]:
        raise ValueError(f"expected {cfg['SAMPLE_RATE']} Hz audio, got {sr}")
    signal = np.asarray(signal, dtype=np.float32)
    if signal.ndim != 1 or len(signal) == 0:
        raise ValueError("logmel needs non-empty mono audio")
    mel = librosa.feature.melspectrogram(
        y=signal, sr=sr, n_fft=cfg["N_FFT"], hop_length=cfg["HOP_LENGTH"], win_length=cfg["WIN_LENGTH"],
        window=cfg["WINDOW"], center=cfg["CENTER"], pad_mode=cfg["PAD_MODE"], power=cfg["POWER"],
        n_mels=cfg["N_MELS"], fmin=cfg["FMIN"], fmax=cfg["FMAX"], htk=cfg["MEL_HTK"], norm=cfg["MEL_NORM"])
    return np.ascontiguousarray(np.log(np.maximum(mel, cfg["EPS"])).T, dtype=np.float32)


def normalize_logmel(features: np.ndarray, mean, std) -> torch.Tensor:
    """(F, 80) -> float16 tensor, (x - mean) / std with meta.json audio_train_statistics (train split only)."""
    normalized = (features.astype(np.float64) - np.asarray(mean, dtype=np.float64)) / np.asarray(std, dtype=np.float64)
    return torch.from_numpy(normalized.astype(np.float16))
