"""Demo step 5: utterances -> SECNet emotions. Steps 1-4 (video -> utterances) are demo/preprocess_video.py (Tuan).

  python -m demo.pipeline VIDEO.mp4                            # full run, config configs/demo.yaml
  python -m demo.pipeline VIDEO.mp4 --num_speakers 2           # fix the number of speakers for diarization
  python -m demo.pipeline --from_result outputs/demo/run_x/result.json   # reuse steps 1-4, only rerun the emotion model

Per utterance the input is built exactly as in training (src/preprocess.py, meta.json, vocab.json): cleaned text ->
token ids and, for the main model, fine-tuned RoBERTa vectors (mean of the fold models); the utterance's audio slice ->
log-mel -> train mean/std -> at most data.max_frames frames; speaker_local in order of appearance; no personality.
Writes next to the step 1-4 result: emotion_result.json and emotions.csv.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dataset import collate_fn  # noqa: E402
from src.models.secnet import SECNet  # noqa: E402
from src.preprocess import clean_text, logmel, normalize_logmel, token_ids  # noqa: E402
from src.utils import load_config, to_device  # noqa: E402

EMOTIONS = ["neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"]


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def windows(n, window, stride):
    """Split n utterances into (context_start, predict_start, end): the model sees [context_start, end) and its
    predictions are kept for [predict_start, end). Every utterance is predicted once and, because block 5 is causal,
    sees min(i, window - stride .. window - 1) earlier utterances, never later ones."""
    if window <= 0 or not 0 < stride <= window:
        raise ValueError("need window > 0 and 0 < stride <= window")
    if n <= window:
        return [(0, 0, n)] if n else []
    return [(max(0, s - (window - stride)), s, min(n, s + stride)) for s in range(0, n, stride)]


class EmotionModel:
    """SECNet checkpoint + everything needed to turn utterances into its input batch."""

    def __init__(self, checkpoint, data_root=None, roberta_dir="outputs/roberta_ft", roberta_name="roberta-base",
                 roberta_max_length=96, roberta_folds=None, device="auto", window=24, stride=12,
                 min_audio_seconds=0.05):
        self.device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device)
        ckpt = torch.load(resolve(checkpoint), map_location="cpu", weights_only=True)
        self.cfg = ckpt["config"]
        self.checkpoint = str(checkpoint)
        root = resolve(data_root or self.cfg["data"]["root"])
        self.meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
        self.vocab = json.loads((root / "vocab.json").read_text(encoding="utf-8"))
        m = self.cfg["model"]
        self.text_mode = m["text"].get("encoder", "glove") if m["use_text"] else None
        emb = np.load(root / "embedding_matrix.npy") if self.text_mode == "glove" else None
        self.model = SECNet(self.cfg, emb)
        self.model.load_state_dict(ckpt["model"])
        self.model.to(self.device).eval()
        self.featurizer = None
        if self.text_mode == "features":
            from src.roberta_features import RobertaFeaturizer
            self.featurizer = RobertaFeaturizer(resolve(roberta_dir), roberta_name, roberta_max_length,
                                                roberta_folds, self.device)
        stats = self.meta["audio_train_statistics"]
        self.mean, self.std = stats["mean"], stats["std"]
        self.audio_cfg = self.meta["CONFIG"]
        self.max_frames = self.cfg["data"]["max_frames"]
        self.max_tokens = self.audio_cfg["MAX_TOKENS"]
        self.window, self.stride, self.min_audio_seconds = window, stride, min_audio_seconds

    @property
    def description(self):
        text = {"features": "RoBERTa fine-tune (5 fold) + SECNet", "glove": "GloVe + SECNet", None: "SECNet (audio only)"}
        return f"{text[self.text_mode]} | {self.checkpoint} | {self.device}"

    def _audio(self, segment):
        sr = self.audio_cfg["SAMPLE_RATE"]
        if segment is None or len(segment) < self.min_audio_seconds * sr:
            return torch.zeros(0, 80, dtype=torch.float16)
        return normalize_logmel(logmel(segment, sr, self.audio_cfg), self.mean, self.std)[: self.max_frames]

    def _item(self, rows, feats):
        """One dialogue item, the same fields src.dataset.MELDDataset.__getitem__ returns."""
        local = {}
        for r in rows:
            local.setdefault(r["speaker"], len(local))
        item = {
            "dialogue_id": 0, "utt_ids": list(range(len(rows))),
            "token_ids": [r["token_ids"] for r in rows],
            "audio": [r["audio"] for r in rows],
            "has_audio": [len(r["audio"]) > 0 for r in rows],
            "speaker_local": [local[r["speaker"]] for r in rows],
            "speaker_global": [6] * len(rows),                 # names unknown: "Other"
            "personality": [[0.0] * 5] * len(rows), "has_personality": [False] * len(rows),
            "emotion_id": [0] * len(rows), "shift": [-1] * len(rows),   # labels unused at inference
        }
        if feats is not None:
            item["text_feat"] = list(feats)
        return item

    @torch.no_grad()
    def predict(self, utterances):
        """utterances: list of {"text": str, "speaker": str, "audio": float32 16 kHz mono slice or None}, in order.
        -> list of {"emotion", "confidence", "probs" {name: p}, "shift_prob" (None for a speaker's first turn
        in the window), "has_audio", "n_frames", "n_tokens", "window"}."""
        rows = []
        for u in utterances:
            text = clean_text(u.get("text") or "")
            rows.append({"text": text, "speaker": str(u.get("speaker", "UNKNOWN")),
                         "token_ids": token_ids(text, self.vocab, self.max_tokens), "audio": self._audio(u.get("audio"))})
        feats = self.featurizer([r["text"] for r in rows]) if self.featurizer is not None and rows else None
        out = [None] * len(rows)
        use_amp = self.device.type == "cuda" and self.cfg["train"].get("amp", True)
        for w, (c0, p0, end) in enumerate(windows(len(rows), self.window, self.stride)):
            batch = collate_fn([self._item(rows[c0:end], None if feats is None else feats[c0:end])])
            batch = to_device(batch, self.device)
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=use_amp):
                res = self.model(batch)
            probs = res["emotion_logits"].float().softmax(-1)[0].cpu()
            shift = res["shift_logits"].float().sigmoid()[0].cpu() if res["shift_logits"] is not None else None
            prev = batch["prev_idx"][0].cpu()
            for j in range(p0 - c0, end - c0):
                i, p = c0 + j, probs[j]
                k = int(p.argmax())
                out[i] = {"emotion": EMOTIONS[k], "confidence": float(p[k]),
                          "probs": {e: float(p[c]) for c, e in enumerate(EMOTIONS)},
                          "shift_prob": float(shift[j]) if shift is not None and prev[j] >= 0 else None,
                          "has_audio": bool(len(rows[i]["audio"])), "n_frames": int(len(rows[i]["audio"])),
                          "n_tokens": len(rows[i]["token_ids"]), "window": w}
        return out


class DemoPipeline:
    """Video -> steps 1-4 (VideoPreprocessor) -> EmotionModel. Backends load lazily and are reused across videos."""

    def __init__(self, config="configs/demo.yaml"):
        self.cfg = load_config(resolve(config)) if not isinstance(config, dict) else dict(config)
        for key in ("output_dir", "segmentation_model", "embedding_model"):
            self.cfg[key] = str(resolve(self.cfg[key]))
        self._pre = None
        self._emotion = None

    @property
    def emotion(self):
        if self._emotion is None:
            self._emotion = EmotionModel(**self.cfg["emotion"])
        return self._emotion

    def preprocessor(self, num_speakers=None):
        from demo.preprocess_video import VideoPreprocessor

        n = -1 if not num_speakers else int(num_speakers)
        if self._pre is None:
            self._pre = VideoPreprocessor(self.cfg)
        if self._pre.config["num_speakers"] != n:      # diarizer is built with a fixed cluster count
            self._pre.config["num_speakers"] = n
            self._pre._diarizer = None
        return self._pre

    def run(self, video, num_speakers=None, output_dir=None):
        t0 = time.perf_counter()
        prep = self.preprocessor(num_speakers).run(video, output_dir)
        t1 = time.perf_counter()
        result = self.add_emotions(prep)
        result["timing"] = {"steps_1_4_seconds": round(t1 - t0, 2), "emotion_seconds": result["timing"]["emotion_seconds"]}
        result["num_speakers_requested"] = num_speakers or "auto"
        save(result)
        return result

    def add_emotions(self, prep):
        """prep: the dict demo/preprocess_video.py returns (or its result.json)."""
        import soundfile as sf

        t0 = time.perf_counter()
        signal, sr = sf.read(prep["audio"], dtype="float32")
        if signal.ndim > 1:
            signal = signal.mean(1)
        utts = [{"text": u["text"], "speaker": u["speaker"],
                 "audio": signal[int(u["start"] * sr): int(np.ceil(u["end"] * sr))]} for u in prep["utterances"]]
        preds = self.emotion.predict(utts)
        result = dict(prep)
        result["utterances"] = [{"index": i, **u, **p} for i, (u, p) in enumerate(zip(prep["utterances"], preds))]
        result.update(status="EMOTION_COMPLETE", emotion_model_run=True, model=self.emotion.description,
                      emotions=EMOTIONS, timing={"emotion_seconds": round(time.perf_counter() - t0, 2)})
        return result


def save(result):
    out = Path(result["result_path"]).with_name("emotion_result.json")
    result["emotion_result_path"] = str(out)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with out.with_name("emotions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        cols = ["index", "start", "end", "speaker", "text", "emotion", "confidence", "shift_prob", "has_audio"] + EMOTIONS
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for u in result["utterances"]:
            w.writerow({**{c: u.get(c) for c in cols if c not in EMOTIONS}, **u["probs"]})
    return out


def main():
    ap = argparse.ArgumentParser(description="Video -> per-utterance emotions with SECNet.")
    ap.add_argument("video", nargs="?", type=Path)
    ap.add_argument("--config", default="configs/demo.yaml")
    ap.add_argument("--num_speakers", type=int, help="number of speakers for diarization (default: automatic)")
    ap.add_argument("--from_result", type=Path, help="result.json of steps 1-4: skip ASR/diarization")
    ap.add_argument("--checkpoint", help="override emotion.checkpoint")
    ap.add_argument("--output_dir", type=Path)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if not args.video and not args.from_result:
        ap.error("give a video or --from_result")

    pipe = DemoPipeline(args.config)
    if args.checkpoint:
        pipe.cfg["emotion"]["checkpoint"] = args.checkpoint
    if args.from_result:
        result = pipe.add_emotions(json.loads(args.from_result.read_text(encoding="utf-8")))
        save(result)
    else:
        result = pipe.run(args.video, args.num_speakers, args.output_dir)
    for u in result["utterances"]:
        shift = "" if u["shift_prob"] is None else f" shift {u['shift_prob']:.2f}"
        print(f"{u['start']:7.2f}-{u['end']:7.2f} {u['speaker']:>11} {u['emotion']:>8} {u['confidence']:.2f}{shift} | {u['text']}")
    print(json.dumps({"model": result["model"], "utterances": len(result["utterances"]), "timing": result["timing"],
                      "emotion_result": result["emotion_result_path"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
