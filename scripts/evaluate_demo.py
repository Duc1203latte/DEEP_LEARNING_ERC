"""Run the demo on the videos from scripts/make_demo_videos.py and compare with their true labels.

For each video:
- speaker: share of speech time whose predicted speaker matches the true one (best one-to-one mapping);
- WER: word error rate of the whole transcript (after clean_text, lower case, punctuation removed);
- emotion (demo): each true utterance takes the emotion of the demo sentence that overlaps it most in time;
- emotion (oracle): the same checkpoint on the TRUE utterances (true text, speaker, audio slice), i.e. with perfect
  steps 1-4. The gap between the two is what steps 1-4 cost.

    python scripts/evaluate_demo.py outputs/demo_videos --num_speakers true
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from demo.pipeline import EMOTIONS, DemoPipeline  # noqa: E402
from src.preprocess import clean_text  # noqa: E402


def overlap(a, b):
    return max(0.0, min(a["end"], b["end"]) - max(a["start"], b["start"]))


def speaker_agreement(truth, pred):
    names = sorted({t["speaker"] for t in truth})
    labels = sorted({p["speaker"] for p in pred})
    if not labels:
        return 0.0
    m = np.zeros((len(names), len(labels)))
    for t in truth:
        for p in pred:
            m[names.index(t["speaker"]), labels.index(p["speaker"])] += overlap(t, p)
    rows, cols = linear_sum_assignment(-m)
    total = sum(t["end"] - t["start"] for t in truth)
    return float(m[rows, cols].sum() / total)


def words(text):
    return re.sub(r"[^a-z0-9' ]+", " ", clean_text(text).lower()).split()


def wer(ref, hyp):
    d = np.arange(len(hyp) + 1)
    for i, r in enumerate(ref, 1):
        prev, d[0] = d.copy(), i
        for j, h in enumerate(hyp, 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (r != h))
    return float(d[-1] / max(1, len(ref)))


def evaluate(folder, num_speakers, config):
    pipe = DemoPipeline(config)
    rows, y_true, y_demo, y_oracle = [], [], [], []
    for ref_path in sorted(folder.glob("*_dialogue_*.json")):
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        truth = ref["utterances"]
        n = len({t["speaker"] for t in truth}) if num_speakers == "true" else None
        t0 = time.perf_counter()
        res = pipe.run(ref_path.with_suffix(".mp4"), n, ROOT / "outputs/demo_eval/runs" / f"{ref_path.stem}_{num_speakers}")
        pred = res["utterances"]
        demo = [max(pred, key=lambda p: overlap(t, p))["emotion"] if pred and max(overlap(t, p) for p in pred) > 0
                else "none" for t in truth]
        signal, sr = sf.read(res["audio"], dtype="float32")
        oracle = [p["emotion"] for p in pipe.emotion.predict(
            [{"text": t["text"], "speaker": t["speaker"], "audio": signal[int(t["start"] * sr): int(np.ceil(t["end"] * sr))]}
             for t in truth])]
        gold = [t["emotion"] for t in truth]
        y_true += gold
        y_demo += demo
        y_oracle += oracle
        rows.append({
            "video": ref_path.with_suffix(".mp4").name, "duration_s": ref["duration"], "true_utterances": len(truth),
            "demo_sentences": len(pred), "true_speakers": len({t["speaker"] for t in truth}),
            "predicted_speakers": len({p["speaker"] for p in pred}),
            "speaker_agreement": round(speaker_agreement(truth, pred), 3),
            "wer": round(wer(sum((words(t["text"]) for t in truth), []), sum((words(p["text"]) for p in pred), [])), 3),
            "emotion_acc_demo": round(float(np.mean([a == b for a, b in zip(gold, demo)])), 3),
            "emotion_acc_oracle": round(float(np.mean([a == b for a, b in zip(gold, oracle)])), 3),
            "seconds": round(time.perf_counter() - t0, 1), "timing": res["timing"],
            "per_utterance": [{"start": t["start"], "end": t["end"], "speaker": t["speaker"], "text": t["text"],
                               "true": g, "demo": d, "oracle": o} for t, g, d, o in zip(truth, gold, demo, oracle)],
            "emotion_result": res["emotion_result_path"]})
        print(json.dumps({k: v for k, v in rows[-1].items() if k not in ("per_utterance",)}, ensure_ascii=False), flush=True)
    summary = {
        "videos": len(rows), "utterances": len(y_true), "num_speakers": num_speakers, "model": pipe.emotion.description,
        "speaker_agreement_mean": round(float(np.mean([r["speaker_agreement"] for r in rows])), 3),
        "wer_mean": round(float(np.mean([r["wer"] for r in rows])), 3),
        "emotion_acc_demo": round(float(np.mean([a == b for a, b in zip(y_true, y_demo)])), 3),
        "emotion_acc_oracle": round(float(np.mean([a == b for a, b in zip(y_true, y_oracle)])), 3),
        "emotion_wf1_demo": round(float(f1_score(y_true, y_demo, labels=EMOTIONS, average="weighted", zero_division=0)), 3),
        "emotion_wf1_oracle": round(float(f1_score(y_true, y_oracle, labels=EMOTIONS, average="weighted", zero_division=0)), 3),
        "note": "Tiny sample (a few dialogues): a sanity check of the demo, not a replacement for the test-set evaluation.",
    }
    return {"summary": summary, "videos": rows}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--num_speakers", choices=["auto", "true"], default="true")
    ap.add_argument("--config", default="configs/demo.yaml")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    report = evaluate(a.folder, a.num_speakers, a.config)
    out = a.out or ROOT / f"outputs/demo_eval/{a.folder.name}_{a.num_speakers}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
