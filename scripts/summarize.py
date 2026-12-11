"""Collect results of all runs into mean ± std tables (dev wF1, test wF1/mF1/acc, shift acc, per-class F1).

Usage:
  python scripts/summarize.py                     # reads outputs/, writes outputs/summary.md
  python scripts/summarize.py --outputs outputs/_week2_patience5 --seeds 42

Reads outputs/<row>_s<seed>/{dev_results,test_results}.json; row 9c comes from
09_personality_big5_s<seed>/test_results_drop_personality.json. Std uses ddof=1 (sample std);
with a single seed only the value is shown.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

EMOTIONS = ["neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"]
RUN_RE = re.compile(r"^(?P<row>.+)_s(?P<seed>\d+)$")


def fmt(values):
    v = np.asarray(values, dtype=float)
    if len(v) == 1:
        return f"{v[0]:.4f}"
    return f"{v.mean():.4f} ± {v.std(ddof=1):.4f}"


def collect(out_dir, seeds):
    """-> {row: [record per seed]}, record = dict of metrics + 'seed'."""
    rows = defaultdict(list)
    for run_dir in sorted(p for p in out_dir.iterdir() if p.is_dir()):
        m = RUN_RE.match(run_dir.name)
        if not m or (seeds and int(m["seed"]) not in seeds):
            continue
        test_path = run_dir / "test_results.json"
        if not test_path.exists():
            print(f"skip {run_dir.name}: unfinished (no test_results.json)")
            continue
        dev = json.loads((run_dir / "dev_results.json").read_text())
        test = json.loads(test_path.read_text())
        rows[m["row"]].append({"seed": int(m["seed"]), "dev_wf1": dev["weighted_f1"],
                               "best_epoch": test["best_epoch"], **test})
        drop = run_dir / "test_results_drop_personality.json"
        if drop.exists():
            t9c = json.loads(drop.read_text())
            rows[m["row"] + " -> 9c (drop personality)"].append(
                {"seed": int(m["seed"]), "dev_wf1": None, "best_epoch": None, **t9c})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--out", help="markdown file to write (default: <outputs>/summary.md)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")   # Windows consoles default to cp1252 (no ±)

    out_dir = Path(args.outputs)
    rows = collect(out_dir, set(args.seeds) if args.seeds else None)
    if not rows:
        raise SystemExit(f"no finished runs in {out_dir}")

    lines = ["## Main metrics (mean ± std over seeds)", "",
             "| Row | Seeds | Dev wF1 | Best epoch | Test wF1 | Test mF1 | Test acc | Shift acc |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in sorted(rows):
        recs = sorted(rows[row], key=lambda r: r["seed"])
        dev = [r["dev_wf1"] for r in recs if r["dev_wf1"] is not None]
        ep = [r["best_epoch"] for r in recs if r["best_epoch"] is not None]
        lines.append(" | ".join([
            f"| {row}", ",".join(str(r["seed"]) for r in recs),
            fmt(dev) if dev else "–", ",".join(map(str, ep)) if ep else "–",
            fmt([r["weighted_f1"] for r in recs]), fmt([r["macro_f1"] for r in recs]),
            fmt([r["accuracy"] for r in recs]), fmt([r["shift_accuracy"] for r in recs]) + " |"]))

    lines += ["", "## Test F1 per class (mean over seeds)", "",
              "| Row | " + " | ".join(EMOTIONS) + " |", "| --- |" + " --- |" * len(EMOTIONS)]
    for row in sorted(rows):
        recs = rows[row]
        lines.append(f"| {row} | " + " | ".join(
            f"{np.mean([r['per_class_f1'][e] for r in recs]):.3f}" for e in EMOTIONS) + " |")

    text = "\n".join(lines) + "\n"
    print(text)
    out = Path(args.out) if args.out else out_dir / "summary.md"
    out.write_text(text, encoding="utf-8")
    print(f"written {out}")


if __name__ == "__main__":
    main()
