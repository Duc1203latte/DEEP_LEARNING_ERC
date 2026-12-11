"""Evaluation — owner: A.

predict:         run model on a loader -> (y_true, y_pred, shift) over real utterances only
compute_metrics: weighted-F1 (main), macro-F1, accuracy, per-class F1, confusion matrix, shift accuracy

CLI (re-evaluate a saved checkpoint, e.g. row 9c):
  python -m src.evaluate --ckpt outputs/09_personality_big5_s42/best.pt --split test --drop_personality
  python -m src.evaluate --ckpt outputs/secnet_roberta_s42/best.pt --split dev --text_fold_agg ensemble   # B2
Writes <split>_results[_drop_personality].json next to the checkpoint.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from src.dataset import collate_fn, dataset_from_config
from src.models.secnet import SECNet
from src.utils import get_device, to_device

EMOTIONS = ["neutral", "surprise", "fear", "sadness", "joy", "disgust", "anger"]


def emotion_scores(model, batch):
    """Emotion logits (B, N, 7); with text_feat (B, N, folds, D) ("ensemble"), the mean softmax over fold vectors."""
    tf = batch.get("text_feat")
    if tf is None or tf.ndim == 3:
        return model(batch)["emotion_logits"]
    probs = [model({**batch, "text_feat": tf[:, :, k]})["emotion_logits"].float().softmax(-1) for k in range(tf.size(2))]
    return torch.stack(probs).mean(0)


@torch.no_grad()
def predict(model, loader, device, max_batches=None, drop_personality=False):
    model.eval()
    ys, ps, shifts = [], [], []
    for i, batch in enumerate(loader):
        if max_batches and i >= max_batches:
            break
        batch = to_device(batch, device)
        if drop_personality:
            batch["has_personality"] = torch.zeros_like(batch["has_personality"])
        logits = emotion_scores(model, batch)
        m = batch["utt_mask"]
        ys.append(batch["emotion"][m].cpu())
        ps.append(logits[m].argmax(-1).cpu())
        shifts.append(batch["shift"][m].cpu())
    return torch.cat(ys).numpy(), torch.cat(ps).numpy(), torch.cat(shifts).numpy()


def compute_metrics(y, p, shift=None):
    labels = list(range(len(EMOTIONS)))
    res = {
        "weighted_f1": float(f1_score(y, p, average="weighted", labels=labels, zero_division=0)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=labels, zero_division=0)),
        "accuracy": float(accuracy_score(y, p)),
        "per_class_f1": dict(zip(EMOTIONS, f1_score(y, p, average=None, labels=labels, zero_division=0).tolist())),
        "confusion_matrix": confusion_matrix(y, p, labels=labels).tolist(),
    }
    if shift is not None and (shift == 1).any():
        res["shift_accuracy"] = float(accuracy_score(y[shift == 1], p[shift == 1]))
        res["n_shift_utterances"] = int((shift == 1).sum())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test", choices=["train", "dev", "test"])
    ap.add_argument("--drop_personality", action="store_true", help="row 9c: has_personality = False everywhere")
    ap.add_argument("--data_root", help="override data.root stored in the checkpoint config")
    ap.add_argument("--text_fold_agg", help="override data.text_fold_agg (mean | 0..4 | ensemble) for B2 checkpoints")
    args = ap.parse_args()

    device = get_device()
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    if args.text_fold_agg is not None:
        cfg["data"]["text_fold_agg"] = args.text_fold_agg
    root = Path(args.data_root or cfg["data"]["root"])
    model = SECNet(cfg, np.load(root / "embedding_matrix.npy")).to(device)
    model.load_state_dict(ckpt["model"])

    loader = DataLoader(dataset_from_config(args.split, cfg, root), batch_size=cfg["train"]["batch_size"],
                        shuffle=False, collate_fn=collate_fn, num_workers=cfg["data"]["num_workers"])
    res = compute_metrics(*predict(model, loader, device, drop_personality=args.drop_personality))
    res |= {"split": args.split, "drop_personality": args.drop_personality, "epoch": ckpt["epoch"]}

    name = (f"{args.split}_results" + ("_drop_personality" if args.drop_personality else "")
            + (f"_agg-{args.text_fold_agg}" if args.text_fold_agg is not None else "") + ".json")
    out = Path(args.ckpt).parent / name
    out.write_text(json.dumps(res, indent=2))
    print(f"{args.split} wF1 {res['weighted_f1']:.4f} mF1 {res['macro_f1']:.4f} "
          f"acc {res['accuracy']:.4f} shift acc {res.get('shift_accuracy', float('nan')):.4f} -> {out}")


if __name__ == "__main__":
    main()
