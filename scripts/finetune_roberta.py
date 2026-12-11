"""B2 stage 1 + 2: fine-tune roberta-base per fold (5-fold cross-fitting on train) and write utterance vectors.

Usage:
  python scripts/finetune_roberta.py                      # all folds, then assemble the vector files
  python scripts/finetune_roberta.py --folds 0 1          # only some folds (finished folds are always skipped)
  python scripts/finetune_roberta.py --max_batches 5      # smoke test (writes to <output_dir>_debug, no vector files)

Per fold k (train split by dialogue into `train.folds` parts):
  - fine-tune on the other folds, choose the best epoch on dev weighted-F1 (test is never used)
  - <s> vector (768) of the best model for: held-out fold k of train, all of dev, all of test
  - save outputs/roberta_ft/fold{k}.pt (fp16 weights) and fold{k}_features.pt
After all folds:
  <data.root>/train_<name>.pt  key "dia{X}_utt{Y}" -> (768,)    out-of-fold vector (from the model that never saw it)
  <data.root>/{dev,test}_<name>.pt  key -> (folds, 768)          one vector per fold model; MELDDataset reduces them
  outputs/roberta_ft/summary.json: per-fold dev wF1, out-of-fold wF1, wF1 on its own training folds (overfit gap)
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.train import class_weights  # noqa: E402
from src.utils import get_device, load_config, set_seed  # noqa: E402

from transformers import AutoModel, AutoTokenizer  # noqa: E402


class UttClassifier(nn.Module):
    """roberta-base -> <s> vector (768) -> dropout -> Linear(768, 7)."""

    def __init__(self, name, num_classes, dropout):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name, add_pooling_layer=False)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.encoder.config.hidden_size, num_classes)

    def features(self, enc):
        return self.encoder(**enc).last_hidden_state[:, 0]          # (B, 768) <s> token

    def forward(self, enc):
        return self.head(self.dropout(self.features(enc)))


def load_split(cfg, split):
    df = pd.read_csv(ROOT / cfg["data"]["root"] / f"{split}_utterances.csv")
    keys = [f"dia{d}_utt{u}" for d, u in zip(df["dialogue_id"], df["utt_id"])]
    texts = df[cfg["data"]["text_column"]].fillna("").astype(str).tolist()
    return keys, texts, df["emotion_id"].to_numpy(), df["dialogue_id"].to_numpy()


def fold_of_dialogue(dialogue_ids, folds, seed):
    """Dialogue id -> fold, from a seeded permutation of the unique train dialogues."""
    uniq = np.unique(dialogue_ids)
    perm = np.random.default_rng(seed).permutation(uniq)
    return {int(d): i % folds for i, d in enumerate(perm)}


def batches(idx, bs, shuffle, rng=None):
    idx = np.asarray(idx)
    if shuffle:
        idx = idx[rng.permutation(len(idx))]
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]


def encode(tok, texts, max_length, device):
    enc = tok(texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
    return {k: v.to(device) for k, v in enc.items()}


@torch.no_grad()
def run_inference(model, tok, texts, cfg, device, max_batches=None):
    """-> (logits (n, 7) float32, <s> vectors (n, 768) float16), in input order."""
    model.eval()
    logits, feats = [], []
    for i, b in enumerate(batches(np.arange(len(texts)), 2 * cfg["train"]["batch_size"], False)):
        if max_batches and i >= max_batches:
            break
        enc = encode(tok, [texts[j] for j in b], cfg["model"]["max_length"], device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=cfg["train"]["amp"] and device.type == "cuda"):
            f = model.features(enc)
            logits.append(model.head(f).float().cpu())
        feats.append(f.half().cpu())
    return torch.cat(logits), torch.cat(feats)


def wf1(y, logits):
    return float(f1_score(y[:len(logits)], logits.argmax(-1).numpy(), average="weighted", labels=list(range(7)),
                          zero_division=0))


def train_fold(k, cfg, data, fold, device, tok, alpha, out_dir, max_batches, log):
    t = cfg["train"]
    set_seed(cfg["seed"] + k)
    tr_keys, tr_texts, tr_y, tr_dia = data["train"]
    train_idx = np.array([i for i, d in enumerate(tr_dia) if fold[int(d)] != k])
    held_idx = np.array([i for i, d in enumerate(tr_dia) if fold[int(d)] == k])

    model = UttClassifier(cfg["model"]["name"], 7, cfg["model"]["dropout"]).to(device)
    no_decay = ("bias", "LayerNorm.weight")
    groups = [
        {"params": [p for n, p in model.named_parameters() if not n.endswith(no_decay)], "weight_decay": t["weight_decay"]},
        {"params": [p for n, p in model.named_parameters() if n.endswith(no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(groups, lr=t["lr"])
    steps_per_epoch = math.ceil(len(train_idx) / t["batch_size"])
    if max_batches:
        steps_per_epoch = min(steps_per_epoch, max_batches)
    total = steps_per_epoch * t["max_epochs"]
    warm = max(1, round(t["warmup_ratio"] * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    use_amp = t["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    rng = np.random.default_rng(cfg["seed"] + k)
    dev_keys, dev_texts, dev_y, _ = data["dev"]

    best, best_state, best_epoch = -1.0, None, 0
    for epoch in range(1, t["max_epochs"] + 1):
        start, total_loss, n = time.time(), 0.0, 0
        model.train()
        for i, b in enumerate(batches(train_idx, t["batch_size"], True, rng)):
            if max_batches and i >= max_batches:
                break
            enc = encode(tok, [tr_texts[j] for j in b], cfg["model"]["max_length"], device)
            y = torch.as_tensor(tr_y[b], device=device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(enc)
            loss = F.cross_entropy(logits.float(), y, reduction="none")
            if alpha is not None:
                loss = loss * alpha[y]
            loss = loss.mean()                                     # divide by |U|, as in src/losses.py
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            scaler.step(opt)
            scaler.update()
            sched.step()
            total_loss += loss.item()
            n += 1
        dev_logits, _ = run_inference(model, tok, dev_texts, cfg, device, max_batches)
        score = wf1(dev_y, dev_logits)
        msg = f"fold {k} epoch {epoch} | train loss {total_loss / max(n, 1):.4f} | dev wF1 {score:.4f} | {time.time() - start:.0f}s"
        if score > best:
            best, best_epoch = score, epoch
            best_state = {name: v.detach().to("cpu", copy=True) for name, v in model.state_dict().items()}
            msg += " *"
        log(msg)

    model.load_state_dict(best_state)
    held_logits, held_feat = run_inference(model, tok, [tr_texts[j] for j in held_idx], cfg, device, max_batches)
    fit_logits, _ = run_inference(model, tok, [tr_texts[j] for j in train_idx], cfg, device, max_batches)
    _, dev_feat = run_inference(model, tok, dev_texts, cfg, device, max_batches)
    test_keys, test_texts, _, _ = data["test"]
    _, test_feat = run_inference(model, tok, test_texts, cfg, device, max_batches)

    metrics = {"fold": k, "best_epoch": best_epoch, "dev_wf1": best,
               "heldout_wf1": wf1(tr_y[held_idx], held_logits),           # out-of-fold: what SECNet's train vectors look like
               "fit_wf1": wf1(tr_y[train_idx], fit_logits),               # on its own training folds: overfit gap
               "n_train": len(train_idx), "n_heldout": len(held_idx)}
    log(f"fold {k} done | best epoch {best_epoch} | dev wF1 {best:.4f} | held-out wF1 {metrics['heldout_wf1']:.4f} | "
        f"own-train wF1 {metrics['fit_wf1']:.4f}")
    feats = {
        "heldout": {tr_keys[j]: held_feat[i] for i, j in enumerate(held_idx[:len(held_feat)])},
        "dev": dict(zip(dev_keys, dev_feat)),
        "test": dict(zip(test_keys, test_feat)),
        "metrics": metrics,
    }
    torch.save({name: v.half() if v.is_floating_point() else v for name, v in best_state.items()},
               out_dir / f"fold{k}.pt")
    torch.save(feats, out_dir / f"fold{k}_features.pt")       # written last: marks the fold as finished
    del model, opt, best_state
    torch.cuda.empty_cache()


def assemble(cfg, data, out_dir, log):
    t = cfg["train"]
    per_fold = [torch.load(out_dir / f"fold{k}_features.pt", weights_only=False) for k in range(t["folds"])]
    root = ROOT / cfg["data"]["root"]
    name = cfg["features_name"]

    train = {}
    for f in per_fold:
        train.update(f["heldout"])
    missing = set(data["train"][0]) - set(train)
    if missing:
        raise RuntimeError(f"{len(missing)} train utterances have no out-of-fold vector")
    torch.save(train, root / f"train_{name}.pt")
    for split in ("dev", "test"):
        stacked = {key: torch.stack([f[split][key] for f in per_fold]) for key in data[split][0]}
        torch.save(stacked, root / f"{split}_{name}.pt")

    metrics = [f["metrics"] for f in per_fold]
    summary = {"folds": metrics,
               "mean_dev_wf1": float(np.mean([m["dev_wf1"] for m in metrics])),
               "mean_heldout_wf1": float(np.mean([m["heldout_wf1"] for m in metrics])),
               "mean_fit_wf1": float(np.mean([m["fit_wf1"] for m in metrics]))}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    log(f"wrote {root}/{{train,dev,test}}_{name}.pt | mean dev wF1 {summary['mean_dev_wf1']:.4f} | "
        f"held-out {summary['mean_heldout_wf1']:.4f} | own-train {summary['mean_fit_wf1']:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs/roberta_ft.yaml"))
    ap.add_argument("--folds", type=int, nargs="+", help="run only these folds (default: all)")
    ap.add_argument("--max_batches", type=int, help="debug: limit batches per epoch and per inference pass")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_config(args.config)
    device = get_device()
    out_dir = ROOT / (cfg["output_dir"] + ("_debug" if args.max_batches else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(out_dir / "log.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    data = {s: load_split(cfg, s) for s in ("train", "dev", "test")}
    fold = fold_of_dialogue(data["train"][3], cfg["train"]["folds"], cfg["seed"])
    meta = json.loads((ROOT / cfg["data"]["root"] / "meta.json").read_text(encoding="utf-8"))
    alpha = class_weights(meta, cfg["loss"], device)
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"])
    (out_dir / "folds.json").write_text(json.dumps({str(d): f for d, f in sorted(fold.items())}))
    log(f"device {device} | train {len(data['train'][0])} utts in {len(fold)} dialogues | "
        f"{cfg['train']['folds']} folds by dialogue")

    for k in (args.folds if args.folds is not None else range(cfg["train"]["folds"])):
        if (out_dir / f"fold{k}_features.pt").exists():
            log(f"fold {k}: already done, skip")
            continue
        train_fold(k, cfg, data, fold, device, tok, alpha, out_dir, args.max_batches, log)

    done = all((out_dir / f"fold{k}_features.pt").exists() for k in range(cfg["train"]["folds"]))
    if done and not args.max_batches:
        assemble(cfg, data, out_dir, log)
    elif not done:
        log("not all folds finished yet; vector files not written")


if __name__ == "__main__":
    main()
