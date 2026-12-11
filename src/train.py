"""Train/eval loop — owner: A.

Usage:
  python -m src.train --config configs/ablation/01_text_only.yaml --seed 42
  python -m src.train --config ... --max_epochs 1 --max_batches 5     # quick smoke test
Writes outputs/<config name>_s<seed>/: config.yaml, log.txt, best.pt, dev_results.json, test_results.json
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.dataset import collate_fn, dataset_from_config
from src.evaluate import compute_metrics, predict
from src.losses import compute_loss
from src.models.secnet import SECNet
from src.utils import get_device, load_config, set_seed, to_device


def build_optimizer(model, t):
    """AdamW with two lr groups: GloVe embedding (emb_lr) and everything else (lr)."""
    emb = [p for n, p in model.named_parameters() if n.startswith("text_encoder.embedding.")]
    emb_ids = {id(p) for p in emb}
    rest = [p for p in model.parameters() if id(p) not in emb_ids]
    groups = [g for g in ({"params": emb, "lr": t["emb_lr"]}, {"params": rest, "lr": t["lr"]}) if g["params"]]
    return torch.optim.AdamW(groups, weight_decay=t["weight_decay"])


def class_weights(meta, loss_cfg, device):
    """Focal/CE alpha. meta.json weights are proportional to 1/n_c (train counts) and sum to K;
    raising them to `class_weight_power` p gives alpha_c ~ n_c^-p, renormalised to sum K.
    p = 1: meta.json weights, 0.5: square-root (softer), 0: all ones. None when use_class_weights is false."""
    if not loss_cfg["use_class_weights"]:
        return None
    a = torch.tensor(meta["class_weights"], dtype=torch.float32) ** loss_cfg["class_weight_power"]
    return (a * len(a) / a.sum()).to(device)


def build_scheduler(opt, t, steps_per_epoch):
    """Per-step lr factor for every group: linear warmup over `warmup_epochs`, then cosine decay to 0 at
    `max_epochs`. Early stopping may end the run before lr reaches 0. scheduler: none keeps lr constant."""
    if t["scheduler"] == "none":
        return None
    if t["scheduler"] != "cosine":
        raise ValueError(f"unknown train.scheduler: {t['scheduler']}")
    warm = max(1, round(t["warmup_epochs"] * steps_per_epoch))
    total = max(warm + 1, t["max_epochs"] * steps_per_epoch)

    def factor(step):
        if step < warm:
            return (step + 1) / warm
        return 0.5 * (1.0 + math.cos(math.pi * min(step - warm, total - warm) / (total - warm)))

    return torch.optim.lr_scheduler.LambdaLR(opt, factor)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--max_epochs", type=int)     # debug override
    ap.add_argument("--max_batches", type=int)    # debug: limit batches per epoch
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.max_epochs is not None:
        cfg["train"]["max_epochs"] = args.max_epochs
    set_seed(cfg["seed"])
    device = get_device()
    t = cfg["train"]

    run_dir = Path(cfg["output_dir"]) / f"{cfg['_name']}_s{cfg['seed']}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    root = Path(cfg["data"]["root"])
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    loaders = {
        s: DataLoader(dataset_from_config(s, cfg), batch_size=t["batch_size"],
                      shuffle=(s == "train"), collate_fn=collate_fn, num_workers=cfg["data"]["num_workers"],
                      persistent_workers=cfg["data"]["num_workers"] > 0)   # Windows re-spawns workers every epoch otherwise
        for s in ("train", "dev", "test")
    }

    model = SECNet(cfg, np.load(root / "embedding_matrix.npy")).to(device)
    alpha = class_weights(meta, cfg["loss"], device)
    opt = build_optimizer(model, t)
    steps_per_epoch = min(len(loaders["train"]), args.max_batches or len(loaders["train"]))
    sched = build_scheduler(opt, t, steps_per_epoch)
    use_amp = t["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    print(f"run {run_dir} | device {device} | amp {use_amp}")

    best, bad = -1.0, 0
    with open(run_dir / "log.txt", "a", encoding="utf-8") as log:
        for epoch in range(1, t["max_epochs"] + 1):
            start = time.time()
            model.train()
            total, steps = 0.0, 0
            for i, batch in enumerate(loaders["train"]):
                if args.max_batches and i >= args.max_batches:
                    break
                batch = to_device(batch, device)
                with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                    out = model(batch)
                loss = compute_loss(out, batch, cfg["loss"], alpha)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
                scaler.step(opt)
                scaler.update()
                if sched is not None:
                    sched.step()
                total += loss.item()
                steps += 1

            dev = compute_metrics(*predict(model, loaders["dev"], device, args.max_batches))
            msg = (f"epoch {epoch:2d} | lr {opt.param_groups[-1]['lr']:.2e} | train loss {total / max(steps, 1):.4f} | "
                   f"dev wF1 {dev['weighted_f1']:.4f} mF1 {dev['macro_f1']:.4f} | {time.time() - start:.0f}s")

            if dev["weighted_f1"] > best:            # model selection on DEV only
                best, bad = dev["weighted_f1"], 0
                torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch}, run_dir / "best.pt")
                (run_dir / "dev_results.json").write_text(json.dumps(dev | {"epoch": epoch}, indent=2))
                msg += " *"
            else:
                bad += 1
            print(msg)
            log.write(msg + "\n")
            log.flush()
            if bad >= t["patience"]:
                print(f"early stopping: no dev improvement for {t['patience']} epochs")
                break

    ckpt = torch.load(run_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    test = compute_metrics(*predict(model, loaders["test"], device, args.max_batches))   # report only
    (run_dir / "test_results.json").write_text(json.dumps(test | {"best_epoch": ckpt["epoch"]}, indent=2))
    print(f"best dev wF1 {best:.4f} (epoch {ckpt['epoch']}) | "
          f"test wF1 {test['weighted_f1']:.4f} mF1 {test['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
