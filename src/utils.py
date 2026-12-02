"""Shared helpers: config loading (with `_base_`), seeding, device handling."""
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def deep_merge(base, over):
    """Recursively merge dict `over` into a copy of `base`; `over` wins."""
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path):
    """Read a YAML config; if it has `_base_`, load that file first and merge on top."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = cfg.pop("_base_", None)
    if base:
        cfg = deep_merge(load_config(path.parent / base), cfg)
    cfg["_name"] = path.stem            # run dir: outputs/<_name>_s<seed>
    return cfg


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    # MPS deliberately skipped: packed GRU is unreliable there.
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def to_device(batch, device):
    """Move every tensor in the batch dict to `device`; leave other values unchanged."""
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
