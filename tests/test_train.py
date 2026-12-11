"""Training helpers: class-weight power and lr schedule."""
import math

import torch

from src.train import build_scheduler, class_weights

META = {"class_weights": [0.1303, 0.5094, 2.2905, 0.8988, 0.3522, 2.2652, 0.5535]}


def test_class_weight_power():
    cfg = {"use_class_weights": True, "class_weight_power": 1.0}
    assert torch.allclose(class_weights(META, cfg, "cpu"), torch.tensor(META["class_weights"]), atol=1e-3)
    cfg["class_weight_power"] = 0.0
    assert torch.allclose(class_weights(META, cfg, "cpu"), torch.ones(7))
    cfg["class_weight_power"] = 0.5
    a = class_weights(META, cfg, "cpu")
    assert math.isclose(a.sum().item(), 7.0, rel_tol=1e-5)
    ratio = (a[2] / a[0]).item()               # fear / neutral = sqrt of the p=1 ratio
    assert math.isclose(ratio, math.sqrt(2.2905 / 0.1303), rel_tol=1e-3)
    assert class_weights(META, {"use_class_weights": False, "class_weight_power": 1.0}, "cpu") is None


def test_cosine_schedule():
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = build_scheduler(opt, {"scheduler": "cosine", "warmup_epochs": 1, "max_epochs": 3}, steps_per_epoch=10)
    lrs = []
    for _ in range(30):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert math.isclose(lrs[0], 0.1) and math.isclose(lrs[9], 1.0)     # linear warmup over 10 steps
    assert math.isclose(lrs[20], 0.5, abs_tol=1e-6)                     # halfway through the cosine
    assert all(b <= a + 1e-9 for a, b in zip(lrs[9:], lrs[10:]))        # non-increasing after warmup
    assert build_scheduler(opt, {"scheduler": "none"}, 10) is None
