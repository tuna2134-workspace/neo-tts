"""Small training utilities."""
from __future__ import annotations

import math
import os
import random
from typing import Dict

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EMA:
    """Exponential moving average of floating point parameters/buffers."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k] = v.detach().clone().float()

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def apply_to_state(self, state_dict) -> None:
        for k, v in self.shadow.items():
            if k in state_dict:
                state_dict[k] = v.to(state_dict[k].dtype).clone()

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module) -> None:
        sd = model.state_dict()
        for k, v in self.shadow.items():
            if k in sd:
                sd[k].copy_(v.to(sd[k].dtype))

    def state_dict(self):
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state):
        self.decay = state["decay"]
        self.shadow = {k: v.clone() for k, v in state["shadow"].items()}


def warmup_cosine(step: int, warmup: int, total: int, base_lr: float, min_lr: float = 1e-6) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * min(1.0, p)))


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def rotate_checkpoints(directory: str, keep: int = 2, prefix: str = "step_") -> None:
    files = sorted(
        (f for f in os.listdir(directory) if f.startswith(prefix) and f.endswith(".pt")),
        key=lambda f: int(f[len(prefix):-3]) if f[len(prefix):-3].isdigit() else -1,
    )
    for f in files[:-keep]:
        try:
            os.remove(os.path.join(directory, f))
        except OSError:
            pass
