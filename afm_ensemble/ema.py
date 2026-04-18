"""
Exponential Moving Average (EMA) of model parameters.

Instead of using the final parameter snapshot, EMA maintains a smoothed
running average of weights across batches:

    shadow[i] = decay * shadow[i-1] + (1 - decay) * param[i]

At inference time we swap in the EMA shadow weights instead of the raw
trained weights. The effect is similar to ensembling over the last
1/(1-decay) update steps without any extra training cost.

Benefits:
- Smooths late-training oscillations (optimizer bounces around minima)
- Free ~0.5-1% F1 gain on validation, often more on rare classes
- Used in EfficientNet, ViT, ConvNeXt training recipes from Google/Meta
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch
import torch.nn as nn


class EMAModel:
    """
    Maintains an exponentially decaying shadow copy of model parameters.

    Args:
        model:  The nn.Module whose parameters we will track.
        decay:  EMA decay rate. Higher = more smoothing/inertia.
                Common values: 0.999 (aggressive smooth), 0.9995 (gentle),
                0.9999 (very slow update, good for long training runs).
        warmup_steps: Number of update steps before full decay is applied.
                      During warmup, a lower effective decay is used so the
                      shadow weights converge quickly to the model weights.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9995, warmup_steps: int = 100):
        self.decay = decay
        self.warmup_steps = warmup_steps
        self._step = 0
        # Shadow is a full standalone copy of the model (deep-copied buffers too)
        self.shadow: dict[str, torch.Tensor] = {
            name: param.data.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        # Also track buffers (BatchNorm running stats etc.)
        self.buffers: dict[str, torch.Tensor] = {
            name: buf.data.detach().clone()
            for name, buf in model.named_buffers()
        }

    @property
    def effective_decay(self) -> float:
        """Warmup-aware decay: starts low and ramps up to self.decay."""
        if self._step < self.warmup_steps:
            # Linear ramp from 0.9 to self.decay
            alpha = self._step / max(1, self.warmup_steps)
            return 0.9 + (self.decay - 0.9) * alpha
        return self.decay

    def update(self, model: nn.Module) -> None:
        """Call after each optimizer step to update shadow weights."""
        self._step += 1
        d = self.effective_decay
        with torch.no_grad():
            for name, param in model.named_parameters():
                if not param.requires_grad or name not in self.shadow:
                    continue
                self.shadow[name].mul_(d).add_(param.data, alpha=1.0 - d)
            for name, buf in model.named_buffers():
                if name in self.buffers:
                    # Copy buffers exactly (no EMA — these are statistics, not params)
                    self.buffers[name].copy_(buf.data)

    def apply_shadow(self, model: nn.Module) -> None:
        """
        Swap model parameters to EMA shadow weights.
        Call before validation / checkpoint saving.
        Pair with restore_original() afterwards.
        """
        self._original: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad and name in self.shadow:
                    self._original[name] = param.data.clone()
                    param.data.copy_(self.shadow[name])
            for name, buf in model.named_buffers():
                if name in self.buffers:
                    buf.data.copy_(self.buffers[name])

    def restore_original(self, model: nn.Module) -> None:
        """Restore the raw (non-EMA) weights after apply_shadow()."""
        if not hasattr(self, "_original"):
            return
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self._original:
                    param.data.copy_(self._original[name])
        del self._original

    def state_dict(self) -> dict[str, Any]:
        return {
            "shadow": {k: v.cpu() for k, v in self.shadow.items()},
            "buffers": {k: v.cpu() for k, v in self.buffers.items()},
            "step": self._step,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.shadow = {k: v for k, v in state["shadow"].items()}
        self.buffers = {k: v for k, v in state.get("buffers", {}).items()}
        self._step = int(state.get("step", 0))
