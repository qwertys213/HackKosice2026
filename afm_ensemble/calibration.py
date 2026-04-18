from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .utils import nll_from_logits, softmax


@dataclass
class TemperatureScaler:
    temperature: float = 1.0

    def transform_logits(self, logits: np.ndarray) -> np.ndarray:
        return logits / max(self.temperature, 1e-6)

    def transform_probabilities(self, probabilities: np.ndarray) -> np.ndarray:
        safe = np.clip(probabilities, 1e-12, 1.0)
        logits = np.log(safe)
        return softmax(self.transform_logits(logits))


def fit_temperature_scaler(logits: np.ndarray, targets: np.ndarray) -> TemperatureScaler:
    best_temperature = 1.0
    best_loss = nll_from_logits(logits / best_temperature, targets)
    lower = 0.05
    upper = 10.0
    for _ in range(4):
        candidates = np.geomspace(lower, upper, num=80)
        losses = [nll_from_logits(logits / candidate, targets) for candidate in candidates]
        best_index = int(np.argmin(losses))
        best_temperature = float(candidates[best_index])
        best_loss = float(losses[best_index])
        left = max(best_index - 1, 0)
        right = min(best_index + 1, len(candidates) - 1)
        lower = float(candidates[left])
        upper = float(candidates[right])
    return TemperatureScaler(temperature=best_temperature)


def fit_temperature_scaler_from_probabilities(
    probabilities: np.ndarray, targets: np.ndarray
) -> TemperatureScaler:
    logits = np.log(np.clip(probabilities, 1e-12, 1.0))
    return fit_temperature_scaler(logits, targets)
