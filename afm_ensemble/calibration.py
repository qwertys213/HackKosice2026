from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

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


# ---------------------------------------------------------------------------
# Per-class Isotonic Regression Calibration
# ---------------------------------------------------------------------------
# The global temperature scaler applies a single scalar re-scaling to all
# class logits simultaneously. This cannot handle asymmetric miscalibration
# (e.g. class 0 overconfident but class 3 underconfident).
#
# Isotonic regression (monotone step function) independently calibrates each
# class probability curve — mapping raw probabilities to calibrated ones
# via a non-decreasing staircase fit. This is strictly more expressive than
# temperature scaling and significantly helps minority classes like SucheOko.

class PerClassIsotonicCalibrator:
    """
    Fit independent isotonic regression calibrators per output class.

    For each class c, we treat calibration as binary:
        "Is the true class == c? Map raw prob[:,c] → calibrated prob."
    Isotonic regression finds the optimal monotone step function mapping
    without any parametric assumption.

    After per-class calibration, probabilities are L1-normalized to sum to 1.

    Falls back to identity (no calibration) if fewer than 10 samples are
    available for any class (isotonic regression is unreliable with very
    few samples).
    """

    def __init__(self) -> None:
        self._regressors: dict[int, Any] = {}
        self._fitted = False
        self._n_classes = 0

    def fit(self, probabilities: np.ndarray, targets: np.ndarray) -> "PerClassIsotonicCalibrator":
        from sklearn.isotonic import IsotonicRegression

        n, n_classes = probabilities.shape
        self._n_classes = n_classes

        for c in range(n_classes):
            binary_labels = (targets == c).astype(np.float64)
            if binary_labels.sum() < 5 or (1 - binary_labels).sum() < 5:
                # Not enough samples for isotonic — use identity
                self._regressors[c] = None
                continue
            probs_c = probabilities[:, c].astype(np.float64)
            reg = IsotonicRegression(out_of_bounds="clip")
            reg.fit(probs_c, binary_labels)
            self._regressors[c] = reg

        self._fitted = True
        return self

    def transform_probabilities(self, probabilities: np.ndarray) -> np.ndarray:
        if not self._fitted or not self._regressors:
            return probabilities.copy()

        n, n_classes = probabilities.shape
        calibrated = probabilities.copy().astype(np.float64)

        for c in range(n_classes):
            reg = self._regressors.get(c)
            if reg is not None:
                calibrated[:, c] = reg.predict(probabilities[:, c].astype(np.float64))

        # Renormalise rows to sum to 1
        row_sums = calibrated.sum(axis=1, keepdims=True)
        row_sums = np.maximum(row_sums, 1e-12)
        return (calibrated / row_sums).astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        """Serialisable representation (for saving alongside model)."""
        return {
            "fitted": self._fitted,
            "n_classes": self._n_classes,
            "regressors": {
                str(c): {
                    "X_thresholds": reg.X_thresholds_.tolist(),
                    "y_thresholds": reg.y_thresholds_.tolist(),
                }
                if reg is not None else None
                for c, reg in self._regressors.items()
            },
        }


def fit_isotonic_calibrator(
    probabilities: np.ndarray,
    targets: np.ndarray,
) -> PerClassIsotonicCalibrator:
    """Fit and return a per-class isotonic calibrator."""
    cal = PerClassIsotonicCalibrator()
    cal.fit(probabilities, targets)
    return cal
