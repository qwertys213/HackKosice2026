"""
Mixup and CutMix augmentation with soft-label aware Focal Loss.

Standard augmentation flips/crops images but keeps hard class labels.
Mixup and CutMix instead blend TWO training samples together,
forcing the model to output smooth probability distributions rather
than spiky one-hot predictions. This dramatically improves calibration
and generalisation, especially for rare classes.

Key innovations here:
- Minority-biased pairing: rare classes (SucheOko, Diabetes) are
  paired with other classes at elevated probability, ensuring their
  boundary with every other class is learned.
- SoftFocalLoss: extends standard Focal Loss to handle soft
  probability-vector targets produced by Mixup/CutMix.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sample_beta(alpha: float) -> float:
    """Sample lambda ~ Beta(alpha, alpha). Returns 1.0 if alpha <= 0."""
    if alpha <= 0.0:
        return 1.0
    return float(np.random.beta(alpha, alpha))


def _build_minority_pairs(
    targets: torch.Tensor,
    minority_class_ids: set[int],
    device: torch.device,
) -> torch.Tensor:
    """
    Build pairing index array for Mixup/CutMix with minority-class bias.

    For each sample:
    - If the sample belongs to a MAJORITY class, try to pair it with a
      MINORITY-class sample (60% probability). This forces learning
      the majority ↔ minority decision boundary.
    - If the sample belongs to a MINORITY class, pair it with any
      sample of a DIFFERENT class (always). This prevents minority
      samples from only seeing themselves.
    - Fall back to random shuffle if no candidates are available.
    """
    n = len(targets)
    targets_np = targets.cpu().numpy()
    minority_mask = np.isin(targets_np, list(minority_class_ids))
    minority_indices = np.where(minority_mask)[0]
    pairs = np.random.permutation(n)  # default: random shuffle

    if len(minority_indices) > 0:
        for i in range(n):
            if not minority_mask[i]:
                # Majority sample: pair with a minority sample most of the time
                if random.random() < 0.6:
                    pairs[i] = int(np.random.choice(minority_indices))
            else:
                # Minority sample: pair with any OTHER class
                other = np.where(targets_np != targets_np[i])[0]
                if len(other) > 0:
                    pairs[i] = int(np.random.choice(other))

    return torch.tensor(pairs, dtype=torch.long, device=device)


def _rand_bbox(height: int, width: int, lam: float) -> tuple[int, int, int, int]:
    """Compute a random bounding box for CutMix given a lambda ratio."""
    cut_ratio = (1.0 - lam) ** 0.5
    cut_h = int(height * cut_ratio)
    cut_w = int(width * cut_ratio)
    cx = random.randint(0, width)
    cy = random.randint(0, height)
    top = max(0, cy - cut_h // 2)
    left = max(0, cx - cut_w // 2)
    bottom = min(height, top + cut_h)
    right = min(width, left + cut_w)
    return top, left, bottom, right


# ---------------------------------------------------------------------------
# Core Mixup / CutMix class
# ---------------------------------------------------------------------------

class MixupCutMix:
    """
    Applies Mixup or CutMix to a mini-batch at training time.

    Mixup:   x̃ = λ·x_i + (1−λ)·x_j
    CutMix:  paste a rectangular crop from x_j into x_i

    In both cases the targets become soft probability vectors:
        ỹ = λ·onehot(y_i) + (1−λ)·onehot(y_j)

    Args:
        num_classes:       Total number of output classes.
        mixup_alpha:       Beta distribution alpha for Mixup (0 = disabled).
        cutmix_alpha:      Beta distribution alpha for CutMix (0 = disabled).
        mixup_prob:        Probability of applying Mixup to a given batch.
        cutmix_prob:       Probability of applying CutMix to a given batch.
        minority_class_ids: Class IDs to treat as minority for biased pairing.
    """

    def __init__(
        self,
        num_classes: int,
        mixup_alpha: float = 0.4,
        cutmix_alpha: float = 1.0,
        mixup_prob: float = 0.5,
        cutmix_prob: float = 0.5,
        minority_class_ids: set[int] | None = None,
    ):
        self.num_classes = num_classes
        self.mixup_alpha = mixup_alpha
        self.cutmix_alpha = cutmix_alpha
        self.mixup_prob = mixup_prob
        self.cutmix_prob = cutmix_prob
        self.minority_class_ids: set[int] = minority_class_ids or set()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _one_hot(self, targets: torch.Tensor) -> torch.Tensor:
        """Convert integer target tensor to one-hot float matrix."""
        return torch.zeros(
            len(targets), self.num_classes, device=targets.device, dtype=torch.float32
        ).scatter_(1, targets.unsqueeze(1).long(), 1.0)

    def _pairs(self, targets: torch.Tensor) -> torch.Tensor:
        return _build_minority_pairs(targets, self.minority_class_ids, targets.device)

    # ------------------------------------------------------------------
    # Augmentation routines
    # ------------------------------------------------------------------

    def apply_mixup(
        self,
        images: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lam = _sample_beta(self.mixup_alpha)
        pairs = self._pairs(targets)
        mixed = lam * images + (1.0 - lam) * images[pairs]
        soft = lam * self._one_hot(targets) + (1.0 - lam) * self._one_hot(targets[pairs])
        return mixed, soft

    def apply_cutmix(
        self,
        images: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lam = _sample_beta(self.cutmix_alpha)
        pairs = self._pairs(targets)
        h, w = images.shape[-2], images.shape[-1]
        top, left, bottom, right = _rand_bbox(h, w, lam)
        mixed = images.clone()
        mixed[:, :, top:bottom, left:right] = images[pairs, :, top:bottom, left:right]
        # Recalculate actual lambda from box area
        actual_lam = 1.0 - float((bottom - top) * (right - left)) / float(h * w)
        soft = actual_lam * self._one_hot(targets) + (1.0 - actual_lam) * self._one_hot(targets[pairs])
        return mixed, soft

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def __call__(
        self,
        images: torch.Tensor,
        targets: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Returns (possibly_mixed_images, soft_targets_or_None).

        soft_targets is None when neither augmentation was applied,
        signalling the downstream loss to use hard labels.
        """
        total_prob = self.mixup_prob + self.cutmix_prob
        if total_prob <= 0.0:
            return images, None

        r = random.random()
        mixup_threshold = self.mixup_prob / total_prob * min(total_prob, 1.0)

        if r < mixup_threshold:
            return self.apply_mixup(images, targets)
        if r < min(total_prob, 1.0):
            return self.apply_cutmix(images, targets)
        return images, None


# ---------------------------------------------------------------------------
# Soft-label aware Focal Loss (replaces FocalLoss from training.py)
# ---------------------------------------------------------------------------

class SoftFocalLoss(nn.Module):
    """
    Focal Loss supporting both hard integer targets and soft probability targets.

    When soft_targets is provided (from Mixup/CutMix):
      - Computes per-sample confidence as max(softmax(logits))
      - Applies focal modulation: (1 - p_max)^gamma
      - Cross-entropy uses KL divergence against soft label distribution
      - Optional class-frequency weighting applied via dominant-class lookup

    When soft_targets is None:
      - Falls back to standard focal loss with hard integer targets
      - Identical behaviour to the previous FocalLoss implementation

    Args:
        weight:          Per-class loss weight tensor (inverse-frequency).
        gamma:           Focal modulating exponent (higher = more focus on hard).
        label_smoothing: Epsilon for label smoothing (applied to soft targets too).
    """

    def __init__(
        self,
        weight: torch.Tensor | None = None,
        gamma: float = 2.5,
        label_smoothing: float = 0.05,
    ):
        super().__init__()
        self.weight = weight
        self.gamma = gamma
        self.label_smoothing = label_smoothing

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        soft_targets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if soft_targets is not None:
            return self._soft_forward(inputs, targets, soft_targets)
        return self._hard_forward(inputs, targets)

    def _hard_forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            inputs,
            targets,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        pt = torch.exp(-ce)
        return ((1.0 - pt) ** self.gamma * ce).mean()

    def _soft_forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor,
        soft_targets: torch.Tensor,
    ) -> torch.Tensor:
        n_classes = soft_targets.shape[1]

        # Apply label smoothing to soft targets
        if self.label_smoothing > 0.0:
            soft_targets = (
                (1.0 - self.label_smoothing) * soft_targets
                + self.label_smoothing / n_classes
            )

        # Log-softmax for numerical stability
        log_probs = F.log_softmax(inputs, dim=1)
        probs = log_probs.exp().detach()

        # Focal weight: based on the model's max confidence
        max_prob = probs.max(dim=1).values
        focal_weight = (1.0 - max_prob) ** self.gamma  # [B]

        # Cross-entropy against soft distribution: -sum(q * log(p))
        ce = -(soft_targets * log_probs).sum(dim=1)  # [B]

        # Per-class weighting via dominant class of soft label
        if self.weight is not None:
            dominant = soft_targets.argmax(dim=1)
            class_w = self.weight[dominant]
            ce = ce * class_w

        return (focal_weight * ce).mean()


# ---------------------------------------------------------------------------
# Helper to build MixupCutMix from config + manifest
# ---------------------------------------------------------------------------

def build_mixup_cutmix(
    config: dict[str, Any],
    train_frame: "Any",  # pd.DataFrame
    num_classes: int,
) -> MixupCutMix:
    """
    Instantiate MixupCutMix with minority classes determined dynamically
    from the training-set class distribution.

    Classes with fewer samples than the median count are considered minority.
    """
    aug_cfg = config.get("augmentations", {})
    mixup_alpha = float(aug_cfg.get("mixup_alpha", 0.4))
    cutmix_alpha = float(aug_cfg.get("cutmix_alpha", 1.0))
    mixup_prob = float(aug_cfg.get("mixup_prob", 0.5))
    cutmix_prob = float(aug_cfg.get("cutmix_prob", 0.5))

    counts = train_frame["class_id"].value_counts().to_dict()
    median_count = float(np.median(list(counts.values())))
    minority_class_ids = {cls_id for cls_id, cnt in counts.items() if cnt < median_count}

    return MixupCutMix(
        num_classes=num_classes,
        mixup_alpha=mixup_alpha,
        cutmix_alpha=cutmix_alpha,
        mixup_prob=mixup_prob,
        cutmix_prob=cutmix_prob,
        minority_class_ids=minority_class_ids,
    )
