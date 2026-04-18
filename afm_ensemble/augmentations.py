from __future__ import annotations

import random

import numpy as np


def _gaussian_blur(image: np.ndarray) -> np.ndarray:
    kernel = np.array(
        [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
        dtype=np.float32,
    )
    kernel /= kernel.sum()
    channels, height, width = image.shape
    padded = np.pad(image, ((0, 0), (1, 1), (1, 1)), mode="reflect")
    blurred = np.zeros_like(image)
    for row in range(3):
        for col in range(3):
            blurred += kernel[row, col] * padded[:, row : row + height, col : col + width]
    return blurred


class MicroscopyAugmenter:
    def __init__(self, config: dict):
        self.horizontal_flip = float(config.get("horizontal_flip", 0.5))
        self.vertical_flip = float(config.get("vertical_flip", 0.5))
        self.transpose = float(config.get("transpose", 0.25))
        self.rot90 = float(config.get("rot90", 0.5))
        self.noise = float(config.get("noise", 0.3))
        self.noise_std = float(config.get("noise_std", 0.02))
        self.blur = float(config.get("blur", 0.15))
        self.intensity_scale = float(config.get("intensity_scale", 0.15))
        self.intensity_shift = float(config.get("intensity_shift", 0.05))

    def __call__(self, image: np.ndarray) -> np.ndarray:
        augmented = np.array(image, copy=True)
        if random.random() < self.horizontal_flip:
            augmented = augmented[:, :, ::-1]
        if random.random() < self.vertical_flip:
            augmented = augmented[:, ::-1, :]
        if random.random() < self.transpose:
            augmented = np.transpose(augmented, (0, 2, 1))
        if random.random() < self.rot90:
            k = random.randint(0, 3)
            augmented = np.rot90(augmented, k=k, axes=(1, 2))

        if self.intensity_scale > 0:
            scales = 1.0 + np.random.uniform(
                -self.intensity_scale, self.intensity_scale, size=(augmented.shape[0], 1, 1)
            ).astype(np.float32)
            augmented = augmented * scales
        if self.intensity_shift > 0:
            shifts = np.random.uniform(
                -self.intensity_shift, self.intensity_shift, size=(augmented.shape[0], 1, 1)
            ).astype(np.float32)
            augmented = augmented + shifts
        if random.random() < self.noise and self.noise_std > 0:
            augmented = augmented + np.random.normal(
                0.0, self.noise_std, size=augmented.shape
            ).astype(np.float32)
        if random.random() < self.blur:
            augmented = _gaussian_blur(augmented)
        return np.clip(augmented, 0.0, 1.0).astype(np.float32, copy=False)

