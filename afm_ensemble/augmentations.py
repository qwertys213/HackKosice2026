from __future__ import annotations

import random

import numpy as np
from PIL import Image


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


def _resize_stack(image: np.ndarray, output_height: int, output_width: int) -> np.ndarray:
    resized_channels: list[np.ndarray] = []
    for channel in image:
        pil_image = Image.fromarray(channel.astype(np.float32, copy=False), mode="F")
        resized = pil_image.resize((output_width, output_height), resample=Image.BILINEAR)
        resized_channels.append(np.asarray(resized, dtype=np.float32))
    return np.stack(resized_channels, axis=0).astype(np.float32, copy=False)


def _random_resized_crop(image: np.ndarray, min_scale: float, max_scale: float) -> np.ndarray:
    _, height, width = image.shape
    shortest_side = min(height, width)
    if shortest_side <= 1:
        return image
    max_scale = min(1.0, max(max_scale, min_scale))
    min_scale = min(max(min_scale, 0.1), max_scale)
    crop_size = max(1, int(round(shortest_side * random.uniform(min_scale, max_scale))))
    if crop_size >= height and crop_size >= width:
        return image
    max_top = max(0, height - crop_size)
    max_left = max(0, width - crop_size)
    top = random.randint(0, max_top) if max_top > 0 else 0
    left = random.randint(0, max_left) if max_left > 0 else 0
    cropped = image[:, top : top + crop_size, left : left + crop_size]
    return _resize_stack(cropped, output_height=height, output_width=width)


def _apply_cutout(image: np.ndarray, scale: float) -> np.ndarray:
    augmented = np.array(image, copy=True)
    _, height, width = augmented.shape
    cutout_height = max(1, int(round(height * scale)))
    cutout_width = max(1, int(round(width * scale)))
    top = random.randint(0, max(0, height - cutout_height)) if height > cutout_height else 0
    left = random.randint(0, max(0, width - cutout_width)) if width > cutout_width else 0
    fill = augmented.mean(axis=(1, 2), keepdims=True)
    augmented[:, top : top + cutout_height, left : left + cutout_width] = fill
    return augmented


def _random_rotate(image: np.ndarray) -> np.ndarray:
    angle = random.uniform(0.0, 360.0)
    rotated_channels = []
    for channel in image:
        pil_image = Image.fromarray(channel.astype(np.float32, copy=False), mode="F")
        rotated = pil_image.rotate(angle, resample=Image.BILINEAR, fillcolor=float(channel.mean()))
        rotated_channels.append(np.asarray(rotated, dtype=np.float32))
    return np.stack(rotated_channels, axis=0).astype(np.float32, copy=False)


def _random_quadrant_crop(image: np.ndarray) -> np.ndarray:
    channels, height, width = image.shape
    mid_h, mid_w = height // 2, width // 2
    quadrants = [
        (0, mid_h, 0, mid_w),           # top left
        (0, mid_h, mid_w, width),       # top right
        (mid_h, height, 0, mid_w),      # bottom left
        (mid_h, height, mid_w, width),  # bottom right
    ]
    r_start, r_end, c_start, c_end = random.choice(quadrants)
    cropped = image[:, r_start:r_end, c_start:c_end]
    return _resize_stack(cropped, output_height=height, output_width=width)


def _grid_shuffle(image: np.ndarray) -> np.ndarray:
    channels, height, width = image.shape
    mid_h, mid_w = height // 2, width // 2
    top_left = image[:, :mid_h, :mid_w]
    top_right = image[:, :mid_h, mid_w:]
    bottom_left = image[:, mid_h:, :mid_w]
    bottom_right = image[:, mid_h:, mid_w:]
    quads = [top_left, top_right, bottom_left, bottom_right]
    random.shuffle(quads)
    top_half = np.concatenate([quads[0], quads[1]], axis=2)
    bottom_half = np.concatenate([quads[2], quads[3]], axis=2)
    shuffled = np.concatenate([top_half, bottom_half], axis=1)
    if shuffled.shape != image.shape:
        return _resize_stack(shuffled, output_height=height, output_width=width)
    return shuffled


class MicroscopyAugmenter:
    def __init__(self, config: dict):
        self.horizontal_flip = float(config.get("horizontal_flip", 0.5))
        self.vertical_flip = float(config.get("vertical_flip", 0.5))
        self.transpose = float(config.get("transpose", 0.25))
        self.rot90 = float(config.get("rot90", 0.5))
        self.arbitrary_rotation = float(config.get("arbitrary_rotation_prob", 0.0))
        self.quadrant_crop = float(config.get("quadrant_crop_prob", 0.0))
        self.grid_shuffle = float(config.get("grid_shuffle_prob", 0.0))
        self.crop = float(config.get("crop", 0.4))
        self.crop_scale_min = float(config.get("crop_scale_min", 0.75))
        self.crop_scale_max = float(config.get("crop_scale_max", 1.0))
        self.noise = float(config.get("noise", 0.3))
        self.noise_std = float(config.get("noise_std", 0.02))
        self.blur = float(config.get("blur", 0.15))
        self.cutout = float(config.get("cutout", 0.15))
        self.cutout_scale = float(config.get("cutout_scale", 0.2))
        self.channel_dropout = float(config.get("channel_dropout", 0.0))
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
        
        # Rotations
        if random.random() < self.arbitrary_rotation:
            augmented = _random_rotate(augmented)
        elif random.random() < self.rot90:
            k = random.randint(1, 3)
            augmented = np.rot90(augmented, k=k, axes=(1, 2))
            
        # Splitting / Shuffling
        if random.random() < self.quadrant_crop:
            augmented = _random_quadrant_crop(augmented)
        if random.random() < self.grid_shuffle:
            augmented = _grid_shuffle(augmented)

        if random.random() < self.crop and self.crop_scale_min < 1.0:
            augmented = _random_resized_crop(augmented, self.crop_scale_min, self.crop_scale_max)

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
        if random.random() < self.cutout and self.cutout_scale > 0:
            augmented = _apply_cutout(augmented, scale=min(max(self.cutout_scale, 0.01), 0.8))
        if random.random() < self.channel_dropout and augmented.shape[0] > 1:
            channel_index = random.randrange(augmented.shape[0])
            fill_value = float(augmented.mean())
            augmented[channel_index] = fill_value
        return np.clip(augmented, 0.0, 1.0).astype(np.float32, copy=False)
