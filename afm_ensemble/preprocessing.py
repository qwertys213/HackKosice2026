from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
import tifffile

from .constants import REQUIRED_CHANNEL_KEYS


@lru_cache(maxsize=4096)
def load_tiff(path: str) -> np.ndarray:
    array = tifffile.imread(path)
    return np.asarray(array)


def load_required_stack(row: dict | object, channel_keys: Iterable[str] = REQUIRED_CHANNEL_KEYS) -> np.ndarray:
    arrays: list[np.ndarray] = []
    for key in channel_keys:
        path_value = row[f"{key}_path"] if isinstance(row, dict) else getattr(row, f"{key}_path")
        array = load_tiff(str(path_value)).astype(np.int16, copy=False)
        arrays.append(array)
    first_shape = arrays[0].shape
    if any(array.shape != first_shape for array in arrays[1:]):
        raise ValueError(f"Channel shapes do not match for sample {row['sample_id']}")
    return np.stack(arrays, axis=0)


def clip_and_scale_channel(channel: np.ndarray, lower_pct: float = 1.0, upper_pct: float = 99.0) -> np.ndarray:
    channel = channel.astype(np.float32, copy=False)
    low = float(np.percentile(channel, lower_pct))
    high = float(np.percentile(channel, upper_pct))
    if np.isclose(low, high):
        return np.zeros_like(channel, dtype=np.float32)
    clipped = np.clip(channel, low, high)
    scaled = (clipped - low) / (high - low)
    return scaled.astype(np.float32, copy=False)


def normalize_stack(stack: np.ndarray, lower_pct: float = 1.0, upper_pct: float = 99.0) -> np.ndarray:
    return np.stack(
        [clip_and_scale_channel(channel, lower_pct, upper_pct) for channel in stack],
        axis=0,
    ).astype(np.float32, copy=False)


def reflect_pad_to_square(stack: np.ndarray) -> np.ndarray:
    _, height, width = stack.shape
    size = max(height, width)
    pad_height = size - height
    pad_width = size - width
    top = pad_height // 2
    bottom = pad_height - top
    left = pad_width // 2
    right = pad_width - left
    mode = "reflect" if height > 1 and width > 1 else "edge"
    return np.pad(stack, ((0, 0), (top, bottom), (left, right)), mode=mode)


def resize_stack(stack: np.ndarray, size: int) -> np.ndarray:
    resized_channels: list[np.ndarray] = []
    for channel in stack:
        image = Image.fromarray(channel.astype(np.float32), mode="F")
        resized = image.resize((size, size), resample=Image.BILINEAR)
        resized_channels.append(np.array(resized, dtype=np.float32))
    return np.stack(resized_channels, axis=0)


def preprocess_stack(
    raw_stack: np.ndarray,
    output_size: int,
    lower_pct: float = 1.0,
    upper_pct: float = 99.0,
) -> np.ndarray:
    normalized = normalize_stack(raw_stack, lower_pct=lower_pct, upper_pct=upper_pct)
    squared = reflect_pad_to_square(normalized)
    resized = resize_stack(squared, output_size)
    resized = np.nan_to_num(resized, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(resized, 0.0, 1.0).astype(np.float32, copy=False)


def split_into_patch_bag(canvas: np.ndarray, grid_size: int = 4, patch_size: int = 256) -> np.ndarray:
    expected_size = grid_size * patch_size
    if canvas.shape[1] != expected_size or canvas.shape[2] != expected_size:
        raise ValueError(
            f"Canvas shape {canvas.shape[1:]} does not match {expected_size}x{expected_size}"
        )
    patches = []
    for row_index in range(grid_size):
        for col_index in range(grid_size):
            top = row_index * patch_size
            left = col_index * patch_size
            patches.append(canvas[:, top : top + patch_size, left : left + patch_size])
    return np.stack(patches, axis=0).astype(np.float32, copy=False)


def build_whole_input(row: dict | object, config: dict) -> np.ndarray:
    stack = load_required_stack(row)
    size = int(config["preprocessing"]["whole_image_size"])
    clip_percentiles = config["preprocessing"]["clip_percentiles"]
    return preprocess_stack(stack, size, clip_percentiles[0], clip_percentiles[1])


def build_patch_input(row: dict | object, config: dict) -> np.ndarray:
    stack = load_required_stack(row)
    canvas_size = int(config["preprocessing"]["patch_canvas_size"])
    clip_percentiles = config["preprocessing"]["clip_percentiles"]
    canvas = preprocess_stack(stack, canvas_size, clip_percentiles[0], clip_percentiles[1])
    grid = int(config["preprocessing"]["patch_grid"])
    patch_size = int(config["preprocessing"]["patch_size"])
    return split_into_patch_bag(canvas, grid_size=grid, patch_size=patch_size)


def summarize_channel(channel: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(channel.mean()),
        "std": float(channel.std()),
        "min": float(channel.min()),
        "max": float(channel.max()),
        "p01": float(np.percentile(channel, 1)),
        "p05": float(np.percentile(channel, 5)),
        "p25": float(np.percentile(channel, 25)),
        "p50": float(np.percentile(channel, 50)),
        "p75": float(np.percentile(channel, 75)),
        "p95": float(np.percentile(channel, 95)),
        "p99": float(np.percentile(channel, 99)),
    }

