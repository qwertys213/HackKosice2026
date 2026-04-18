from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .augmentations import MicroscopyAugmenter
from .preprocessing import (
    build_multiscale_inputs,
    build_patch_canvas,
    build_patch_input,
    build_whole_input,
    split_into_patch_bag,
)


def _target_from_row(row: dict[str, Any]) -> int:
    value = row.get("class_id", -1)
    return int(value) if value not in {"", None} else -1


class _BaseAFMDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, config: dict[str, Any], training: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.config = config
        self.training = training
        self.augmenter = MicroscopyAugmenter(config["augmentations"]) if training else None
        repeat_factor = int(config["augmentations"].get("train_repeats", 1)) if training else 1
        self.repeat_factor = max(1, repeat_factor)

    def __len__(self) -> int:
        return int(len(self.frame) * self.repeat_factor)

    def _row_for_index(self, index: int) -> dict[str, Any]:
        base_index = index % len(self.frame)
        return self.frame.iloc[base_index].to_dict()

    def expand_sample_weights(self, weights: np.ndarray) -> np.ndarray:
        if self.repeat_factor <= 1:
            return weights.astype(np.float32, copy=False)
        return np.tile(weights, self.repeat_factor).astype(np.float32, copy=False)


class AFMWholeScanDataset(_BaseAFMDataset):
    def __init__(self, frame: pd.DataFrame, config: dict[str, Any], training: bool = False):
        super().__init__(frame, config, training=training)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self._row_for_index(index)
        image = build_whole_input(row, self.config)
        if self.augmenter is not None:
            image = self.augmenter(image)
        return {
            "inputs": torch.from_numpy(image.astype(np.float32, copy=False)),
            "target": _target_from_row(row),
            "sample_id": row["sample_id"],
            "group_key": row["group_key"],
        }


class AFMPatchBagDataset(_BaseAFMDataset):
    def __init__(self, frame: pd.DataFrame, config: dict[str, Any], training: bool = False):
        super().__init__(frame, config, training=training)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self._row_for_index(index)
        if self.augmenter is None:
            bag = build_patch_input(row, self.config)
        else:
            canvas = build_patch_canvas(row, self.config)
            augmented = self.augmenter(canvas)
            bag = split_into_patch_bag(
                augmented,
                grid_size=int(self.config["preprocessing"]["patch_grid"]),
                patch_size=int(self.config["preprocessing"]["patch_size"]),
            )
        return {
            "inputs": torch.from_numpy(bag.astype(np.float32, copy=False)),
            "target": _target_from_row(row),
            "sample_id": row["sample_id"],
            "group_key": row["group_key"],
        }


class AFMMultiScaleDataset(_BaseAFMDataset):
    def __init__(self, frame: pd.DataFrame, config: dict[str, Any], training: bool = False):
        super().__init__(frame, config, training=training)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self._row_for_index(index)
        whole_image, patch_bag = build_multiscale_inputs(row, self.config)
        if self.augmenter is not None:
            whole_image = self.augmenter(whole_image)
            canvas = build_patch_canvas(row, self.config)
            canvas = self.augmenter(canvas)
            patch_bag = split_into_patch_bag(
                canvas,
                grid_size=int(self.config["preprocessing"]["patch_grid"]),
                patch_size=int(self.config["preprocessing"]["patch_size"]),
            )
        return {
            "whole_inputs": torch.from_numpy(whole_image.astype(np.float32, copy=False)),
            "patch_inputs": torch.from_numpy(patch_bag.astype(np.float32, copy=False)),
            "target": _target_from_row(row),
            "sample_id": row["sample_id"],
            "group_key": row["group_key"],
        }
