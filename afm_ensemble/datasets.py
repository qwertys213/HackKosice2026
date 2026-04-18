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


class AFMWholeScanDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, config: dict[str, Any], training: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.config = config
        self.training = training
        self.augmenter = MicroscopyAugmenter(config["augmentations"]) if training else None

    def __len__(self) -> int:
        return int(len(self.frame))

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index].to_dict()
        image = build_whole_input(row, self.config)
        if self.augmenter is not None:
            image = self.augmenter(image)
        return {
            "inputs": torch.from_numpy(image.astype(np.float32, copy=False)),
            "target": _target_from_row(row),
            "sample_id": row["sample_id"],
            "group_key": row["group_key"],
        }


class AFMPatchBagDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, config: dict[str, Any], training: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.config = config
        self.training = training
        self.augmenter = MicroscopyAugmenter(config["augmentations"]) if training else None

    def __len__(self) -> int:
        return int(len(self.frame))

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index].to_dict()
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


class AFMMultiScaleDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, config: dict[str, Any], training: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.config = config
        self.training = training
        self.augmenter = MicroscopyAugmenter(config["augmentations"]) if training else None

    def __len__(self) -> int:
        return int(len(self.frame))

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index].to_dict()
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

