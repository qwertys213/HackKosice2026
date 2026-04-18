from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .augmentations import MicroscopyAugmenter
from .preprocessing import build_patch_input, build_whole_input, split_into_patch_bag


class AFMWholeScanDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, config: dict[str, Any], training: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.config = config
        self.training = training
        self.augmenter = (
            MicroscopyAugmenter(config["augmentations"]) if training else None
        )

    def __len__(self) -> int:
        return int(len(self.frame))

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index].to_dict()
        image = build_whole_input(row, self.config)
        if self.augmenter is not None:
            image = self.augmenter(image)
        return {
            "inputs": torch.from_numpy(image.astype(np.float32, copy=False)),
            "target": int(row["class_id"]),
            "sample_id": row["sample_id"],
            "group_key": row["group_key"],
        }


class AFMPatchBagDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, config: dict[str, Any], training: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.config = config
        self.training = training
        self.augmenter = (
            MicroscopyAugmenter(config["augmentations"]) if training else None
        )

    def __len__(self) -> int:
        return int(len(self.frame))

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index].to_dict()
        bag = build_patch_input(row, self.config)
        if self.augmenter is not None:
            channels = bag.shape[1]
            canvas_size = int(self.config["preprocessing"]["patch_canvas_size"])
            patch_size = int(self.config["preprocessing"]["patch_size"])
            grid = int(self.config["preprocessing"]["patch_grid"])
            canvas = np.zeros((channels, canvas_size, canvas_size), dtype=np.float32)
            patch_index = 0
            for row_index in range(grid):
                for col_index in range(grid):
                    top = row_index * patch_size
                    left = col_index * patch_size
                    canvas[:, top : top + patch_size, left : left + patch_size] = bag[patch_index]
                    patch_index += 1
            augmented = self.augmenter(canvas)
            bag = split_into_patch_bag(
                augmented,
                grid_size=grid,
                patch_size=patch_size,
            )
        return {
            "inputs": torch.from_numpy(bag.astype(np.float32, copy=False)),
            "target": int(row["class_id"]),
            "sample_id": row["sample_id"],
            "group_key": row["group_key"],
        }
