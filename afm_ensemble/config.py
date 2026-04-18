from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from .constants import DEFAULT_FAMILY_ORDER


DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 20260418,
    "data": {
        "dataset_root": "TRAIN_SET_AI",
        "artifact_root": "artifacts/afm_ensemble",
        "manifest_path": "artifacts/afm_ensemble/manifest.csv",
        "splits_path": "artifacts/afm_ensemble/splits.json",
        "predictions_root": "artifacts/afm_ensemble/predictions",
        "models_root": "artifacts/afm_ensemble/models",
        "features_root": "artifacts/afm_ensemble/features",
        "required_channels": ["zsensor", "amplitudeerror", "height"],
        "optional_channels": ["phase", "height_2"],
    },
    "splits": {
        "num_splits": 10,
        "validation_group_quotas": {
            "Diabetes": 1,
            "PGOV_Glaukom": 1,
            "SklerózaMultiplex": 2,
            "SucheOko": 1,
            "ZdraviLudia": 4,
        },
    },
    "preprocessing": {
        "whole_image_size": 384,
        "patch_canvas_size": 1024,
        "patch_grid": 4,
        "patch_size": 256,
        "clip_percentiles": [1.0, 99.0],
        "texture_size": 512,
    },
    "training": {
        "device": None,
        "num_workers": 0,
        "max_epochs": 15,
        "patience": 4,
        "batch_size": 8,
        "patch_batch_size": 2,
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "label_smoothing": 0.05,
        "mixed_precision": True,
    },
    "augmentations": {
        "horizontal_flip": 0.5,
        "vertical_flip": 0.5,
        "transpose": 0.25,
        "rot90": 0.5,
        "noise": 0.3,
        "noise_std": 0.02,
        "blur": 0.15,
        "intensity_scale": 0.15,
        "intensity_shift": 0.05,
    },
    "families": {
        "convnext_small_whole": {
            "type": "whole_image",
            "model_name": "convnext_small",
            "pretrained": True,
        },
        "efficientnetv2_s_whole": {
            "type": "whole_image",
            "model_name": "tf_efficientnetv2_s",
            "pretrained": True,
        },
        "swin_small_whole": {
            "type": "whole_image",
            "model_name": "swin_small_patch4_window7_224",
            "pretrained": True,
        },
        "convnext_tiny_patch_mil": {
            "type": "patch_mil",
            "model_name": "convnext_tiny",
            "pretrained": True,
            "attention_hidden_dim": 256,
        },
        "vit_small_patch_mil": {
            "type": "patch_mil",
            "model_name": "vit_small_patch16_224",
            "pretrained": True,
            "attention_hidden_dim": 256,
        },
        "lightgbm_texture": {
            "type": "lightgbm_texture",
            "num_boost_round": 200,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "feature_fraction": 0.85,
            "bagging_fraction": 0.85,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
        },
        "catboost_metadata": {
            "type": "catboost_metadata",
            "iterations": 250,
            "learning_rate": 0.05,
            "depth": 6,
            "l2_leaf_reg": 3.0,
        },
    },
    "stacker": {
        "families": list(DEFAULT_FAMILY_ORDER),
        "max_iter": 3000,
        "class_weight": "balanced",
    },
}


def merge_dicts(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_dicts(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: str | Path | None) -> dict[str, Any]:
    config = deepcopy(DEFAULT_CONFIG)
    if config_path:
        path = Path(config_path)
        if path.exists():
            loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            config = merge_dicts(config, loaded)
    return resolve_paths(config, Path.cwd())


def resolve_paths(config: dict[str, Any], cwd: Path) -> dict[str, Any]:
    resolved = deepcopy(config)
    for section in ("data",):
        for key, value in resolved.get(section, {}).items():
            if key.endswith("_root") or key.endswith("_path"):
                resolved[section][key] = str((cwd / value).resolve())
    return resolved

