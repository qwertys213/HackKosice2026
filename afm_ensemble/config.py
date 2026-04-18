from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from .constants import DEFAULT_FAMILY_ORDER


DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 20260418,
    "profiles": {
        "default_profile": "baseline_3ch",
        "profiles_root": "configs/profiles",
    },
    "data": {
        "dataset_root": "TRAIN_SET_AI",
        "artifact_root": "artifacts/afm_ensemble",
        "required_channels": ["zsensor", "amplitudeerror", "height"],
        "optional_channels": ["phase", "height_2"],
        "allow_unlabeled_inference": True,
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
    "stacker_splits": {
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
        "cache_square_arrays": True,
        "cache_resized_arrays": True,
    },
    "training": {
        "device": None,
        "num_workers": 0,
        "max_epochs": 15,
        "patience": 4,
        "batch_size": 8,
        "patch_batch_size": 2,
        "multiscale_batch_size": 1,
        "learning_rate": 1e-4,
        "weight_decay": 1e-4,
        "label_smoothing": 0.05,
        "mixed_precision": True,
        "auto_backoff": True,
        "min_batch_size": 1,
        "max_gradient_accumulation": 16,
        "fallback_tabular_gpu_to_cpu": True,
    },
    "augmentations": {
        "train_repeats": 2,
        "horizontal_flip": 0.5,
        "vertical_flip": 0.5,
        "transpose": 0.25,
        "rot90": 0.5,
        "crop": 0.4,
        "crop_scale_min": 0.75,
        "crop_scale_max": 1.0,
        "noise": 0.3,
        "noise_std": 0.02,
        "blur": 0.15,
        "cutout": 0.15,
        "cutout_scale": 0.2,
        "channel_dropout": 0.05,
        "intensity_scale": 0.15,
        "intensity_shift": 0.05,
        "mixup_alpha": 0.4,
        "cutmix_alpha": 1.0,
        "mixup_prob": 0.5,
        "cutmix_prob": 0.5,
    },
    "inference": {
        "tta_enabled": False,
        "tta_mode": "d4",
    },
    "caching": {
        "enabled": True,
    },
    "reporting": {
        "write_markdown": True,
        "comparison_name": "comparison.csv",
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
        "channel_aware_convnext_tiny": {
            "type": "channel_aware_whole",
            "model_name": "convnext_tiny",
            "pretrained": True,
            "num_attention_heads": 4,
            "classifier_hidden_dim": 512,
        },
        "convnext_tiny_multiscale_mil": {
            "type": "multiscale_mil",
            "whole_model_name": "convnext_tiny",
            "patch_model_name": "convnext_tiny",
            "pretrained": True,
            "attention_hidden_dim": 256,
            "fusion_hidden_dim": 256,
        },
        "vit_small_multiscale_mil": {
            "type": "multiscale_mil",
            "whole_model_name": "vit_small_patch16_224",
            "patch_model_name": "vit_small_patch16_224",
            "pretrained": True,
            "attention_hidden_dim": 256,
            "fusion_hidden_dim": 256,
        },
        "lightgbm_texture": {
            "type": "lightgbm_texture",
            "num_boost_round": 500,
            "learning_rate": 0.03,
            "num_leaves": 63,
            "feature_fraction": 0.85,
            "bagging_fraction": 0.85,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "min_data_in_leaf": 2,
            "device_type": "cpu",
            "gpu_platform_id": -1,
            "gpu_device_id": -1,
            "gpu_use_dp": False,
        },
        "catboost_metadata": {
            "type": "catboost_metadata",
            "iterations": 600,
            "learning_rate": 0.03,
            "depth": 8,
            "l2_leaf_reg": 3.0,
            "task_type": "CPU",
            "devices": "",
        },
        "linear_texture": {
            "type": "linear_texture",
            "c": 1.0,
        },
        "linear_metadata": {
            "type": "linear_metadata",
            "c": 1.0,
        },
    },
    "stacker": {
        "families": list(DEFAULT_FAMILY_ORDER),
        "max_iter": 3000,
        "class_weight": "balanced",
        "c": 1.0,
        "shap_rfe_drop_fraction": 0.25,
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


def load_yaml_config(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    config_path = Path(path)
    if not config_path.exists():
        return {}
    return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}


def _resolve_mapping_paths(mapping: dict[str, Any], cwd: Path) -> dict[str, Any]:
    resolved: dict[str, Any] = {}
    for key, value in mapping.items():
        if isinstance(value, dict):
            resolved[key] = _resolve_mapping_paths(value, cwd)
        elif isinstance(value, list):
            resolved[key] = [
                str((cwd / item).resolve()) if isinstance(item, str) and (key.endswith("_path") or key.endswith("_root")) else item
                for item in value
            ]
        elif isinstance(value, str) and (key.endswith("_root") or key.endswith("_path")):
            resolved[key] = str((cwd / value).resolve())
        else:
            resolved[key] = value
    return resolved


def resolve_paths(config: dict[str, Any], cwd: Path) -> dict[str, Any]:
    return _resolve_mapping_paths(deepcopy(config), cwd)


def load_config(config_path: str | Path | None) -> dict[str, Any]:
    config = deepcopy(DEFAULT_CONFIG)
    if config_path:
        config = merge_dicts(config, load_yaml_config(config_path))
    return resolve_paths(config, Path.cwd())
