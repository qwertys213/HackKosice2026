from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from afm_ensemble.config import DEFAULT_CONFIG, merge_dicts
from afm_ensemble.runtime import ensure_runtime_context


CLASS_NAMES = [
    "Diabetes",
    "PGOV_Glaukom",
    "Skler\u00f3zaMultiplex",
    "SucheOko",
    "ZdraviLudia",
]


def _write_scan_sample(
    sample_dir: Path,
    class_name: str,
    sample_id: str,
    class_index: int,
    height: int = 96,
    width: int = 88,
    include_phase: bool = True,
    include_height_2: bool = False,
) -> None:
    sample_dir.mkdir(parents=True, exist_ok=True)
    yy, xx = np.meshgrid(
        np.linspace(0, 1, height, dtype=np.float32),
        np.linspace(0, 1, width, dtype=np.float32),
        indexing="ij",
    )
    base = (class_index + 1) * 250
    zsensor = ((yy + xx) * 1000 + base).astype(np.int16)
    amplitude = ((yy * 0.75 + xx * 0.25) * 800 + base * 0.5).astype(np.int16)
    height_map = ((yy - xx) * 900 + base * 1.5).astype(np.int16)
    phase = (((np.sin(xx * np.pi) + np.cos(yy * np.pi)) * 400) + base).astype(np.int16)
    height_2 = (height_map + 120).astype(np.int16)

    tifffile.imwrite(sample_dir / f"{sample_id}__zsensor.tiff", zsensor)
    tifffile.imwrite(sample_dir / f"{sample_id}__amplitudeerror.tiff", amplitude)
    tifffile.imwrite(sample_dir / f"{sample_id}__height.tiff", height_map)
    channels = [
        ("ZSensor", "Height Sensor"),
        ("AmplitudeError", "Amplitude Error"),
        ("Height", "Height"),
    ]
    if include_phase:
        tifffile.imwrite(sample_dir / f"{sample_id}__phase.tiff", phase)
        channels.insert(2, ("Phase", "Phase"))
    if include_height_2:
        tifffile.imwrite(sample_dir / f"{sample_id}__height_2.tiff", height_2)
        channels.append(("Height", "Height"))

    json_channels = []
    for channel_name, label in channels:
        json_channels.append(
            {
                "channel": channel_name,
                "label": label,
                "offset": 0,
                "length": int(height * width * 2),
                "bytes_per_pixel": 2,
                "width": width,
                "height": height,
                "valid_x": 0,
                "valid_y": 0,
                "valid_width": width,
                "valid_height": height,
                "block_metadata": {
                    "Scan Size": "92.5 92.5 ~m",
                    "Start context": "OL1BIG",
                    "Data type": "AFM",
                    "Frame direction": "Down",
                    "Capture start line": "0",
                    "Color Table Index": "12",
                    "Aspect Ratio": "1:1",
                    "Scan Line": "Main",
                    "Line Direction": "Retrace",
                    "Highpass": "0",
                    "Lowpass": "0",
                    "Realtime Planefit": "Line",
                    "Offline Planefit": "None",
                    "Bytes/pixel": "2",
                    "Valid data start X": "0",
                    "Valid data start Y": "0",
                    "Valid data len X": str(width),
                    "Valid data len Y": str(height),
                    "Tip x width correction factor": "1",
                    "Tip y width correction factor": "1",
                    "Tip x width correction factor sigma": "1",
                    "Tip y width correction factor sigma": "1",
                },
            }
        )

    metadata = {
        "source_file": sample_id,
        "source_relative_path": f"{class_name}\\{sample_id}",
        "channel_count": len(json_channels),
        "channels": json_channels,
    }
    (sample_dir / f"{sample_id}__metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (sample_dir / f"{sample_id}__header.txt").write_text("\\*Synthetic header\n", encoding="utf-8")


def _make_config(
    tmp_path: Path,
    dataset_root: Path,
    overrides: dict | None = None,
    experiment: str = "default",
    profile: str = "baseline_3ch",
) -> dict:
    base = deepcopy(DEFAULT_CONFIG)
    override = {
        "profiles": {
            "profiles_root": str((Path.cwd() / "configs" / "profiles").resolve()),
            "default_profile": profile,
        },
        "data": {
            "dataset_root": str(dataset_root.resolve()),
            "artifact_root": str((tmp_path / "artifacts").resolve()),
        },
    }
    if overrides:
        override = merge_dicts(override, overrides)
    return ensure_runtime_context(
        merge_dicts(base, override),
        experiment=experiment,
        profile=profile,
    )


@pytest.fixture()
def plan_dataset(tmp_path: Path) -> tuple[Path, dict]:
    dataset_root = tmp_path / "TRAIN_SET_AI"
    group_layout = {
        "Diabetes": 4,
        "PGOV_Glaukom": 5,
        "Skler\u00f3zaMultiplex": 6,
        "SucheOko": 2,
        "ZdraviLudia": 5,
    }
    for class_index, (class_name, num_groups) in enumerate(group_layout.items()):
        for group_index in range(num_groups):
            group_name = f"{class_name[:2]}G{group_index:02d}"
            for scan_index in range(2):
                sample_id = f"{group_name}.{scan_index:03d}"
                _write_scan_sample(
                    dataset_root / class_name,
                    class_name,
                    sample_id,
                    class_index,
                    include_phase=True,
                    include_height_2=(class_name == "Diabetes" and group_index == 0),
                )
    return dataset_root, _make_config(tmp_path, dataset_root)


@pytest.fixture()
def smoke_dataset(tmp_path: Path) -> tuple[Path, dict]:
    dataset_root = tmp_path / "TRAIN_SET_AI"
    for class_index, class_name in enumerate(CLASS_NAMES):
        for group_index in range(2):
            group_name = f"{class_name[:2]}S{group_index:02d}"
            for scan_index in range(2):
                sample_id = f"{group_name}.{scan_index:03d}"
                _write_scan_sample(
                    dataset_root / class_name,
                    class_name,
                    sample_id,
                    class_index,
                    include_phase=True,
                    include_height_2=(class_name == "Diabetes" and group_index == 0),
                )
    config = _make_config(
        tmp_path,
        dataset_root,
        overrides={
            "splits": {
                "num_splits": 2,
                "validation_group_quotas": {
                    "Diabetes": 1,
                    "PGOV_Glaukom": 1,
                    "Skler\u00f3zaMultiplex": 1,
                    "SucheOko": 1,
                    "ZdraviLudia": 1,
                },
            },
            "stacker_splits": {
                "num_splits": 2,
                "validation_group_quotas": {
                    "Diabetes": 1,
                    "PGOV_Glaukom": 1,
                    "Skler\u00f3zaMultiplex": 1,
                    "SucheOko": 1,
                    "ZdraviLudia": 1,
                },
            },
            "preprocessing": {
                "whole_image_size": 64,
                "patch_canvas_size": 128,
                "patch_grid": 4,
                "patch_size": 32,
                "texture_size": 64,
            },
            "training": {
                "device": "cpu",
                "max_epochs": 1,
                "patience": 1,
                "batch_size": 2,
                "patch_batch_size": 1,
                "multiscale_batch_size": 1,
                "num_workers": 0,
                "mixed_precision": False,
                "auto_backoff": True,
            },
            "families": {
                "convnext_small_whole": {"model_name": "resnet18", "pretrained": False},
                "efficientnetv2_s_whole": {"model_name": "resnet18", "pretrained": False},
                "swin_small_whole": {"model_name": "resnet18", "pretrained": False},
                "convnext_tiny_patch_mil": {"model_name": "resnet18", "pretrained": False},
                "vit_small_patch_mil": {"model_name": "resnet18", "pretrained": False},
                "convnext_tiny_multiscale_mil": {
                    "whole_model_name": "resnet18",
                    "patch_model_name": "resnet18",
                    "pretrained": False,
                },
                "vit_small_multiscale_mil": {
                    "whole_model_name": "resnet18",
                    "patch_model_name": "resnet18",
                    "pretrained": False,
                },
                "lightgbm_texture": {"num_boost_round": 10},
                "catboost_metadata": {"iterations": 20},
            },
            "stacker": {
                "max_iter": 200,
            },
        },
    )
    return dataset_root, config

