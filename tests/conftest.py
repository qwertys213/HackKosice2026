from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from afm_ensemble.config import DEFAULT_CONFIG, merge_dicts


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


def _make_config(tmp_path: Path, dataset_root: Path, overrides: dict | None = None) -> dict:
    base = deepcopy(DEFAULT_CONFIG)
    override = {
        "data": {
            "dataset_root": str(dataset_root),
            "artifact_root": str(tmp_path / "artifacts"),
            "manifest_path": str(tmp_path / "artifacts" / "manifest.csv"),
            "splits_path": str(tmp_path / "artifacts" / "splits.json"),
            "predictions_root": str(tmp_path / "artifacts" / "predictions"),
            "models_root": str(tmp_path / "artifacts" / "models"),
            "features_root": str(tmp_path / "artifacts" / "features"),
        }
    }
    if overrides:
        override = merge_dicts(override, overrides)
    return merge_dicts(base, override)


@pytest.fixture()
def plan_dataset(tmp_path: Path) -> tuple[Path, dict]:
    dataset_root = tmp_path / "TRAIN_SET_AI"
    group_layout = {
        "Diabetes": 4,
        "PGOV_Glaukom": 5,
        "SklerózaMultiplex": 6,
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
    class_names = [
        "Diabetes",
        "PGOV_Glaukom",
        "SklerózaMultiplex",
        "SucheOko",
        "ZdraviLudia",
    ]
    for class_index, class_name in enumerate(class_names):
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
                    "SklerózaMultiplex": 1,
                    "SucheOko": 1,
                    "ZdraviLudia": 1,
                },
            },
            "preprocessing": {
                "whole_image_size": 128,
                "patch_canvas_size": 256,
                "patch_grid": 4,
                "patch_size": 64,
                "texture_size": 128,
            },
            "training": {
                "device": "cpu",
                "max_epochs": 1,
                "patience": 1,
                "batch_size": 2,
                "patch_batch_size": 1,
                "num_workers": 0,
                "mixed_precision": False,
            },
            "families": {
                "convnext_small_whole": {"model_name": "resnet18", "pretrained": False},
                "efficientnetv2_s_whole": {"model_name": "resnet18", "pretrained": False},
                "swin_small_whole": {"model_name": "resnet18", "pretrained": False},
                "convnext_tiny_patch_mil": {"model_name": "resnet18", "pretrained": False},
                "vit_small_patch_mil": {"model_name": "resnet18", "pretrained": False},
                "lightgbm_texture": {"num_boost_round": 10},
                "catboost_metadata": {"iterations": 20},
            },
        },
    )
    return dataset_root, config
