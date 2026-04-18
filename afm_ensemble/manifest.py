from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from .constants import (
    CLASS_NAME_TO_ID,
    CLASS_NAME_TO_NORMALIZED,
    REQUIRED_CHANNEL_KEYS,
    WHITELISTED_METADATA_FIELDS,
)
from .utils import ensure_dir, load_json, parse_float, save_json


def stem_before_last_dot(sample_id: str) -> str:
    if "." not in sample_id:
        return sample_id
    return sample_id.rsplit(".", 1)[0]


def parse_scan_size(scan_size_text: str | None) -> tuple[float | None, float | None]:
    if not scan_size_text:
        return None, None
    values = re.findall(r"-?\d+(?:[.,]\d+)?", scan_size_text)
    if len(values) < 2:
        parsed = parse_float(scan_size_text)
        return parsed, parsed
    return parse_float(values[0]), parse_float(values[1])


def normalize_channel_key(name: str) -> str:
    sanitized = re.sub(r"[^A-Za-z0-9]+", "_", name.strip()).strip("_").lower()
    return sanitized or "channel"


def choose_anchor_metadata(channels: list[dict[str, Any]]) -> dict[str, Any]:
    for channel in channels:
        if channel["channel"] == "ZSensor":
            return channel
    return channels[0]


def parse_channel_index(channels: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    counts: defaultdict[str, int] = defaultdict(int)
    indexed: dict[str, dict[str, Any]] = {}
    for channel in channels:
        key = normalize_channel_key(channel["channel"])
        counts[key] += 1
        indexed_key = key if counts[key] == 1 else f"{key}_{counts[key]}"
        indexed[indexed_key] = channel
    return indexed


def extract_whitelisted_metadata(anchor_metadata: dict[str, Any]) -> dict[str, Any]:
    block = anchor_metadata.get("block_metadata", {})
    payload: dict[str, Any] = {}
    for raw_key, (column_name, column_type) in WHITELISTED_METADATA_FIELDS.items():
        value = block.get(raw_key)
        if column_type == "numeric":
            payload[column_name] = parse_float(value)
        else:
            payload[column_name] = str(value).strip() if value is not None else ""
    return payload


def build_manifest_row(meta_path: Path) -> dict[str, Any]:
    meta = load_json(meta_path)
    class_name = meta_path.parent.name
    normalized_class_name = CLASS_NAME_TO_NORMALIZED[class_name]
    class_id = CLASS_NAME_TO_ID[class_name]
    sample_id = meta_path.name.replace("__metadata.json", "")
    channels = meta["channels"]
    channel_map = parse_channel_index(channels)
    anchor = choose_anchor_metadata(channels)
    block = anchor["block_metadata"]
    scan_size_x_um, scan_size_y_um = parse_scan_size(block.get("Scan Size"))
    width = int(anchor["valid_width"])
    height = int(anchor["valid_height"])
    pixel_size_x_um = scan_size_x_um / width if scan_size_x_um and width else None
    pixel_size_y_um = scan_size_y_um / height if scan_size_y_um and height else None

    row = {
        "sample_id": sample_id,
        "class_name": class_name,
        "normalized_class_name": normalized_class_name,
        "class_id": class_id,
        "group_id": stem_before_last_dot(sample_id),
        "group_key": f"{class_name}::{stem_before_last_dot(sample_id)}",
        "metadata_path": str(meta_path.resolve()),
        "header_path": str(meta_path.with_name(f"{sample_id}__header.txt").resolve()),
        "zsensor_path": str(meta_path.with_name(f"{sample_id}__zsensor.tiff").resolve()),
        "amplitudeerror_path": str(
            meta_path.with_name(f"{sample_id}__amplitudeerror.tiff").resolve()
        ),
        "height_path": str(meta_path.with_name(f"{sample_id}__height.tiff").resolve()),
        "phase_path": "",
        "height2_path": "",
        "width": width,
        "height": height,
        "scan_size_x_um": scan_size_x_um,
        "scan_size_y_um": scan_size_y_um,
        "pixel_size_x_um": pixel_size_x_um,
        "pixel_size_y_um": pixel_size_y_um,
    }
    if "phase" in channel_map:
        row["phase_path"] = str(meta_path.with_name(f"{sample_id}__phase.tiff").resolve())
    if "height_2" in channel_map:
        row["height2_path"] = str(meta_path.with_name(f"{sample_id}__height_2.tiff").resolve())
    row.update(extract_whitelisted_metadata(anchor))
    return row


def prepare_manifest(config: dict[str, Any]) -> pd.DataFrame:
    dataset_root = Path(config["data"]["dataset_root"])
    manifest_path = Path(config["data"]["manifest_path"])
    ensure_dir(manifest_path.parent)

    rows: list[dict[str, Any]] = []
    for meta_path in sorted(dataset_root.rglob("*__metadata.json")):
        rows.append(build_manifest_row(meta_path))

    if not rows:
        raise FileNotFoundError(f"No metadata files found under {dataset_root}")

    manifest = pd.DataFrame(rows).sort_values(
        by=["class_id", "group_id", "sample_id"]
    ).reset_index(drop=True)

    missing_columns = [
        column
        for column in ("zsensor_path", "amplitudeerror_path", "height_path")
        if manifest[column].eq("").any()
    ]
    if missing_columns:
        raise ValueError(f"Required manifest columns missing values: {missing_columns}")

    for column in ("zsensor_path", "amplitudeerror_path", "height_path"):
        missing_paths = [path for path in manifest[column].tolist() if not Path(path).exists()]
        if missing_paths:
            raise FileNotFoundError(f"Missing channel files for {column}: {missing_paths[:3]}")

    manifest.to_csv(manifest_path, index=False)

    class_counts = manifest.groupby(["class_name", "group_id"]).size().reset_index()
    save_json(
        manifest_path.with_suffix(".stats.json"),
        {
            "samples": int(len(manifest)),
            "groups": int(manifest["group_key"].nunique()),
            "class_counts": manifest["class_name"].value_counts().to_dict(),
            "group_counts": class_counts.groupby("class_name").size().to_dict(),
        },
    )
    return manifest


def load_manifest(config: dict[str, Any]) -> pd.DataFrame:
    manifest_path = Path(config["data"]["manifest_path"])
    if not manifest_path.exists():
        return prepare_manifest(config)
    return pd.read_csv(manifest_path, keep_default_na=False)
