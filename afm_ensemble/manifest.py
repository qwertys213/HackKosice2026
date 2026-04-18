from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from .constants import (
    CHANNEL_FILE_SUFFIXES,
    KNOWN_CHANNEL_KEYS,
    OPTIONAL_CHANNEL_KEYS,
    REQUIRED_CHANNEL_KEYS,
    WHITELISTED_METADATA_FIELDS,
    canonical_class_name,
    class_id_from_name,
    normalized_class_name,
    CLASS_NAME_TO_ID,
)
from .runtime import ensure_runtime_context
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


def _resolve_label_metadata(raw_class_name: str, allow_unlabeled: bool) -> tuple[str, str, int]:
    canonical_name = canonical_class_name(raw_class_name)
    if canonical_name not in CLASS_NAME_TO_ID:
        if not allow_unlabeled:
            raise KeyError(raw_class_name)
        return raw_class_name, "", -1
    return raw_class_name, normalized_class_name(raw_class_name), class_id_from_name(raw_class_name)


def _channel_path(meta_path: Path, sample_id: str, channel_key: str) -> str:
    column_key = "height2_path" if channel_key == "height_2" else f"{channel_key}_path"
    candidate = meta_path.with_name(f"{sample_id}{CHANNEL_FILE_SUFFIXES[channel_key]}")
    return str(candidate.resolve()) if candidate.exists() else ""


def build_manifest_row(meta_path: Path, allow_unlabeled: bool = True) -> dict[str, Any]:
    meta = load_json(meta_path)
    raw_class_name = meta_path.parent.name
    class_name, normalized_name, class_id = _resolve_label_metadata(raw_class_name, allow_unlabeled)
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
    canonical_name = canonical_class_name(raw_class_name)
    group_id = stem_before_last_dot(sample_id)
    group_key = f"{canonical_name}::{group_id}" if class_id >= 0 else group_id

    row = {
        "sample_id": sample_id,
        "class_name": raw_class_name,
        "canonical_class_name": canonical_name if class_id >= 0 else "",
        "normalized_class_name": normalized_name,
        "class_id": class_id,
        "group_id": group_id,
        "group_key": group_key,
        "metadata_path": str(meta_path.resolve()),
        "header_path": str(meta_path.with_name(f"{sample_id}__header.txt").resolve()),
        "width": width,
        "height": height,
        "scan_size_x_um": scan_size_x_um,
        "scan_size_y_um": scan_size_y_um,
        "pixel_size_x_um": pixel_size_x_um,
        "pixel_size_y_um": pixel_size_y_um,
        "available_channels": ",".join(sorted(channel_map)),
    }
    for channel_key in KNOWN_CHANNEL_KEYS:
        column_key = "height2_path" if channel_key == "height_2" else f"{channel_key}_path"
        row[column_key] = _channel_path(meta_path, sample_id, channel_key)
    row.update(extract_whitelisted_metadata(anchor))
    return row


def _required_path_column(channel_key: str) -> str:
    return "height2_path" if channel_key == "height_2" else f"{channel_key}_path"


def _summarize_manifest(manifest: pd.DataFrame) -> dict[str, Any]:
    labeled = manifest[manifest["class_id"] >= 0].copy()
    if labeled.empty:
        return {
            "samples": int(len(manifest)),
            "groups": int(manifest["group_key"].nunique()),
            "class_counts": {},
            "group_counts": {},
        }
    class_counts = labeled["class_name"].value_counts().to_dict()
    group_counts = (
        labeled.groupby(["class_name", "group_id"]).size().reset_index().groupby("class_name").size().to_dict()
    )
    return {
        "samples": int(len(manifest)),
        "groups": int(manifest["group_key"].nunique()),
        "class_counts": class_counts,
        "group_counts": group_counts,
        "normalized_class_counts": labeled["normalized_class_name"].value_counts().to_dict(),
    }


def prepare_manifest(
    config: dict[str, Any],
    dataset_root: str | Path | None = None,
    manifest_path: str | Path | None = None,
) -> pd.DataFrame:
    config = ensure_runtime_context(config)
    dataset_root_path = Path(dataset_root or config["data"]["dataset_root"])
    output_path = Path(manifest_path or config["data"]["manifest_path"])
    output_stats_path = (
        output_path.parent / f"{output_path.stem}.stats.json"
        if manifest_path is not None
        else Path(config["data"]["manifest_stats_path"])
    )
    drop_audit_path = (
        output_path.parent / f"{output_path.stem}.drop_audit.json"
        if manifest_path is not None
        else Path(config["data"]["manifest_drop_audit_path"])
    )
    ensure_dir(output_path.parent)

    rows: list[dict[str, Any]] = []
    for meta_path in sorted(dataset_root_path.rglob("*__metadata.json")):
        rows.append(
            build_manifest_row(
                meta_path,
                allow_unlabeled=bool(config["data"].get("allow_unlabeled_inference", True)),
            )
        )

    if not rows:
        raise FileNotFoundError(f"No metadata files found under {dataset_root_path}")

    manifest = pd.DataFrame(rows).sort_values(
        by=["class_id", "group_id", "sample_id"], kind="mergesort"
    ).reset_index(drop=True)
    required_channels = tuple(config["data"].get("required_channels", REQUIRED_CHANNEL_KEYS))

    kept_indices: list[int] = []
    drop_reasons: list[dict[str, Any]] = []
    for index, row in manifest.iterrows():
        missing_channels = []
        for channel_key in required_channels:
            column = _required_path_column(channel_key)
            if not row.get(column):
                missing_channels.append(channel_key)
                continue
            if not Path(str(row[column])).exists():
                missing_channels.append(channel_key)
        if missing_channels:
            drop_reasons.append(
                {
                    "sample_id": row["sample_id"],
                    "class_name": row["class_name"],
                    "group_key": row["group_key"],
                    "reason": "missing_required_channels",
                    "missing_channels": missing_channels,
                }
            )
            continue
        kept_indices.append(index)

    filtered = manifest.iloc[kept_indices].reset_index(drop=True)
    filtered.to_csv(output_path, index=False)
    save_json(output_stats_path, _summarize_manifest(filtered))

    dropped_by_reason: dict[str, int] = defaultdict(int)
    for entry in drop_reasons:
        missing_summary = ",".join(entry["missing_channels"])
        dropped_by_reason[f"{entry['reason']}::{missing_summary}"] += 1
    save_json(
        drop_audit_path,
        {
            "dataset_root": str(dataset_root_path.resolve()),
            "required_channels": list(required_channels),
            "optional_channels": list(config["data"].get("optional_channels", OPTIONAL_CHANNEL_KEYS)),
            "samples_before_filtering": int(len(manifest)),
            "samples_after_filtering": int(len(filtered)),
            "groups_after_filtering": int(filtered["group_key"].nunique()),
            "dropped_by_reason": dict(sorted(dropped_by_reason.items())),
            "dropped_samples": drop_reasons,
        },
    )
    return filtered


def load_manifest(
    config: dict[str, Any],
    manifest_path: str | Path | None = None,
) -> pd.DataFrame:
    config = ensure_runtime_context(config)
    target_path = Path(manifest_path or config["data"]["manifest_path"])
    if not target_path.exists():
        return prepare_manifest(config, manifest_path=target_path)
    return pd.read_csv(target_path, keep_default_na=False)
