from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from .constants import (
    CHANNEL_FILE_SUFFIXES,
    ID_TO_CLASS_NAME,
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


def _default_label_source(class_id: Any) -> str:
    try:
        return "ground_truth" if int(class_id) >= 0 else "unlabeled"
    except (TypeError, ValueError):
        return "unlabeled"


def _canonical_label_from_payload(payload: dict[str, Any]) -> tuple[str, str, int]:
    assigned_class_name = payload.get("class_name", payload.get("assigned_class_name", ""))
    if assigned_class_name:
        canonical_name = canonical_class_name(str(assigned_class_name))
        if canonical_name not in CLASS_NAME_TO_ID:
            raise KeyError(f"Unknown pseudo-label class name: {assigned_class_name}")
        return canonical_name, normalized_class_name(canonical_name), CLASS_NAME_TO_ID[canonical_name]

    assigned_class_id = payload.get("class_id", payload.get("assigned_class_id", ""))
    if assigned_class_id in {"", None}:
        raise KeyError("Pseudo-label payload must include class_name or class_id")
    class_id = int(assigned_class_id)
    if class_id not in ID_TO_CLASS_NAME:
        raise KeyError(f"Unknown pseudo-label class id: {class_id}")
    canonical_name = ID_TO_CLASS_NAME[class_id]
    return canonical_name, normalized_class_name(canonical_name), class_id


def load_pseudo_label_index(pseudo_label_root: str | Path | None) -> dict[str, dict[str, Any]]:
    if pseudo_label_root in {"", None}:
        return {}
    root = Path(pseudo_label_root)
    if not root.exists():
        return {}

    pseudo_labels: dict[str, dict[str, Any]] = {}
    for pseudo_path in sorted(root.rglob("*__pseudo_metadata.json")):
        payload = load_json(pseudo_path)
        sample_id = str(payload.get("sample_id") or pseudo_path.name.replace("__pseudo_metadata.json", ""))
        class_name, normalized_name, class_id = _canonical_label_from_payload(payload)
        pseudo_labels[sample_id] = {
            "class_name": class_name,
            "canonical_class_name": class_name,
            "normalized_class_name": normalized_name,
            "class_id": class_id,
            "confidence": parse_float(payload.get("confidence")),
            "pseudo_label_path": str(pseudo_path.resolve()),
        }
    return pseudo_labels


def apply_pseudo_labels(
    manifest: pd.DataFrame,
    pseudo_label_root: str | Path | None = None,
) -> pd.DataFrame:
    frame = manifest.copy()
    if "label_source" not in frame.columns:
        frame["label_source"] = frame["class_id"].map(_default_label_source)
    else:
        frame["label_source"] = frame["label_source"].replace("", pd.NA).fillna(
            frame["class_id"].map(_default_label_source)
        )
    if "pseudo_label_path" not in frame.columns:
        frame["pseudo_label_path"] = ""
    else:
        frame["pseudo_label_path"] = frame["pseudo_label_path"].fillna("").astype(str)
    if "pseudo_confidence" not in frame.columns:
        frame["pseudo_confidence"] = pd.Series([None] * len(frame), dtype="float64")
    else:
        frame["pseudo_confidence"] = pd.to_numeric(frame["pseudo_confidence"], errors="coerce")

    pseudo_index = load_pseudo_label_index(pseudo_label_root)
    if not pseudo_index:
        return frame

    for row_index, row in frame.iterrows():
        if _default_label_source(row.get("class_id", -1)) == "ground_truth":
            continue
        payload = pseudo_index.get(str(row["sample_id"]))
        if payload is None:
            continue
        frame.at[row_index, "class_name"] = payload["class_name"]
        frame.at[row_index, "canonical_class_name"] = payload["canonical_class_name"]
        frame.at[row_index, "normalized_class_name"] = payload["normalized_class_name"]
        frame.at[row_index, "class_id"] = payload["class_id"]
        frame.at[row_index, "group_key"] = f"{payload['canonical_class_name']}::{row['group_id']}"
        frame.at[row_index, "label_source"] = "pseudo"
        frame.at[row_index, "pseudo_label_path"] = payload["pseudo_label_path"]
        if payload["confidence"] is not None:
            frame.at[row_index, "pseudo_confidence"] = payload["confidence"]
    return frame


def _summarize_manifest(manifest: pd.DataFrame) -> dict[str, Any]:
    labeled = manifest[manifest["class_id"] >= 0].copy()
    if labeled.empty:
        return {
            "samples": int(len(manifest)),
            "groups": int(manifest["group_key"].nunique()),
            "class_counts": {},
            "group_counts": {},
            "ground_truth_samples": int((manifest.get("label_source", "") == "ground_truth").sum()),
            "pseudo_labeled_samples": int((manifest.get("label_source", "") == "pseudo").sum()),
            "unlabeled_samples": int((manifest.get("label_source", "") == "unlabeled").sum()),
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
        "ground_truth_samples": int((manifest.get("label_source", "") == "ground_truth").sum()),
        "pseudo_labeled_samples": int((manifest.get("label_source", "") == "pseudo").sum()),
        "unlabeled_samples": int((manifest.get("label_source", "") == "unlabeled").sum()),
    }


def prepare_manifest(
    config: dict[str, Any],
    dataset_root: str | Path | None = None,
    manifest_path: str | Path | None = None,
    pseudo_label_root: str | Path | None = None,
    include_pseudo_labels: bool = True,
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
    filtered = apply_pseudo_labels(filtered, pseudo_label_root=None)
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
    if not include_pseudo_labels:
        return filtered
    return apply_pseudo_labels(
        filtered,
        pseudo_label_root or config["data"].get("pseudo_labels_root"),
    )


def load_manifest(
    config: dict[str, Any],
    manifest_path: str | Path | None = None,
    pseudo_label_root: str | Path | None = None,
    include_pseudo_labels: bool = True,
) -> pd.DataFrame:
    config = ensure_runtime_context(config)
    target_path = Path(manifest_path or config["data"]["manifest_path"])
    if not target_path.exists():
        return prepare_manifest(
            config,
            manifest_path=target_path,
            pseudo_label_root=pseudo_label_root,
            include_pseudo_labels=include_pseudo_labels,
        )
    manifest = pd.read_csv(target_path, keep_default_na=False)
    if not include_pseudo_labels:
        return apply_pseudo_labels(manifest, pseudo_label_root=None)
    return apply_pseudo_labels(
        manifest,
        pseudo_label_root or config["data"].get("pseudo_labels_root"),
    )
