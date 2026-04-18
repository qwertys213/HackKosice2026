from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from .constants import CLASS_NAME_TO_ID, ID_TO_CLASS_NAME
from .manifest import load_manifest
from .runtime import ensure_runtime_context
from .utils import load_json, save_json, stable_order_key


def _split_settings(config: dict[str, Any], split_kind: str) -> tuple[dict[str, Any], Path]:
    if split_kind == "outer":
        return config["splits"], Path(config["data"]["outer_splits_path"])
    if split_kind == "stacker":
        return config["stacker_splits"], Path(config["data"]["stacker_splits_path"])
    raise ValueError(f"Unsupported split kind: {split_kind}")


def _choose_validation_groups(
    groups: list[str],
    quota: int,
    selection_counts: dict[str, int],
    last_selected_split: dict[str, int],
    seed: int,
) -> list[str]:
    if quota > len(groups):
        raise ValueError(f"Quota {quota} is larger than available groups {len(groups)}")
    ranked = sorted(
        groups,
        key=lambda group: (
            selection_counts[group],
            last_selected_split[group],
            stable_order_key(group, seed),
        ),
    )
    return ranked[:quota]


def _build_split_audit_payload(
    split_kind: str,
    splits: list[dict[str, Any]],
    selection_counts: dict[str, int],
    quotas: dict[str, int],
) -> dict[str, Any]:
    return {
        "split_kind": split_kind,
        "num_splits": len(splits),
        "validation_group_quotas": quotas,
        "selection_counts": dict(sorted(selection_counts.items())),
        "splits": [
            {
                "split_id": split["split_id"],
                "train_group_count": len(split["train_group_keys"]),
                "validation_group_count": len(split["validation_group_keys"]),
                "validation_groups_by_class": split["validation_groups_by_class"],
            }
            for split in splits
        ],
    }


def build_group_holdout_splits(
    config: dict[str, Any],
    manifest: pd.DataFrame | None = None,
    split_kind: str = "outer",
) -> list[dict[str, Any]]:
    config = ensure_runtime_context(config)
    manifest = manifest if manifest is not None else load_manifest(config)
    settings, split_path = _split_settings(config, split_kind)
    num_splits = int(settings["num_splits"])
    quotas = settings["validation_group_quotas"]
    seed = int(config["seed"]) + (10_000 if split_kind == "stacker" else 0)

    labeled_manifest = manifest[manifest["class_id"] >= 0].copy()
    group_frame = (
        labeled_manifest.groupby(["canonical_class_name", "group_id", "group_key"])
        .size()
        .reset_index(name="num_samples")
        .sort_values(["canonical_class_name", "group_id"])
        .reset_index(drop=True)
    )
    groups_by_class: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in group_frame.itertuples(index=False):
        groups_by_class[row.canonical_class_name].append(
            {"group_id": row.group_id, "group_key": row.group_key}
        )

    selection_counts: dict[str, int] = defaultdict(int)
    last_selected_split: dict[str, int] = defaultdict(lambda: -1)
    splits: list[dict[str, Any]] = []

    for split_id in range(num_splits):
        validation_group_keys: list[str] = []
        validation_groups_by_class: dict[str, list[str]] = {}
        for class_name in sorted(CLASS_NAME_TO_ID, key=lambda item: CLASS_NAME_TO_ID[item]):
            class_groups = [item["group_key"] for item in groups_by_class[class_name]]
            chosen = _choose_validation_groups(
                class_groups,
                int(quotas[class_name]),
                selection_counts,
                last_selected_split,
                seed + split_id,
            )
            validation_group_keys.extend(chosen)
            validation_groups_by_class[class_name] = chosen
            for group_key in chosen:
                selection_counts[group_key] += 1
                last_selected_split[group_key] = split_id

        val_mask = labeled_manifest["group_key"].isin(validation_group_keys)
        train_samples = labeled_manifest.loc[~val_mask, "sample_id"].tolist()
        val_samples = labeled_manifest.loc[val_mask, "sample_id"].tolist()
        train_group_keys = sorted(labeled_manifest.loc[~val_mask, "group_key"].unique().tolist())
        val_group_keys = sorted(validation_group_keys)
        splits.append(
            {
                "split_id": split_id,
                "split_kind": split_kind,
                "validation_groups_by_class": validation_groups_by_class,
                "train_group_keys": train_group_keys,
                "validation_group_keys": val_group_keys,
                "train_samples": train_samples,
                "validation_samples": val_samples,
            }
        )

    uncovered = [group for group in group_frame["group_key"].tolist() if selection_counts[group] == 0]
    if uncovered:
        raise RuntimeError(f"Some groups were never selected for validation: {uncovered}")

    payload = {
        "seed": seed,
        "num_splits": num_splits,
        "validation_group_quotas": quotas,
        "split_kind": split_kind,
        "splits": splits,
        "selection_counts": dict(selection_counts),
    }
    save_json(split_path, payload)

    split_audit_path = Path(config["data"]["split_audit_path"])
    existing = load_json(split_audit_path) if split_audit_path.exists() else {}
    existing[split_kind] = _build_split_audit_payload(split_kind, splits, selection_counts, quotas)
    save_json(split_audit_path, existing)
    return splits


def load_splits(config: dict[str, Any], split_kind: str = "outer") -> list[dict[str, Any]]:
    config = ensure_runtime_context(config)
    _, split_path = _split_settings(config, split_kind)
    if not split_path.exists():
        return build_group_holdout_splits(config, split_kind=split_kind)
    return load_json(split_path)["splits"]


def get_split_frames(
    manifest: pd.DataFrame,
    split: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    val_mask = manifest["sample_id"].isin(split["validation_samples"])
    train_frame = manifest.loc[~val_mask].reset_index(drop=True)
    val_frame = manifest.loc[val_mask].reset_index(drop=True)
    return train_frame, val_frame

