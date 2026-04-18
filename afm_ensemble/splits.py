from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from .constants import CLASS_NAME_TO_ID
from .manifest import load_manifest
from .utils import load_json, save_json, stable_order_key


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


def build_group_holdout_splits(config: dict[str, Any], manifest: pd.DataFrame | None = None) -> list[dict[str, Any]]:
    manifest = manifest if manifest is not None else load_manifest(config)
    num_splits = int(config["splits"]["num_splits"])
    quotas = config["splits"]["validation_group_quotas"]
    seed = int(config["seed"])

    group_frame = (
        manifest.groupby(["class_name", "group_id", "group_key"])
        .size()
        .reset_index(name="num_samples")
        .sort_values(["class_name", "group_id"])
        .reset_index(drop=True)
    )
    groups_by_class: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in group_frame.itertuples(index=False):
        groups_by_class[row.class_name].append({"group_id": row.group_id, "group_key": row.group_key})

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

        val_mask = manifest["group_key"].isin(validation_group_keys)
        train_samples = manifest.loc[~val_mask, "sample_id"].tolist()
        val_samples = manifest.loc[val_mask, "sample_id"].tolist()
        splits.append(
            {
                "split_id": split_id,
                "validation_groups_by_class": validation_groups_by_class,
                "train_samples": train_samples,
                "validation_samples": val_samples,
            }
        )

    uncovered = [group for group in group_frame["group_key"].tolist() if selection_counts[group] == 0]
    if uncovered:
        raise RuntimeError(f"Some groups were never selected for validation: {uncovered}")

    split_path = Path(config["data"]["splits_path"])
    save_json(
        split_path,
        {
            "seed": seed,
            "num_splits": num_splits,
            "validation_group_quotas": quotas,
            "splits": splits,
            "selection_counts": dict(selection_counts),
        },
    )
    return splits


def load_splits(config: dict[str, Any]) -> list[dict[str, Any]]:
    split_path = Path(config["data"]["splits_path"])
    if not split_path.exists():
        return build_group_holdout_splits(config)
    return load_json(split_path)["splits"]


def get_split_frames(
    manifest: pd.DataFrame, split: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    val_mask = manifest["sample_id"].isin(split["validation_samples"])
    train_frame = manifest.loc[~val_mask].reset_index(drop=True)
    val_frame = manifest.loc[val_mask].reset_index(drop=True)
    return train_frame, val_frame

