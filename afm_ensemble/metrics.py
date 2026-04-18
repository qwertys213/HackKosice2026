from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score


def compute_scan_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    class_labels: list[int],
    class_names: list[str],
) -> dict[str, Any]:
    predictions = probabilities.argmax(axis=1)
    metric_payload = {
        "macro_f1": float(f1_score(targets, predictions, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "per_class_recall": {
            class_names[index]: float(value)
            for index, value in enumerate(
                recall_score(
                    targets,
                    predictions,
                    labels=class_labels,
                    average=None,
                    zero_division=0,
                )
            )
        },
        "confusion_matrix": confusion_matrix(
            targets, predictions, labels=class_labels
        ).tolist(),
    }
    return metric_payload


def compute_group_metrics(
    frame: pd.DataFrame,
    probabilities: np.ndarray,
    class_labels: list[int],
    class_names: list[str],
) -> dict[str, Any]:
    probability_columns = [f"class_{class_id}" for class_id in class_labels]
    prediction_frame = frame[["group_key", "class_id"]].copy()
    for index, column in enumerate(probability_columns):
        prediction_frame[column] = probabilities[:, index]
    grouped = prediction_frame.groupby("group_key", as_index=False)[probability_columns].mean()
    grouped_labels = frame.groupby("group_key", as_index=False)["class_id"].first()
    merged = grouped.merge(grouped_labels, on="group_key", how="inner")
    group_probabilities = merged[probability_columns].to_numpy()
    group_targets = merged["class_id"].to_numpy(dtype=np.int64)
    scan_metrics = compute_scan_metrics(group_targets, group_probabilities, class_labels, class_names)
    return {"group_macro_f1": scan_metrics["macro_f1"], "group_size": int(len(merged))}


def summarize_metric_list(metric_payloads: list[dict[str, Any]]) -> dict[str, Any]:
    if not metric_payloads:
        return {}
    summary: dict[str, Any] = {}
    for key in metric_payloads[0]:
        values = [item[key] for item in metric_payloads if isinstance(item.get(key), (int, float))]
        if values:
            summary[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
            }
    return summary

