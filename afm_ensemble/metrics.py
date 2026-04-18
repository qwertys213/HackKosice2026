from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, recall_score


def multiclass_brier_score(targets: np.ndarray, probabilities: np.ndarray) -> float:
    one_hot = np.eye(probabilities.shape[1], dtype=np.float32)[targets]
    return float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1)))


def multiclass_nll(targets: np.ndarray, probabilities: np.ndarray) -> float:
    safe = np.clip(probabilities, 1e-12, 1.0)
    return float(-np.log(safe[np.arange(len(targets)), targets]).mean())


def expected_calibration_error(
    targets: np.ndarray,
    probabilities: np.ndarray,
    bins: int = 10,
) -> float:
    predictions = probabilities.argmax(axis=1)
    confidences = probabilities.max(axis=1)
    accuracies = (predictions == targets).astype(np.float32)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for left, right in zip(edges[:-1], edges[1:], strict=False):
        if right == 1.0:
            mask = (confidences >= left) & (confidences <= right)
        else:
            mask = (confidences >= left) & (confidences < right)
        if not mask.any():
            continue
        bin_confidence = float(confidences[mask].mean())
        bin_accuracy = float(accuracies[mask].mean())
        ece += float(mask.mean()) * abs(bin_confidence - bin_accuracy)
    return float(ece)


def compute_scan_metrics(
    targets: np.ndarray,
    probabilities: np.ndarray,
    class_labels: list[int],
    class_names: list[str],
) -> dict[str, Any]:
    predictions = probabilities.argmax(axis=1)
    return {
        "macro_f1": float(f1_score(targets, predictions, average="macro")),
        "balanced_accuracy": float(balanced_accuracy_score(targets, predictions)),
        "nll": multiclass_nll(targets, probabilities),
        "brier_score": multiclass_brier_score(targets, probabilities),
        "ece": expected_calibration_error(targets, probabilities),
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
            targets,
            predictions,
            labels=class_labels,
        ).tolist(),
    }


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
    group_probabilities = merged[probability_columns].to_numpy(dtype=np.float32)
    group_targets = merged["class_id"].to_numpy(dtype=np.int64)
    group_scan_metrics = compute_scan_metrics(group_targets, group_probabilities, class_labels, class_names)
    return {
        "group_macro_f1": group_scan_metrics["macro_f1"],
        "group_balanced_accuracy": group_scan_metrics["balanced_accuracy"],
        "group_nll": group_scan_metrics["nll"],
        "group_brier_score": group_scan_metrics["brier_score"],
        "group_ece": group_scan_metrics["ece"],
        "group_confusion_matrix": group_scan_metrics["confusion_matrix"],
        "group_size": int(len(merged)),
    }


def summarize_metric_list(metric_payloads: list[dict[str, Any]]) -> dict[str, Any]:
    if not metric_payloads:
        return {}
    summary: dict[str, Any] = {}
    keys = sorted({key for payload in metric_payloads for key in payload})
    for key in keys:
        values = [item[key] for item in metric_payloads if isinstance(item.get(key), (int, float))]
        if values:
            summary[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values)),
            }
    return summary

