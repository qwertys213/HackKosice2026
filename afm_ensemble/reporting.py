from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.metrics import normalized_mutual_info_score

from .constants import ID_TO_NORMALIZED_CLASS_NAME, WHITELISTED_METADATA_FIELDS
from .manifest import load_manifest
from .runtime import ensure_runtime_context, record_step, update_artifact_index
from .utils import ensure_dir, flatten_metrics, load_json, progress_print, save_json


def _safe_load_json(path: Path, default: Any) -> Any:
    return load_json(path) if path.exists() else default


def _write_confusion_matrix_csv(path: Path, matrix: list[list[int]], class_names: list[str]) -> None:
    frame = pd.DataFrame(matrix, index=class_names, columns=class_names)
    frame.index.name = "actual"
    frame.to_csv(path)


def _aggregate_feature_importance(family_root: Path) -> pd.DataFrame | None:
    frames = []
    for path in sorted(family_root.glob("split_*/feature_importance.csv")):
        frame = pd.read_csv(path)
        frame["split_id"] = path.parent.name
        frames.append(frame)
    if not frames:
        return None
    combined = pd.concat(frames, axis=0, ignore_index=True)
    numeric_columns = [column for column in combined.columns if column not in {"feature", "split_id"}]
    aggregated = combined.groupby("feature", as_index=False)[numeric_columns].mean().sort_values(
        by=numeric_columns[0], ascending=False
    )
    return aggregated


def _metadata_leakage_frame(manifest: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    labeled = manifest[manifest["class_id"] >= 0].copy()
    group_count = max(int(labeled["group_key"].nunique()), 1)
    for _, (column_name, _) in WHITELISTED_METADATA_FIELDS.items():
        series = labeled[column_name]
        if not is_numeric_dtype(series):
            missing_rate = float(series.fillna("").astype(str).eq("").mean())
        else:
            missing_rate = float(series.isna().mean())
        non_missing = series[series.notna()]
        if not is_numeric_dtype(series):
            encoded = series.fillna("").astype(str)
        else:
            encoded = series.fillna(series.median() if not series.dropna().empty else 0.0)
            try:
                encoded = pd.qcut(encoded, q=min(10, encoded.nunique()), duplicates="drop").astype(str)
            except ValueError:
                encoded = encoded.astype(str)
        class_association = normalized_mutual_info_score(
            labeled["class_id"].astype(str),
            encoded.astype(str),
        )
        value_to_groups = labeled.groupby(column_name)["group_key"].nunique() if column_name in labeled else pd.Series(dtype=np.float32)
        unique_group_values = int((value_to_groups == 1).sum()) if not value_to_groups.empty else 0
        rows.append(
            {
                "field": column_name,
                "missing_rate": missing_rate,
                "unique_non_missing_values": int(non_missing.nunique()),
                "group_uniqueness_ratio": float(unique_group_values / group_count),
                "class_association_nmi": float(class_association),
            }
        )
    return pd.DataFrame(rows).sort_values("class_association_nmi", ascending=False)


def generate_experiment_report(
    config: dict[str, Any],
    family_names: list[str] | None = None,
) -> dict[str, Any]:
    config = ensure_runtime_context(config)
    reports_root = ensure_dir(Path(config["data"]["reports_root"]))
    family_names = family_names or list(config["stacker"]["families"])
    progress_print(f"[report] generating report for {len(family_names)} family/families")
    manifest = load_manifest(config)
    manifest_stats = _safe_load_json(Path(config["data"]["manifest_stats_path"]), {})
    manifest_drop_audit = _safe_load_json(Path(config["data"]["manifest_drop_audit_path"]), {})
    run_manifest = _safe_load_json(Path(config["data"]["run_manifest_path"]), {"steps": []})
    cache_metrics = _safe_load_json(Path(config["data"]["cache_metrics_path"]), {})
    stacker_metrics = _safe_load_json(Path(config["data"]["models_root"]) / "stacker" / "metrics.json", {})

    family_rows = []
    calibration_rows = []
    class_names = [ID_TO_NORMALIZED_CLASS_NAME[index] for index in range(len(ID_TO_NORMALIZED_CLASS_NAME))]

    for family_name in family_names:
        summary_path = Path(config["data"]["predictions_root"]) / family_name / "summary.json"
        oof_metrics_path = Path(config["data"]["predictions_root"]) / "oof" / f"{family_name}.metrics.json"
        summary = _safe_load_json(summary_path, {})
        oof_metrics = _safe_load_json(oof_metrics_path, {})
        family_rows.append(
            {
                "family_name": family_name,
                **flatten_metrics("summary.", summary.get("metrics_summary", {})),
                **flatten_metrics("oof.", oof_metrics),
            }
        )
        for split_path in sorted((Path(config["data"]["models_root"]) / family_name).glob("split_*/metrics.json")):
            metrics = load_json(split_path)
            calibration_rows.append(
                {
                    "family_name": family_name,
                    "split_id": split_path.parent.name,
                    "temperature": metrics.get("temperature", 1.0),
                    "macro_f1": metrics.get("macro_f1", 0.0),
                    "nll": metrics.get("nll", 0.0),
                    "brier_score": metrics.get("brier_score", 0.0),
                    "ece": metrics.get("ece", 0.0),
                }
            )
            if "confusion_matrix" in metrics:
                _write_confusion_matrix_csv(
                    reports_root / f"{family_name}_{split_path.parent.name}_scan_confusion.csv",
                    metrics["confusion_matrix"],
                    class_names,
                )
            if "group_confusion_matrix" in metrics:
                _write_confusion_matrix_csv(
                    reports_root / f"{family_name}_{split_path.parent.name}_group_confusion.csv",
                    metrics["group_confusion_matrix"],
                    class_names,
                )
        importance = _aggregate_feature_importance(Path(config["data"]["models_root"]) / family_name)
        if importance is not None:
            importance.to_csv(reports_root / f"{family_name}_feature_importance.csv", index=False)

    family_metrics_frame = pd.DataFrame(family_rows)
    family_metrics_frame.to_csv(reports_root / "family_metrics.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(reports_root / "calibration_metrics.csv", index=False)

    if "confusion_matrix" in stacker_metrics:
        _write_confusion_matrix_csv(
            reports_root / "stacker_scan_confusion.csv",
            stacker_metrics["confusion_matrix"],
            class_names,
        )
    if "group_confusion_matrix" in stacker_metrics:
        _write_confusion_matrix_csv(
            reports_root / "stacker_group_confusion.csv",
            stacker_metrics["group_confusion_matrix"],
            class_names,
        )
    save_json(reports_root / "stacker_metrics.json", stacker_metrics)

    metadata_leakage = _metadata_leakage_frame(manifest)
    metadata_leakage.to_csv(reports_root / "metadata_leakage.csv", index=False)

    skipped_steps = [step for step in run_manifest.get("steps", []) if step.get("status") == "skipped"]
    summary_lines = [
        f"# Experiment {config['runtime']['experiment']}",
        "",
        f"- Profile: `{config['runtime']['profile']}`",
        f"- Samples: `{manifest_stats.get('samples', len(manifest))}`",
        f"- Groups: `{manifest_stats.get('groups', manifest['group_key'].nunique())}`",
        f"- Required channels: `{', '.join(config['data']['required_channels'])}`",
        f"- Families: `{', '.join(family_names)}`",
        f"- Skipped steps: `{len(skipped_steps)}`",
        f"- Cache hits: `{cache_metrics.get('hits', {})}`",
        f"- Cache misses: `{cache_metrics.get('misses', {})}`",
        f"- Dropped samples from channel filtering: `{manifest_drop_audit.get('samples_before_filtering', len(manifest)) - manifest_drop_audit.get('samples_after_filtering', len(manifest))}`",
    ]
    if stacker_metrics:
        summary_lines.extend(
            [
                "",
                "## Stacker",
                f"- Macro F1: `{stacker_metrics.get('macro_f1', 0.0):.4f}`",
                f"- Balanced accuracy: `{stacker_metrics.get('balanced_accuracy', 0.0):.4f}`",
                f"- Group macro F1: `{stacker_metrics.get('group_macro_f1', 0.0):.4f}`",
                f"- NLL: `{stacker_metrics.get('nll', 0.0):.4f}`",
                f"- Brier score: `{stacker_metrics.get('brier_score', 0.0):.4f}`",
                f"- ECE: `{stacker_metrics.get('ece', 0.0):.4f}`",
            ]
        )
    (reports_root / "summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    record_step(
        config,
        "report",
        "completed",
        outputs=[
            str(reports_root / "summary.md"),
            str(reports_root / "family_metrics.csv"),
            str(reports_root / "stacker_metrics.json"),
        ],
        details={"families": family_names},
    )
    update_artifact_index(config)
    progress_print(f"[report] completed -> {reports_root / 'summary.md'}")
    return {
        "family_metrics_path": str(reports_root / "family_metrics.csv"),
        "stacker_metrics_path": str(reports_root / "stacker_metrics.json"),
        "summary_path": str(reports_root / "summary.md"),
    }


def compare_experiments(config: dict[str, Any], experiments: list[str]) -> Path:
    config = ensure_runtime_context(config)
    rows = []
    artifact_root = Path(config["data"]["artifact_root"])
    for experiment in experiments:
        experiment_root = artifact_root / "experiments" / experiment
        stacker_metrics = _safe_load_json(experiment_root / "reports" / "stacker_metrics.json", {})
        manifest_stats = _safe_load_json(experiment_root / "manifest.stats.json", {})
        environment = _safe_load_json(experiment_root / "environment.json", {})
        rows.append(
            {
                "experiment": experiment,
                "profile": environment.get("profile", ""),
                "samples": manifest_stats.get("samples", 0),
                "groups": manifest_stats.get("groups", 0),
                "macro_f1": stacker_metrics.get("macro_f1", 0.0),
                "balanced_accuracy": stacker_metrics.get("balanced_accuracy", 0.0),
                "group_macro_f1": stacker_metrics.get("group_macro_f1", 0.0),
                "nll": stacker_metrics.get("nll", 0.0),
                "brier_score": stacker_metrics.get("brier_score", 0.0),
                "ece": stacker_metrics.get("ece", 0.0),
            }
        )
    comparison_path = ensure_dir(Path(config["data"]["global_reports_root"])) / config["reporting"].get(
        "comparison_name",
        "comparison.csv",
    )
    pd.DataFrame(rows).to_csv(comparison_path, index=False)
    return comparison_path
