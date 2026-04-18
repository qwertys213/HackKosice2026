from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from afm_ensemble.cache import warm_cache
from afm_ensemble.cli import _run_train_pipeline
from afm_ensemble.manifest import load_manifest, prepare_manifest
from afm_ensemble.predict import predict_ensemble
from afm_ensemble.reporting import compare_experiments
from afm_ensemble.runtime import ensure_runtime_context
from afm_ensemble.splits import build_group_holdout_splits, load_splits
from afm_ensemble.training import generate_oof_predictions, train_base_family, train_stacker
from afm_ensemble.utils import load_json


def test_train_pipeline_generates_reports_and_artifacts(smoke_dataset):
    _, config = smoke_dataset
    _run_train_pipeline(config, family_names=None)

    reports_root = Path(config["data"]["reports_root"])
    assert (reports_root / "summary.md").exists()
    assert (reports_root / "family_metrics.csv").exists()
    assert (reports_root / "stacker_metrics.json").exists()
    assert (reports_root / "calibration_metrics.csv").exists()
    assert (reports_root / "metadata_leakage.csv").exists()
    assert Path(config["data"]["artifact_index_path"]).exists()
    assert Path(config["data"]["cache_metrics_path"]).exists()

    family_metrics = pd.read_csv(reports_root / "family_metrics.csv")
    assert set(config["stacker"]["families"]).issubset(set(family_metrics["family_name"]))


def test_stacker_eval_uses_separate_group_holdouts(smoke_dataset):
    _, config = smoke_dataset
    config = deepcopy(config)
    config["stacker"]["families"] = ["lightgbm_texture", "catboost_metadata"]
    prepare_manifest(config)
    build_group_holdout_splits(config, split_kind="outer")
    build_group_holdout_splits(config, split_kind="stacker")
    warm_cache(config, load_manifest(config))
    train_base_family(config, "lightgbm_texture")
    train_base_family(config, "catboost_metadata")
    generate_oof_predictions(config, config["stacker"]["families"])
    metrics = train_stacker(config, config["stacker"]["families"])
    assert "macro_f1" in metrics
    feature_schema = load_json(Path(config["data"]["models_root"]) / "stacker" / "feature_schema.json")
    assert feature_schema["families"] == config["stacker"]["families"]
    assert len(feature_schema["selected_feature_names"]) < len(feature_schema["all_feature_names"])
    assert set(feature_schema["selected_feature_names"]).issubset(set(feature_schema["all_feature_names"]))

    stacker_splits = {split["split_id"]: split for split in load_splits(config, split_kind="stacker")}
    for split_id, split in stacker_splits.items():
        predictions_path = (
            Path(config["data"]["models_root"])
            / "stacker"
            / "eval"
            / f"split_{split_id:02d}"
            / "predictions.csv"
        )
        split_predictions = pd.read_csv(predictions_path)
        assert set(split_predictions["sample_id"]).issubset(set(split["validation_samples"]))
        assert set(split_predictions["group_key"]).issubset(set(split["validation_group_keys"]))


def test_predict_with_dataset_root_and_tta_is_deterministic(smoke_dataset):
    dataset_root, config = smoke_dataset
    config = deepcopy(config)
    config["stacker"]["families"] = ["convnext_small_whole", "lightgbm_texture"]
    config["inference"]["tta_enabled"] = True
    prepare_manifest(config)
    build_group_holdout_splits(config, split_kind="outer")
    build_group_holdout_splits(config, split_kind="stacker")
    train_base_family(config, "convnext_small_whole")
    train_base_family(config, "lightgbm_texture")
    generate_oof_predictions(config, config["stacker"]["families"])
    train_stacker(config, config["stacker"]["families"])

    first_predictions = predict_ensemble(
        config,
        dataset_root=dataset_root,
        family_names=config["stacker"]["families"],
    )
    second_predictions = predict_ensemble(
        config,
        dataset_root=dataset_root,
        family_names=config["stacker"]["families"],
    )
    probability_columns = [column for column in first_predictions.columns if column.startswith("prob_")]
    assert len(probability_columns) == 5
    assert np.allclose(
        first_predictions[probability_columns].to_numpy(dtype=np.float32),
        second_predictions[probability_columns].to_numpy(dtype=np.float32),
        atol=1e-6,
    )
    assert np.allclose(
        first_predictions[probability_columns].to_numpy(dtype=np.float32).sum(axis=1),
        1.0,
        atol=1e-4,
    )
    assert (Path(config["data"]["inference_root"]) / "manifest.csv").exists()


def test_experiment_isolation_and_profile_overlay(smoke_dataset):
    _, config = smoke_dataset
    height_only_config = ensure_runtime_context(
        config,
        experiment="height_only_exp",
        profile="height_only",
    )
    baseline_config = ensure_runtime_context(
        config,
        experiment="baseline_exp",
        profile="baseline_3ch",
    )
    assert baseline_config["data"]["experiment_root"] != height_only_config["data"]["experiment_root"]
    assert baseline_config["data"]["required_channels"] == ["zsensor", "amplitudeerror", "height"]
    assert height_only_config["data"]["required_channels"] == ["height"]

    baseline_manifest = prepare_manifest(baseline_config)
    height_manifest = prepare_manifest(height_only_config)
    assert len(baseline_manifest) == len(height_manifest)
    assert Path(baseline_config["data"]["manifest_path"]).exists()
    assert Path(height_only_config["data"]["manifest_path"]).exists()


def test_skip_existing_reuses_completed_split_work(smoke_dataset):
    _, config = smoke_dataset
    config = deepcopy(config)
    config["stacker"]["families"] = ["lightgbm_texture"]
    prepare_manifest(config)
    build_group_holdout_splits(config, split_kind="outer")
    first_summary = train_base_family(config, "lightgbm_texture")
    assert first_summary["skipped_splits"] == []

    reused_config = ensure_runtime_context(
        config,
        experiment=config["runtime"]["experiment"],
        profile=config["runtime"]["profile"],
        skip_existing=True,
    )
    reused_summary = train_base_family(reused_config, "lightgbm_texture")
    assert len(reused_summary["skipped_splits"]) == len(load_splits(reused_config, split_kind="outer"))

    split_root = Path(reused_config["data"]["models_root"]) / "lightgbm_texture" / "split_00"
    (split_root / "metrics.json").unlink()
    resumed_summary = train_base_family(reused_config, "lightgbm_texture")
    assert len(resumed_summary["skipped_splits"]) == len(load_splits(reused_config, split_kind="outer")) - 1
    assert (split_root / "metrics.json").exists()


def test_compare_reports_writes_global_comparison(smoke_dataset):
    _, config = smoke_dataset
    artifact_root = Path(config["data"]["artifact_root"])
    for experiment_name, macro_f1 in (("exp_a", 0.5), ("exp_b", 0.6)):
        experiment_root = artifact_root / "experiments" / experiment_name
        (experiment_root / "reports").mkdir(parents=True, exist_ok=True)
        (experiment_root / "reports" / "stacker_metrics.json").write_text(
            '{"macro_f1": %s, "balanced_accuracy": 0.5, "group_macro_f1": 0.4, "nll": 1.0, "brier_score": 0.8, "ece": 0.1}'
            % macro_f1,
            encoding="utf-8",
        )
        (experiment_root / "manifest.stats.json").write_text(
            '{"samples": 20, "groups": 10}',
            encoding="utf-8",
        )
        (experiment_root / "environment.json").write_text(
            '{"profile": "baseline_3ch"}',
            encoding="utf-8",
        )
    comparison_path = compare_experiments(config, ["exp_a", "exp_b"])
    comparison = pd.read_csv(comparison_path)
    assert set(comparison["experiment"]) == {"exp_a", "exp_b"}
