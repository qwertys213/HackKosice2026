from __future__ import annotations

from pathlib import Path

import pandas as pd

import afm_ensemble.cli as cli
import afm_ensemble.training as training


def test_train_pipeline_prints_stage_progress(monkeypatch, capsys):
    config = {
        "runtime": {
            "experiment": "progress-exp",
            "profile": "baseline_3ch",
        },
        "stacker": {
            "families": ["family_a", "family_b"],
        },
    }
    manifest = pd.DataFrame({"sample_id": ["sample-001"], "group_key": ["group-001"]})

    monkeypatch.setattr(cli, "prepare_manifest", lambda current_config: manifest)
    monkeypatch.setattr(cli, "_run_build_splits", lambda current_config, kind: None)
    monkeypatch.setattr(
        cli,
        "warm_cache",
        lambda current_config, current_manifest: {
            "hits": {"square": 1},
            "writes": {"square": 2},
        },
    )
    monkeypatch.setattr(cli, "train_base_family", lambda current_config, family_name: None)
    monkeypatch.setattr(cli, "generate_oof_predictions", lambda current_config, family_names: None)
    monkeypatch.setattr(cli, "train_stacker", lambda current_config, family_names: None)
    monkeypatch.setattr(cli, "predict_ensemble", lambda current_config, family_names=None: None)
    monkeypatch.setattr(cli, "generate_experiment_report", lambda current_config, family_names=None: None)

    cli._run_train_pipeline(config, family_names=["family_a", "family_b"])

    output = capsys.readouterr().out
    assert "[progress-exp/baseline_3ch] Starting training pipeline." in output
    assert "[progress-exp/baseline_3ch] [1/7] Preparing manifest..." in output
    assert "[progress-exp/baseline_3ch] [3/7] Warming preprocessing and feature cache..." in output
    assert "[progress-exp/baseline_3ch] Base family 1/2: family_a" in output
    assert "[progress-exp/baseline_3ch] [5/7] Generating out-of-fold predictions..." in output
    assert "[progress-exp/baseline_3ch] Training pipeline complete." in output


def test_train_base_family_prints_split_progress(monkeypatch, capsys, tmp_path: Path):
    config = {
        "runtime": {
            "skip_existing": True,
        },
        "data": {
            "predictions_root": str(tmp_path / "predictions"),
        },
    }
    manifest = pd.DataFrame(
        {
            "sample_id": ["sample-001", "sample-002"],
            "group_key": ["group-001", "group-002"],
            "class_id": [0, 1],
        }
    )
    train_frame = manifest.iloc[[0]].reset_index(drop=True)
    val_frame = manifest.iloc[[1]].reset_index(drop=True)
    splits = [{"split_id": 0}, {"split_id": 1}]

    monkeypatch.setattr(training, "ensure_runtime_context", lambda current_config: current_config)
    monkeypatch.setattr(training, "load_manifest", lambda current_config: manifest)
    monkeypatch.setattr(training, "load_splits", lambda current_config, split_kind="outer": splits)
    monkeypatch.setattr(
        training,
        "_maybe_skip_split",
        lambda current_config, family_name, split_id: (
            {"macro_f1": 0.25, "group_macro_f1": 0.20} if split_id == 0 else None
        ),
    )
    monkeypatch.setattr(training, "get_split_frames", lambda current_manifest, split: (train_frame, val_frame))
    monkeypatch.setattr(training, "_family_type", lambda current_config, family_name: "lightgbm_texture")
    monkeypatch.setattr(
        training,
        "_fit_lightgbm_for_split",
        lambda current_config, family_name, split_id, current_train_frame, current_val_frame: {
            "macro_f1": 0.75,
            "group_macro_f1": 0.70,
        },
    )
    monkeypatch.setattr(training, "record_step", lambda *args, **kwargs: None)
    monkeypatch.setattr(training, "save_cache_stats", lambda *args, **kwargs: None)
    monkeypatch.setattr(training, "update_artifact_index", lambda *args, **kwargs: None)

    summary = training.train_base_family(config, "lightgbm_texture")

    output = capsys.readouterr().out
    assert "[train_base:lightgbm_texture] starting 2 split(s)" in output
    assert "[train_base:lightgbm_texture] split 1/2 (id=00) skipped via --skip-existing" in output
    assert "[train_base:lightgbm_texture] split 2/2 (id=01) starting type=lightgbm_texture train=1 val=1" in output
    assert "[train_base:lightgbm_texture] split 2/2 (id=01) completed macro_f1=0.7500 group_macro_f1=0.7000" in output
    assert "[train_base:lightgbm_texture] summary macro_f1=0.5000 group_macro_f1=0.4500 skipped=1/2" in output
    assert summary["skipped_splits"] == [0]
