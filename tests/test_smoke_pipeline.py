from __future__ import annotations

import numpy as np
import pandas as pd

from afm_ensemble.manifest import prepare_manifest
from afm_ensemble.predict import predict_ensemble
from afm_ensemble.splits import build_group_holdout_splits
from afm_ensemble.training import generate_oof_predictions, train_base_family, train_stacker


def test_smoke_pipeline_trains_all_families_and_predicts(smoke_dataset):
    _, config = smoke_dataset
    manifest = prepare_manifest(config)
    build_group_holdout_splits(config, manifest)

    families = [
        "convnext_small_whole",
        "efficientnetv2_s_whole",
        "swin_small_whole",
        "convnext_tiny_patch_mil",
        "vit_small_patch_mil",
        "lightgbm_texture",
        "catboost_metadata",
    ]
    for family_name in families:
        summary = train_base_family(config, family_name)
        assert "macro_f1_mean" in summary

    oof_summary = generate_oof_predictions(config, families)
    assert set(oof_summary) == set(families)

    stacker_metrics = train_stacker(config, families)
    assert "macro_f1" in stacker_metrics

    predictions = predict_ensemble(config, family_names=families)
    assert isinstance(predictions, pd.DataFrame)
    assert len(predictions) == len(manifest)
    probability_columns = [column for column in predictions.columns if column.startswith("prob_")]
    assert len(probability_columns) == 5
    probability_sums = predictions[probability_columns].to_numpy(dtype=np.float32).sum(axis=1)
    assert np.allclose(probability_sums, 1.0, atol=1e-4)
