from __future__ import annotations

from pathlib import Path

import numpy as np

from afm_ensemble.cache import get_cache_stats, reset_cache_stats, warm_cache
from afm_ensemble.manifest import prepare_manifest
from afm_ensemble.preprocessing import build_patch_input, build_square_input, build_whole_input


def test_preprocessing_outputs_expected_shapes_values_and_cache_hits(smoke_dataset):
    _, config = smoke_dataset
    manifest = prepare_manifest(config)
    row = manifest.iloc[0].to_dict()

    reset_cache_stats()
    whole = build_whole_input(row, config)
    square = build_square_input(row, config)
    patches = build_patch_input(row, config)
    first_stats = get_cache_stats()

    assert whole.shape == (3, 64, 64)
    assert square.shape[0] == 3
    assert patches.shape == (16, 3, 32, 32)
    assert np.isfinite(whole).all()
    assert np.isfinite(square).all()
    assert np.isfinite(patches).all()
    assert whole.min() >= 0.0
    assert whole.max() <= 1.0
    assert patches.min() >= 0.0
    assert patches.max() <= 1.0
    assert first_stats["writes"]["square"] >= 1

    whole_again = build_whole_input(row, config)
    patches_again = build_patch_input(row, config)
    second_stats = get_cache_stats()
    assert np.allclose(whole, whole_again)
    assert np.allclose(patches, patches_again)
    assert second_stats["hits"]["whole"] >= 1
    assert second_stats["hits"]["canvas"] >= 1

    cache_stats = warm_cache(config, manifest)
    assert Path(config["data"]["cache_metrics_path"]).exists()
    assert cache_stats["writes"]["features"] >= 1 or cache_stats["hits"]["features"] >= 1

