from __future__ import annotations

import numpy as np

from afm_ensemble.manifest import prepare_manifest
from afm_ensemble.preprocessing import build_patch_input, build_whole_input


def test_preprocessing_outputs_expected_shapes_and_values(smoke_dataset):
    _, config = smoke_dataset
    manifest = prepare_manifest(config)
    row = manifest.iloc[0].to_dict()

    whole = build_whole_input(row, config)
    assert whole.shape == (3, 128, 128)
    assert np.isfinite(whole).all()
    assert whole.min() >= 0.0
    assert whole.max() <= 1.0

    patches = build_patch_input(row, config)
    assert patches.shape == (16, 3, 64, 64)
    assert np.isfinite(patches).all()
    assert patches.min() >= 0.0
    assert patches.max() <= 1.0
