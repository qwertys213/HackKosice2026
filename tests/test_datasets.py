from __future__ import annotations

from copy import deepcopy
import random

import numpy as np

from afm_ensemble.datasets import AFMPatchBagDataset, AFMWholeScanDataset
from afm_ensemble.manifest import prepare_manifest
from afm_ensemble.preprocessing import build_patch_input
from afm_ensemble.training import _create_data_loader


def test_training_dataset_repeats_samples_and_expands_weights(smoke_dataset):
    _, config = smoke_dataset
    repeated_config = deepcopy(config)
    repeated_config["augmentations"]["train_repeats"] = 3
    manifest = prepare_manifest(repeated_config)
    frame = manifest.iloc[:4].copy()

    dataset = AFMWholeScanDataset(frame, repeated_config, training=True)

    assert len(dataset) == len(frame) * 3
    assert dataset[0]["sample_id"] == frame.iloc[0]["sample_id"]
    assert dataset[len(frame)]["sample_id"] == frame.iloc[0]["sample_id"]

    expanded = dataset.expand_sample_weights(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
    assert expanded.tolist() == [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]

    loader = _create_data_loader(dataset, frame, batch_size=2, training=True, num_workers=0)
    assert len(loader.sampler.weights) == len(dataset)


def test_patch_dataset_crop_augmentation_creates_new_views_with_same_shape(smoke_dataset):
    _, config = smoke_dataset
    augmented_config = deepcopy(config)
    augmented_config["augmentations"].update(
        {
            "train_repeats": 1,
            "horizontal_flip": 0.0,
            "vertical_flip": 0.0,
            "transpose": 0.0,
            "rot90": 0.0,
            "crop": 1.0,
            "crop_scale_min": 0.7,
            "crop_scale_max": 0.7,
            "noise": 0.0,
            "blur": 0.0,
            "cutout": 0.0,
            "channel_dropout": 0.0,
            "intensity_scale": 0.0,
            "intensity_shift": 0.0,
        }
    )
    manifest = prepare_manifest(augmented_config)
    row = manifest.iloc[0].to_dict()
    baseline = build_patch_input(row, augmented_config)
    dataset = AFMPatchBagDataset(manifest.iloc[:1].copy(), augmented_config, training=True)

    random.seed(7)
    np.random.seed(7)
    augmented = dataset[0]["inputs"].numpy()

    assert augmented.shape == baseline.shape
    assert augmented.shape == (16, 3, 32, 32)
    assert np.isfinite(augmented).all()
    assert augmented.min() >= 0.0
    assert augmented.max() <= 1.0
    assert not np.allclose(augmented, baseline)
