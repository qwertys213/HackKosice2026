from __future__ import annotations

from copy import deepcopy

from afm_ensemble.manifest import prepare_manifest
from afm_ensemble.splits import build_group_holdout_splits
from afm_ensemble.training import train_base_family


def test_optional_multiscale_and_linear_families_train(smoke_dataset):
    _, config = smoke_dataset
    config = deepcopy(config)
    prepare_manifest(config)
    build_group_holdout_splits(config, split_kind="outer")

    for family_name in ("convnext_tiny_multiscale_mil", "linear_texture", "linear_metadata"):
        summary = train_base_family(config, family_name)
        assert "macro_f1_mean" in summary

