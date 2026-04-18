from __future__ import annotations

from afm_ensemble.manifest import prepare_manifest
from afm_ensemble.splits import build_group_holdout_splits


def test_prepare_manifest_contains_required_fields(plan_dataset):
    _, config = plan_dataset
    manifest = prepare_manifest(config)
    expected_columns = {
        "sample_id",
        "class_name",
        "normalized_class_name",
        "class_id",
        "group_id",
        "zsensor_path",
        "amplitudeerror_path",
        "height_path",
        "phase_path",
        "height2_path",
        "width",
        "height",
        "scan_size_x_um",
        "scan_size_y_um",
        "pixel_size_x_um",
        "pixel_size_y_um",
    }
    assert expected_columns.issubset(set(manifest.columns))
    assert manifest["zsensor_path"].ne("").all()
    assert manifest["amplitudeerror_path"].ne("").all()
    assert manifest["height_path"].ne("").all()
    assert manifest["group_key"].nunique() == 22
    assert manifest.loc[manifest["class_name"] == "SklerózaMultiplex", "normalized_class_name"].eq(
        "SklerozaMultiplex"
    ).all()


def test_build_splits_is_group_disjoint_and_covers_all_groups(plan_dataset):
    _, config = plan_dataset
    manifest = prepare_manifest(config)
    splits = build_group_holdout_splits(config, manifest)
    assert len(splits) == 10

    seen_groups = set()
    for split in splits:
        train_samples = set(split["train_samples"])
        val_samples = set(split["validation_samples"])
        assert train_samples.isdisjoint(val_samples)
        val_groups_by_class = split["validation_groups_by_class"]
        assert len(val_groups_by_class["Diabetes"]) == 1
        assert len(val_groups_by_class["PGOV_Glaukom"]) == 1
        assert len(val_groups_by_class["SklerózaMultiplex"]) == 2
        assert len(val_groups_by_class["SucheOko"]) == 1
        assert len(val_groups_by_class["ZdraviLudia"]) == 4
        for groups in val_groups_by_class.values():
            seen_groups.update(groups)

    assert seen_groups == set(manifest["group_key"].unique())
