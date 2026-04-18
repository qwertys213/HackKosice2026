from __future__ import annotations

import json
from pathlib import Path

from afm_ensemble.manifest import prepare_manifest
from afm_ensemble.splits import build_group_holdout_splits
from afm_ensemble.utils import load_json


def test_prepare_manifest_contains_required_fields_and_unicode_normalization(plan_dataset):
    _, config = plan_dataset
    manifest = prepare_manifest(config)
    expected_columns = {
        "sample_id",
        "class_name",
        "canonical_class_name",
        "normalized_class_name",
        "class_id",
        "group_id",
        "group_key",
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
    assert manifest.loc[
        manifest["class_name"] == "Skler\u00f3zaMultiplex",
        "normalized_class_name",
    ].eq("SklerozaMultiplex").all()

    stats_path = Path(config["data"]["manifest_stats_path"])
    drop_audit_path = Path(config["data"]["manifest_drop_audit_path"])
    assert stats_path.exists()
    assert drop_audit_path.exists()
    drop_audit = load_json(drop_audit_path)
    assert drop_audit["samples_after_filtering"] == len(manifest)


def test_build_outer_and_stacker_splits_are_group_disjoint_and_cover_all_groups(plan_dataset):
    _, config = plan_dataset
    manifest = prepare_manifest(config)
    outer_splits = build_group_holdout_splits(config, manifest, split_kind="outer")
    stacker_splits = build_group_holdout_splits(config, manifest, split_kind="stacker")
    assert len(outer_splits) == 10
    assert len(stacker_splits) == 10

    for split_set in (outer_splits, stacker_splits):
        seen_groups = set()
        for split in split_set:
            train_samples = set(split["train_samples"])
            val_samples = set(split["validation_samples"])
            assert train_samples.isdisjoint(val_samples)
            assert set(split["train_group_keys"]).isdisjoint(set(split["validation_group_keys"]))
            val_groups_by_class = split["validation_groups_by_class"]
            assert len(val_groups_by_class["Diabetes"]) == 1
            assert len(val_groups_by_class["PGOV_Glaukom"]) == 1
            assert len(val_groups_by_class["Skler\u00f3zaMultiplex"]) == 2
            assert len(val_groups_by_class["SucheOko"]) == 1
            assert len(val_groups_by_class["ZdraviLudia"]) == 4
            for groups in val_groups_by_class.values():
                seen_groups.update(groups)
        assert seen_groups == set(manifest["group_key"].unique())

    split_audit = load_json(Path(config["data"]["split_audit_path"]))
    assert "outer" in split_audit
    assert "stacker" in split_audit


def test_prepare_manifest_applies_pseudo_labels_only_to_unlabeled_rows(plan_dataset):
    dataset_root, config = plan_dataset
    manifest = prepare_manifest(config, include_pseudo_labels=False)
    source_row = manifest.iloc[0]

    unknown_dir = dataset_root / "UnknownClass"
    unknown_dir.mkdir(parents=True, exist_ok=True)
    new_sample_id = "pseudo_case.000"
    for suffix in (
        "__zsensor.tiff",
        "__amplitudeerror.tiff",
        "__height.tiff",
        "__phase.tiff",
    ):
        source_path = Path(str(source_row[f"{suffix[2:-5]}_path" if suffix != "__height.tiff" else "height_path"]))
        (unknown_dir / f"{new_sample_id}{suffix}").write_bytes(source_path.read_bytes())

    source_metadata = load_json(Path(source_row["metadata_path"]))
    source_metadata["source_file"] = new_sample_id
    source_metadata["source_relative_path"] = f"UnknownClass\\{new_sample_id}"
    (unknown_dir / f"{new_sample_id}__metadata.json").write_text(
        json.dumps(source_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (unknown_dir / f"{new_sample_id}__header.txt").write_text("*Pseudo test header\n", encoding="utf-8")

    raw_manifest = prepare_manifest(config, include_pseudo_labels=False)
    unlabeled_row = raw_manifest.loc[raw_manifest["sample_id"] == new_sample_id].iloc[0]
    assert int(unlabeled_row["class_id"]) == -1
    assert unlabeled_row["label_source"] == "unlabeled"

    pseudo_root = Path(config["data"]["pseudo_labels_root"])
    pseudo_root.mkdir(parents=True, exist_ok=True)
    (pseudo_root / f"{new_sample_id}__pseudo_metadata.json").write_text(
        json.dumps(
            {
                "sample_id": new_sample_id,
                "class_name": "Diabetes",
                "class_id": 0,
                "confidence": 0.991,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (pseudo_root / f"{source_row['sample_id']}__pseudo_metadata.json").write_text(
        json.dumps(
            {
                "sample_id": source_row["sample_id"],
                "class_name": "PGOV_Glaukom",
                "class_id": 1,
                "confidence": 0.999,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    merged_manifest = prepare_manifest(config)
    pseudo_row = merged_manifest.loc[merged_manifest["sample_id"] == new_sample_id].iloc[0]
    ground_truth_row = merged_manifest.loc[merged_manifest["sample_id"] == source_row["sample_id"]].iloc[0]

    assert int(pseudo_row["class_id"]) == 0
    assert pseudo_row["class_name"] == "Diabetes"
    assert pseudo_row["label_source"] == "pseudo"
    assert float(pseudo_row["pseudo_confidence"]) == 0.991
    assert pseudo_row["group_key"] == f"Diabetes::{pseudo_row['group_id']}"

    assert int(ground_truth_row["class_id"]) == int(source_row["class_id"])
    assert ground_truth_row["class_name"] == source_row["class_name"]
    assert ground_truth_row["label_source"] == "ground_truth"
