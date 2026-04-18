from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

# Allow direct execution via `python scripts/pseudo_label.py ...`.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from afm_ensemble.constants import ID_TO_CLASS_NAME
from afm_ensemble.manifest import load_manifest, prepare_manifest
from afm_ensemble.predict import load_stacker_artifact, predict_families, predict_stacker_probabilities
from afm_ensemble.runtime import build_runtime_config, initialize_experiment, now_utc_iso, record_step, update_artifact_index
from afm_ensemble.utils import ensure_dir, progress_print, save_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate pseudo labels for unlabeled AFM samples")
    parser.add_argument("--config", default="configs/afm_ensemble.yaml", help="Path to the YAML config file.")
    parser.add_argument("--experiment", default="", help="Experiment id under artifacts/afm_ensemble/experiments.")
    parser.add_argument("--profile", default="", help="Optional profile overlay from configs/profiles.")
    parser.add_argument("--manifest", default="", help="Optional manifest CSV path.")
    parser.add_argument("--dataset-root", default="", help="Optional dataset root for on-the-fly manifest generation.")
    parser.add_argument("--families", default="", help="Comma-separated family names. Defaults to stacker schema.")
    parser.add_argument("--threshold", type=float, default=0.95, help="Minimum max class probability to keep.")
    parser.add_argument(
        "--output-root",
        default="",
        help="Directory for per-sample pseudo metadata files. Defaults to the experiment pseudo_labels root.",
    )
    return parser


def _parse_csv_argument(raw_value: str) -> list[str] | None:
    values = [item.strip() for item in raw_value.split(",") if item.strip()]
    return values or None


def _load_raw_manifest(config: dict, manifest_path: str, dataset_root: str) -> pd.DataFrame:
    if dataset_root:
        inference_root = ensure_dir(Path(config["data"]["inference_root"]))
        return prepare_manifest(
            config,
            dataset_root=Path(dataset_root),
            manifest_path=inference_root / "manifest.csv",
            include_pseudo_labels=False,
        )
    if manifest_path:
        return load_manifest(
            config,
            manifest_path=Path(manifest_path),
            include_pseudo_labels=False,
        )
    return load_manifest(config, include_pseudo_labels=False)


def _probability_payload(probabilities: list[float]) -> dict[str, float]:
    return {
        ID_TO_CLASS_NAME[class_id]: float(probability)
        for class_id, probability in enumerate(probabilities)
    }


def main() -> None:
    args = build_parser().parse_args()
    config = build_runtime_config(
        args.config,
        experiment=args.experiment or None,
        profile=args.profile or None,
        command="pseudo_label",
        argv=list(vars(args).items()),
    )
    initialize_experiment(config)

    output_root = ensure_dir(Path(args.output_root) if args.output_root else Path(config["data"]["pseudo_labels_root"]))
    raw_manifest = _load_raw_manifest(config, args.manifest, args.dataset_root)
    unlabeled = raw_manifest.loc[raw_manifest["class_id"].astype(int) < 0].reset_index(drop=True)
    if unlabeled.empty:
        unlabeled_predictions_path = output_root / "unlabeled_predictions.csv"
        pseudo_labels_path = output_root / "pseudo_labels.csv"
        summary_path = output_root / "pseudo_label_summary.json"
        summary = {
            "created_at": now_utc_iso(),
            "threshold": float(args.threshold),
            "unlabeled_samples": 0,
            "pseudo_labeled_samples": 0,
            "pseudo_labels_root": str(output_root.resolve()),
        }
        pd.DataFrame(columns=["sample_id", "class_name", "confidence"]).to_csv(pseudo_labels_path, index=False)
        pd.DataFrame(columns=["sample_id", "class_name", "confidence"]).to_csv(unlabeled_predictions_path, index=False)
        save_json(summary_path, summary)
        record_step(
            config,
            "pseudo_label",
            "completed",
            outputs=[str(unlabeled_predictions_path), str(pseudo_labels_path), str(summary_path)],
            details=summary,
        )
        update_artifact_index(config)
        progress_print("[pseudo_label] no unlabeled samples found")
        return

    stacker_payload = load_stacker_artifact(config)
    family_names = _parse_csv_argument(args.families) or list(stacker_payload["families"])
    progress_print(
        f"[pseudo_label] scoring {len(unlabeled)} unlabeled sample(s) with {len(family_names)} family/families"
    )
    family_predictions = predict_families(config, unlabeled, family_names)
    probabilities = predict_stacker_probabilities(
        config,
        family_predictions,
        feature_names=stacker_payload["feature_names"],
    )

    prediction_frame = unlabeled.copy()
    for class_id in range(probabilities.shape[1]):
        prediction_frame[f"prob_{class_id}"] = probabilities[:, class_id]
    prediction_frame["predicted_class_id"] = probabilities.argmax(axis=1)
    prediction_frame["predicted_class_name"] = prediction_frame["predicted_class_id"].map(ID_TO_CLASS_NAME)
    prediction_frame["confidence"] = probabilities.max(axis=1)
    prediction_frame["pseudo_json_path"] = ""

    selected = prediction_frame.loc[prediction_frame["confidence"] >= float(args.threshold)].copy()
    created_at = now_utc_iso()
    for row in selected.itertuples(index=True):
        pseudo_path = output_root / f"{row.sample_id}__pseudo_metadata.json"
        payload = {
            "sample_id": row.sample_id,
            "class_id": int(row.predicted_class_id),
            "class_name": row.predicted_class_name,
            "confidence": float(row.confidence),
            "threshold": float(args.threshold),
            "label_source": "pseudo",
            "created_at": created_at,
            "source_class_name": row.class_name,
            "source_metadata_path": row.metadata_path,
            "group_id": row.group_id,
            "stacker_model_path": stacker_payload["path"],
            "family_names": family_names,
            "probabilities": _probability_payload(
                [getattr(row, f"prob_{class_id}") for class_id in range(probabilities.shape[1])]
            ),
        }
        save_json(pseudo_path, payload)
        selected.at[row.Index, "pseudo_json_path"] = str(pseudo_path.resolve())
        prediction_frame.at[row.Index, "pseudo_json_path"] = str(pseudo_path.resolve())

    prediction_frame.to_csv(output_root / "unlabeled_predictions.csv", index=False)
    selected.to_csv(output_root / "pseudo_labels.csv", index=False)
    summary = {
        "created_at": created_at,
        "threshold": float(args.threshold),
        "unlabeled_samples": int(len(unlabeled)),
        "pseudo_labeled_samples": int(len(selected)),
        "pseudo_labels_root": str(output_root.resolve()),
        "stacker_model_path": stacker_payload["path"],
        "family_names": family_names,
    }
    save_json(output_root / "pseudo_label_summary.json", summary)
    record_step(
        config,
        "pseudo_label",
        "completed",
        outputs=[
            str(output_root / "unlabeled_predictions.csv"),
            str(output_root / "pseudo_labels.csv"),
            str(output_root / "pseudo_label_summary.json"),
        ],
        details=summary,
    )
    update_artifact_index(config)
    progress_print(
        f"[pseudo_label] created {len(selected)} pseudo label(s) above threshold {float(args.threshold):.2f}"
    )


if __name__ == "__main__":
    main()
