from __future__ import annotations

import argparse
from pathlib import Path

from .config import load_config
from .manifest import prepare_manifest
from .predict import predict_ensemble
from .splits import build_group_holdout_splits
from .training import generate_oof_predictions, train_base_family, train_stacker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AFM ensemble training pipeline")
    parser.add_argument(
        "--config",
        default="configs/afm_ensemble.yaml",
        help="Path to the YAML config file.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("prepare_manifest", help="Build the manifest CSV from TRAIN_SET_AI")
    subparsers.add_parser("build_splits", help="Build deterministic group holdout splits")

    train_parser = subparsers.add_parser("train_base", help="Train a base family across splits")
    train_parser.add_argument("--family", required=True, help="Family name to train.")
    train_parser.add_argument(
        "--splits",
        default="",
        help="Comma-separated split ids. Defaults to all configured splits.",
    )

    oof_parser = subparsers.add_parser("generate_oof", help="Aggregate calibrated OOF predictions")
    oof_parser.add_argument(
        "--families",
        default="",
        help="Comma-separated family names. Defaults to config stacker families.",
    )

    stacker_parser = subparsers.add_parser("train_stacker", help="Train the logistic stacker")
    stacker_parser.add_argument(
        "--families",
        default="",
        help="Comma-separated family names. Defaults to config stacker families.",
    )

    predict_parser = subparsers.add_parser("predict", help="Run ensemble inference")
    predict_parser.add_argument(
        "--manifest",
        default="",
        help="Optional manifest CSV path for inference. Defaults to the configured manifest.",
    )
    predict_parser.add_argument(
        "--families",
        default="",
        help="Comma-separated family names. Defaults to config stacker families.",
    )
    return parser


def _parse_csv_argument(raw_value: str) -> list[str] | None:
    values = [item.strip() for item in raw_value.split(",") if item.strip()]
    return values or None


def _parse_split_ids(raw_value: str) -> list[int] | None:
    values = [item.strip() for item in raw_value.split(",") if item.strip()]
    return [int(item) for item in values] if values else None


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)

    if args.command == "prepare_manifest":
        prepare_manifest(config)
        return
    if args.command == "build_splits":
        build_group_holdout_splits(config)
        return
    if args.command == "train_base":
        train_base_family(config, args.family, split_ids=_parse_split_ids(args.splits))
        return
    if args.command == "generate_oof":
        generate_oof_predictions(config, family_names=_parse_csv_argument(args.families))
        return
    if args.command == "train_stacker":
        train_stacker(config, family_names=_parse_csv_argument(args.families))
        return
    if args.command == "predict":
        predict_ensemble(
            config,
            manifest_path=Path(args.manifest) if args.manifest else None,
            family_names=_parse_csv_argument(args.families),
        )
        return
    raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
