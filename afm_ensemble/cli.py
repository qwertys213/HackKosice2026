from __future__ import annotations

import argparse
from pathlib import Path

from .cache import save_cache_stats, warm_cache
from .manifest import load_manifest, prepare_manifest
from .predict import predict_ensemble
from .reporting import compare_experiments, generate_experiment_report
from .runtime import build_runtime_config, initialize_experiment, record_step, update_artifact_index
from .splits import build_group_holdout_splits
from .training import generate_oof_predictions, train_base_family, train_stacker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AFM ensemble training pipeline")
    parser.add_argument(
        "--config",
        default="configs/afm_ensemble.yaml",
        help="Path to the YAML config file.",
    )
    parser.add_argument("--experiment", default="", help="Experiment id under artifacts/afm_ensemble/experiments.")
    parser.add_argument("--profile", default="", help="Optional profile overlay from configs/profiles.")
    parser.add_argument("--resume", action="store_true", help="Resume interrupted work where possible.")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse completed artifacts instead of rebuilding them.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("prepare_manifest", help="Build the manifest CSV from TRAIN_SET_AI")

    split_parser = subparsers.add_parser("build_splits", help="Build deterministic group holdout splits")
    split_parser.add_argument(
        "--kind",
        default="all",
        choices=["all", "outer", "stacker"],
        help="Which split set to build.",
    )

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
        help="Optional manifest CSV path for inference.",
    )
    predict_parser.add_argument(
        "--dataset-root",
        default="",
        help="Optional dataset root for on-the-fly inference manifest generation.",
    )
    predict_parser.add_argument(
        "--families",
        default="",
        help="Comma-separated family names. Defaults to config stacker families.",
    )

    warm_parser = subparsers.add_parser("warm_cache", help="Populate shared preprocessing and feature caches")
    warm_parser.add_argument(
        "--manifest",
        default="",
        help="Optional manifest CSV to warm from. Defaults to the experiment manifest.",
    )

    pipeline_parser = subparsers.add_parser("train_pipeline", help="Run the full baseline pipeline")
    pipeline_parser.add_argument(
        "--families",
        default="",
        help="Comma-separated family names. Defaults to config stacker families.",
    )

    report_parser = subparsers.add_parser("report", help="Write experiment reports or compare experiments")
    report_parser.add_argument(
        "--compare",
        default="",
        help="Comma-separated experiment ids to compare.",
    )
    return parser


def _parse_csv_argument(raw_value: str) -> list[str] | None:
    values = [item.strip() for item in raw_value.split(",") if item.strip()]
    return values or None


def _parse_split_ids(raw_value: str) -> list[int] | None:
    values = [item.strip() for item in raw_value.split(",") if item.strip()]
    return [int(item) for item in values] if values else None


def _run_build_splits(config: dict, kind: str) -> None:
    manifest = load_manifest(config)
    if kind in {"all", "outer"}:
        build_group_holdout_splits(config, manifest, split_kind="outer")
    if kind in {"all", "stacker"}:
        build_group_holdout_splits(config, manifest, split_kind="stacker")
    record_step(
        config,
        "build_splits",
        "completed",
        outputs=[
            str(Path(config["data"]["outer_splits_path"])),
            str(Path(config["data"]["stacker_splits_path"])),
        ],
        details={"kind": kind},
    )


def _run_train_pipeline(config: dict, family_names: list[str] | None) -> None:
    prepare_manifest(config)
    _run_build_splits(config, kind="all")
    manifest = load_manifest(config)
    warm_cache(config, manifest)
    selected_families = family_names or list(config["stacker"]["families"])
    for family_name in selected_families:
        train_base_family(config, family_name)
    generate_oof_predictions(config, selected_families)
    train_stacker(config, selected_families)
    predict_ensemble(config, family_names=selected_families)
    generate_experiment_report(config, selected_families)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = build_runtime_config(
        args.config,
        experiment=args.experiment or None,
        profile=args.profile or None,
        resume=args.resume,
        skip_existing=args.skip_existing,
        command=args.command,
        argv=list(vars(args).items()),
    )
    initialize_experiment(config)

    if args.command == "prepare_manifest":
        prepare_manifest(config)
    elif args.command == "build_splits":
        _run_build_splits(config, args.kind)
    elif args.command == "train_base":
        train_base_family(config, args.family, split_ids=_parse_split_ids(args.splits))
    elif args.command == "generate_oof":
        generate_oof_predictions(config, family_names=_parse_csv_argument(args.families))
    elif args.command == "train_stacker":
        train_stacker(config, family_names=_parse_csv_argument(args.families))
    elif args.command == "predict":
        predict_ensemble(
            config,
            manifest_path=Path(args.manifest) if args.manifest else None,
            dataset_root=Path(args.dataset_root) if args.dataset_root else None,
            family_names=_parse_csv_argument(args.families),
        )
    elif args.command == "warm_cache":
        manifest = load_manifest(config, manifest_path=Path(args.manifest) if args.manifest else None)
        warm_cache(config, manifest)
        save_cache_stats(config)
        record_step(config, "warm_cache", "completed", outputs=[str(Path(config["data"]["cache_metrics_path"]))])
    elif args.command == "train_pipeline":
        _run_train_pipeline(config, family_names=_parse_csv_argument(args.families))
    elif args.command == "report":
        if args.compare:
            compare_experiments(config, _parse_csv_argument(args.compare) or [])
        else:
            generate_experiment_report(config)
    else:
        raise ValueError(f"Unsupported command: {args.command}")

    update_artifact_index(config)


if __name__ == "__main__":
    main()

