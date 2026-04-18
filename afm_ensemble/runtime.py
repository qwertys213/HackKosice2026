from __future__ import annotations

import hashlib
import importlib.metadata
import json
import subprocess
import sys
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .config import load_config, load_yaml_config, merge_dicts
from .utils import ensure_dir, load_json, save_json


RUNTIME_VERSION_PACKAGES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "torch",
    "torchvision",
    "timm",
    "lightgbm",
    "catboost",
    "tifffile",
    "pillow",
    "pyyaml",
)


def now_utc_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def stable_json_hash(payload: Any) -> str:
    serialized = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def compute_dataset_fingerprint(dataset_root: str | Path) -> str:
    root = Path(dataset_root)
    if not root.exists():
        return "missing_dataset"
    digest = hashlib.sha256()
    matched = False
    for path in sorted(root.rglob("*__metadata.json")):
        matched = True
        stat = path.stat()
        digest.update(str(path.relative_to(root)).encode("utf-8"))
        digest.update(str(stat.st_size).encode("utf-8"))
        digest.update(str(int(stat.st_mtime_ns)).encode("utf-8"))
    if not matched:
        digest.update(str(root.resolve()).encode("utf-8"))
    return digest.hexdigest()[:16]


def compute_cache_fingerprint(config: dict[str, Any]) -> str:
    payload = {
        "required_channels": config["data"]["required_channels"],
        "whole_image_size": config["preprocessing"]["whole_image_size"],
        "patch_canvas_size": config["preprocessing"]["patch_canvas_size"],
        "patch_grid": config["preprocessing"]["patch_grid"],
        "patch_size": config["preprocessing"]["patch_size"],
        "clip_percentiles": config["preprocessing"]["clip_percentiles"],
        "texture_size": config["preprocessing"]["texture_size"],
    }
    return stable_json_hash(payload)


def _load_profile_overlay(config: dict[str, Any], profile_name: str | None) -> dict[str, Any]:
    if not profile_name:
        return deepcopy(config)
    profiles_root = Path(config["profiles"]["profiles_root"])
    profile_path = profiles_root / f"{profile_name}.yaml"
    overlay = load_yaml_config(profile_path)
    return merge_dicts(config, overlay)


def _safe_git_head(cwd: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return ""


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package_name in RUNTIME_VERSION_PACKAGES:
        try:
            versions[package_name] = importlib.metadata.version(package_name)
        except importlib.metadata.PackageNotFoundError:
            versions[package_name] = ""
    return versions


def _resolve_experiment_paths(config: dict[str, Any], experiment_name: str) -> dict[str, str]:
    artifact_root = Path(config["data"]["artifact_root"])
    experiment_root = artifact_root / "experiments" / experiment_name
    shared_cache_root = artifact_root / "shared_cache"
    global_reports_root = artifact_root / "reports"
    return {
        "artifact_root": str(artifact_root),
        "experiment_root": str(experiment_root),
        "shared_cache_root": str(shared_cache_root),
        "global_reports_root": str(global_reports_root),
        "pseudo_labels_root": str(experiment_root / "pseudo_labels"),
        "manifest_path": str(experiment_root / "manifest.csv"),
        "manifest_stats_path": str(experiment_root / "manifest.stats.json"),
        "manifest_drop_audit_path": str(experiment_root / "manifest_drop_audit.json"),
        "outer_splits_path": str(experiment_root / "outer_splits.json"),
        "stacker_splits_path": str(experiment_root / "stacker_splits.json"),
        "models_root": str(experiment_root / "models"),
        "predictions_root": str(experiment_root / "predictions"),
        "features_root": str(experiment_root / "features"),
        "reports_root": str(experiment_root / "reports"),
        "inference_root": str(experiment_root / "inference"),
        "resolved_config_path": str(experiment_root / "resolved_config.yaml"),
        "run_manifest_path": str(experiment_root / "run_manifest.json"),
        "environment_path": str(experiment_root / "environment.json"),
        "split_audit_path": str(experiment_root / "split_audit.json"),
        "artifact_index_path": str(experiment_root / "artifact_index.json"),
        "cache_metrics_path": str(experiment_root / "cache_metrics.json"),
    }


def ensure_runtime_context(
    config: dict[str, Any],
    experiment: str | None = None,
    profile: str | None = None,
    resume: bool = False,
    skip_existing: bool = False,
    command: str | None = None,
    argv: list[str] | None = None,
) -> dict[str, Any]:
    hydrated = deepcopy(config)
    resolved_profile = profile or hydrated.get("runtime", {}).get("profile") or hydrated["profiles"]["default_profile"]
    if not hydrated.get("runtime", {}).get("profile") or profile:
        hydrated = _load_profile_overlay(hydrated, resolved_profile)

    experiment_name = experiment or hydrated.get("runtime", {}).get("experiment") or "default"
    runtime_paths = _resolve_experiment_paths(hydrated, experiment_name)
    hydrated["data"] = merge_dicts(hydrated["data"], runtime_paths)
    hydrated["runtime"] = merge_dicts(
        hydrated.get("runtime", {}),
        {
            "experiment": experiment_name,
            "profile": resolved_profile,
            "resume": bool(resume or hydrated.get("runtime", {}).get("resume", False)),
            "skip_existing": bool(
                skip_existing or hydrated.get("runtime", {}).get("skip_existing", False)
            ),
            "command": command or hydrated.get("runtime", {}).get("command", ""),
            "argv": argv or hydrated.get("runtime", {}).get("argv", []),
            "started_at": hydrated.get("runtime", {}).get("started_at", now_utc_iso()),
            "cwd": hydrated.get("runtime", {}).get("cwd", str(Path.cwd())),
        },
    )
    hydrated["runtime"]["dataset_fingerprint"] = compute_dataset_fingerprint(
        hydrated["data"]["dataset_root"]
    )
    hydrated["runtime"]["cache_fingerprint"] = compute_cache_fingerprint(hydrated)
    hydrated["runtime"]["config_hash"] = stable_json_hash(
        {
            "profiles": hydrated.get("profiles", {}),
            "data": {
                key: value
                for key, value in hydrated["data"].items()
                if key
                not in {
                    "experiment_root",
                    "pseudo_labels_root",
                    "manifest_path",
                    "manifest_stats_path",
                    "manifest_drop_audit_path",
                    "outer_splits_path",
                    "stacker_splits_path",
                    "models_root",
                    "predictions_root",
                    "features_root",
                    "reports_root",
                    "inference_root",
                    "resolved_config_path",
                    "run_manifest_path",
                    "environment_path",
                    "split_audit_path",
                    "artifact_index_path",
                    "cache_metrics_path",
                }
            },
            "splits": hydrated["splits"],
            "stacker_splits": hydrated["stacker_splits"],
            "preprocessing": hydrated["preprocessing"],
            "training": hydrated["training"],
            "augmentations": hydrated["augmentations"],
            "inference": hydrated["inference"],
            "families": hydrated["families"],
            "stacker": hydrated["stacker"],
        }
    )
    return hydrated


def build_runtime_config(
    config_path: str | Path | None,
    experiment: str | None = None,
    profile: str | None = None,
    resume: bool = False,
    skip_existing: bool = False,
    command: str | None = None,
    argv: list[str] | None = None,
) -> dict[str, Any]:
    config = load_config(config_path)
    return ensure_runtime_context(
        config,
        experiment=experiment,
        profile=profile,
        resume=resume,
        skip_existing=skip_existing,
        command=command,
        argv=argv,
    )


def initialize_experiment(config: dict[str, Any]) -> None:
    experiment_root = ensure_dir(Path(config["data"]["experiment_root"]))
    ensure_dir(Path(config["data"]["models_root"]))
    ensure_dir(Path(config["data"]["predictions_root"]))
    ensure_dir(Path(config["data"]["features_root"]))
    ensure_dir(Path(config["data"]["reports_root"]))
    ensure_dir(Path(config["data"]["inference_root"]))
    ensure_dir(Path(config["data"]["pseudo_labels_root"]))
    ensure_dir(Path(config["data"]["shared_cache_root"]))
    ensure_dir(Path(config["data"]["global_reports_root"]))

    resolved_config_path = Path(config["data"]["resolved_config_path"])
    resolved_config_path.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )

    environment_payload = {
        "python_version": sys.version,
        "platform": sys.platform,
        "git_head": _safe_git_head(Path.cwd()),
        "package_versions": _package_versions(),
        "dataset_fingerprint": config["runtime"]["dataset_fingerprint"],
        "cache_fingerprint": config["runtime"]["cache_fingerprint"],
        "config_hash": config["runtime"]["config_hash"],
        "experiment": config["runtime"]["experiment"],
        "profile": config["runtime"]["profile"],
        "command": config["runtime"]["command"],
        "argv": config["runtime"]["argv"],
        "started_at": config["runtime"]["started_at"],
    }
    save_json(Path(config["data"]["environment_path"]), environment_payload)

    run_manifest_path = Path(config["data"]["run_manifest_path"])
    if not run_manifest_path.exists():
        save_json(
            run_manifest_path,
            {
                "experiment": config["runtime"]["experiment"],
                "profile": config["runtime"]["profile"],
                "started_at": config["runtime"]["started_at"],
                "steps": [],
            },
        )


def record_step(
    config: dict[str, Any],
    step_name: str,
    status: str,
    outputs: list[str] | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    run_manifest_path = Path(config["data"]["run_manifest_path"])
    payload = load_json(run_manifest_path) if run_manifest_path.exists() else {"steps": []}
    payload.setdefault("steps", [])
    payload["steps"].append(
        {
            "step": step_name,
            "status": status,
            "timestamp": now_utc_iso(),
            "outputs": outputs or [],
            "details": details or {},
        }
    )
    save_json(run_manifest_path, payload)


def update_cache_metrics(config: dict[str, Any], cache_stats: dict[str, Any]) -> None:
    save_json(Path(config["data"]["cache_metrics_path"]), cache_stats)


def update_artifact_index(config: dict[str, Any]) -> None:
    experiment_root = Path(config["data"]["experiment_root"])
    files = [
        str(path.relative_to(experiment_root))
        for path in sorted(experiment_root.rglob("*"))
        if path.is_file()
    ]
    save_json(
        Path(config["data"]["artifact_index_path"]),
        {
            "experiment": config["runtime"]["experiment"],
            "profile": config["runtime"]["profile"],
            "files": files,
        },
    )
