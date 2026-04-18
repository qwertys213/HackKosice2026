from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .runtime import ensure_runtime_context
from .utils import ensure_dir, load_json, progress_print, save_json, slugify


_CACHE_STATS = {
    "hits": {"square": 0, "whole": 0, "canvas": 0, "features": 0},
    "misses": {"square": 0, "whole": 0, "canvas": 0, "features": 0},
    "writes": {"square": 0, "whole": 0, "canvas": 0, "features": 0},
}


def reset_cache_stats() -> None:
    for section in _CACHE_STATS.values():
        for key in section:
            section[key] = 0


def get_cache_stats() -> dict[str, Any]:
    return {
        "hits": dict(_CACHE_STATS["hits"]),
        "misses": dict(_CACHE_STATS["misses"]),
        "writes": dict(_CACHE_STATS["writes"]),
    }


def _record(kind: str, result: str) -> None:
    _CACHE_STATS[result][kind] += 1


def _shared_cache_root(config: dict[str, Any]) -> Path:
    config = ensure_runtime_context(config)
    root = (
        Path(config["data"]["shared_cache_root"])
        / config["runtime"]["dataset_fingerprint"]
        / config["runtime"]["cache_fingerprint"]
    )
    return ensure_dir(root)


def cache_enabled(config: dict[str, Any]) -> bool:
    return bool(config.get("caching", {}).get("enabled", True))


def sample_cache_key(row: dict[str, Any] | Any) -> str:
    if not isinstance(row, dict):
        row = row._asdict() if hasattr(row, "_asdict") else dict(row)
    payload = "::".join(
        str(row.get(key, ""))
        for key in (
            "class_name",
            "sample_id",
            "metadata_path",
            "zsensor_path",
            "amplitudeerror_path",
            "height_path",
            "phase_path",
            "height2_path",
        )
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"{slugify(str(row.get('sample_id', 'sample')))}__{digest}"


def array_cache_path(config: dict[str, Any], sample_key: str, kind: str, size: int | None = None) -> Path:
    root = _shared_cache_root(config)
    folder = root / kind if size is None else root / f"{kind}_{size}"
    return ensure_dir(folder) / f"{sample_key}.npy"


def load_cached_array(path: Path, kind: str) -> np.ndarray | None:
    if not path.exists():
        _record(kind, "misses")
        return None
    _record(kind, "hits")
    return np.load(path)


def save_cached_array(path: Path, array: np.ndarray, kind: str) -> np.ndarray:
    ensure_dir(path.parent)
    np.save(path, array.astype(np.float32, copy=False))
    _record(kind, "writes")
    return array.astype(np.float32, copy=False)


def feature_cache_paths(config: dict[str, Any], manifest: pd.DataFrame) -> tuple[Path, Path]:
    root = ensure_dir(_shared_cache_root(config) / "features")
    sample_signature = hashlib.sha256(
        "\n".join(sorted(manifest["sample_id"].astype(str).tolist())).encode("utf-8")
    ).hexdigest()[:16]
    subdir = ensure_dir(root / sample_signature)
    return subdir / "texture_features.csv", subdir / "summary_features.csv"


def read_feature_cache(texture_path: Path, summary_path: Path) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    if texture_path.exists() and summary_path.exists():
        _record("features", "hits")
        return pd.read_csv(texture_path), pd.read_csv(summary_path)
    _record("features", "misses")
    return None


def write_feature_cache(
    texture_path: Path,
    summary_path: Path,
    texture_frame: pd.DataFrame,
    summary_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_dir(texture_path.parent)
    texture_frame.to_csv(texture_path, index=False)
    summary_frame.to_csv(summary_path, index=False)
    _record("features", "writes")
    return texture_frame, summary_frame


def save_cache_stats(config: dict[str, Any]) -> None:
    save_json(Path(config["data"]["cache_metrics_path"]), get_cache_stats())


def load_cache_stats(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.exists():
        return get_cache_stats()
    return load_json(file_path)


def _cache_progress_interval(total_rows: int) -> int:
    if total_rows <= 10:
        return 1
    return max(1, min(25, total_rows // 10))


def warm_cache(config: dict[str, Any], manifest: pd.DataFrame) -> dict[str, Any]:
    from .features import build_feature_tables
    from .preprocessing import build_patch_canvas, build_square_input, build_whole_input

    config = ensure_runtime_context(config)
    reset_cache_stats()
    families = list(config["stacker"]["families"])
    family_types = {config["families"][family_name]["type"] for family_name in families if family_name in config["families"]}
    total_rows = int(len(manifest))
    interval = _cache_progress_interval(total_rows)

    progress_print(
        f"[warm_cache] Starting cache warmup for {total_rows} sample(s) across {len(families)} family/families."
    )

    for index, row in enumerate(manifest.itertuples(index=False), start=1):
        row_dict = row._asdict()
        if "whole_image" in family_types or "multiscale_mil" in family_types:
            build_whole_input(row_dict, config)
        if "patch_mil" in family_types or "multiscale_mil" in family_types:
            build_patch_canvas(row_dict, config)
        if config["preprocessing"].get("cache_square_arrays", True):
            build_square_input(row_dict, config)
        if index == 1 or index == total_rows or index % interval == 0:
            stats = get_cache_stats()
            progress_print(
                f"[warm_cache] Processed {index}/{total_rows} sample(s) | "
                f"hits={stats['hits']} writes={stats['writes']}"
            )

    if any(config["families"][family_name]["type"] in {"lightgbm_texture", "catboost_metadata", "linear_texture", "linear_metadata"} for family_name in families):
        progress_print("[warm_cache] Building cached tabular feature tables...")
        build_feature_tables(config, manifest=manifest)

    stats = get_cache_stats()
    save_cache_stats(config)
    progress_print(f"[warm_cache] Completed. hits={stats['hits']} misses={stats['misses']} writes={stats['writes']}")
    return stats
