from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .cache import (
    cache_enabled,
    feature_cache_paths,
    read_feature_cache,
    write_feature_cache,
)
from .manifest import load_manifest
from .preprocessing import (
    load_required_stack,
    normalize_stack,
    preprocess_stack,
    summarize_channel,
)
from .runtime import ensure_runtime_context
from .utils import ensure_dir


def _safe_corrcoef(first: np.ndarray, second: np.ndarray) -> float:
    if np.std(first) < 1e-8 or np.std(second) < 1e-8:
        return 0.0
    return float(np.corrcoef(first, second)[0, 1])


def _quantize_channel(channel: np.ndarray, levels: int = 16) -> np.ndarray:
    scaled = np.clip(channel, 0.0, 1.0) * (levels - 1)
    return np.rint(scaled).astype(np.int32)


def _glcm_statistics(channel: np.ndarray, levels: int = 16) -> dict[str, float]:
    quantized = _quantize_channel(channel, levels=levels)
    offsets = ((0, 1), (1, 0), (1, 1), (-1, 1))
    stats = {
        "contrast": 0.0,
        "dissimilarity": 0.0,
        "homogeneity": 0.0,
        "asm": 0.0,
        "energy": 0.0,
        "correlation": 0.0,
    }
    for delta_row, delta_col in offsets:
        base = quantized[
            max(0, -delta_row) : quantized.shape[0] - max(0, delta_row),
            max(0, -delta_col) : quantized.shape[1] - max(0, delta_col),
        ]
        neighbor = quantized[
            max(0, delta_row) : quantized.shape[0] - max(0, -delta_row),
            max(0, delta_col) : quantized.shape[1] - max(0, -delta_col),
        ]
        matrix = np.zeros((levels, levels), dtype=np.float64)
        np.add.at(matrix, (base.ravel(), neighbor.ravel()), 1)
        if matrix.sum() == 0:
            continue
        matrix /= matrix.sum()
        ii, jj = np.indices(matrix.shape)
        diff = ii - jj
        stats["contrast"] += float((matrix * diff**2).sum())
        stats["dissimilarity"] += float((matrix * np.abs(diff)).sum())
        stats["homogeneity"] += float((matrix / (1.0 + diff**2)).sum())
        stats["asm"] += float((matrix**2).sum())
        stats["energy"] += float(np.sqrt((matrix**2).sum()))
        marginal_i = matrix.sum(axis=1)
        marginal_j = matrix.sum(axis=0)
        mu_i = float((np.arange(levels) * marginal_i).sum())
        mu_j = float((np.arange(levels) * marginal_j).sum())
        sigma_i = float(np.sqrt(((np.arange(levels) - mu_i) ** 2 * marginal_i).sum()))
        sigma_j = float(np.sqrt(((np.arange(levels) - mu_j) ** 2 * marginal_j).sum()))
        if sigma_i > 1e-8 and sigma_j > 1e-8:
            numerator = ((ii - mu_i) * (jj - mu_j) * matrix).sum()
            stats["correlation"] += float(numerator / (sigma_i * sigma_j))
    for key in stats:
        stats[key] /= len(offsets)
    return stats


def _lbp_histogram(channel: np.ndarray, bins: int = 16) -> np.ndarray:
    center = channel[1:-1, 1:-1]
    neighbors = [
        channel[:-2, :-2],
        channel[:-2, 1:-1],
        channel[:-2, 2:],
        channel[1:-1, 2:],
        channel[2:, 2:],
        channel[2:, 1:-1],
        channel[2:, :-2],
        channel[1:-1, :-2],
    ]
    codes = np.zeros_like(center, dtype=np.uint8)
    for bit, neighbor in enumerate(neighbors):
        codes |= ((neighbor >= center) << bit).astype(np.uint8)
    histogram, _ = np.histogram(codes, bins=bins, range=(0, 256), density=False)
    histogram = histogram.astype(np.float32)
    return histogram / np.clip(histogram.sum(), 1.0, None)


def _fft_band_features(channel: np.ndarray, bands: int = 8) -> np.ndarray:
    fft = np.fft.fftshift(np.fft.fft2(channel))
    magnitude = np.abs(fft)
    rows, cols = channel.shape
    yy, xx = np.indices((rows, cols))
    center_y = (rows - 1) / 2.0
    center_x = (cols - 1) / 2.0
    radius = np.sqrt((yy - center_y) ** 2 + (xx - center_x) ** 2)
    max_radius = np.max(radius)
    boundaries = np.linspace(0.0, max_radius, bands + 1)
    features = []
    for band_index in range(bands):
        mask = (radius >= boundaries[band_index]) & (radius < boundaries[band_index + 1])
        if not mask.any():
            features.append(0.0)
        else:
            features.append(float(magnitude[mask].mean()))
    return np.array(features, dtype=np.float32)


def extract_texture_features_from_stack(
    stack: np.ndarray,
    channel_names: list[str],
) -> dict[str, float]:
    features: dict[str, float] = {}
    for channel_index, channel_name in enumerate(channel_names):
        channel = stack[channel_index]
        histogram, _ = np.histogram(channel, bins=16, range=(0.0, 1.0), density=True)
        for bin_index, value in enumerate(histogram.astype(np.float32)):
            features[f"{channel_name}_hist_{bin_index:02d}"] = float(value)

        gradient_y, gradient_x = np.gradient(channel)
        gradient_mag = np.sqrt(gradient_x**2 + gradient_y**2)
        features[f"{channel_name}_grad_mean"] = float(gradient_mag.mean())
        features[f"{channel_name}_grad_std"] = float(gradient_mag.std())

        for stat_name, value in summarize_channel(channel).items():
            features[f"{channel_name}_{stat_name}"] = value

        fft_features = _fft_band_features(channel)
        for band_index, value in enumerate(fft_features):
            features[f"{channel_name}_fft_{band_index:02d}"] = float(value)

        glcm_features = _glcm_statistics(channel)
        for stat_name, value in glcm_features.items():
            features[f"{channel_name}_glcm_{stat_name}"] = float(value)

        lbp_features = _lbp_histogram(channel)
        for bin_index, value in enumerate(lbp_features):
            features[f"{channel_name}_lbp_{bin_index:02d}"] = float(value)

        flat_channel = channel.ravel()
        features[f"{channel_name}_spatial_corr_x"] = _safe_corrcoef(
            flat_channel[:-1], flat_channel[1:]
        )
        features[f"{channel_name}_spatial_corr_y"] = _safe_corrcoef(
            channel[:-1, :].ravel(), channel[1:, :].ravel()
        )
    return features


def extract_summary_features_from_stack(
    stack: np.ndarray,
    channel_names: list[str],
) -> dict[str, float]:
    features: dict[str, float] = {}
    for channel_index, channel_name in enumerate(channel_names):
        for stat_name, value in summarize_channel(stack[channel_index]).items():
            features[f"{channel_name}_summary_{stat_name}"] = value
    return features


def build_feature_tables_from_manifest(
    manifest: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    config = ensure_runtime_context(config)
    texture_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    texture_size = int(config["preprocessing"]["texture_size"])
    clip_percentiles = config["preprocessing"]["clip_percentiles"]
    channel_names = list(config["data"]["required_channels"])

    for row in manifest.itertuples(index=False):
        raw_stack = load_required_stack(row._asdict(), config=config)
        normalized = preprocess_stack(
            raw_stack,
            output_size=texture_size,
            lower_pct=clip_percentiles[0],
            upper_pct=clip_percentiles[1],
        )
        texture_features = {"sample_id": row.sample_id}
        texture_features.update(extract_texture_features_from_stack(normalized, channel_names))
        texture_rows.append(texture_features)

        summary_stack = normalize_stack(
            raw_stack,
            lower_pct=clip_percentiles[0],
            upper_pct=clip_percentiles[1],
        )
        summary_features = {"sample_id": row.sample_id}
        summary_features.update(extract_summary_features_from_stack(summary_stack, channel_names))
        summary_rows.append(summary_features)

    texture_frame = pd.DataFrame(texture_rows).sort_values("sample_id").reset_index(drop=True)
    summary_frame = pd.DataFrame(summary_rows).sort_values("sample_id").reset_index(drop=True)
    return texture_frame, summary_frame


def build_feature_tables(
    config: dict[str, Any],
    manifest: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    config = ensure_runtime_context(config)
    manifest = manifest if manifest is not None else load_manifest(config)
    features_root = ensure_dir(Path(config["data"]["features_root"]))
    texture_path = features_root / "texture_features.csv"
    summary_path = features_root / "summary_features.csv"

    cache_paths = feature_cache_paths(config, manifest)
    if cache_enabled(config):
        cached = read_feature_cache(*cache_paths)
        if cached is not None:
            texture_frame, summary_frame = cached
            texture_frame.to_csv(texture_path, index=False)
            summary_frame.to_csv(summary_path, index=False)
            return texture_frame, summary_frame

    texture_frame, summary_frame = build_feature_tables_from_manifest(manifest, config)
    if cache_enabled(config):
        write_feature_cache(*cache_paths, texture_frame, summary_frame)
    texture_frame.to_csv(texture_path, index=False)
    summary_frame.to_csv(summary_path, index=False)
    return texture_frame, summary_frame


def load_feature_tables(
    config: dict[str, Any],
    manifest: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    config = ensure_runtime_context(config)
    manifest = manifest if manifest is not None else load_manifest(config)
    features_root = Path(config["data"]["features_root"])
    texture_path = features_root / "texture_features.csv"
    summary_path = features_root / "summary_features.csv"
    if texture_path.exists() and summary_path.exists():
        return pd.read_csv(texture_path), pd.read_csv(summary_path)
    return build_feature_tables(config, manifest)

