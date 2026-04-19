from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from .cache import (
    cache_enabled,
    feature_cache_paths,
    read_feature_cache,
    write_feature_cache,
)
from .manifest import load_manifest
from .morphology import extract_morphological_features
from .preprocessing import (
    load_required_stack,
    normalize_stack,
    preprocess_stack,
    summarize_channel,
)
from .runtime import ensure_runtime_context
from .utils import ensure_dir, progress_print


def _feature_progress_interval(total_rows: int) -> int:
    if total_rows <= 10:
        return 1
    return max(1, min(25, total_rows // 10))


def _safe_corrcoef(first: np.ndarray, second: np.ndarray) -> float:
    if np.std(first) < 1e-8 or np.std(second) < 1e-8:
        return 0.0
    return float(np.corrcoef(first, second)[0, 1])


def _append_anomaly_scores(
    texture_frame: pd.DataFrame,
    summary_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Fit an IsolationForest on the combined tabular manifold and append a
    [0, 1] anomaly severity score for each sample.

    `decision_function` is positive for inliers and negative for outliers.
    We map all inliers to 0.0 and rescale the negative margin so the most
    isolated sample becomes 1.0.
    """
    if texture_frame.empty or summary_frame.empty:
        texture_frame = texture_frame.copy()
        summary_frame = summary_frame.copy()
        texture_frame["anomaly_score"] = 0.0
        summary_frame["anomaly_score"] = 0.0
        return texture_frame, summary_frame

    merged = texture_frame.merge(
        summary_frame,
        on="sample_id",
        how="inner",
        suffixes=("_texture", "_summary"),
    )
    feature_columns = [column for column in merged.columns if column != "sample_id"]
    if not feature_columns:
        texture_frame = texture_frame.copy()
        summary_frame = summary_frame.copy()
        texture_frame["anomaly_score"] = 0.0
        summary_frame["anomaly_score"] = 0.0
        return texture_frame, summary_frame

    matrix = merged[feature_columns].replace([np.inf, -np.inf], np.nan)
    matrix = matrix.apply(pd.to_numeric, errors="coerce")
    matrix = matrix.fillna(matrix.median(numeric_only=True)).fillna(0.0)
    matrix_np = matrix.to_numpy(dtype=np.float32, copy=False)

    if len(matrix_np) < 4:
        anomaly_scores = np.zeros(len(matrix_np), dtype=np.float32)
    else:
        progress_print(
            f"[features] Fitting IsolationForest for anomaly scores on {len(matrix_np)} sample(s)"
        )
        detector = IsolationForest(
            n_estimators=256,
            contamination="auto",
            random_state=42,
            n_jobs=-1,
        )
        detector.fit(matrix_np)
        signed_margin = detector.decision_function(matrix_np).astype(np.float32, copy=False)
        severity = np.clip(-signed_margin, 0.0, None)
        max_severity = float(severity.max()) if len(severity) else 0.0
        if max_severity > 1e-8:
            anomaly_scores = severity / max_severity
        else:
            anomaly_scores = np.zeros(len(severity), dtype=np.float32)
        progress_print("[features] IsolationForest anomaly scoring completed")

    anomaly_frame = pd.DataFrame(
        {
            "sample_id": merged["sample_id"].to_numpy(copy=False),
            "anomaly_score": anomaly_scores.astype(np.float32, copy=False),
        }
    )
    texture_frame = texture_frame.merge(anomaly_frame, on="sample_id", how="left")
    summary_frame = summary_frame.merge(anomaly_frame, on="sample_id", how="left")
    texture_frame["anomaly_score"] = texture_frame["anomaly_score"].fillna(0.0).astype(np.float32)
    summary_frame["anomaly_score"] = summary_frame["anomaly_score"].fillna(0.0).astype(np.float32)
    return texture_frame, summary_frame


# ---------------------------------------------------------------------------
# System 3A – Gabor Filter Bank
# ---------------------------------------------------------------------------

def _gabor_kernel(theta: float, sigma: float, frequency: float, size: int = 15) -> np.ndarray:
    """Build a real-valued zero-mean Gabor kernel."""
    half = size // 2
    y_coords, x_coords = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float64)
    x_rot = x_coords * np.cos(theta) + y_coords * np.sin(theta)
    y_rot = -x_coords * np.sin(theta) + y_coords * np.cos(theta)
    sigma_x, sigma_y = sigma, sigma * 1.5
    envelope = np.exp(-0.5 * (x_rot ** 2 / sigma_x ** 2 + y_rot ** 2 / sigma_y ** 2))
    carrier = np.cos(2.0 * np.pi * frequency * x_rot)
    kernel = (envelope * carrier).astype(np.float32)
    kernel -= kernel.mean()
    norm = float(np.sqrt((kernel ** 2).sum()))
    return kernel / (norm + 1e-12)


def _gabor_bank_features(channel: np.ndarray) -> dict[str, float]:
    """
    Apply a 6-orientation x 4-scale Gabor filter bank.
    Returns 48 features per channel (mean + energy per filter).
    """
    orientations = np.linspace(0, np.pi, 6, endpoint=False)
    scales = [(2.0, 0.10), (3.0, 0.07), (5.0, 0.05), (7.0, 0.03)]
    features: dict[str, float] = {}
    padded = np.pad(channel, 7, mode="reflect")
    ph, pw = channel.shape
    for scale_idx, (sigma, freq) in enumerate(scales):
        for theta_idx, theta in enumerate(orientations):
            kernel = _gabor_kernel(theta, sigma, freq, size=15)
            kh, kw = kernel.shape
            response = np.zeros((ph, pw), dtype=np.float64)
            for r in range(kh):
                for c in range(kw):
                    response += kernel[r, c] * padded[r : r + ph, c : c + pw]
            mag = np.abs(response)
            prefix = f"gabor_s{scale_idx}_o{theta_idx}"
            features[f"{prefix}_mean"] = float(mag.mean())
            features[f"{prefix}_energy"] = float((mag ** 2).mean())
    return features


# ---------------------------------------------------------------------------
# System 3B – Haar Wavelet 3-Level Decomposition
# ---------------------------------------------------------------------------

def _haar_2d_single_level(
    channel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One level of 2-D Haar DWT; returns (LL, LH, HL, HH)."""
    h, w = channel.shape
    if h % 2 != 0:
        channel = np.concatenate([channel, channel[-1:, :]], axis=0)
    if w % 2 != 0:
        channel = np.concatenate([channel, channel[:, -1:]], axis=1)
    even_rows, odd_rows = channel[0::2, :], channel[1::2, :]
    low_rows = (even_rows + odd_rows) * 0.5
    high_rows = (even_rows - odd_rows) * 0.5
    LL = (low_rows[:, 0::2] + low_rows[:, 1::2]) * 0.5
    LH = (low_rows[:, 0::2] - low_rows[:, 1::2]) * 0.5
    HL = (high_rows[:, 0::2] + high_rows[:, 1::2]) * 0.5
    HH = (high_rows[:, 0::2] - high_rows[:, 1::2]) * 0.5
    return LL, LH, HL, HH


def _wavelet_energy_features(channel: np.ndarray, levels: int = 3) -> dict[str, float]:
    """
    Haar wavelet sub-band energies at `levels` decomposition levels.
    Returns 3*levels*2 + 2 features (energy + relative energy per sub-band).
    """
    features: dict[str, float] = {}
    approx = channel.astype(np.float64)
    total_energy = float((approx ** 2).mean()) + 1e-12
    for level in range(1, levels + 1):
        LL, LH, HL, HH = _haar_2d_single_level(approx)
        for band_name, band in [("LH", LH), ("HL", HL), ("HH", HH)]:
            energy = float((band ** 2).mean())
            features[f"wavelet_L{level}_{band_name}_energy"] = energy
            features[f"wavelet_L{level}_{band_name}_rel_energy"] = energy / total_energy
        approx = LL
    features["wavelet_approx_energy"] = float((approx ** 2).mean())
    features["wavelet_approx_rel_energy"] = float((approx ** 2).mean()) / total_energy
    return features


# ---------------------------------------------------------------------------
# System 3C – Box-Counting Fractal Dimension
# ---------------------------------------------------------------------------

def _box_counting_fractal_dimension(channel: np.ndarray) -> float:
    """
    Estimate the 2-D box-counting fractal dimension.
    Healthy cells typically have D_f ~ 1.5; diseased membranes skew higher.
    """
    threshold = float(np.median(channel))
    binary = (channel > threshold).astype(np.uint8)
    h, w = binary.shape
    max_box = min(h, w) // 4
    if max_box < 4:
        return 1.5
    log_s, log_n = [], []
    box_size = 2
    while box_size <= max_box:
        count = 0
        for r in range(0, h - box_size + 1, box_size):
            for c in range(0, w - box_size + 1, box_size):
                if binary[r : r + box_size, c : c + box_size].any():
                    count += 1
        if count > 0:
            log_s.append(np.log(box_size))
            log_n.append(np.log(count))
        box_size *= 2
    if len(log_s) < 2:
        return 1.5
    slope = float(np.polyfit(log_s, log_n, 1)[0])
    return float(abs(slope))


def _advanced_texture_features(channel: np.ndarray, channel_name: str) -> dict[str, float]:
    """Combine all three advanced descriptors for one channel."""
    out: dict[str, float] = {}
    for key, val in _gabor_bank_features(channel).items():
        out[f"{channel_name}_{key}"] = val
    for key, val in _wavelet_energy_features(channel, levels=3).items():
        out[f"{channel_name}_{key}"] = val
    out[f"{channel_name}_fractal_dim"] = _box_counting_fractal_dimension(channel)
    return out


def _cross_channel_features(
    stack: np.ndarray,
    channel_names: list[str],
) -> dict[str, float]:
    """
    Compute pairwise cross-channel interaction features.

    AFM channels are physically correlated:
      - zsensor / height  ≈ surface stiffness proxy
      - amplitudeerror / height  ≈ oscillation damping proxy
      - Pearson correlation between channels reveals scan-quality

    These ratios can only be computed across channels, not within one channel,
    making them unique discriminators that single-channel extractors miss.
    """
    features: dict[str, float] = {}
    n_channels = len(channel_names)

    # Spatial mean correlations between all channel pairs
    for i in range(n_channels):
        for j in range(i + 1, n_channels):
            ch_a = stack[i].ravel().astype(np.float64)
            ch_b = stack[j].ravel().astype(np.float64)
            features[f"cross_corr_{channel_names[i]}_{channel_names[j]}"] = _safe_corrcoef(ch_a, ch_b)

            # Ratio of means: meaningful physical quantity
            mean_b = float(np.mean(ch_b))
            mean_a = float(np.mean(ch_a))
            if abs(mean_b) > 1e-8:
                features[f"cross_ratio_mean_{channel_names[i]}_{channel_names[j]}"] = mean_a / mean_b
            # Ratio of standard deviations: channel noise coupling
            std_a = float(np.std(ch_a))
            std_b = float(np.std(ch_b))
            if std_b > 1e-8:
                features[f"cross_ratio_std_{channel_names[i]}_{channel_names[j]}"] = std_a / std_b

    # Global contrast index: max range across all channels
    ranges = [float(stack[i].max() - stack[i].min()) for i in range(n_channels)]
    if len(ranges) > 0:
        features["cross_range_max"] = float(max(ranges))
        features["cross_range_min"] = float(min(ranges))
        features["cross_range_spread"] = float(max(ranges) - min(ranges))

    # Channel entropy differences (which channel has most information?)
    entropies = []
    for i in range(n_channels):
        hist, _ = np.histogram(stack[i], bins=32, range=(0.0, 1.0), density=True)
        hist = hist + 1e-12
        hist /= hist.sum()
        entropies.append(-float(np.sum(hist * np.log(hist))))
    for i in range(n_channels):
        features[f"{channel_names[i]}_entropy_global"] = entropies[i]
    if len(entropies) > 1:
        features["cross_entropy_range"] = float(max(entropies) - min(entropies))

    return features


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

        # ---- NEW: Advanced texture descriptors (Systems 3A / 3B / 3C) ----
        features.update(_advanced_texture_features(channel, channel_name))

    # ---- NEW: Cross-channel interaction features ----
    features.update(_cross_channel_features(stack, channel_names))

    return features


def extract_summary_features_from_stack(
    stack: np.ndarray,
    channel_names: list[str],
) -> dict[str, float]:
    features: dict[str, float] = {}
    for channel_index, channel_name in enumerate(channel_names):
        for stat_name, value in summarize_channel(stack[channel_index]).items():
            features[f"{channel_name}_summary_{stat_name}"] = value

    # ---- Morphological cell analysis on every channel ----
    # The height channel is the most physically meaningful for morphology,
    # but zsensor also captures vertical cell displacement.
    for channel_index, channel_name in enumerate(channel_names):
        features.update(extract_morphological_features(stack[channel_index], channel_name=channel_name))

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
    total_rows = int(len(manifest))
    interval = _feature_progress_interval(total_rows)

    progress_print(
        f"[features] Building tabular feature tables for {total_rows} sample(s)"
    )

    for index, row in enumerate(manifest.itertuples(index=False), start=1):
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
        if index == 1 or index == total_rows or index % interval == 0:
            progress_print(
                f"[features] Extracted tabular features for {index}/{total_rows} sample(s)"
            )

    texture_frame = pd.DataFrame(texture_rows).sort_values("sample_id").reset_index(drop=True)
    summary_frame = pd.DataFrame(summary_rows).sort_values("sample_id").reset_index(drop=True)
    progress_print("[features] Finished per-sample feature extraction; scoring anomalies next")
    texture_frame, summary_frame = _append_anomaly_scores(texture_frame, summary_frame)
    progress_print("[features] Tabular feature tables completed")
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
            progress_print("[features] Reusing cached tabular feature tables")
            texture_frame, summary_frame = cached
            if "anomaly_score" not in texture_frame.columns or "anomaly_score" not in summary_frame.columns:
                progress_print("[features] Cached tables missing anomaly scores; backfilling now")
                texture_frame, summary_frame = _append_anomaly_scores(texture_frame, summary_frame)
                write_feature_cache(*cache_paths, texture_frame, summary_frame)
            texture_frame.to_csv(texture_path, index=False)
            summary_frame.to_csv(summary_path, index=False)
            return texture_frame, summary_frame

    progress_print("[features] Cache miss for tabular feature tables; rebuilding")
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
        texture_frame = pd.read_csv(texture_path)
        summary_frame = pd.read_csv(summary_path)
        if "anomaly_score" in texture_frame.columns and "anomaly_score" in summary_frame.columns:
            return texture_frame, summary_frame
    return build_feature_tables(config, manifest)
