"""
Morphological Cell Analysis for AFM Height Maps.

In Atomic Force Microscopy, the height channel directly measures the physical
elevation of the sample surface in nanometres. Biological cells appear as
elevated "islands" above the flat substrate/glass.

Key insight: different diseases alter cell morphology in measurable ways:
  - SklerózaMultiplex: cells show altered membrane rigidity → changed height spread
  - Diabetes: affects cytoskeletal structure → changed cell clustering pattern
  - SucheOko (dry eye): ocular surface cell count/density differs
  - PGOV_Glaukom: trabecular meshwork cell morphology changes

This module segments cell bodies from substrate, labels connected components,
and extracts morphological descriptors that are impossible to capture with
pixel-level texture features alone.

All implemented in pure NumPy (no scipy) for portability.
"""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Connected component labelling (BFS, pure NumPy/Python)
# ---------------------------------------------------------------------------

def _connected_components_bfs(binary: np.ndarray) -> tuple[np.ndarray, int]:
    """
    Label connected foreground regions in a binary image via BFS.

    Returns:
        labels:   int32 array with same shape as binary, 0=background, 1..N=components
        n_labels: total number of components found
    """
    h, w = binary.shape
    labels = np.zeros((h, w), dtype=np.int32)
    current_label = 0
    neighbors = ((-1, 0), (1, 0), (0, -1), (0, 1))

    for r in range(h):
        for c in range(w):
            if binary[r, c] == 0 or labels[r, c] != 0:
                continue
            current_label += 1
            queue: deque[tuple[int, int]] = deque()
            queue.append((r, c))
            labels[r, c] = current_label
            while queue:
                row, col = queue.popleft()
                for dr, dc in neighbors:
                    nr, nc = row + dr, col + dc
                    if 0 <= nr < h and 0 <= nc < w and binary[nr, nc] == 1 and labels[nr, nc] == 0:
                        labels[nr, nc] = current_label
                        queue.append((nr, nc))
    return labels, current_label


# ---------------------------------------------------------------------------
# Cell segmentation by adaptive thresholding
# ---------------------------------------------------------------------------

def _segment_cells(height: np.ndarray, sigma_above_median: float) -> np.ndarray:
    """
    Threshold a height channel to produce a binary cell mask.

    Cells are regions elevated sigma_above_median standard deviations
    above the image median. This is a rough background subtraction
    that works well for AFM where the substrate is the dominant area.
    """
    median = float(np.median(height))
    std = float(np.std(height))
    threshold = median + sigma_above_median * std
    return (height > threshold).astype(np.uint8)


# ---------------------------------------------------------------------------
# Per-component property extraction
# ---------------------------------------------------------------------------

def _component_stats(
    height: np.ndarray,
    labels: np.ndarray,
    n_labels: int,
    total_pixels: int,
) -> dict[str, Any]:
    """Compute summary statistics over all detected cell components."""
    if n_labels == 0:
        return {
            "count": 0.0,
            "mean_area": 0.0, "max_area": 0.0, "area_std": 0.0,
            "mean_height": 0.0, "max_height": 0.0, "height_std": 0.0,
            "small_fraction": 0.0, "large_fraction": 0.0,
            "total_cell_fraction": 0.0,
            "height_cv": 0.0,          # coefficient of variation of heights
            "area_gini": 0.0,          # Gini coefficient of area distribution
        }

    areas: list[int] = []
    mean_heights: list[float] = []
    max_heights: list[float] = []
    std_heights: list[float] = []

    for lbl in range(1, n_labels + 1):
        mask = labels == lbl
        area = int(mask.sum())
        if area == 0:
            continue
        cell_heights = height[mask]
        areas.append(area)
        mean_heights.append(float(cell_heights.mean()))
        max_heights.append(float(cell_heights.max()))
        std_heights.append(float(cell_heights.std()))

    if not areas:
        return _component_stats(height, labels, 0, total_pixels)

    areas_arr = np.array(areas, dtype=np.float64)
    small_thresh = total_pixels * 0.005   # < 0.5% of image = small fragment
    large_thresh = total_pixels * 0.05   # > 5% of image = large cell body

    # Gini coefficient of area distribution (0=equal, 1=one giant cell dominates)
    sorted_areas = np.sort(areas_arr)
    n = len(sorted_areas)
    gini = float(
        (2.0 * np.sum((np.arange(1, n + 1) * sorted_areas))) / (n * sorted_areas.sum()) - (n + 1) / n
        if sorted_areas.sum() > 0 else 0.0
    )

    all_mean_h = np.array(mean_heights, dtype=np.float64)
    mean_h_global = float(all_mean_h.mean())
    std_h_global = float(all_mean_h.std())
    return {
        "count": float(n_labels),
        "mean_area": float(areas_arr.mean()),
        "max_area": float(areas_arr.max()),
        "area_std": float(areas_arr.std()),
        "mean_height": mean_h_global,
        "max_height": float(np.max(max_heights)),
        "height_std": std_h_global,
        "small_fraction": float(np.sum(areas_arr < small_thresh)) / n,
        "large_fraction": float(np.sum(areas_arr >= large_thresh)) / n,
        "total_cell_fraction": float(areas_arr.sum()) / total_pixels,
        "height_cv": std_h_global / (abs(mean_h_global) + 1e-12),
        "area_gini": max(0.0, gini),
    }


# ---------------------------------------------------------------------------
# Main public API
# ---------------------------------------------------------------------------

def extract_morphological_features(
    height_channel: np.ndarray,
    channel_name: str = "height",
) -> dict[str, float]:
    """
    Extract morphological cell features from an AFM height channel.

    Runs segmentation at three sensitivity levels (sigma = 0.5, 0.75, 1.0)
    to capture both faint small cells and prominent large cell bodies.

    Example output features:
        height_morph_t050_count          -- cell cluster count at sigma=0.5
        height_morph_t075_mean_area      -- mean cell area at sigma=0.75
        height_morph_t100_area_gini      -- size inequality at sigma=1.0
        height_morph_t075_total_cell_frac -- fraction of image covered by cells
        ...
    """
    features: dict[str, float] = {}
    total_pixels = height_channel.size
    sigmas = [0.5, 0.75, 1.0]

    for sigma in sigmas:
        tag = f"t{int(sigma * 100):03d}"
        binary = _segment_cells(height_channel, sigma_above_median=sigma)
        labels, n_labels = _connected_components_bfs(binary)
        stats = _component_stats(height_channel, labels, n_labels, total_pixels)
        for stat_name, value in stats.items():
            features[f"{channel_name}_morph_{tag}_{stat_name}"] = float(value)

    # Height above substrate (cells vs. background comparison)
    median = float(np.median(height_channel))
    substrate_mask = height_channel <= median
    cell_mask = height_channel > median
    if substrate_mask.any() and cell_mask.any():
        substrate_mean = float(height_channel[substrate_mask].mean())
        cell_mean = float(height_channel[cell_mask].mean())
        features[f"{channel_name}_morph_cell_substrate_ratio"] = cell_mean / (abs(substrate_mean) + 1e-12)
        features[f"{channel_name}_morph_cell_substrate_diff"] = cell_mean - substrate_mean
    else:
        features[f"{channel_name}_morph_cell_substrate_ratio"] = 1.0
        features[f"{channel_name}_morph_cell_substrate_diff"] = 0.0

    return features
