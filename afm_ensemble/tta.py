from __future__ import annotations

import torch

from .constants import D4_TTA_VARIANTS


def apply_d4_image(batch: torch.Tensor, variant: str) -> torch.Tensor:
    if variant == "identity":
        return batch
    if variant == "rot90":
        return torch.rot90(batch, k=1, dims=(-2, -1))
    if variant == "rot180":
        return torch.rot90(batch, k=2, dims=(-2, -1))
    if variant == "rot270":
        return torch.rot90(batch, k=3, dims=(-2, -1))
    transposed = torch.transpose(batch, -2, -1)
    if variant == "transpose":
        return transposed
    if variant == "transpose_rot90":
        return torch.rot90(transposed, k=1, dims=(-2, -1))
    if variant == "transpose_rot180":
        return torch.rot90(transposed, k=2, dims=(-2, -1))
    if variant == "transpose_rot270":
        return torch.rot90(transposed, k=3, dims=(-2, -1))
    raise ValueError(f"Unsupported D4 variant: {variant}")


def _bag_to_canvas(patch_bag: torch.Tensor, grid_size: int, patch_size: int) -> torch.Tensor:
    batch_size, num_patches, channels, _, _ = patch_bag.shape
    expected = grid_size * grid_size
    if num_patches != expected:
        raise ValueError(f"Patch bag has {num_patches} patches, expected {expected}")
    canvas_size = grid_size * patch_size
    canvas = torch.zeros(
        (batch_size, channels, canvas_size, canvas_size),
        dtype=patch_bag.dtype,
        device=patch_bag.device,
    )
    patch_index = 0
    for row_index in range(grid_size):
        for col_index in range(grid_size):
            top = row_index * patch_size
            left = col_index * patch_size
            canvas[:, :, top : top + patch_size, left : left + patch_size] = patch_bag[:, patch_index]
            patch_index += 1
    return canvas


def _canvas_to_bag(canvas: torch.Tensor, grid_size: int, patch_size: int) -> torch.Tensor:
    patches = []
    for row_index in range(grid_size):
        for col_index in range(grid_size):
            top = row_index * patch_size
            left = col_index * patch_size
            patches.append(canvas[:, :, top : top + patch_size, left : left + patch_size])
    return torch.stack(patches, dim=1)


def apply_d4_patch_bag(
    patch_bag: torch.Tensor,
    variant: str,
    grid_size: int,
    patch_size: int,
) -> torch.Tensor:
    canvas = _bag_to_canvas(patch_bag, grid_size=grid_size, patch_size=patch_size)
    transformed = apply_d4_image(canvas, variant)
    return _canvas_to_bag(transformed, grid_size=grid_size, patch_size=patch_size)


def d4_variants(enabled: bool, mode: str) -> tuple[str, ...]:
    if not enabled:
        return ("identity",)
    if mode != "d4":
        raise ValueError(f"Unsupported TTA mode: {mode}")
    return D4_TTA_VARIANTS

