from __future__ import annotations

from typing import Any, Final

import torch
import torch.nn.functional as F
from torch import nn

from .constants import D4_TTA_VARIANTS


ADVANCED_TTA_VARIANTS: Final[tuple[str, ...]] = (
    "identity",
    "rot90",
    "rot180",
    "rot270",
    "transpose",
    "transpose_rot90",
    "transpose_rot180",
    "transpose_rot270",
    "zoom_center",
    "zoom_center_rot90",
    "zoom_center_rot180",
    "zoom_center_rot270",
    "zoom_tl",
    "zoom_tr",
    "zoom_bl",
    "zoom_br",
)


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


def _resize_to_original(batch: torch.Tensor, crop: torch.Tensor) -> torch.Tensor:
    return F.interpolate(
        crop,
        size=batch.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )


def _crop_region(
    batch: torch.Tensor,
    top: int,
    left: int,
    crop_height: int,
    crop_width: int,
) -> torch.Tensor:
    return batch[:, :, top : top + crop_height, left : left + crop_width]


def _center_crop(batch: torch.Tensor) -> torch.Tensor:
    height, width = batch.shape[-2:]
    crop_height = max(1, height // 2)
    crop_width = max(1, width // 2)
    top = max(0, (height - crop_height) // 2)
    left = max(0, (width - crop_width) // 2)
    return _crop_region(batch, top, left, crop_height, crop_width)


def _quadrant_crop(batch: torch.Tensor, variant: str) -> torch.Tensor:
    height, width = batch.shape[-2:]
    crop_height = max(1, height // 2)
    crop_width = max(1, width // 2)
    top = 0 if variant in {"zoom_tl", "zoom_tr"} else max(0, height - crop_height)
    left = 0 if variant in {"zoom_tl", "zoom_bl"} else max(0, width - crop_width)
    return _crop_region(batch, top, left, crop_height, crop_width)


def apply_advanced_image_tta(batch: torch.Tensor, variant: str) -> torch.Tensor:
    if variant in D4_TTA_VARIANTS:
        return apply_d4_image(batch, variant)
    if variant in {"zoom_center", "zoom_center_rot90", "zoom_center_rot180", "zoom_center_rot270"}:
        crop = _center_crop(batch)
        if variant == "zoom_center_rot90":
            crop = torch.rot90(crop, k=1, dims=(-2, -1))
        elif variant == "zoom_center_rot180":
            crop = torch.rot90(crop, k=2, dims=(-2, -1))
        elif variant == "zoom_center_rot270":
            crop = torch.rot90(crop, k=3, dims=(-2, -1))
        return _resize_to_original(batch, crop)
    if variant in {"zoom_tl", "zoom_tr", "zoom_bl", "zoom_br"}:
        return _resize_to_original(batch, _quadrant_crop(batch, variant))
    raise ValueError(f"Unsupported advanced TTA variant: {variant}")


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


def apply_advanced_patch_bag_tta(
    patch_bag: torch.Tensor,
    variant: str,
    grid_size: int,
    patch_size: int,
) -> torch.Tensor:
    canvas = _bag_to_canvas(patch_bag, grid_size=grid_size, patch_size=patch_size)
    transformed = apply_advanced_image_tta(canvas, variant)
    return _canvas_to_bag(transformed, grid_size=grid_size, patch_size=patch_size)


def d4_variants(enabled: bool, mode: str) -> tuple[str, ...]:
    if not enabled:
        return ("identity",)
    if mode != "d4":
        raise ValueError(f"Unsupported TTA mode: {mode}")
    return D4_TTA_VARIANTS


def tta_variants(enabled: bool, mode: str) -> tuple[str, ...]:
    if not enabled:
        return ("identity",)
    if mode in {"advanced16", "deterministic16", "d4"}:
        return ADVANCED_TTA_VARIANTS
    if mode == "d4_only":
        return D4_TTA_VARIANTS
    raise ValueError(f"Unsupported TTA mode: {mode}")


class TTARunner:
    def __init__(
        self,
        model: nn.Module,
        family_type: str,
        device: torch.device,
        *,
        enabled: bool = True,
        mode: str = "advanced16",
        grid_size: int | None = None,
        patch_size: int | None = None,
    ) -> None:
        self.model = model
        self.family_type = family_type
        self.device = device
        self.grid_size = grid_size
        self.patch_size = patch_size
        self.variants = tta_variants(enabled=enabled, mode=mode)
        if family_type in {"patch_mil", "multiscale_mil"} and (grid_size is None or patch_size is None):
            raise ValueError(f"grid_size and patch_size are required for family_type={family_type}")

    def _forward_variant(
        self,
        variant: str,
        *,
        inputs: torch.Tensor | None = None,
        whole_inputs: torch.Tensor | None = None,
        patch_inputs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.family_type == "multiscale_mil":
            if whole_inputs is None or patch_inputs is None:
                raise ValueError("multiscale_mil TTA requires whole_inputs and patch_inputs")
            whole_augmented = apply_advanced_image_tta(whole_inputs, variant)
            patch_augmented = apply_advanced_patch_bag_tta(
                patch_inputs,
                variant,
                grid_size=int(self.grid_size),
                patch_size=int(self.patch_size),
            )
            return self.model(whole_augmented, patch_augmented)
        if self.family_type == "patch_mil":
            if patch_inputs is None:
                raise ValueError("patch_mil TTA requires patch_inputs")
            patch_augmented = apply_advanced_patch_bag_tta(
                patch_inputs,
                variant,
                grid_size=int(self.grid_size),
                patch_size=int(self.patch_size),
            )
            return self.model(patch_augmented)
        if inputs is None:
            raise ValueError("whole-image TTA requires inputs")
        return self.model(apply_advanced_image_tta(inputs, variant))

    @torch.no_grad()
    def predict_probabilities(self, batch: dict[str, Any]) -> torch.Tensor:
        if self.family_type == "multiscale_mil":
            whole_inputs = batch["whole_inputs"].to(self.device)
            patch_inputs = batch["patch_inputs"].to(self.device)
            probabilities = [
                torch.softmax(
                    self._forward_variant(
                        variant,
                        whole_inputs=whole_inputs,
                        patch_inputs=patch_inputs,
                    ),
                    dim=1,
                )
                for variant in self.variants
            ]
        elif self.family_type == "patch_mil":
            patch_inputs = batch["inputs"].to(self.device)
            probabilities = [
                torch.softmax(self._forward_variant(variant, patch_inputs=patch_inputs), dim=1)
                for variant in self.variants
            ]
        else:
            inputs = batch["inputs"].to(self.device)
            probabilities = [
                torch.softmax(self._forward_variant(variant, inputs=inputs), dim=1)
                for variant in self.variants
            ]
        return torch.stack(probabilities, dim=0).mean(dim=0)
