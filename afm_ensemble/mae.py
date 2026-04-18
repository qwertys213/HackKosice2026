from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .models import _create_timm_model


def patchify(images: torch.Tensor, patch_size: int) -> torch.Tensor:
    batch_size, channels, height, width = images.shape
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(
            f"Image size {(height, width)} must be divisible by patch_size={patch_size}."
        )
    patches_h = height // patch_size
    patches_w = width // patch_size
    patches = images.view(
        batch_size,
        channels,
        patches_h,
        patch_size,
        patches_w,
        patch_size,
    )
    patches = patches.permute(0, 2, 4, 1, 3, 5).contiguous()
    return patches.view(batch_size, patches_h * patches_w, channels * patch_size * patch_size)


def sample_patch_mask(
    batch_size: int,
    num_patches: int,
    mask_ratio: float,
    device: torch.device | str,
) -> torch.Tensor:
    if not 0.0 < mask_ratio < 1.0:
        raise ValueError(f"mask_ratio must be between 0 and 1, got {mask_ratio}.")
    num_masked = max(1, int(round(num_patches * mask_ratio)))
    noise = torch.rand(batch_size, num_patches, device=device)
    ids = noise.argsort(dim=1)
    mask = torch.zeros(batch_size, num_patches, device=device, dtype=torch.bool)
    mask.scatter_(1, ids[:, :num_masked], True)
    return mask


def patch_mask_to_pixel_mask(
    patch_mask: torch.Tensor,
    patch_size: int,
    height: int,
    width: int,
) -> torch.Tensor:
    if height % patch_size != 0 or width % patch_size != 0:
        raise ValueError(
            f"Image size {(height, width)} must be divisible by patch_size={patch_size}."
        )
    patches_h = height // patch_size
    patches_w = width // patch_size
    pixel_mask = patch_mask.view(-1, patches_h, patches_w)
    pixel_mask = pixel_mask.repeat_interleave(patch_size, dim=1)
    pixel_mask = pixel_mask.repeat_interleave(patch_size, dim=2)
    return pixel_mask.unsqueeze(1).to(dtype=torch.float32)


def apply_patch_mask(
    images: torch.Tensor,
    patch_mask: torch.Tensor,
    patch_size: int,
    fill_value: float = 0.0,
) -> torch.Tensor:
    pixel_mask = patch_mask_to_pixel_mask(
        patch_mask=patch_mask,
        patch_size=patch_size,
        height=images.shape[-2],
        width=images.shape[-1],
    ).to(device=images.device, dtype=images.dtype)
    fill_tensor = torch.full_like(images, fill_value)
    return torch.where(pixel_mask.bool(), fill_tensor, images)


def masked_patch_mse(
    reconstruction: torch.Tensor,
    target: torch.Tensor,
    pixel_mask: torch.Tensor,
) -> torch.Tensor:
    expanded_mask = pixel_mask.to(device=reconstruction.device, dtype=reconstruction.dtype).expand_as(reconstruction)
    squared_error = (reconstruction - target) ** 2
    denominator = expanded_mask.sum().clamp_min(1.0)
    return (squared_error * expanded_mask).sum() / denominator


def extract_encoder_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    encoder = model.encoder if hasattr(model, "encoder") else model
    return {key: value.detach().cpu() for key, value in encoder.state_dict().items()}


def load_mae_encoder_state_dict(source: str | Path | dict[str, Any]) -> dict[str, torch.Tensor]:
    if isinstance(source, (str, Path)):
        payload = torch.load(source, map_location="cpu", weights_only=False)
    else:
        payload = source
    if not isinstance(payload, dict):
        raise TypeError("MAE checkpoint must resolve to a mapping.")
    if "encoder_state_dict" in payload:
        state_dict = payload["encoder_state_dict"]
    else:
        state_dict = payload
    if not isinstance(state_dict, dict):
        raise TypeError("MAE checkpoint did not contain an encoder_state_dict.")
    return state_dict


class LightweightMaskedAutoencoder(nn.Module):
    def __init__(
        self,
        model_name: str,
        in_chans: int,
        image_size: int,
        patch_size: int = 16,
        mask_ratio: float = 0.75,
        decoder_dim: int = 256,
        encoder_pretrained: bool = False,
    ) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(
                f"image_size={image_size} must be divisible by patch_size={patch_size}."
            )
        self.model_name = model_name
        self.in_chans = in_chans
        self.image_size = image_size
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.encoder = _create_timm_model(
            model_name,
            pretrained=encoder_pretrained,
            in_chans=in_chans,
            num_classes=0,
            global_pool="",
            img_size=image_size,
        )
        feature_dim = getattr(self.encoder, "num_features", None)
        if feature_dim is None:
            raise ValueError(f"Could not determine encoder feature dimension for {model_name}.")
        self.decoder = nn.Sequential(
            nn.Conv2d(feature_dim, decoder_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(decoder_dim, decoder_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(decoder_dim, in_chans, kernel_size=1),
        )

    def _encoder_features(self, images: torch.Tensor) -> torch.Tensor:
        features = self.encoder.forward_features(images)
        if isinstance(features, (tuple, list)):
            features = features[-1]
        if features.ndim == 4:
            return features
        if features.ndim == 3:
            batch_size, tokens, channels = features.shape
            if int(tokens**0.5) ** 2 != tokens and int((tokens - 1) ** 0.5) ** 2 == tokens - 1:
                features = features[:, 1:, :]
                tokens = features.shape[1]
            spatial = int(tokens**0.5)
            if spatial * spatial != tokens:
                raise ValueError(
                    f"Cannot reshape encoder tokens of length {tokens} into a square feature map."
                )
            return features.transpose(1, 2).reshape(batch_size, channels, spatial, spatial)
        raise ValueError(f"Unsupported encoder feature shape: {tuple(features.shape)}")

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        _, _, height, width = images.shape
        num_patches = (height // self.patch_size) * (width // self.patch_size)
        patch_mask = sample_patch_mask(
            batch_size=images.shape[0],
            num_patches=num_patches,
            mask_ratio=self.mask_ratio,
            device=images.device,
        )
        masked_images = apply_patch_mask(images, patch_mask, patch_size=self.patch_size)
        features = self._encoder_features(masked_images)
        reconstruction = self.decoder(features)
        reconstruction = F.interpolate(
            reconstruction,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
        pixel_mask = patch_mask_to_pixel_mask(
            patch_mask=patch_mask,
            patch_size=self.patch_size,
            height=height,
            width=width,
        ).to(device=images.device)
        loss = masked_patch_mse(reconstruction, images, pixel_mask)
        return {
            "loss": loss,
            "reconstruction": reconstruction,
            "masked_inputs": masked_images,
            "patch_mask": patch_mask,
            "pixel_mask": pixel_mask,
        }
