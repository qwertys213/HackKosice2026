from __future__ import annotations

from pathlib import Path
import warnings
from typing import Any

import torch
from torch import nn

from .channel_attention import ChannelCrossAttentionClassifier


def _create_timm_model(model_name: str, pretrained: bool, **kwargs):
    import timm

    model_kwargs = dict(kwargs)
    attempted_without_img_size = False
    while True:
        try:
            return timm.create_model(model_name, pretrained=pretrained, **model_kwargs)
        except TypeError as error:
            message = str(error)
            if "img_size" in model_kwargs and "img_size" in message and not attempted_without_img_size:
                model_kwargs.pop("img_size")
                attempted_without_img_size = True
                continue
            if pretrained:
                warnings.warn(
                    f"Falling back to pretrained=False for {model_name}: {error}",
                    stacklevel=2,
                )
                pretrained = False
                continue
            raise
        except Exception as error:
            if pretrained:
                warnings.warn(
                    f"Falling back to pretrained=False for {model_name}: {error}",
                    stacklevel=2,
                )
                pretrained = False
                continue
            raise


def _pool_features(features: torch.Tensor) -> torch.Tensor:
    if isinstance(features, (tuple, list)):
        features = features[0]
    if features.ndim > 2:
        features = features.mean(dim=tuple(range(2, features.ndim)))
    return features


def _resolve_encoder_state_dict(
    checkpoint_or_state: str | Path | dict[str, Any],
) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint_or_state, (str, Path)):
        payload = torch.load(checkpoint_or_state, map_location="cpu", weights_only=False)
    else:
        payload = checkpoint_or_state
    if not isinstance(payload, dict):
        raise TypeError("Encoder checkpoint must resolve to a state-dict-like mapping.")
    if "encoder_state_dict" in payload:
        state_dict = payload["encoder_state_dict"]
    elif "state_dict" in payload:
        state_dict = payload["state_dict"]
    else:
        state_dict = payload
    if not isinstance(state_dict, dict):
        raise TypeError("Resolved encoder payload does not contain a valid state dict.")
    return state_dict


def load_encoder_weights(
    model: nn.Module,
    checkpoint_or_state: str | Path | dict[str, Any],
    strict: bool = False,
) -> torch.nn.modules.module._IncompatibleKeys:
    encoder_state = _resolve_encoder_state_dict(checkpoint_or_state)
    model_state = model.state_dict()
    compatible_state = {
        key: value
        for key, value in encoder_state.items()
        if key in model_state and getattr(model_state[key], "shape", None) == getattr(value, "shape", None)
    }
    if not compatible_state:
        raise ValueError("No compatible encoder weights were found for the target model.")
    return model.load_state_dict(compatible_state, strict=strict)


def create_whole_image_model(
    model_name: str,
    pretrained: bool,
    num_classes: int,
    in_chans: int,
    image_size: int | None = None,
    encoder_checkpoint_path: str | Path | dict[str, Any] | None = None,
) -> nn.Module:
    model_kwargs = {
        "in_chans": in_chans,
        "num_classes": num_classes,
    }
    if image_size is not None:
        model_kwargs["img_size"] = image_size
    model = _create_timm_model(model_name, pretrained=pretrained, **model_kwargs)
    if encoder_checkpoint_path is not None:
        load_encoder_weights(model, encoder_checkpoint_path, strict=False)
    return model


def create_channel_aware_model(
    model_name: str,
    pretrained: bool,
    num_classes: int,
    in_chans: int,
    image_size: int | None = None,
    num_attention_heads: int = 4,
    classifier_hidden_dim: int = 512,
) -> nn.Module:
    """Instantiate a ChannelCrossAttentionClassifier for channel_aware_whole families."""
    return ChannelCrossAttentionClassifier(
        model_name=model_name,
        pretrained=pretrained,
        num_classes=num_classes,
        in_chans=in_chans,
        image_size=image_size,
        num_attention_heads=num_attention_heads,
        classifier_hidden_dim=classifier_hidden_dim,
    )


class AttentionMILClassifier(nn.Module):
    def __init__(
        self,
        model_name: str,
        pretrained: bool,
        num_classes: int,
        in_chans: int,
        image_size: int | None = None,
        attention_hidden_dim: int = 256,
    ):
        super().__init__()
        backbone_kwargs = {
            "in_chans": in_chans,
            "num_classes": 0,
            "global_pool": "avg",
        }
        if image_size is not None:
            backbone_kwargs["img_size"] = image_size
        self.backbone = _create_timm_model(model_name, pretrained=pretrained, **backbone_kwargs)
        feature_dim = getattr(self.backbone, "num_features", None)
        if feature_dim is None:
            raise ValueError(f"Could not determine feature dimension for {model_name}")
        self.attention_v = nn.Sequential(
            nn.Linear(feature_dim, attention_hidden_dim),
            nn.Tanh(),
        )
        self.attention_u = nn.Sequential(
            nn.Linear(feature_dim, attention_hidden_dim),
            nn.Sigmoid(),
        )
        self.attention_weights = nn.Linear(attention_hidden_dim, 1)
        self.classifier = nn.Linear(feature_dim, num_classes)

    def encode_bag(self, patch_bag: torch.Tensor) -> torch.Tensor:
        batch_size, num_patches, channels, height, width = patch_bag.shape
        flat = patch_bag.view(batch_size * num_patches, channels, height, width)
        features = _pool_features(self.backbone(flat))
        features = features.view(batch_size, num_patches, -1)
        a_v = self.attention_v(features)
        a_u = self.attention_u(features)
        scores = self.attention_weights(a_v * a_u)
        weights = torch.softmax(scores, dim=1)
        return (weights * features).sum(dim=1)

    def forward(self, patch_bag: torch.Tensor) -> torch.Tensor:
        pooled = self.encode_bag(patch_bag)
        return self.classifier(pooled)


class MultiScaleMILClassifier(nn.Module):
    def __init__(
        self,
        whole_model_name: str,
        patch_model_name: str,
        pretrained: bool,
        num_classes: int,
        in_chans: int,
        whole_image_size: int | None = None,
        patch_image_size: int | None = None,
        attention_hidden_dim: int = 256,
        fusion_hidden_dim: int = 256,
    ):
        super().__init__()
        whole_backbone_kwargs = {
            "in_chans": in_chans,
            "num_classes": 0,
            "global_pool": "avg",
        }
        if whole_image_size is not None:
            whole_backbone_kwargs["img_size"] = whole_image_size
        self.whole_backbone = _create_timm_model(whole_model_name, pretrained=pretrained, **whole_backbone_kwargs)
        whole_dim = getattr(self.whole_backbone, "num_features", None)
        if whole_dim is None:
            raise ValueError(f"Could not determine feature dimension for {whole_model_name}")

        self.patch_encoder = AttentionMILClassifier(
            patch_model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            in_chans=in_chans,
            image_size=patch_image_size,
            attention_hidden_dim=attention_hidden_dim,
        )
        patch_dim = self.patch_encoder.classifier.in_features
        self.fusion = nn.Sequential(
            nn.Linear(whole_dim + patch_dim, fusion_hidden_dim),
            nn.GELU(),
            nn.Dropout(p=0.1),
            nn.Linear(fusion_hidden_dim, num_classes),
        )

    def forward(self, whole_image: torch.Tensor, patch_bag: torch.Tensor) -> torch.Tensor:
        whole_features = _pool_features(self.whole_backbone(whole_image))
        patch_features = self.patch_encoder.encode_bag(patch_bag)
        fused = torch.cat([whole_features, patch_features], dim=1)
        return self.fusion(fused)
