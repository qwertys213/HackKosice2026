from __future__ import annotations

import warnings

import torch
from torch import nn


def _create_timm_model(model_name: str, pretrained: bool, **kwargs):
    import timm

    try:
        return timm.create_model(model_name, pretrained=pretrained, **kwargs)
    except Exception as error:
        if pretrained:
            warnings.warn(
                f"Falling back to pretrained=False for {model_name}: {error}",
                stacklevel=2,
            )
            return timm.create_model(model_name, pretrained=False, **kwargs)
        raise


def create_whole_image_model(model_name: str, pretrained: bool, num_classes: int) -> nn.Module:
    return _create_timm_model(
        model_name,
        pretrained=pretrained,
        in_chans=3,
        num_classes=num_classes,
    )


class AttentionMILClassifier(nn.Module):
    def __init__(
        self,
        model_name: str,
        pretrained: bool,
        num_classes: int,
        attention_hidden_dim: int = 256,
    ):
        super().__init__()
        self.backbone = _create_timm_model(
            model_name,
            pretrained=pretrained,
            in_chans=3,
            num_classes=0,
            global_pool="avg",
        )
        feature_dim = getattr(self.backbone, "num_features", None)
        if feature_dim is None:
            raise ValueError(f"Could not determine feature dimension for {model_name}")
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, attention_hidden_dim),
            nn.Tanh(),
            nn.Linear(attention_hidden_dim, 1),
        )
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, patch_bag: torch.Tensor) -> torch.Tensor:
        batch_size, num_patches, channels, height, width = patch_bag.shape
        flat = patch_bag.view(batch_size * num_patches, channels, height, width)
        features = self.backbone(flat)
        if isinstance(features, (tuple, list)):
            features = features[0]
        if features.ndim > 2:
            features = features.mean(dim=tuple(range(2, features.ndim)))
        features = features.view(batch_size, num_patches, -1)
        scores = self.attention(features)
        weights = torch.softmax(scores, dim=1)
        pooled = (weights * features).sum(dim=1)
        return self.classifier(pooled)

