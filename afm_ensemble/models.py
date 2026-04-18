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


def _pool_features(features: torch.Tensor) -> torch.Tensor:
    if isinstance(features, (tuple, list)):
        features = features[0]
    if features.ndim > 2:
        features = features.mean(dim=tuple(range(2, features.ndim)))
    return features


def create_whole_image_model(
    model_name: str,
    pretrained: bool,
    num_classes: int,
    in_chans: int,
) -> nn.Module:
    return _create_timm_model(
        model_name,
        pretrained=pretrained,
        in_chans=in_chans,
        num_classes=num_classes,
    )


class AttentionMILClassifier(nn.Module):
    def __init__(
        self,
        model_name: str,
        pretrained: bool,
        num_classes: int,
        in_chans: int,
        attention_hidden_dim: int = 256,
    ):
        super().__init__()
        self.backbone = _create_timm_model(
            model_name,
            pretrained=pretrained,
            in_chans=in_chans,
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

    def encode_bag(self, patch_bag: torch.Tensor) -> torch.Tensor:
        batch_size, num_patches, channels, height, width = patch_bag.shape
        flat = patch_bag.view(batch_size * num_patches, channels, height, width)
        features = _pool_features(self.backbone(flat))
        features = features.view(batch_size, num_patches, -1)
        scores = self.attention(features)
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
        attention_hidden_dim: int = 256,
        fusion_hidden_dim: int = 256,
    ):
        super().__init__()
        self.whole_backbone = _create_timm_model(
            whole_model_name,
            pretrained=pretrained,
            in_chans=in_chans,
            num_classes=0,
            global_pool="avg",
        )
        whole_dim = getattr(self.whole_backbone, "num_features", None)
        if whole_dim is None:
            raise ValueError(f"Could not determine feature dimension for {whole_model_name}")

        self.patch_encoder = AttentionMILClassifier(
            patch_model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            in_chans=in_chans,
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

