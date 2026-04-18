"""
Channel Cross-Attention Classifier for AFM multi-channel scans.

AFM produces physically correlated channels (zsensor, amplitudeerror, height).
Standard CNNs just stack them like RGB. This module instead:
  1. Encodes each channel INDEPENDENTLY through a shared CNN backbone.
  2. Treats each channel's feature vector as a "token".
  3. Applies Multi-Head Cross-Attention so channels can query each other.
  4. Uses a learned gating mechanism to weight channel importance.
  5. Classifies from the fused, attention-weighted representation.

This explicitly models the fact that e.g. height channel and amplitude-error
channel carry complementary information about cell morphology that should be
cross-correlated, not just concatenated.
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_single_channel_backbone(
    model_name: str,
    pretrained: bool,
    image_size: int | None = None,
) -> nn.Module:
    import timm

    kwargs: dict[str, Any] = {
        "in_chans": 1,
        "num_classes": 0,
        "global_pool": "avg",
    }
    if image_size is not None:
        kwargs["img_size"] = image_size

    for attempt_pretrained in ([pretrained, False] if pretrained else [False]):
        for drop_img_size in [False, True]:
            kw = dict(kwargs)
            if drop_img_size:
                kw.pop("img_size", None)
            try:
                return timm.create_model(model_name, pretrained=attempt_pretrained, **kw)
            except TypeError:
                continue
            except Exception as exc:
                if attempt_pretrained:
                    warnings.warn(f"[ChannelAttn] Falling back to pretrained=False for {model_name}: {exc}")
                    continue
                raise
    raise RuntimeError(f"Could not instantiate backbone {model_name}")


class ChannelCrossAttentionClassifier(nn.Module):
    """
    Process each AFM channel independently → cross-channel attention → classify.

    Architecture:
        x: [B, C, H, W]  (C = number of AFM channels, e.g. 3)
        ↓ Split along channel dim
        c_i: [B, 1, H, W]  for i in 0..C-1
        ↓ Shared CNN backbone (in_chans=1)
        f_i: [B, D]  (D = backbone feature dim)
        ↓ Stack into [B, C, D] token sequence
        ↓ Multi-Head Self/Cross-Attention
        ↓ Residual + LayerNorm
        ↓ Channel gating (softmax weights per channel)
        ↓ Weighted sum → [B, D]
        ↓ MLP head → [B, num_classes]
    """

    def __init__(
        self,
        model_name: str,
        pretrained: bool,
        num_classes: int,
        in_chans: int,
        image_size: int | None = None,
        num_attention_heads: int = 4,
        attention_dropout: float = 0.1,
        classifier_hidden_dim: int = 512,
        classifier_dropout: float = 0.2,
    ):
        super().__init__()
        self.in_chans = in_chans

        self.backbone = _build_single_channel_backbone(model_name, pretrained, image_size)
        feature_dim = getattr(self.backbone, "num_features", None)
        if feature_dim is None:
            raise ValueError(f"Cannot determine feature_dim for backbone {model_name!r}")
        self.feature_dim = feature_dim

        # Multi-head attention across channel tokens.
        # Each channel's embedding attends to all other channels.
        self.cross_channel_attn = nn.MultiheadAttention(
            embed_dim=feature_dim,
            num_heads=num_attention_heads,
            dropout=attention_dropout,
            batch_first=True,
        )
        self.attn_norm = nn.LayerNorm(feature_dim)

        # Gating: learn a per-channel scalar importance weight.
        self.channel_gate = nn.Sequential(
            nn.Linear(feature_dim * in_chans, in_chans),
            nn.Softmax(dim=-1),
        )

        # Final MLP classifier.
        self.classifier = nn.Sequential(
            nn.Dropout(classifier_dropout),
            nn.Linear(feature_dim, classifier_hidden_dim),
            nn.GELU(),
            nn.Dropout(classifier_dropout * 0.5),
            nn.Linear(classifier_hidden_dim, num_classes),
        )

    # ------------------------------------------------------------------
    # Public interface expected by the rest of the codebase
    # ------------------------------------------------------------------

    def encode_channels(self, x: torch.Tensor) -> torch.Tensor:
        """Return per-channel feature tokens [B, in_chans, feature_dim]."""
        tokens: list[torch.Tensor] = []
        for ch_idx in range(self.in_chans):
            ch = x[:, ch_idx : ch_idx + 1, :, :]     # [B, 1, H, W]
            feat = self.backbone(ch)                   # [B, D] or [B, D, 1, 1]
            if feat.ndim > 2:
                feat = feat.mean(dim=tuple(range(2, feat.ndim)))
            tokens.append(feat)
        return torch.stack(tokens, dim=1)              # [B, in_chans, D]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.encode_channels(x)               # [B, C, D]

        # Cross-channel attention (each channel queries all others)
        attended, _ = self.cross_channel_attn(tokens, tokens, tokens)
        tokens = self.attn_norm(tokens + attended)     # residual + norm [B, C, D]

        # Channel importance gating
        flat = tokens.reshape(tokens.shape[0], -1)     # [B, C*D]
        gates = self.channel_gate(flat)                # [B, C]
        fused = (tokens * gates.unsqueeze(-1)).sum(dim=1)  # [B, D]

        return self.classifier(fused)
