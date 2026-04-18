from __future__ import annotations

import torch
from torch import nn

import afm_ensemble.mae as mae
import afm_ensemble.models as models


def test_patch_mask_roundtrip_shapes():
    images = torch.ones(2, 4, 64, 64)
    patches = mae.patchify(images, patch_size=16)
    assert patches.shape == (2, 16, 4 * 16 * 16)

    patch_mask = mae.sample_patch_mask(batch_size=2, num_patches=16, mask_ratio=0.75, device="cpu")
    assert patch_mask.shape == (2, 16)
    assert torch.all(patch_mask.sum(dim=1) == 12)

    pixel_mask = mae.patch_mask_to_pixel_mask(patch_mask, patch_size=16, height=64, width=64)
    assert pixel_mask.shape == (2, 1, 64, 64)
    assert torch.all(pixel_mask.sum(dim=(1, 2, 3)) == 12 * 16 * 16)

    masked = mae.apply_patch_mask(images, patch_mask, patch_size=16, fill_value=0.0)
    assert masked.shape == images.shape
    assert torch.all(masked[pixel_mask.expand_as(masked).bool()] == 0.0)


def test_lightweight_mae_forward_with_fake_encoder(monkeypatch):
    class FakeEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_features = 8
            self.proj = nn.Conv2d(4, 8, kernel_size=4, stride=4)

        def forward_features(self, inputs: torch.Tensor) -> torch.Tensor:
            return self.proj(inputs)

    monkeypatch.setattr(mae, "_create_timm_model", lambda *args, **kwargs: FakeEncoder())

    model = mae.LightweightMaskedAutoencoder(
        model_name="fake_convnext",
        in_chans=4,
        image_size=64,
        patch_size=16,
        mask_ratio=0.75,
        decoder_dim=16,
        encoder_pretrained=False,
    )
    outputs = model(torch.rand(2, 4, 64, 64))

    assert outputs["reconstruction"].shape == (2, 4, 64, 64)
    assert outputs["masked_inputs"].shape == (2, 4, 64, 64)
    assert outputs["patch_mask"].sum(dim=1).tolist() == [12, 12]
    assert float(outputs["loss"].detach()) >= 0.0


def test_create_whole_image_model_can_load_encoder_checkpoint(monkeypatch):
    class FakeClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Parameter(torch.zeros(3))
            self.head = nn.Parameter(torch.zeros(2))
            self.loaded = None

        def load_state_dict(self, state_dict, strict=False):
            self.loaded = (state_dict, strict)
            return nn.modules.module._IncompatibleKeys(missing_keys=["head"], unexpected_keys=[])

        def state_dict(self, *args, **kwargs):
            return {"stem": self.stem, "head": self.head}

    fake_model = FakeClassifier()
    monkeypatch.setattr(models, "_create_timm_model", lambda *args, **kwargs: fake_model)

    checkpoint = {
        "encoder_state_dict": {
            "stem": torch.ones(3),
            "decoder.weight": torch.ones(1),
        }
    }
    model = models.create_whole_image_model(
        model_name="fake_convnext",
        pretrained=False,
        num_classes=5,
        in_chans=4,
        image_size=64,
        encoder_checkpoint_path=checkpoint,
    )

    assert model is fake_model
    assert fake_model.loaded is not None
    loaded_state, strict = fake_model.loaded
    assert strict is False
    assert list(loaded_state) == ["stem"]
    assert torch.equal(loaded_state["stem"], torch.ones(3))
