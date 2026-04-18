from __future__ import annotations

import afm_ensemble.predict as predict
import afm_ensemble.training as training


def test_create_model_uses_configured_image_sizes(monkeypatch):
    observed: list[tuple[str, tuple, dict]] = []

    monkeypatch.setattr(
        training,
        "create_whole_image_model",
        lambda *args, **kwargs: observed.append(("whole", args, kwargs)) or object(),
    )
    monkeypatch.setattr(
        training,
        "AttentionMILClassifier",
        lambda *args, **kwargs: observed.append(("patch", args, kwargs)) or object(),
    )
    monkeypatch.setattr(
        training,
        "MultiScaleMILClassifier",
        lambda *args, **kwargs: observed.append(("multiscale", args, kwargs)) or object(),
    )

    config = {
        "data": {"required_channels": ["zsensor", "amplitudeerror", "height"]},
        "preprocessing": {"whole_image_size": 384, "patch_size": 256},
        "families": {
            "whole": {"type": "whole_image", "model_name": "swin_small_patch4_window7_224", "pretrained": True},
            "patch": {"type": "patch_mil", "model_name": "vit_small_patch16_224", "pretrained": True},
            "multi": {
                "type": "multiscale_mil",
                "whole_model_name": "convnext_tiny",
                "patch_model_name": "vit_small_patch16_224",
                "pretrained": True,
            },
        },
    }

    training._create_model(config, "whole")
    training._create_model(config, "patch")
    training._create_model(config, "multi")

    assert observed[0][2]["image_size"] == 384
    assert observed[1][2]["image_size"] == 256
    assert observed[2][2]["whole_image_size"] == 384
    assert observed[2][2]["patch_image_size"] == 256


def test_load_image_model_uses_checkpoint_sizes(monkeypatch):
    observed: list[tuple[str, tuple, dict]] = []

    class FakeModel:
        def load_state_dict(self, state_dict):
            self.state_dict = state_dict

    monkeypatch.setattr(
        predict,
        "create_whole_image_model",
        lambda *args, **kwargs: observed.append(("whole", args, kwargs)) or FakeModel(),
    )
    monkeypatch.setattr(
        predict,
        "AttentionMILClassifier",
        lambda *args, **kwargs: observed.append(("patch", args, kwargs)) or FakeModel(),
    )
    monkeypatch.setattr(
        predict,
        "MultiScaleMILClassifier",
        lambda *args, **kwargs: observed.append(("multiscale", args, kwargs)) or FakeModel(),
    )
    monkeypatch.setattr(
        predict.torch,
        "load",
        lambda *args, **kwargs: {
            "family_config": {"type": "whole_image", "model_name": "swin_small_patch4_window7_224", "pretrained": False},
            "state_dict": {"weights": 1},
            "required_channels": ["zsensor", "amplitudeerror", "height"],
            "whole_image_size": 384,
            "patch_image_size": 256,
            "temperature": 1.25,
        },
    )

    model, temperature = predict._load_image_model(
        "whole",
        checkpoint_path=None,
        config={
            "data": {"required_channels": ["zsensor", "amplitudeerror", "height"]},
            "preprocessing": {"whole_image_size": 224, "patch_size": 224},
        },
    )

    assert isinstance(model, FakeModel)
    assert temperature == 1.25
    assert observed[0][2]["image_size"] == 384
