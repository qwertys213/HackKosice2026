from __future__ import annotations

import torch
from torch import nn

from afm_ensemble.tta import TTARunner


class _RecordingWholeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seen_inputs: list[torch.Tensor] = []

    @staticmethod
    def logits_from_input(inputs: torch.Tensor) -> torch.Tensor:
        score = inputs.flatten(1).mean(dim=1)
        return torch.stack((score, -score), dim=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        self.seen_inputs.append(inputs.detach().clone())
        return self.logits_from_input(inputs)


class _RecordingPatchModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seen_inputs: list[torch.Tensor] = []

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        self.seen_inputs.append(inputs.detach().clone())
        score = inputs.flatten(1).mean(dim=1)
        return torch.stack((score, -score), dim=1)


def test_tta_runner_uses_16_views_and_averages_softmax_probabilities() -> None:
    model = _RecordingWholeModel()
    runner = TTARunner(
        model,
        family_type="whole_image",
        device=torch.device("cpu"),
        enabled=True,
        mode="d4",
    )
    batch = {
        "inputs": torch.arange(16, dtype=torch.float32).view(1, 1, 4, 4),
    }

    probabilities = runner.predict_probabilities(batch)

    assert probabilities.shape == (1, 2)
    assert len(model.seen_inputs) == 16
    assert any(not torch.equal(model.seen_inputs[0], seen) for seen in model.seen_inputs[1:])

    expected = torch.stack(
        [
            torch.softmax(_RecordingWholeModel.logits_from_input(seen_inputs), dim=1)
            for seen_inputs in model.seen_inputs
        ],
        dim=0,
    ).mean(dim=0)
    assert torch.allclose(probabilities, expected)


def test_tta_runner_supports_patch_bags() -> None:
    model = _RecordingPatchModel()
    runner = TTARunner(
        model,
        family_type="patch_mil",
        device=torch.device("cpu"),
        enabled=True,
        mode="advanced16",
        grid_size=2,
        patch_size=2,
    )
    batch = {
        "inputs": torch.arange(16, dtype=torch.float32).view(1, 4, 1, 2, 2),
    }

    probabilities = runner.predict_probabilities(batch)

    assert probabilities.shape == (1, 2)
    assert len(model.seen_inputs) == 16
    assert all(seen.shape == (1, 4, 1, 2, 2) for seen in model.seen_inputs)
