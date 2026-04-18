from __future__ import annotations

from afm_ensemble.runtime import ensure_runtime_context
import afm_ensemble.training as training


def test_gpu_partial_profile_enables_partial_gpu_targets(smoke_dataset):
    _, config = smoke_dataset

    gpu_config = ensure_runtime_context(
        config,
        experiment="gpu-partial-exp",
        profile="gpu_partial",
    )

    assert gpu_config["training"]["device"] == "cuda"
    assert gpu_config["training"]["fallback_tabular_gpu_to_cpu"] is True
    assert gpu_config["families"]["lightgbm_texture"]["device_type"] == "gpu"
    assert gpu_config["families"]["catboost_metadata"]["task_type"] == "GPU"


def test_lightgbm_gpu_request_falls_back_to_cpu(monkeypatch, capsys):
    calls: list[dict] = []
    cpu_model = object()

    def fake_train(params, train_dataset, num_boost_round, valid_sets, callbacks):
        calls.append(dict(params))
        if params["device_type"] != "cpu":
            raise RuntimeError("GPU Tree Learner was not enabled in this build.")
        return cpu_model

    monkeypatch.setattr(training.lgb, "train", fake_train)

    model = training._train_lightgbm_with_optional_gpu_fallback(
        {"training": {"fallback_tabular_gpu_to_cpu": True}},
        "lightgbm_texture",
        0,
        {
            "device_type": "gpu",
            "gpu_platform_id": 0,
            "gpu_device_id": 0,
            "gpu_use_dp": False,
        },
        object(),
        object(),
        num_boost_round=32,
    )

    output = capsys.readouterr().out
    assert model is cpu_model
    assert len(calls) == 2
    assert calls[0]["device_type"] == "gpu"
    assert calls[1]["device_type"] == "cpu"
    assert "gpu_platform_id" not in calls[1]
    assert "gpu_device_id" not in calls[1]
    assert "gpu_use_dp" not in calls[1]
    assert "retrying on CPU" in output


def test_catboost_gpu_request_falls_back_to_cpu(monkeypatch, capsys):
    constructor_calls: list[dict] = []

    class FakeCatBoostClassifier:
        def __init__(self, **kwargs):
            self.kwargs = dict(kwargs)
            constructor_calls.append(self.kwargs)

        def fit(self, train_pool, eval_set=None, use_best_model=None, early_stopping_rounds=None, verbose=None):
            if self.kwargs["task_type"] != "CPU":
                raise RuntimeError("CUDA driver version is insufficient for CUDA runtime version")
            return self

    monkeypatch.setattr(training, "CatBoostClassifier", FakeCatBoostClassifier)

    model = training._train_catboost_with_optional_gpu_fallback(
        {"training": {"fallback_tabular_gpu_to_cpu": True}},
        "catboost_metadata",
        1,
        {
            "task_type": "GPU",
            "devices": "0",
            "iterations": 25,
        },
        object(),
        object(),
    )

    output = capsys.readouterr().out
    assert isinstance(model, FakeCatBoostClassifier)
    assert [call["task_type"] for call in constructor_calls] == ["GPU", "CPU"]
    assert constructor_calls[0]["devices"] == "0"
    assert "devices" not in constructor_calls[1]
    assert "retrying on CPU" in output
