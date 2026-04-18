from __future__ import annotations

import gc
import pickle
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler

from .cache import save_cache_stats
from .calibration import fit_temperature_scaler_from_probabilities
from .constants import (
    CLASS_NAME_TO_ID,
    ID_TO_NORMALIZED_CLASS_NAME,
    IMAGE_FAMILIES,
    METADATA_FAMILIES,
    TABULAR_FAMILIES,
    TEXTURE_FAMILIES,
)
from .datasets import AFMMultiScaleDataset, AFMPatchBagDataset, AFMWholeScanDataset
from .features import load_feature_tables
from .manifest import load_manifest
from .metrics import compute_group_metrics, compute_scan_metrics, summarize_metric_list
from .models import AttentionMILClassifier, MultiScaleMILClassifier, create_whole_image_model
from .runtime import ensure_runtime_context, record_step, update_artifact_index
from .splits import get_split_frames, load_splits
from .tta import apply_d4_image, apply_d4_patch_bag, d4_variants
from .utils import (
    choose_device,
    ensure_dir,
    entropy_from_probs,
    flatten_metrics,
    load_json,
    margin_from_probs,
    progress_print,
    save_json,
    set_seed,
)


def _class_labels_and_names() -> tuple[list[int], list[str]]:
    labels = list(range(len(CLASS_NAME_TO_ID)))
    names = [ID_TO_NORMALIZED_CLASS_NAME[label] for label in labels]
    return labels, names


def _family_config(config: dict[str, Any], family_name: str) -> dict[str, Any]:
    if family_name not in config["families"]:
        raise ValueError(f"Unknown family: {family_name}")
    return config["families"][family_name]


def _family_type(config: dict[str, Any], family_name: str) -> str:
    return _family_config(config, family_name)["type"]


def _split_model_dir(config: dict[str, Any], family_name: str, split_id: int) -> Path:
    return ensure_dir(Path(config["data"]["models_root"]) / family_name / f"split_{split_id:02d}")


def _prediction_dir(config: dict[str, Any], family_name: str) -> Path:
    return ensure_dir(Path(config["data"]["predictions_root"]) / family_name)


def _family_progress_prefix(family_name: str, split_id: int | None = None) -> str:
    prefix = f"[train_base:{family_name}]"
    if split_id is not None:
        prefix = f"{prefix}[split_{split_id:02d}]"
    return prefix


def _metric_summary(metrics: dict[str, Any]) -> str:
    macro_f1 = float(metrics.get("macro_f1", metrics.get("macro_f1_mean", 0.0)))
    group_macro_f1 = float(metrics.get("group_macro_f1", metrics.get("group_macro_f1_mean", 0.0)))
    return f"macro_f1={macro_f1:.4f} group_macro_f1={group_macro_f1:.4f}"


def _tabular_gpu_fallback_enabled(config: dict[str, Any]) -> bool:
    return bool(config.get("training", {}).get("fallback_tabular_gpu_to_cpu", True))


def _looks_like_gpu_runtime_error(error: Exception) -> bool:
    message = str(error).lower()
    gpu_markers = (
        "gpu",
        "cuda",
        "opencl",
        "device_type",
        "device type",
        "driver version is insufficient",
        "tree learner was not enabled",
        "not compiled with gpu",
        "requested gpu devices",
    )
    return any(marker in message for marker in gpu_markers)


def _compute_sample_weights(frame: pd.DataFrame) -> np.ndarray:
    class_counts = frame["class_id"].value_counts().to_dict()
    group_counts = frame.groupby("group_key").size().to_dict()
    weights = []
    for row in frame.itertuples(index=False):
        class_weight = 1.0 / np.sqrt(class_counts[row.class_id])
        group_weight = 1.0 / group_counts[row.group_key]
        weights.append(class_weight * group_weight)
    return np.array(weights, dtype=np.float32)


def _compute_loss_weights(frame: pd.DataFrame) -> torch.Tensor:
    class_counts = frame["class_id"].value_counts().sort_index()
    weights = np.zeros(len(CLASS_NAME_TO_ID), dtype=np.float32)
    for class_id in range(len(CLASS_NAME_TO_ID)):
        count = float(class_counts.get(class_id, 1))
        weights[class_id] = 1.0 / np.sqrt(count)
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def _create_data_loader(
    dataset,
    frame: pd.DataFrame,
    batch_size: int,
    training: bool,
    num_workers: int,
) -> DataLoader:
    if training:
        weights = torch.tensor(_compute_sample_weights(frame), dtype=torch.double)
        sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=False,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )


def _create_dataset(frame: pd.DataFrame, config: dict[str, Any], family_type: str, training: bool):
    if family_type == "whole_image":
        return AFMWholeScanDataset(frame, config, training=training)
    if family_type == "patch_mil":
        return AFMPatchBagDataset(frame, config, training=training)
    if family_type == "multiscale_mil":
        return AFMMultiScaleDataset(frame, config, training=training)
    raise ValueError(f"Unsupported dataset family type: {family_type}")


def _create_model(config: dict[str, Any], family_name: str) -> nn.Module:
    family_config = _family_config(config, family_name)
    family_type = family_config["type"]
    num_classes = len(CLASS_NAME_TO_ID)
    in_chans = len(config["data"]["required_channels"])
    if family_type == "whole_image":
        return create_whole_image_model(
            family_config["model_name"],
            bool(family_config.get("pretrained", True)),
            num_classes=num_classes,
            in_chans=in_chans,
        )
    if family_type == "patch_mil":
        return AttentionMILClassifier(
            family_config["model_name"],
            bool(family_config.get("pretrained", True)),
            num_classes=num_classes,
            in_chans=in_chans,
            attention_hidden_dim=int(family_config.get("attention_hidden_dim", 256)),
        )
    if family_type == "multiscale_mil":
        return MultiScaleMILClassifier(
            family_config["whole_model_name"],
            family_config["patch_model_name"],
            bool(family_config.get("pretrained", True)),
            num_classes=num_classes,
            in_chans=in_chans,
            attention_hidden_dim=int(family_config.get("attention_hidden_dim", 256)),
            fusion_hidden_dim=int(family_config.get("fusion_hidden_dim", 256)),
        )
    raise ValueError(f"Unsupported model family type: {family_type}")


def _forward_model(
    model: nn.Module,
    batch: dict[str, Any],
    device: torch.device,
    family_type: str,
) -> torch.Tensor:
    if family_type == "multiscale_mil":
        whole_inputs = batch["whole_inputs"].to(device)
        patch_inputs = batch["patch_inputs"].to(device)
        return model(whole_inputs, patch_inputs)
    return model(batch["inputs"].to(device))


def _run_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
    family_type: str,
    gradient_accumulation: int,
) -> float:
    model.train()
    losses: list[float] = []
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader, start=1):
        targets = batch["target"].to(device)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = _forward_model(model, batch, device, family_type)
            loss = criterion(logits, targets) / gradient_accumulation
        scaler.scale(loss).backward()
        if step % gradient_accumulation == 0:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach().cpu()) * gradient_accumulation)
    if len(loader) % gradient_accumulation != 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
    return float(np.mean(losses)) if losses else 0.0


def _d4_probability_average(
    model: nn.Module,
    batch: dict[str, Any],
    device: torch.device,
    family_type: str,
    config: dict[str, Any],
) -> np.ndarray:
    variants = d4_variants(
        enabled=bool(config["inference"].get("tta_enabled", False)),
        mode=str(config["inference"].get("tta_mode", "d4")),
    )
    batch_probabilities = []
    for variant in variants:
        if family_type == "multiscale_mil":
            whole_inputs = apply_d4_image(batch["whole_inputs"].to(device), variant)
            patch_inputs = apply_d4_patch_bag(
                batch["patch_inputs"].to(device),
                variant,
                grid_size=int(config["preprocessing"]["patch_grid"]),
                patch_size=int(config["preprocessing"]["patch_size"]),
            )
            logits = model(whole_inputs, patch_inputs)
        elif family_type == "patch_mil":
            patch_inputs = apply_d4_patch_bag(
                batch["inputs"].to(device),
                variant,
                grid_size=int(config["preprocessing"]["patch_grid"]),
                patch_size=int(config["preprocessing"]["patch_size"]),
            )
            logits = model(patch_inputs)
        else:
            inputs = apply_d4_image(batch["inputs"].to(device), variant)
            logits = model(inputs)
        batch_probabilities.append(torch.softmax(logits, dim=1).detach().cpu().numpy())
    return np.mean(np.stack(batch_probabilities, axis=0), axis=0)


@torch.no_grad()
def _collect_image_probabilities(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    family_type: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    model.eval()
    probabilities_list = []
    targets_list = []
    sample_ids: list[str] = []
    group_keys: list[str] = []
    for batch in loader:
        probabilities = _d4_probability_average(model, batch, device, family_type, config)
        probabilities_list.append(probabilities)
        targets_list.append(batch["target"].numpy())
        sample_ids.extend(batch["sample_id"])
        group_keys.extend(batch["group_key"])
    probabilities = np.concatenate(probabilities_list, axis=0)
    targets = np.concatenate(targets_list, axis=0)
    return {
        "sample_id": sample_ids,
        "group_key": group_keys,
        "targets": targets,
        "probabilities": probabilities,
    }


def _prediction_frame(
    split_id: int,
    sample_ids: list[str],
    group_keys: list[str],
    targets: np.ndarray,
    probabilities: np.ndarray,
) -> pd.DataFrame:
    payload = {
        "split_id": split_id,
        "sample_id": sample_ids,
        "group_key": group_keys,
        "class_id": targets.astype(int),
    }
    for class_id in range(probabilities.shape[1]):
        payload[f"prob_{class_id}"] = probabilities[:, class_id]
    return pd.DataFrame(payload)


def _evaluate_predictions(frame: pd.DataFrame, probabilities: np.ndarray) -> dict[str, Any]:
    labels, names = _class_labels_and_names()
    return {
        **compute_scan_metrics(frame["class_id"].to_numpy(dtype=np.int64), probabilities, labels, names),
        **compute_group_metrics(frame, probabilities, labels, names),
    }


def _is_oom_error(error: Exception) -> bool:
    message = str(error).lower()
    return "out of memory" in message or "cuda error: out of memory" in message


def _cleanup_after_failure(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _fit_image_model_once(
    config: dict[str, Any],
    family_name: str,
    split_id: int,
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    batch_size: int,
    gradient_accumulation: int,
) -> dict[str, Any]:
    family_type = _family_type(config, family_name)
    device = torch.device(choose_device(config["training"].get("device")))
    set_seed(int(config["seed"]) + split_id)
    num_workers = int(config["training"]["num_workers"])

    train_dataset = _create_dataset(train_frame, config, family_type, training=True)
    val_dataset = _create_dataset(val_frame, config, family_type, training=False)
    train_loader = _create_data_loader(train_dataset, train_frame, batch_size, True, num_workers)
    val_loader = _create_data_loader(val_dataset, val_frame, batch_size, False, num_workers)
    progress_prefix = _family_progress_prefix(family_name, split_id)
    progress_print(
        f"{progress_prefix} device={device} family_type={family_type} "
        f"train_samples={len(train_frame)} val_samples={len(val_frame)} "
        f"batch_size={batch_size} grad_accum={gradient_accumulation} "
        f"train_batches={len(train_loader)} val_batches={len(val_loader)}"
    )

    model = _create_model(config, family_name)
    model.to(device)

    class_weights = _compute_loss_weights(train_frame).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=float(config["training"]["label_smoothing"]),
    )
    optimizer = AdamW(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=int(config["training"]["max_epochs"]))
    amp_enabled = bool(config["training"]["mixed_precision"]) and device.type == "cuda"

    best_metric = -np.inf
    best_payload: dict[str, Any] | None = None
    patience = int(config["training"]["patience"])
    max_epochs = int(config["training"]["max_epochs"])
    epochs_without_improvement = 0

    for epoch in range(max_epochs):
        train_loss = _run_train_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            amp_enabled,
            family_type,
            gradient_accumulation,
        )
        scheduler.step()
        outputs = _collect_image_probabilities(model, val_loader, device, family_type, config)
        metrics = _evaluate_predictions(val_frame, outputs["probabilities"])
        metrics["train_loss"] = train_loss
        metrics["epoch"] = epoch
        improved = metrics["macro_f1"] > best_metric
        if improved:
            best_metric = metrics["macro_f1"]
            best_payload = {
                "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "outputs": outputs,
                "metrics": metrics,
                "epoch": epoch,
                "device": str(device),
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        progress_print(
            f"{progress_prefix} epoch {epoch + 1}/{max_epochs} "
            f"train_loss={train_loss:.4f} {_metric_summary(metrics)} "
            f"best_macro_f1={best_metric:.4f} "
            f"{'improved' if improved else f'no_improve={epochs_without_improvement}/{patience}'}"
        )
        if epochs_without_improvement >= patience:
            progress_print(
                f"{progress_prefix} early stopping after epoch {epoch + 1} "
                f"(patience={patience}, best_epoch={int(best_payload['epoch']) + 1 if best_payload else epoch + 1})"
            )
            break

    if best_payload is None:
        raise RuntimeError(f"No best payload recorded for {family_name} split {split_id}")

    model.load_state_dict(best_payload["state_dict"])
    outputs = best_payload["outputs"]
    scaler = fit_temperature_scaler_from_probabilities(outputs["probabilities"], outputs["targets"])
    calibrated_probabilities = scaler.transform_probabilities(outputs["probabilities"])
    calibrated_metrics = _evaluate_predictions(val_frame, calibrated_probabilities)
    calibrated_metrics["temperature"] = scaler.temperature
    calibrated_metrics["best_epoch"] = int(best_payload["epoch"])

    output_dir = _split_model_dir(config, family_name, split_id)
    checkpoint_path = output_dir / "model.pt"
    torch.save(
        {
            "family_name": family_name,
            "family_config": _family_config(config, family_name),
            "state_dict": model.state_dict(),
            "temperature": scaler.temperature,
            "required_channels": list(config["data"]["required_channels"]),
            "resolved_batch_size": batch_size,
            "gradient_accumulation": gradient_accumulation,
        },
        checkpoint_path,
    )

    raw_frame = _prediction_frame(
        split_id,
        outputs["sample_id"],
        outputs["group_key"],
        outputs["targets"],
        outputs["probabilities"],
    )
    calibrated_frame = _prediction_frame(
        split_id,
        outputs["sample_id"],
        outputs["group_key"],
        outputs["targets"],
        calibrated_probabilities,
    )
    raw_frame.to_csv(output_dir / "validation_predictions_raw.csv", index=False)
    calibrated_frame.to_csv(output_dir / "validation_predictions.csv", index=False)
    save_json(output_dir / "metrics.json", calibrated_metrics)
    save_json(
        output_dir / "training_summary.json",
        {
            "family_name": family_name,
            "split_id": split_id,
            "num_train_samples": int(len(train_frame)),
            "num_val_samples": int(len(val_frame)),
            "device": str(device),
            "resolved_batch_size": batch_size,
            "gradient_accumulation": gradient_accumulation,
            "effective_batch_size": batch_size * gradient_accumulation,
            "tta_enabled": bool(config["inference"].get("tta_enabled", False)),
        },
    )
    progress_print(
        f"{progress_prefix} completed best_epoch={int(best_payload['epoch']) + 1} "
        f"{_metric_summary(calibrated_metrics)}"
    )
    return calibrated_metrics


def _fit_image_model_for_split(
    config: dict[str, Any],
    family_name: str,
    split_id: int,
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
) -> dict[str, Any]:
    family_type = _family_type(config, family_name)
    if family_type == "patch_mil":
        initial_batch_size = int(config["training"]["patch_batch_size"])
    elif family_type == "multiscale_mil":
        initial_batch_size = int(config["training"]["multiscale_batch_size"])
    else:
        initial_batch_size = int(config["training"]["batch_size"])

    batch_size = initial_batch_size
    gradient_accumulation = 1
    min_batch_size = int(config["training"].get("min_batch_size", 1))
    max_gradient_accumulation = int(config["training"].get("max_gradient_accumulation", 16))
    auto_backoff = bool(config["training"].get("auto_backoff", True))

    while True:
        try:
            return _fit_image_model_once(
                config,
                family_name,
                split_id,
                train_frame,
                val_frame,
                batch_size,
                gradient_accumulation,
            )
        except RuntimeError as error:
            device = torch.device(choose_device(config["training"].get("device")))
            if not auto_backoff or not _is_oom_error(error):
                _cleanup_after_failure(device)
                raise
            next_batch_size = max(min_batch_size, batch_size // 2)
            if next_batch_size == batch_size and gradient_accumulation >= max_gradient_accumulation:
                _cleanup_after_failure(device)
                raise
            batch_size = next_batch_size
            gradient_accumulation = min(
                max_gradient_accumulation,
                max(1, int(np.ceil(initial_batch_size / batch_size))),
            )
            progress_print(
                f"{_family_progress_prefix(family_name, split_id)} encountered OOM; "
                f"retrying with batch_size={batch_size} grad_accum={gradient_accumulation}"
            )
            _cleanup_after_failure(device)


def _load_texture_feature_frame(config: dict[str, Any], manifest: pd.DataFrame) -> pd.DataFrame:
    texture_features, _ = load_feature_tables(config, manifest=manifest)
    return manifest[["sample_id"]].merge(texture_features, on="sample_id", how="inner")


def _lightgbm_training_params(
    config: dict[str, Any],
    family_name: str,
    split_id: int,
) -> dict[str, Any]:
    family_config = _family_config(config, family_name)
    device_type = str(family_config.get("device_type", "cpu")).lower()
    if device_type not in {"cpu", "gpu", "cuda"}:
        raise ValueError(f"Unsupported LightGBM device_type: {device_type}")
    params = {
        "objective": "multiclass",
        "num_class": len(CLASS_NAME_TO_ID),
        "metric": "multi_logloss",
        "learning_rate": float(family_config["learning_rate"]),
        "num_leaves": int(family_config["num_leaves"]),
        "feature_fraction": float(family_config["feature_fraction"]),
        "bagging_fraction": float(family_config["bagging_fraction"]),
        "bagging_freq": int(family_config["bagging_freq"]),
        "lambda_l2": float(family_config["lambda_l2"]),
        "verbosity": -1,
        "seed": int(config["seed"]) + split_id,
        "device_type": device_type,
    }
    if device_type == "gpu":
        params["gpu_platform_id"] = int(family_config.get("gpu_platform_id", -1))
        params["gpu_device_id"] = int(family_config.get("gpu_device_id", -1))
        params["gpu_use_dp"] = bool(family_config.get("gpu_use_dp", False))
    return params


def _train_lightgbm_with_optional_gpu_fallback(
    config: dict[str, Any],
    family_name: str,
    split_id: int,
    params: dict[str, Any],
    train_dataset: lgb.Dataset,
    val_dataset: lgb.Dataset,
    num_boost_round: int,
):
    progress_prefix = _family_progress_prefix(family_name, split_id)
    requested_device = str(params.get("device_type", "cpu"))
    progress_print(f"{progress_prefix} LightGBM device_type={requested_device}")
    try:
        return lgb.train(
            params,
            train_dataset,
            num_boost_round=num_boost_round,
            valid_sets=[val_dataset],
            callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
        )
    except Exception as error:
        if (
            requested_device != "cpu"
            and _tabular_gpu_fallback_enabled(config)
            and _looks_like_gpu_runtime_error(error)
        ):
            progress_print(
                f"{progress_prefix} LightGBM {requested_device} unavailable; retrying on CPU ({error})"
            )
            cpu_params = dict(params)
            cpu_params["device_type"] = "cpu"
            cpu_params.pop("gpu_platform_id", None)
            cpu_params.pop("gpu_device_id", None)
            cpu_params.pop("gpu_use_dp", None)
            return lgb.train(
                cpu_params,
                train_dataset,
                num_boost_round=num_boost_round,
                valid_sets=[val_dataset],
                callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
            )
        raise


def _catboost_model_kwargs(
    config: dict[str, Any],
    family_name: str,
    split_id: int,
    output_dir: Path,
) -> dict[str, Any]:
    family_config = _family_config(config, family_name)
    task_type = str(family_config.get("task_type", "CPU")).upper()
    if task_type not in {"CPU", "GPU"}:
        raise ValueError(f"Unsupported CatBoost task_type: {task_type}")
    model_kwargs = {
        "loss_function": "MultiClass",
        "eval_metric": "TotalF1",
        "iterations": int(family_config["iterations"]),
        "learning_rate": float(family_config["learning_rate"]),
        "depth": int(family_config["depth"]),
        "l2_leaf_reg": float(family_config["l2_leaf_reg"]),
        "verbose": False,
        "random_seed": int(config["seed"]) + split_id,
        "train_dir": str(output_dir / "catboost_info"),
        "task_type": task_type,
    }
    devices = str(family_config.get("devices", "")).strip()
    if devices:
        model_kwargs["devices"] = devices
    return model_kwargs


def _train_catboost_with_optional_gpu_fallback(
    config: dict[str, Any],
    family_name: str,
    split_id: int,
    model_kwargs: dict[str, Any],
    train_pool: Pool,
    val_pool: Pool,
):
    progress_prefix = _family_progress_prefix(family_name, split_id)
    task_type = str(model_kwargs.get("task_type", "CPU")).upper()
    devices = str(model_kwargs.get("devices", "")).strip()
    progress_print(
        f"{progress_prefix} CatBoost task_type={task_type}"
        + (f" devices={devices}" if devices else "")
    )
    try:
        model = CatBoostClassifier(**model_kwargs)
        model.fit(train_pool, eval_set=val_pool, use_best_model=True, early_stopping_rounds=25, verbose=False)
        return model
    except Exception as error:
        if task_type != "CPU" and _tabular_gpu_fallback_enabled(config) and _looks_like_gpu_runtime_error(error):
            progress_print(f"{progress_prefix} CatBoost GPU unavailable; retrying on CPU ({error})")
            cpu_model_kwargs = dict(model_kwargs)
            cpu_model_kwargs["task_type"] = "CPU"
            cpu_model_kwargs.pop("devices", None)
            model = CatBoostClassifier(**cpu_model_kwargs)
            model.fit(train_pool, eval_set=val_pool, use_best_model=True, early_stopping_rounds=25, verbose=False)
            return model
        raise


def _load_metadata_feature_frame(
    config: dict[str, Any],
    manifest: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    _, summary_features = load_feature_tables(config, manifest=manifest)
    frame = manifest.merge(summary_features, on="sample_id", how="inner")
    categorical_columns = [
        column_name
        for column_name in frame.columns
        if column_name.startswith("meta_") and not is_numeric_dtype(frame[column_name])
    ]
    numeric_columns = [
        "width",
        "height",
        "scan_size_x_um",
        "scan_size_y_um",
        "pixel_size_x_um",
        "pixel_size_y_um",
    ] + [
        column_name
        for column_name in frame.columns
        if column_name.startswith("meta_") and is_numeric_dtype(frame[column_name])
    ]
    summary_columns = [
        column
        for column in frame.columns
        if column.endswith(
            (
                "_summary_mean",
                "_summary_std",
                "_summary_min",
                "_summary_max",
                "_summary_p01",
                "_summary_p99",
            )
        )
    ]
    feature_columns = numeric_columns + categorical_columns + summary_columns
    for column in categorical_columns:
        frame[column] = frame[column].fillna("").astype(str)
    for column in numeric_columns + summary_columns:
        frame[column] = frame[column].fillna(0.0).astype(np.float32)
    return frame, feature_columns, categorical_columns, numeric_columns + summary_columns


def _fit_lightgbm_for_split(
    config: dict[str, Any],
    family_name: str,
    split_id: int,
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
) -> dict[str, Any]:
    family_config = _family_config(config, family_name)
    feature_frame = _load_texture_feature_frame(
        config,
        pd.concat([train_frame, val_frame], axis=0).drop_duplicates("sample_id"),
    )
    train_data = train_frame[["sample_id", "class_id", "group_key"]].merge(feature_frame, on="sample_id", how="inner")
    val_data = val_frame[["sample_id", "class_id", "group_key"]].merge(feature_frame, on="sample_id", how="inner")
    feature_columns = [column for column in feature_frame.columns if column != "sample_id"]
    sample_weights = _compute_sample_weights(train_data)
    train_dataset = lgb.Dataset(train_data[feature_columns], label=train_data["class_id"], weight=sample_weights)
    val_dataset = lgb.Dataset(val_data[feature_columns], label=val_data["class_id"])
    params = _lightgbm_training_params(config, family_name, split_id)
    model = _train_lightgbm_with_optional_gpu_fallback(
        config,
        family_name,
        split_id,
        params,
        train_dataset,
        val_dataset,
        num_boost_round=int(family_config["num_boost_round"]),
    )
    raw_probabilities = model.predict(val_data[feature_columns], num_iteration=model.best_iteration)
    scaler = fit_temperature_scaler_from_probabilities(raw_probabilities, val_data["class_id"].to_numpy())
    calibrated_probabilities = scaler.transform_probabilities(raw_probabilities)
    metrics = _evaluate_predictions(val_data, calibrated_probabilities)
    metrics["temperature"] = scaler.temperature

    output_dir = _split_model_dir(config, family_name, split_id)
    model.save_model(str(output_dir / "model.txt"))
    save_json(output_dir / "calibration.json", {"temperature": scaler.temperature})
    _prediction_frame(
        split_id,
        val_data["sample_id"].tolist(),
        val_data["group_key"].tolist(),
        val_data["class_id"].to_numpy(),
        calibrated_probabilities,
    ).to_csv(output_dir / "validation_predictions.csv", index=False)
    save_json(output_dir / "metrics.json", metrics)
    save_json(output_dir / "feature_columns.json", {"feature_columns": feature_columns})
    pd.DataFrame(
        {
            "feature": feature_columns,
            "gain": model.feature_importance(importance_type="gain"),
            "split": model.feature_importance(importance_type="split"),
        }
    ).to_csv(output_dir / "feature_importance.csv", index=False)
    return metrics


def _fit_catboost_for_split(
    config: dict[str, Any],
    family_name: str,
    split_id: int,
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
) -> dict[str, Any]:
    family_config = _family_config(config, family_name)
    combined = pd.concat([train_frame, val_frame], axis=0).drop_duplicates("sample_id")
    feature_frame, feature_columns, categorical_columns, _ = _load_metadata_feature_frame(config, combined)
    train_data = feature_frame[feature_frame["sample_id"].isin(train_frame["sample_id"])].copy()
    val_data = feature_frame[feature_frame["sample_id"].isin(val_frame["sample_id"])].copy()

    cat_features = [feature_columns.index(column) for column in categorical_columns]
    sample_weights = _compute_sample_weights(train_data)
    train_pool = Pool(
        train_data[feature_columns],
        label=train_data["class_id"],
        cat_features=cat_features,
        weight=sample_weights,
    )
    val_pool = Pool(
        val_data[feature_columns],
        label=val_data["class_id"],
        cat_features=cat_features,
    )
    output_dir = _split_model_dir(config, family_name, split_id)
    model_kwargs = _catboost_model_kwargs(config, family_name, split_id, output_dir)
    model = _train_catboost_with_optional_gpu_fallback(
        config,
        family_name,
        split_id,
        model_kwargs,
        train_pool,
        val_pool,
    )
    raw_probabilities = np.asarray(model.predict_proba(val_data[feature_columns]))
    scaler = fit_temperature_scaler_from_probabilities(raw_probabilities, val_data["class_id"].to_numpy())
    calibrated_probabilities = scaler.transform_probabilities(raw_probabilities)
    metrics = _evaluate_predictions(val_data, calibrated_probabilities)
    metrics["temperature"] = scaler.temperature

    model.save_model(str(output_dir / "model.cbm"))
    save_json(output_dir / "calibration.json", {"temperature": scaler.temperature})
    _prediction_frame(
        split_id,
        val_data["sample_id"].tolist(),
        val_data["group_key"].tolist(),
        val_data["class_id"].to_numpy(),
        calibrated_probabilities,
    ).to_csv(output_dir / "validation_predictions.csv", index=False)
    save_json(output_dir / "metrics.json", metrics)
    save_json(
        output_dir / "feature_columns.json",
        {"feature_columns": feature_columns, "categorical_columns": categorical_columns},
    )
    pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": model.get_feature_importance(type="PredictionValuesChange"),
        }
    ).to_csv(output_dir / "feature_importance.csv", index=False)
    return metrics


def _fit_linear_texture_for_split(
    config: dict[str, Any],
    family_name: str,
    split_id: int,
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
) -> dict[str, Any]:
    family_config = _family_config(config, family_name)
    feature_frame = _load_texture_feature_frame(
        config,
        pd.concat([train_frame, val_frame], axis=0).drop_duplicates("sample_id"),
    )
    train_data = train_frame[["sample_id", "class_id", "group_key"]].merge(feature_frame, on="sample_id", how="inner")
    val_data = val_frame[["sample_id", "class_id", "group_key"]].merge(feature_frame, on="sample_id", how="inner")
    feature_columns = [column for column in feature_frame.columns if column != "sample_id"]
    scaler = StandardScaler()
    train_matrix = scaler.fit_transform(train_data[feature_columns].to_numpy(dtype=np.float32))
    val_matrix = scaler.transform(val_data[feature_columns].to_numpy(dtype=np.float32))
    model = LogisticRegression(
        max_iter=int(config["stacker"]["max_iter"]),
        class_weight="balanced",
        C=float(family_config.get("c", 1.0)),
        solver="lbfgs",
    )
    model.fit(train_matrix, train_data["class_id"], sample_weight=_compute_sample_weights(train_data))
    raw_probabilities = model.predict_proba(val_matrix)
    temperature = fit_temperature_scaler_from_probabilities(
        raw_probabilities, val_data["class_id"].to_numpy(dtype=np.int64)
    )
    calibrated_probabilities = temperature.transform_probabilities(raw_probabilities)
    metrics = _evaluate_predictions(val_data, calibrated_probabilities)
    metrics["temperature"] = temperature.temperature

    output_dir = _split_model_dir(config, family_name, split_id)
    with (output_dir / "model.pkl").open("wb") as handle:
        pickle.dump(
            {
                "model": model,
                "scaler": scaler,
                "feature_columns": feature_columns,
            },
            handle,
        )
    save_json(output_dir / "calibration.json", {"temperature": temperature.temperature})
    save_json(output_dir / "metrics.json", metrics)
    _prediction_frame(
        split_id,
        val_data["sample_id"].tolist(),
        val_data["group_key"].tolist(),
        val_data["class_id"].to_numpy(),
        calibrated_probabilities,
    ).to_csv(output_dir / "validation_predictions.csv", index=False)
    pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": np.abs(model.coef_).mean(axis=0),
        }
    ).to_csv(output_dir / "feature_importance.csv", index=False)
    return metrics


def _fit_linear_metadata_for_split(
    config: dict[str, Any],
    family_name: str,
    split_id: int,
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
) -> dict[str, Any]:
    family_config = _family_config(config, family_name)
    combined = pd.concat([train_frame, val_frame], axis=0).drop_duplicates("sample_id")
    feature_frame, feature_columns, categorical_columns, numeric_columns = _load_metadata_feature_frame(config, combined)
    dummy_frame = pd.get_dummies(feature_frame[["sample_id"] + feature_columns], columns=categorical_columns)
    train_data = train_frame[["sample_id", "class_id", "group_key"]].merge(dummy_frame, on="sample_id", how="inner")
    val_data = val_frame[["sample_id", "class_id", "group_key"]].merge(dummy_frame, on="sample_id", how="inner")
    model_columns = [column for column in train_data.columns if column not in {"sample_id", "class_id", "group_key"}]
    scaler = StandardScaler()
    train_matrix = scaler.fit_transform(train_data[model_columns].to_numpy(dtype=np.float32))
    val_matrix = scaler.transform(val_data[model_columns].to_numpy(dtype=np.float32))
    model = LogisticRegression(
        max_iter=int(config["stacker"]["max_iter"]),
        class_weight="balanced",
        C=float(family_config.get("c", 1.0)),
        solver="lbfgs",
    )
    model.fit(train_matrix, train_data["class_id"], sample_weight=_compute_sample_weights(train_data))
    raw_probabilities = model.predict_proba(val_matrix)
    temperature = fit_temperature_scaler_from_probabilities(
        raw_probabilities, val_data["class_id"].to_numpy(dtype=np.int64)
    )
    calibrated_probabilities = temperature.transform_probabilities(raw_probabilities)
    metrics = _evaluate_predictions(val_data, calibrated_probabilities)
    metrics["temperature"] = temperature.temperature

    output_dir = _split_model_dir(config, family_name, split_id)
    with (output_dir / "model.pkl").open("wb") as handle:
        pickle.dump(
            {
                "model": model,
                "scaler": scaler,
                "feature_columns": feature_columns,
                "numeric_columns": numeric_columns,
                "categorical_columns": categorical_columns,
                "dummy_columns": model_columns,
            },
            handle,
        )
    save_json(output_dir / "calibration.json", {"temperature": temperature.temperature})
    save_json(output_dir / "metrics.json", metrics)
    _prediction_frame(
        split_id,
        val_data["sample_id"].tolist(),
        val_data["group_key"].tolist(),
        val_data["class_id"].to_numpy(),
        calibrated_probabilities,
    ).to_csv(output_dir / "validation_predictions.csv", index=False)
    pd.DataFrame(
        {
            "feature": model_columns,
            "importance": np.abs(model.coef_).mean(axis=0),
        }
    ).to_csv(output_dir / "feature_importance.csv", index=False)
    return metrics


def _maybe_skip_split(config: dict[str, Any], family_name: str, split_id: int) -> dict[str, Any] | None:
    if not config["runtime"].get("skip_existing", False):
        return None
    output_dir = _split_model_dir(config, family_name, split_id)
    metrics_path = output_dir / "metrics.json"
    validation_path = output_dir / "validation_predictions.csv"
    family_type = _family_type(config, family_name)
    model_path = output_dir / (
        "model.pt"
        if family_type in {"whole_image", "patch_mil", "multiscale_mil"}
        else "model.txt"
        if family_name == "lightgbm_texture"
        else "model.cbm"
        if family_name == "catboost_metadata"
        else "model.pkl"
    )
    if metrics_path.exists() and validation_path.exists() and model_path.exists():
        return load_json(metrics_path)
    return None


def train_base_family(
    config: dict[str, Any],
    family_name: str,
    split_ids: list[int] | None = None,
) -> dict[str, Any]:
    config = ensure_runtime_context(config)
    manifest = load_manifest(config)
    splits = load_splits(config, split_kind="outer")
    split_ids = split_ids or [split["split_id"] for split in splits]
    selected_splits = [split for split in splits if split["split_id"] in split_ids]
    metrics_by_split: list[dict[str, Any]] = []
    skipped_splits: list[int] = []
    progress_prefix = _family_progress_prefix(family_name)

    progress_print(f"{progress_prefix} starting {len(selected_splits)} split(s)")

    for split_index, split in enumerate(selected_splits, start=1):
        skipped_metrics = _maybe_skip_split(config, family_name, split["split_id"])
        if skipped_metrics is not None:
            skipped_metrics["split_id"] = split["split_id"]
            metrics_by_split.append(skipped_metrics)
            skipped_splits.append(split["split_id"])
            progress_print(
                f"{progress_prefix} split {split_index}/{len(selected_splits)} "
                f"(id={split['split_id']:02d}) skipped via --skip-existing"
            )
            continue
        train_frame, val_frame = get_split_frames(manifest, split)
        family_type = _family_type(config, family_name)
        progress_print(
            f"{progress_prefix} split {split_index}/{len(selected_splits)} "
            f"(id={split['split_id']:02d}) starting type={family_type} "
            f"train={len(train_frame)} val={len(val_frame)}"
        )
        if family_type in {"whole_image", "patch_mil", "multiscale_mil"}:
            metrics = _fit_image_model_for_split(config, family_name, split["split_id"], train_frame, val_frame)
        elif family_name == "lightgbm_texture":
            metrics = _fit_lightgbm_for_split(config, family_name, split["split_id"], train_frame, val_frame)
        elif family_name == "catboost_metadata":
            metrics = _fit_catboost_for_split(config, family_name, split["split_id"], train_frame, val_frame)
        elif family_name == "linear_texture":
            metrics = _fit_linear_texture_for_split(config, family_name, split["split_id"], train_frame, val_frame)
        elif family_name == "linear_metadata":
            metrics = _fit_linear_metadata_for_split(config, family_name, split["split_id"], train_frame, val_frame)
        else:
            raise ValueError(f"Unknown family: {family_name}")
        metrics["split_id"] = split["split_id"]
        metrics_by_split.append(metrics)
        progress_print(
            f"{progress_prefix} split {split_index}/{len(selected_splits)} "
            f"(id={split['split_id']:02d}) completed {_metric_summary(metrics)}"
        )

    summary = {
        "family_name": family_name,
        "metrics_by_split": metrics_by_split,
        "metrics_summary": summarize_metric_list(metrics_by_split),
        "macro_f1_mean": float(np.mean([item["macro_f1"] for item in metrics_by_split])) if metrics_by_split else 0.0,
        "macro_f1_std": float(np.std([item["macro_f1"] for item in metrics_by_split])) if metrics_by_split else 0.0,
        "group_macro_f1_mean": float(np.mean([item["group_macro_f1"] for item in metrics_by_split])) if metrics_by_split else 0.0,
        "group_macro_f1_std": float(np.std([item["group_macro_f1"] for item in metrics_by_split])) if metrics_by_split else 0.0,
        "skipped_splits": skipped_splits,
    }
    summary_path = _prediction_dir(config, family_name) / "summary.json"
    save_json(summary_path, summary)
    record_step(
        config,
        f"train_base:{family_name}",
        "skipped" if skipped_splits and len(skipped_splits) == len(split_ids) else "completed",
        outputs=[str(summary_path)],
        details={"skipped_splits": skipped_splits, "split_ids": split_ids},
    )
    save_cache_stats(config)
    update_artifact_index(config)
    progress_print(
        f"{progress_prefix} summary {_metric_summary(summary)} "
        f"skipped={len(skipped_splits)}/{len(selected_splits)}"
    )
    return summary


def load_prediction_file(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def generate_oof_predictions(
    config: dict[str, Any],
    family_names: list[str] | None = None,
) -> dict[str, Any]:
    config = ensure_runtime_context(config)
    family_names = family_names or list(config["stacker"]["families"])
    manifest = load_manifest(config)
    output_root = ensure_dir(Path(config["data"]["predictions_root"]) / "oof")
    summaries: dict[str, Any] = {}
    labels, names = _class_labels_and_names()
    progress_print(f"[generate_oof] starting {len(family_names)} family/families")

    for index, family_name in enumerate(family_names, start=1):
        progress_print(f"[generate_oof] family {index}/{len(family_names)}: {family_name}")
        output_path = output_root / f"{family_name}.csv"
        metrics_path = output_root / f"{family_name}.metrics.json"
        if config["runtime"].get("skip_existing", False) and output_path.exists() and metrics_path.exists():
            summaries[family_name] = load_json(metrics_path)
            progress_print(f"[generate_oof] family {family_name} reused existing outputs")
            continue
        frames = []
        family_root = Path(config["data"]["models_root"]) / family_name
        for prediction_path in sorted(family_root.glob("split_*/validation_predictions.csv")):
            frames.append(load_prediction_file(prediction_path))
        if not frames:
            raise FileNotFoundError(f"No validation prediction files found for {family_name}")
        combined = pd.concat(frames, axis=0, ignore_index=True)
        probability_columns = [column for column in combined.columns if column.startswith("prob_")]
        aggregated = (
            combined.groupby("sample_id", as_index=False)[probability_columns]
            .mean()
            .merge(manifest[["sample_id", "class_id", "group_key"]], on="sample_id", how="left")
        )
        coverage = combined.groupby("sample_id").size().reset_index(name="num_oof_observations")
        aggregated = aggregated.merge(coverage, on="sample_id", how="left")
        missing_samples = sorted(set(manifest["sample_id"]) - set(aggregated["sample_id"]))
        if missing_samples:
            raise ValueError(
                f"OOF coverage is incomplete for {family_name}; missing samples include {missing_samples[:3]}"
            )
        probabilities = aggregated[probability_columns].to_numpy(dtype=np.float32)
        metrics = {
            **compute_scan_metrics(aggregated["class_id"].to_numpy(dtype=np.int64), probabilities, labels, names),
            **compute_group_metrics(aggregated, probabilities, labels, names),
        }
        aggregated.to_csv(output_path, index=False)
        save_json(metrics_path, metrics)
        summaries[family_name] = metrics
        progress_print(f"[generate_oof] family {family_name} completed {_metric_summary(metrics)}")
    save_json(output_root / "summary.json", summaries)
    record_step(
        config,
        "generate_oof",
        "completed",
        outputs=[str(output_root / "summary.json")],
        details={"families": family_names},
    )
    update_artifact_index(config)
    progress_print("[generate_oof] completed")
    return summaries


def _build_stacker_frame(
    oof_frames: dict[str, pd.DataFrame],
    family_names: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    merged: pd.DataFrame | None = None
    feature_names: list[str] = []
    for family_name in family_names:
        frame = oof_frames[family_name].copy()
        probability_columns = [column for column in frame.columns if column.startswith("prob_")]
        renamed = {column: f"{family_name}__{column}" for column in probability_columns}
        frame = frame.rename(columns=renamed)
        family_probs = frame[list(renamed.values())].to_numpy(dtype=np.float32)
        frame[f"{family_name}__entropy"] = entropy_from_probs(family_probs)
        frame[f"{family_name}__margin"] = margin_from_probs(family_probs)
        current_features = list(renamed.values()) + [f"{family_name}__entropy", f"{family_name}__margin"]
        feature_names.extend(current_features)
        selected = frame[["sample_id", "class_id", "group_key"] + current_features]
        if merged is None:
            merged = selected
        else:
            merged = merged.merge(selected.drop(columns=["class_id", "group_key"]), on="sample_id", how="inner")
    if merged is None:
        raise ValueError("No OOF frames were provided to build the stacker matrix")
    return merged, feature_names


def _fit_stacker_model(config: dict[str, Any], matrix: np.ndarray, targets: np.ndarray) -> tuple[StandardScaler, LogisticRegression]:
    scaler = StandardScaler()
    scaled_matrix = scaler.fit_transform(matrix)
    model = LogisticRegression(
        max_iter=int(config["stacker"]["max_iter"]),
        class_weight=config["stacker"]["class_weight"],
        C=float(config["stacker"].get("c", 1.0)),
        solver="lbfgs",
    )
    model.fit(scaled_matrix, targets)
    return scaler, model


def train_stacker(config: dict[str, Any], family_names: list[str] | None = None) -> dict[str, Any]:
    config = ensure_runtime_context(config)
    family_names = family_names or list(config["stacker"]["families"])
    progress_print(f"[train_stacker] starting with {len(family_names)} family/families")
    oof_root = Path(config["data"]["predictions_root"]) / "oof"
    oof_frames = {family_name: pd.read_csv(oof_root / f"{family_name}.csv") for family_name in family_names}
    stacker_frame, feature_names = _build_stacker_frame(oof_frames, family_names)
    matrix = stacker_frame[feature_names].to_numpy(dtype=np.float32)
    targets = stacker_frame["class_id"].to_numpy(dtype=np.int64)

    stacker_root = ensure_dir(Path(config["data"]["models_root"]) / "stacker")
    eval_output_path = stacker_root / "stacker_eval_oof.csv"
    metrics_path = stacker_root / "metrics.json"
    if (
        config["runtime"].get("skip_existing", False)
        and eval_output_path.exists()
        and metrics_path.exists()
        and (stacker_root / "stacker_final.pkl").exists()
    ):
        progress_print("[train_stacker] reused existing stacker outputs")
        return load_json(metrics_path)

    stacker_splits = load_splits(config, split_kind="stacker")
    eval_frames: list[pd.DataFrame] = []
    split_metrics: list[dict[str, Any]] = []
    labels, names = _class_labels_and_names()

    for split_index, split in enumerate(stacker_splits, start=1):
        progress_print(
            f"[train_stacker] eval split {split_index}/{len(stacker_splits)} "
            f"(id={split['split_id']:02d})"
        )
        split_root = ensure_dir(stacker_root / "eval" / f"split_{split['split_id']:02d}")
        val_mask = stacker_frame["sample_id"].isin(split["validation_samples"])
        train_mask = ~val_mask
        train_matrix = matrix[train_mask]
        val_matrix = matrix[val_mask]
        train_targets = targets[train_mask]
        val_targets = targets[val_mask]
        scaler, model = _fit_stacker_model(config, train_matrix, train_targets)
        probabilities = model.predict_proba(scaler.transform(val_matrix))
        split_frame = stacker_frame.loc[val_mask, ["sample_id", "class_id", "group_key"]].copy()
        split_frame["split_id"] = split["split_id"]
        for class_id in range(probabilities.shape[1]):
            split_frame[f"prob_{class_id}"] = probabilities[:, class_id]
        split_frame.to_csv(split_root / "predictions.csv", index=False)
        metrics = {
            **compute_scan_metrics(val_targets, probabilities, labels, names),
            **compute_group_metrics(split_frame, probabilities, labels, names),
        }
        metrics["split_id"] = split["split_id"]
        save_json(split_root / "metrics.json", metrics)
        eval_frames.append(split_frame)
        split_metrics.append(metrics)
        progress_print(
            f"[train_stacker] eval split {split_index}/{len(stacker_splits)} "
            f"(id={split['split_id']:02d}) completed {_metric_summary(metrics)}"
        )

    combined_eval = pd.concat(eval_frames, axis=0, ignore_index=True)
    probability_columns = [column for column in combined_eval.columns if column.startswith("prob_")]
    aggregated_eval = (
        combined_eval.groupby("sample_id", as_index=False)[probability_columns]
        .mean()
        .merge(stacker_frame[["sample_id", "class_id", "group_key"]], on="sample_id", how="left")
    )
    aggregated_eval = aggregated_eval.drop_duplicates(subset=["sample_id"])
    probabilities = aggregated_eval[probability_columns].to_numpy(dtype=np.float32)
    metrics = {
        **compute_scan_metrics(aggregated_eval["class_id"].to_numpy(dtype=np.int64), probabilities, labels, names),
        **compute_group_metrics(aggregated_eval, probabilities, labels, names),
        "split_summary": summarize_metric_list(split_metrics),
    }
    aggregated_eval.to_csv(eval_output_path, index=False)
    save_json(metrics_path, metrics)
    save_json(stacker_root / "split_metrics.json", {"metrics_by_split": split_metrics})

    scaler, model = _fit_stacker_model(config, matrix, targets)
    with (stacker_root / "stacker_final.pkl").open("wb") as handle:
        pickle.dump(
            {
                "model": model,
                "scaler": scaler,
                "feature_names": feature_names,
                "families": family_names,
                "stacker_config": config["stacker"],
            },
            handle,
        )
    save_json(
        stacker_root / "feature_schema.json",
        {
            "feature_names": feature_names,
            "families": family_names,
            "scaler_mean": scaler.mean_.tolist(),
            "scaler_scale": scaler.scale_.tolist(),
        },
    )
    record_step(
        config,
        "train_stacker",
        "completed",
        outputs=[str(metrics_path), str(stacker_root / "stacker_final.pkl")],
        details={"families": family_names},
    )
    update_artifact_index(config)
    progress_print(f"[train_stacker] completed {_metric_summary(metrics)}")
    return metrics
