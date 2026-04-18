from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.linear_model import LogisticRegression
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, WeightedRandomSampler

from .calibration import TemperatureScaler, fit_temperature_scaler, fit_temperature_scaler_from_probabilities
from .constants import (
    CLASS_NAME_TO_ID,
    ID_TO_NORMALIZED_CLASS_NAME,
    PATCH_IMAGE_FAMILIES,
    TABULAR_FAMILIES,
    WHOLE_IMAGE_FAMILIES,
    WHITELISTED_METADATA_FIELDS,
)
from .datasets import AFMPatchBagDataset, AFMWholeScanDataset
from .features import load_feature_tables
from .manifest import load_manifest
from .metrics import compute_group_metrics, compute_scan_metrics
from .models import AttentionMILClassifier, create_whole_image_model
from .splits import get_split_frames, load_splits
from .utils import choose_device, ensure_dir, entropy_from_probs, margin_from_probs, save_json, set_seed, softmax


def _class_labels_and_names() -> tuple[list[int], list[str]]:
    labels = list(range(len(CLASS_NAME_TO_ID)))
    names = [ID_TO_NORMALIZED_CLASS_NAME[label] for label in labels]
    return labels, names


def _split_model_dir(config: dict[str, Any], family_name: str, split_id: int) -> Path:
    return ensure_dir(Path(config["data"]["models_root"]) / family_name / f"split_{split_id:02d}")


def _prediction_dir(config: dict[str, Any], family_name: str) -> Path:
    return ensure_dir(Path(config["data"]["predictions_root"]) / family_name)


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
    dataset, frame: pd.DataFrame, batch_size: int, training: bool, num_workers: int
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
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False)


def _run_train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
) -> float:
    model.train()
    losses: list[float] = []
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    for batch in loader:
        inputs = batch["inputs"].to(device)
        targets = batch["target"].to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(inputs)
            loss = criterion(logits, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def _collect_outputs(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> dict[str, Any]:
    model.eval()
    logits_list = []
    targets_list = []
    sample_ids: list[str] = []
    group_keys: list[str] = []
    for batch in loader:
        inputs = batch["inputs"].to(device)
        logits = model(inputs).detach().cpu().numpy()
        logits_list.append(logits)
        targets_list.append(batch["target"].numpy())
        sample_ids.extend(batch["sample_id"])
        group_keys.extend(batch["group_key"])
    logits = np.concatenate(logits_list, axis=0)
    targets = np.concatenate(targets_list, axis=0)
    probabilities = softmax(logits)
    return {
        "sample_id": sample_ids,
        "group_key": group_keys,
        "targets": targets,
        "logits": logits,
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
        "target": targets.astype(int),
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


def _fit_image_model_for_split(
    config: dict[str, Any],
    family_name: str,
    split_id: int,
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
) -> dict[str, Any]:
    family_config = config["families"][family_name]
    device = torch.device(choose_device(config["training"].get("device")))
    set_seed(int(config["seed"]) + split_id)

    is_patch = family_name in PATCH_IMAGE_FAMILIES
    batch_size = int(
        config["training"]["patch_batch_size"] if is_patch else config["training"]["batch_size"]
    )
    num_workers = int(config["training"]["num_workers"])

    train_dataset = (
        AFMPatchBagDataset(train_frame, config, training=True)
        if is_patch
        else AFMWholeScanDataset(train_frame, config, training=True)
    )
    val_dataset = (
        AFMPatchBagDataset(val_frame, config, training=False)
        if is_patch
        else AFMWholeScanDataset(val_frame, config, training=False)
    )
    train_loader = _create_data_loader(train_dataset, train_frame, batch_size, True, num_workers)
    val_loader = _create_data_loader(val_dataset, val_frame, batch_size, False, num_workers)

    if family_name in WHOLE_IMAGE_FAMILIES:
        model = create_whole_image_model(
            family_config["model_name"],
            bool(family_config.get("pretrained", True)),
            num_classes=len(CLASS_NAME_TO_ID),
        )
    else:
        model = AttentionMILClassifier(
            family_config["model_name"],
            bool(family_config.get("pretrained", True)),
            num_classes=len(CLASS_NAME_TO_ID),
            attention_hidden_dim=int(family_config.get("attention_hidden_dim", 256)),
        )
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
        train_loss = _run_train_epoch(model, train_loader, optimizer, criterion, device, amp_enabled)
        scheduler.step()
        outputs = _collect_outputs(model, val_loader, device)
        val_probabilities = outputs["probabilities"]
        metrics = _evaluate_predictions(val_frame, val_probabilities)
        metrics["train_loss"] = train_loss
        metrics["epoch"] = epoch
        if metrics["macro_f1"] > best_metric:
            best_metric = metrics["macro_f1"]
            best_payload = {
                "state_dict": model.state_dict(),
                "outputs": outputs,
                "metrics": metrics,
                "epoch": epoch,
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            break

    if best_payload is None:
        raise RuntimeError(f"No best payload recorded for {family_name} split {split_id}")

    model.load_state_dict(best_payload["state_dict"])
    outputs = best_payload["outputs"]
    scaler = fit_temperature_scaler(outputs["logits"], outputs["targets"])
    calibrated_probabilities = softmax(scaler.transform_logits(outputs["logits"]))
    calibrated_metrics = _evaluate_predictions(val_frame, calibrated_probabilities)
    calibrated_metrics["temperature"] = scaler.temperature
    calibrated_metrics["best_epoch"] = int(best_payload["epoch"])

    output_dir = _split_model_dir(config, family_name, split_id)
    checkpoint_path = output_dir / "model.pt"
    torch.save(
        {
            "family_name": family_name,
            "family_config": family_config,
            "state_dict": model.state_dict(),
            "temperature": scaler.temperature,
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
        },
    )
    return calibrated_metrics


def _load_texture_feature_frame(config: dict[str, Any], manifest: pd.DataFrame) -> pd.DataFrame:
    texture_features, _ = load_feature_tables(config)
    return manifest[["sample_id"]].merge(texture_features, on="sample_id", how="inner")


def _load_metadata_feature_frame(config: dict[str, Any], manifest: pd.DataFrame) -> tuple[pd.DataFrame, list[str], list[str]]:
    _, summary_features = load_feature_tables(config)
    frame = manifest.merge(summary_features, on="sample_id", how="inner")
    categorical_columns = [
        column_name
        for _, (column_name, column_type) in WHITELISTED_METADATA_FIELDS.items()
        if column_type == "categorical"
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
        for _, (column_name, column_type) in WHITELISTED_METADATA_FIELDS.items()
        if column_type == "numeric"
    ]
    summary_columns = [column for column in frame.columns if column.endswith(tuple([
        "_summary_mean",
        "_summary_std",
        "_summary_min",
        "_summary_max",
        "_summary_p01",
        "_summary_p99",
    ]))]
    feature_columns = numeric_columns + categorical_columns + summary_columns
    for column in categorical_columns:
        frame[column] = frame[column].fillna("").astype(str)
    for column in numeric_columns + summary_columns:
        frame[column] = frame[column].fillna(0.0).astype(np.float32)
    return frame, feature_columns, categorical_columns


def _fit_lightgbm_for_split(
    config: dict[str, Any],
    family_name: str,
    split_id: int,
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
) -> dict[str, Any]:
    family_config = config["families"][family_name]
    feature_frame = _load_texture_feature_frame(config, pd.concat([train_frame, val_frame], axis=0).drop_duplicates("sample_id"))
    train_data = train_frame[["sample_id", "class_id", "group_key"]].merge(
        feature_frame, on="sample_id", how="inner"
    )
    val_data = val_frame[["sample_id", "class_id", "group_key"]].merge(
        feature_frame, on="sample_id", how="inner"
    )
    feature_columns = [
        column
        for column in feature_frame.columns
        if column not in {"sample_id"}
    ]
    sample_weights = _compute_sample_weights(train_data)
    train_dataset = lgb.Dataset(train_data[feature_columns], label=train_data["class_id"], weight=sample_weights)
    val_dataset = lgb.Dataset(val_data[feature_columns], label=val_data["class_id"])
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
    }
    model = lgb.train(
        params,
        train_dataset,
        num_boost_round=int(family_config["num_boost_round"]),
        valid_sets=[val_dataset],
        callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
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
    return metrics


def _fit_catboost_for_split(
    config: dict[str, Any],
    family_name: str,
    split_id: int,
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
) -> dict[str, Any]:
    family_config = config["families"][family_name]
    combined = pd.concat([train_frame, val_frame], axis=0).drop_duplicates("sample_id")
    feature_frame, feature_columns, categorical_columns = _load_metadata_feature_frame(config, combined)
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
    model = CatBoostClassifier(
        loss_function="MultiClass",
        eval_metric="TotalF1",
        iterations=int(family_config["iterations"]),
        learning_rate=float(family_config["learning_rate"]),
        depth=int(family_config["depth"]),
        l2_leaf_reg=float(family_config["l2_leaf_reg"]),
        verbose=False,
        random_seed=int(config["seed"]) + split_id,
    )
    model.fit(train_pool, eval_set=val_pool, use_best_model=True, early_stopping_rounds=25, verbose=False)
    raw_probabilities = np.asarray(model.predict_proba(val_data[feature_columns]))
    scaler = fit_temperature_scaler_from_probabilities(raw_probabilities, val_data["class_id"].to_numpy())
    calibrated_probabilities = scaler.transform_probabilities(raw_probabilities)
    metrics = _evaluate_predictions(val_data, calibrated_probabilities)
    metrics["temperature"] = scaler.temperature

    output_dir = _split_model_dir(config, family_name, split_id)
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
    return metrics


def train_base_family(
    config: dict[str, Any],
    family_name: str,
    split_ids: list[int] | None = None,
) -> dict[str, Any]:
    manifest = load_manifest(config)
    splits = load_splits(config)
    split_ids = split_ids or [split["split_id"] for split in splits]
    metrics_by_split: list[dict[str, Any]] = []

    for split in splits:
        if split["split_id"] not in split_ids:
            continue
        train_frame, val_frame = get_split_frames(manifest, split)
        if family_name in WHOLE_IMAGE_FAMILIES or family_name in PATCH_IMAGE_FAMILIES:
            metrics = _fit_image_model_for_split(config, family_name, split["split_id"], train_frame, val_frame)
        elif family_name == "lightgbm_texture":
            metrics = _fit_lightgbm_for_split(config, family_name, split["split_id"], train_frame, val_frame)
        elif family_name == "catboost_metadata":
            metrics = _fit_catboost_for_split(config, family_name, split["split_id"], train_frame, val_frame)
        else:
            raise ValueError(f"Unknown family: {family_name}")
        metrics["split_id"] = split["split_id"]
        metrics_by_split.append(metrics)

    summary = {
        "family_name": family_name,
        "metrics_by_split": metrics_by_split,
        "macro_f1_mean": float(np.mean([item["macro_f1"] for item in metrics_by_split])),
        "macro_f1_std": float(np.std([item["macro_f1"] for item in metrics_by_split])),
        "group_macro_f1_mean": float(np.mean([item["group_macro_f1"] for item in metrics_by_split])),
        "group_macro_f1_std": float(np.std([item["group_macro_f1"] for item in metrics_by_split])),
    }
    save_json(_prediction_dir(config, family_name) / "summary.json", summary)
    return summary


def load_prediction_file(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def generate_oof_predictions(
    config: dict[str, Any], family_names: list[str] | None = None
) -> dict[str, Any]:
    family_names = family_names or list(config["stacker"]["families"])
    manifest = load_manifest(config)
    output_root = ensure_dir(Path(config["data"]["predictions_root"]) / "oof")
    summaries: dict[str, Any] = {}
    labels, names = _class_labels_and_names()

    for family_name in family_names:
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
        missing_samples = sorted(set(manifest["sample_id"]) - set(aggregated["sample_id"]))
        if missing_samples:
            raise ValueError(
                f"OOF coverage is incomplete for {family_name}; "
                f"missing samples include {missing_samples[:3]}"
            )
        if aggregated["class_id"].isna().any():
            missing = aggregated.loc[aggregated["class_id"].isna(), "sample_id"].tolist()
            raise ValueError(f"OOF aggregation produced samples without labels: {missing[:3]}")
        probabilities = aggregated[probability_columns].to_numpy(dtype=np.float32)
        metrics = {
            **compute_scan_metrics(aggregated["class_id"].to_numpy(dtype=np.int64), probabilities, labels, names),
            **compute_group_metrics(aggregated, probabilities, labels, names),
        }
        aggregated.to_csv(output_root / f"{family_name}.csv", index=False)
        save_json(output_root / f"{family_name}.metrics.json", metrics)
        summaries[family_name] = metrics
    save_json(output_root / "summary.json", summaries)
    return summaries


def _build_stacker_matrix(
    oof_frames: dict[str, pd.DataFrame],
    family_names: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    merged: pd.DataFrame | None = None
    feature_names: list[str] = []
    for family_name in family_names:
        frame = oof_frames[family_name].copy()
        probability_columns = [column for column in frame.columns if column.startswith("prob_")]
        renamed = {}
        for column in probability_columns:
            renamed[column] = f"{family_name}__{column}"
        frame = frame.rename(columns=renamed)
        family_probs = frame[list(renamed.values())].to_numpy(dtype=np.float32)
        frame[f"{family_name}__entropy"] = entropy_from_probs(family_probs)
        frame[f"{family_name}__margin"] = margin_from_probs(family_probs)
        current_features = list(renamed.values()) + [
            f"{family_name}__entropy",
            f"{family_name}__margin",
        ]
        feature_names.extend(current_features)
        selected = frame[["sample_id", "class_id", "group_key"] + current_features]
        if merged is None:
            merged = selected
        else:
            merged = merged.merge(selected.drop(columns=["class_id", "group_key"]), on="sample_id", how="inner")
    if merged is None:
        raise ValueError("No OOF frames were provided to build the stacker matrix")
    matrix = merged[feature_names].to_numpy(dtype=np.float32)
    targets = merged["class_id"].to_numpy(dtype=np.int64)
    return matrix, targets, feature_names, merged["sample_id"].to_numpy()


def train_stacker(config: dict[str, Any], family_names: list[str] | None = None) -> dict[str, Any]:
    family_names = family_names or list(config["stacker"]["families"])
    oof_root = Path(config["data"]["predictions_root"]) / "oof"
    oof_frames = {family_name: pd.read_csv(oof_root / f"{family_name}.csv") for family_name in family_names}
    matrix, targets, feature_names, sample_ids = _build_stacker_matrix(oof_frames, family_names)
    model = LogisticRegression(
        max_iter=int(config["stacker"]["max_iter"]),
        class_weight=config["stacker"]["class_weight"],
        solver="lbfgs",
    )
    model.fit(matrix, targets)
    probabilities = model.predict_proba(matrix)

    labels, names = _class_labels_and_names()
    manifest = load_manifest(config)
    evaluation_frame = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "class_id": targets,
        }
    ).merge(manifest[["sample_id", "group_key"]], on="sample_id", how="left")
    metrics = {
        **compute_scan_metrics(targets, probabilities, labels, names),
        **compute_group_metrics(evaluation_frame, probabilities, labels, names),
    }
    stacker_root = ensure_dir(Path(config["data"]["models_root"]) / "stacker")
    with (stacker_root / "stacker.pkl").open("wb") as handle:
        pickle.dump({"model": model, "feature_names": feature_names, "families": family_names}, handle)
    prediction_frame = pd.DataFrame({"sample_id": sample_ids, "class_id": targets})
    for class_id in range(probabilities.shape[1]):
        prediction_frame[f"prob_{class_id}"] = probabilities[:, class_id]
    prediction_frame.to_csv(stacker_root / "oof_predictions.csv", index=False)
    save_json(stacker_root / "metrics.json", metrics)
    return metrics
