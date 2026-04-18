from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
import torch
from torch.utils.data import DataLoader

from .calibration import TemperatureScaler
from .constants import (
    CLASS_NAME_TO_ID,
    ID_TO_NORMALIZED_CLASS_NAME,
    PATCH_IMAGE_FAMILIES,
    WHOLE_IMAGE_FAMILIES,
)
from .datasets import AFMPatchBagDataset, AFMWholeScanDataset
from .features import build_feature_tables_from_manifest
from .manifest import load_manifest, prepare_manifest
from .metrics import compute_group_metrics, compute_scan_metrics
from .models import AttentionMILClassifier, create_whole_image_model
from .utils import choose_device, ensure_dir, entropy_from_probs, load_json, margin_from_probs, save_json, softmax


@torch.no_grad()
def _collect_model_probabilities(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    temperature: float,
) -> np.ndarray:
    model.eval()
    logits_list = []
    for batch in loader:
        logits = model(batch["inputs"].to(device)).detach().cpu().numpy()
        logits_list.append(logits)
    logits = np.concatenate(logits_list, axis=0)
    scaler = TemperatureScaler(temperature=temperature)
    return softmax(scaler.transform_logits(logits))


def _build_dataset_and_loader(
    family_name: str, manifest: pd.DataFrame, config: dict[str, Any]
) -> DataLoader:
    if family_name in PATCH_IMAGE_FAMILIES:
        dataset = AFMPatchBagDataset(manifest, config, training=False)
        batch_size = int(config["training"]["patch_batch_size"])
    else:
        dataset = AFMWholeScanDataset(manifest, config, training=False)
        batch_size = int(config["training"]["batch_size"])
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(config["training"]["num_workers"]),
    )


def _load_image_model(family_name: str, checkpoint_path: Path) -> tuple[torch.nn.Module, float]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    family_config = checkpoint["family_config"]
    if family_name in WHOLE_IMAGE_FAMILIES:
        model = create_whole_image_model(
            family_config["model_name"],
            bool(family_config.get("pretrained", False)),
            num_classes=len(CLASS_NAME_TO_ID),
        )
    else:
        model = AttentionMILClassifier(
            family_config["model_name"],
            bool(family_config.get("pretrained", False)),
            num_classes=len(CLASS_NAME_TO_ID),
            attention_hidden_dim=int(family_config.get("attention_hidden_dim", 256)),
        )
    model.load_state_dict(checkpoint["state_dict"])
    return model, float(checkpoint.get("temperature", 1.0))


def _predict_image_family(
    config: dict[str, Any], family_name: str, manifest: pd.DataFrame
) -> np.ndarray:
    device = torch.device(choose_device(config["training"].get("device")))
    loader = _build_dataset_and_loader(family_name, manifest, config)
    probabilities = []
    family_root = Path(config["data"]["models_root"]) / family_name
    for checkpoint_path in sorted(family_root.glob("split_*/model.pt")):
        model, temperature = _load_image_model(family_name, checkpoint_path)
        model.to(device)
        probabilities.append(_collect_model_probabilities(model, loader, device, temperature))
    if not probabilities:
        raise FileNotFoundError(f"No checkpoints found for {family_name}")
    return np.mean(np.stack(probabilities, axis=0), axis=0)


def _predict_lightgbm_family(
    config: dict[str, Any], family_name: str, manifest: pd.DataFrame
) -> np.ndarray:
    texture_features, _ = build_feature_tables_from_manifest(manifest, config)
    feature_frame = manifest.merge(texture_features, on="sample_id", how="inner")
    probabilities = []
    family_root = Path(config["data"]["models_root"]) / family_name
    for model_path in sorted(family_root.glob("split_*/model.txt")):
        split_root = model_path.parent
        feature_columns = load_json(split_root / "feature_columns.json")["feature_columns"]
        model = lgb.Booster(model_file=str(model_path))
        raw_probabilities = model.predict(feature_frame[feature_columns])
        temperature = float(load_json(split_root / "calibration.json")["temperature"])
        scaler = TemperatureScaler(temperature=temperature)
        probabilities.append(scaler.transform_probabilities(raw_probabilities))
    if not probabilities:
        raise FileNotFoundError(f"No LightGBM models found for {family_name}")
    return np.mean(np.stack(probabilities, axis=0), axis=0)


def _predict_catboost_family(
    config: dict[str, Any], family_name: str, manifest: pd.DataFrame
) -> np.ndarray:
    _, summary_features = build_feature_tables_from_manifest(manifest, config)
    feature_frame = manifest.merge(summary_features, on="sample_id", how="inner")
    probabilities = []
    family_root = Path(config["data"]["models_root"]) / family_name
    for model_path in sorted(family_root.glob("split_*/model.cbm")):
        split_root = model_path.parent
        meta = load_json(split_root / "feature_columns.json")
        feature_columns = meta["feature_columns"]
        categorical_columns = meta["categorical_columns"]
        for column in categorical_columns:
            feature_frame[column] = feature_frame[column].fillna("").astype(str)
        model = CatBoostClassifier()
        model.load_model(str(model_path))
        raw_probabilities = np.asarray(model.predict_proba(feature_frame[feature_columns]))
        temperature = float(load_json(split_root / "calibration.json")["temperature"])
        scaler = TemperatureScaler(temperature=temperature)
        probabilities.append(scaler.transform_probabilities(raw_probabilities))
    if not probabilities:
        raise FileNotFoundError(f"No CatBoost models found for {family_name}")
    return np.mean(np.stack(probabilities, axis=0), axis=0)


def predict_families(
    config: dict[str, Any],
    manifest: pd.DataFrame,
    family_names: list[str],
) -> dict[str, np.ndarray]:
    family_probabilities: dict[str, np.ndarray] = {}
    for family_name in family_names:
        if family_name in WHOLE_IMAGE_FAMILIES or family_name in PATCH_IMAGE_FAMILIES:
            family_probabilities[family_name] = _predict_image_family(config, family_name, manifest)
        elif family_name == "lightgbm_texture":
            family_probabilities[family_name] = _predict_lightgbm_family(config, family_name, manifest)
        elif family_name == "catboost_metadata":
            family_probabilities[family_name] = _predict_catboost_family(config, family_name, manifest)
        else:
            raise ValueError(f"Unknown family name {family_name}")
    return family_probabilities


def _build_stacker_matrix_from_family_predictions(
    family_predictions: dict[str, np.ndarray],
    family_names: list[str],
) -> np.ndarray:
    columns = []
    for family_name in family_names:
        probabilities = family_predictions[family_name]
        columns.append(probabilities)
        columns.append(entropy_from_probs(probabilities)[:, None])
        columns.append(margin_from_probs(probabilities)[:, None])
    return np.concatenate(columns, axis=1)


def predict_ensemble(
    config: dict[str, Any],
    manifest_path: str | Path | None = None,
    family_names: list[str] | None = None,
) -> pd.DataFrame:
    if manifest_path is None:
        manifest = load_manifest(config)
    else:
        path = Path(manifest_path)
        if path.exists():
            manifest = pd.read_csv(path, keep_default_na=False)
        else:
            manifest = prepare_manifest(config)
    family_names = family_names or list(config["stacker"]["families"])
    family_predictions = predict_families(config, manifest, family_names)
    predictions_root = ensure_dir(Path(config["data"]["predictions_root"]))

    for family_name, probabilities in family_predictions.items():
        family_output = manifest[["sample_id"]].copy()
        for class_id in range(probabilities.shape[1]):
            family_output[f"prob_{class_id}"] = probabilities[:, class_id]
        family_output.to_csv(
            predictions_root / f"{family_name}_inference.csv",
            index=False,
        )

    stacker_root = Path(config["data"]["models_root"]) / "stacker"
    with (stacker_root / "stacker.pkl").open("rb") as handle:
        stacker_payload = pickle.load(handle)
    stacker = stacker_payload["model"]
    stacker_families = stacker_payload["families"]
    matrix = _build_stacker_matrix_from_family_predictions(family_predictions, stacker_families)
    probabilities = stacker.predict_proba(matrix)

    predictions = manifest.copy()
    for class_id in range(probabilities.shape[1]):
        predictions[f"prob_{class_id}"] = probabilities[:, class_id]
    predictions["predicted_class_id"] = probabilities.argmax(axis=1)
    predictions["predicted_class_name"] = predictions["predicted_class_id"].map(
        {value: key for key, value in CLASS_NAME_TO_ID.items()}
    )

    output_path = predictions_root / "ensemble_predictions.csv"
    predictions.to_csv(output_path, index=False)

    if "class_id" in predictions.columns and predictions["class_id"].notna().all():
        labels = list(range(len(CLASS_NAME_TO_ID)))
        names = [ID_TO_NORMALIZED_CLASS_NAME[label] for label in labels]
        metrics = {
            **compute_scan_metrics(predictions["class_id"].to_numpy(dtype=np.int64), probabilities, labels, names),
            **compute_group_metrics(predictions, probabilities, labels, names),
        }
        save_json(predictions_root / "ensemble_metrics.json", metrics)
    return predictions
