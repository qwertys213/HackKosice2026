from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from catboost import CatBoostClassifier
import torch
from torch.utils.data import DataLoader

from .calibration import TemperatureScaler
from .constants import CLASS_NAME_TO_ID, ID_TO_CLASS_NAME
from .datasets import AFMMultiScaleDataset, AFMPatchBagDataset, AFMWholeScanDataset
from .features import build_feature_tables_from_manifest
from .manifest import load_manifest, prepare_manifest
from .metrics import compute_group_metrics, compute_scan_metrics
from .models import AttentionMILClassifier, MultiScaleMILClassifier, create_whole_image_model
from .runtime import ensure_runtime_context, record_step, update_artifact_index
from .tta import apply_d4_image, apply_d4_patch_bag, d4_variants
from .utils import choose_device, ensure_dir, entropy_from_probs, load_json, margin_from_probs, progress_print, save_json


def _family_type(config: dict[str, Any], family_name: str) -> str:
    return config["families"][family_name]["type"]


def _build_dataset_and_loader(
    family_name: str,
    manifest: pd.DataFrame,
    config: dict[str, Any],
) -> DataLoader:
    family_type = _family_type(config, family_name)
    if family_type == "whole_image":
        dataset = AFMWholeScanDataset(manifest, config, training=False)
        batch_size = int(config["training"]["batch_size"])
    elif family_type == "patch_mil":
        dataset = AFMPatchBagDataset(manifest, config, training=False)
        batch_size = int(config["training"]["patch_batch_size"])
    elif family_type == "multiscale_mil":
        dataset = AFMMultiScaleDataset(manifest, config, training=False)
        batch_size = int(config["training"]["multiscale_batch_size"])
    else:
        raise ValueError(f"Unsupported image family type: {family_type}")
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(config["training"]["num_workers"]),
    )


def _load_image_model(family_name: str, checkpoint_path: Path, config: dict[str, Any]) -> tuple[torch.nn.Module, float]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    family_config = checkpoint["family_config"]
    in_chans = len(checkpoint.get("required_channels", config["data"]["required_channels"]))
    whole_image_size = int(checkpoint.get("whole_image_size", config["preprocessing"]["whole_image_size"]))
    patch_image_size = int(checkpoint.get("patch_image_size", config["preprocessing"]["patch_size"]))
    family_type = family_config["type"]
    if family_type == "whole_image":
        model = create_whole_image_model(
            family_config["model_name"],
            bool(family_config.get("pretrained", False)),
            num_classes=len(CLASS_NAME_TO_ID),
            in_chans=in_chans,
            image_size=whole_image_size,
        )
    elif family_type == "patch_mil":
        model = AttentionMILClassifier(
            family_config["model_name"],
            bool(family_config.get("pretrained", False)),
            num_classes=len(CLASS_NAME_TO_ID),
            in_chans=in_chans,
            image_size=patch_image_size,
            attention_hidden_dim=int(family_config.get("attention_hidden_dim", 256)),
        )
    elif family_type == "multiscale_mil":
        model = MultiScaleMILClassifier(
            family_config["whole_model_name"],
            family_config["patch_model_name"],
            bool(family_config.get("pretrained", False)),
            num_classes=len(CLASS_NAME_TO_ID),
            in_chans=in_chans,
            whole_image_size=whole_image_size,
            patch_image_size=patch_image_size,
            attention_hidden_dim=int(family_config.get("attention_hidden_dim", 256)),
            fusion_hidden_dim=int(family_config.get("fusion_hidden_dim", 256)),
        )
    else:
        raise ValueError(f"Unsupported image family type: {family_type}")
    model.load_state_dict(checkpoint["state_dict"])
    return model, float(checkpoint.get("temperature", 1.0))


@torch.no_grad()
def _collect_image_probabilities(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    family_type: str,
    config: dict[str, Any],
) -> np.ndarray:
    model.eval()
    probabilities_list = []
    variants = d4_variants(
        enabled=bool(config["inference"].get("tta_enabled", False)),
        mode=str(config["inference"].get("tta_mode", "d4")),
    )
    for batch in loader:
        batch_probs = []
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
            batch_probs.append(torch.softmax(logits, dim=1).detach().cpu().numpy())
        probabilities_list.append(np.mean(np.stack(batch_probs, axis=0), axis=0))
    return np.concatenate(probabilities_list, axis=0)


def _predict_image_family(
    config: dict[str, Any],
    family_name: str,
    manifest: pd.DataFrame,
) -> np.ndarray:
    device = torch.device(choose_device(config["training"].get("device")))
    loader = _build_dataset_and_loader(family_name, manifest, config)
    probabilities = []
    family_root = Path(config["data"]["models_root"]) / family_name
    family_type = _family_type(config, family_name)
    checkpoint_paths = sorted(family_root.glob("split_*/model.pt"))
    for checkpoint_index, checkpoint_path in enumerate(checkpoint_paths, start=1):
        progress_print(
            f"[predict:{family_name}] checkpoint {checkpoint_index}/{len(checkpoint_paths)} "
            f"({checkpoint_path.parent.name})"
        )
        model, temperature = _load_image_model(family_name, checkpoint_path, config)
        model.to(device)
        raw_probabilities = _collect_image_probabilities(model, loader, device, family_type, config)
        scaler = TemperatureScaler(temperature=temperature)
        probabilities.append(scaler.transform_probabilities(raw_probabilities))
    if not probabilities:
        raise FileNotFoundError(f"No checkpoints found for {family_name}")
    return np.mean(np.stack(probabilities, axis=0), axis=0)


def _predict_lightgbm_family(
    config: dict[str, Any],
    family_name: str,
    manifest: pd.DataFrame,
) -> np.ndarray:
    texture_features, _ = build_feature_tables_from_manifest(manifest, config)
    feature_frame = manifest.merge(texture_features, on="sample_id", how="inner")
    probabilities = []
    family_root = Path(config["data"]["models_root"]) / family_name
    model_paths = sorted(family_root.glob("split_*/model.txt"))
    for model_index, model_path in enumerate(model_paths, start=1):
        progress_print(
            f"[predict:{family_name}] model {model_index}/{len(model_paths)} ({model_path.parent.name})"
        )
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


def _metadata_prediction_matrix(
    manifest: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    _, summary_features = build_feature_tables_from_manifest(manifest, config)
    feature_frame = manifest.merge(summary_features, on="sample_id", how="inner")
    categorical_columns = [
        column_name
        for column_name in feature_frame.columns
        if column_name.startswith("meta_") and not is_numeric_dtype(feature_frame[column_name])
    ]
    numeric_columns = [
        column_name
        for column_name in feature_frame.columns
        if column_name.startswith("meta_") and is_numeric_dtype(feature_frame[column_name])
    ] + [
        "width",
        "height",
        "scan_size_x_um",
        "scan_size_y_um",
        "pixel_size_x_um",
        "pixel_size_y_um",
    ] + [
        column_name
        for column_name in feature_frame.columns
        if column_name.endswith(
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
    for column in categorical_columns:
        feature_frame[column] = feature_frame[column].fillna("").astype(str)
    for column in numeric_columns:
        feature_frame[column] = feature_frame[column].fillna(0.0).astype(np.float32)
    return feature_frame, summary_features


def _predict_catboost_family(
    config: dict[str, Any],
    family_name: str,
    manifest: pd.DataFrame,
) -> np.ndarray:
    feature_frame, _ = _metadata_prediction_matrix(manifest, config)
    probabilities = []
    family_root = Path(config["data"]["models_root"]) / family_name
    model_paths = sorted(family_root.glob("split_*/model.cbm"))
    for model_index, model_path in enumerate(model_paths, start=1):
        progress_print(
            f"[predict:{family_name}] model {model_index}/{len(model_paths)} ({model_path.parent.name})"
        )
        split_root = model_path.parent
        meta = load_json(split_root / "feature_columns.json")
        feature_columns = meta["feature_columns"]
        categorical_columns = meta["categorical_columns"]
        frame = feature_frame.copy()
        for column in categorical_columns:
            frame[column] = frame[column].fillna("").astype(str)
        model = CatBoostClassifier()
        model.load_model(str(model_path))
        raw_probabilities = np.asarray(model.predict_proba(frame[feature_columns]))
        temperature = float(load_json(split_root / "calibration.json")["temperature"])
        scaler = TemperatureScaler(temperature=temperature)
        probabilities.append(scaler.transform_probabilities(raw_probabilities))
    if not probabilities:
        raise FileNotFoundError(f"No CatBoost models found for {family_name}")
    return np.mean(np.stack(probabilities, axis=0), axis=0)


def _predict_linear_family(
    config: dict[str, Any],
    family_name: str,
    manifest: pd.DataFrame,
) -> np.ndarray:
    family_root = Path(config["data"]["models_root"]) / family_name
    probabilities = []
    if family_name == "linear_texture":
        texture_features, _ = build_feature_tables_from_manifest(manifest, config)
        feature_frame = manifest.merge(texture_features, on="sample_id", how="inner")
        model_paths = sorted(family_root.glob("split_*/model.pkl"))
        for model_index, model_path in enumerate(model_paths, start=1):
            progress_print(
                f"[predict:{family_name}] model {model_index}/{len(model_paths)} ({model_path.parent.name})"
            )
            split_root = model_path.parent
            with model_path.open("rb") as handle:
                payload = pickle.load(handle)
            matrix = feature_frame[payload["feature_columns"]].to_numpy(dtype=np.float32)
            raw_probabilities = payload["model"].predict_proba(payload["scaler"].transform(matrix))
            temperature = float(load_json(split_root / "calibration.json")["temperature"])
            scaler = TemperatureScaler(temperature=temperature)
            probabilities.append(scaler.transform_probabilities(raw_probabilities))
    else:
        feature_frame, _ = _metadata_prediction_matrix(manifest, config)
        model_paths = sorted(family_root.glob("split_*/model.pkl"))
        for model_index, model_path in enumerate(model_paths, start=1):
            progress_print(
                f"[predict:{family_name}] model {model_index}/{len(model_paths)} ({model_path.parent.name})"
            )
            split_root = model_path.parent
            with model_path.open("rb") as handle:
                payload = pickle.load(handle)
            dummy_frame = pd.get_dummies(
                feature_frame[["sample_id"] + payload["feature_columns"]],
                columns=payload["categorical_columns"],
            )
            for column in payload["dummy_columns"]:
                if column not in dummy_frame.columns:
                    dummy_frame[column] = 0.0
            matrix = dummy_frame[payload["dummy_columns"]].to_numpy(dtype=np.float32)
            raw_probabilities = payload["model"].predict_proba(payload["scaler"].transform(matrix))
            temperature = float(load_json(split_root / "calibration.json")["temperature"])
            scaler = TemperatureScaler(temperature=temperature)
            probabilities.append(scaler.transform_probabilities(raw_probabilities))
    if not probabilities:
        raise FileNotFoundError(f"No models found for {family_name}")
    return np.mean(np.stack(probabilities, axis=0), axis=0)


def predict_families(
    config: dict[str, Any],
    manifest: pd.DataFrame,
    family_names: list[str],
) -> dict[str, np.ndarray]:
    family_probabilities: dict[str, np.ndarray] = {}
    for index, family_name in enumerate(family_names, start=1):
        progress_print(f"[predict] family {index}/{len(family_names)}: {family_name}")
        family_type = _family_type(config, family_name)
        if family_type in {"whole_image", "patch_mil", "multiscale_mil"}:
            family_probabilities[family_name] = _predict_image_family(config, family_name, manifest)
        elif family_name == "lightgbm_texture":
            family_probabilities[family_name] = _predict_lightgbm_family(config, family_name, manifest)
        elif family_name == "catboost_metadata":
            family_probabilities[family_name] = _predict_catboost_family(config, family_name, manifest)
        elif family_name in {"linear_texture", "linear_metadata"}:
            family_probabilities[family_name] = _predict_linear_family(config, family_name, manifest)
        else:
            raise ValueError(f"Unknown family name {family_name}")
        progress_print(f"[predict] family {family_name} completed")
    return family_probabilities


def _build_stacker_matrix_from_family_predictions(
    family_predictions: dict[str, np.ndarray],
    feature_names: list[str],
) -> np.ndarray:
    columns: dict[str, np.ndarray] = {}
    requested = set(feature_names)

    for family_name, probabilities in family_predictions.items():
        num_classes = probabilities.shape[1]
        for class_id in range(num_classes):
            feature_name = f"{family_name}__prob_{class_id}"
            if feature_name in requested:
                columns[feature_name] = probabilities[:, class_id]
        entropy_name = f"{family_name}__entropy"
        if entropy_name in requested:
            columns[entropy_name] = entropy_from_probs(probabilities)
        margin_name = f"{family_name}__margin"
        if margin_name in requested:
            columns[margin_name] = margin_from_probs(probabilities)
        top_class_name = f"{family_name}__top_class"
        if top_class_name in requested:
            columns[top_class_name] = probabilities.argmax(axis=1).astype(np.float32)
        max_prob_name = f"{family_name}__max_prob"
        if max_prob_name in requested:
            columns[max_prob_name] = probabilities.max(axis=1)

    disagree_features = [name for name in feature_names if name.startswith("disagree__")]
    for feature_name in disagree_features:
        _, family_a, family_b = feature_name.split("__", maxsplit=2)
        if family_a not in family_predictions or family_b not in family_predictions:
            raise KeyError(f"Missing family prediction(s) required for {feature_name}")
        p = np.clip(family_predictions[family_a], 1e-9, 1.0)
        q = np.clip(family_predictions[family_b], 1e-9, 1.0)
        m = 0.5 * (p + q)
        columns[feature_name] = (
            0.5 * np.sum(p * np.log(p / m), axis=1) + 0.5 * np.sum(q * np.log(q / m), axis=1)
        ).astype(np.float32)

    consensus_features = [name for name in feature_names if name.startswith("consensus__")]
    if consensus_features:
        consensus = np.mean([family_predictions[name] for name in family_predictions], axis=0)
        for class_id in range(consensus.shape[1]):
            feature_name = f"consensus__prob_{class_id}"
            if feature_name in requested:
                columns[feature_name] = consensus[:, class_id]
        if "consensus__entropy" in requested:
            columns["consensus__entropy"] = entropy_from_probs(consensus)
        if "consensus__margin" in requested:
            columns["consensus__margin"] = margin_from_probs(consensus)

    missing = [name for name in feature_names if name not in columns]
    if missing:
        raise KeyError(f"Missing stacker feature(s): {missing}")
    matrix = np.column_stack([columns[name] for name in feature_names]).astype(np.float32, copy=False)
    return matrix


def load_stacker_artifact(config: dict[str, Any]) -> dict[str, Any]:
    stacker_root = Path(config["data"]["models_root"]) / "stacker"
    feature_schema_path = stacker_root / "feature_schema.json"
    feature_schema = load_json(feature_schema_path) if feature_schema_path.exists() else {}

    lgb_path = stacker_root / "stacker_final.lgb"
    if lgb_path.exists():
        return {
            "type": "lightgbm",
            "model": lgb.Booster(model_file=str(lgb_path)),
            "feature_names": list(feature_schema.get("selected_feature_names", feature_schema.get("feature_names", []))),
            "families": list(feature_schema.get("families", config["stacker"]["families"])),
            "path": str(lgb_path),
        }

    legacy_path = stacker_root / "stacker_final.pkl"
    if legacy_path.exists():
        with legacy_path.open("rb") as handle:
            payload = pickle.load(handle)
        return {
            "type": "legacy_pickle",
            "model": payload["model"],
            "scaler": payload["scaler"],
            "feature_names": list(payload["feature_names"]),
            "families": list(feature_schema.get("families", config["stacker"]["families"])),
            "path": str(legacy_path),
        }

    raise FileNotFoundError(f"No stacker artifact found under {stacker_root}")


def predict_stacker_probabilities(
    config: dict[str, Any],
    family_predictions: dict[str, np.ndarray],
    feature_names: list[str] | None = None,
) -> np.ndarray:
    stacker_payload = load_stacker_artifact(config)
    resolved_feature_names = feature_names or stacker_payload["feature_names"]
    if not resolved_feature_names:
        raise ValueError("Stacker feature schema is empty")
    matrix = _build_stacker_matrix_from_family_predictions(family_predictions, resolved_feature_names)
    if stacker_payload["type"] == "lightgbm":
        return np.asarray(
            stacker_payload["model"].predict(
                matrix,
                num_iteration=stacker_payload["model"].best_iteration or -1,
            )
        )
    return np.asarray(
        stacker_payload["model"].predict_proba(
            stacker_payload["scaler"].transform(matrix)
        )
    )


def predict_ensemble(
    config: dict[str, Any],
    manifest_path: str | Path | None = None,
    dataset_root: str | Path | None = None,
    family_names: list[str] | None = None,
) -> pd.DataFrame:
    config = ensure_runtime_context(config)
    inference_root = ensure_dir(Path(config["data"]["inference_root"]))
    progress_print("[predict] starting ensemble inference")
    if dataset_root is not None:
        manifest = prepare_manifest(
            config,
            dataset_root=dataset_root,
            manifest_path=inference_root / "manifest.csv",
        )
        output_root = inference_root
    elif manifest_path is not None:
        manifest = load_manifest(config, manifest_path=manifest_path)
        output_root = inference_root
    else:
        manifest = load_manifest(config)
        output_root = ensure_dir(Path(config["data"]["predictions_root"]))

    stacker_payload = load_stacker_artifact(config)
    family_names = family_names or list(stacker_payload["families"])
    progress_print(f"[predict] using {len(family_names)} family/families for {len(manifest)} sample(s)")
    family_predictions = predict_families(config, manifest, family_names)

    for family_name, probabilities in family_predictions.items():
        family_output = manifest[["sample_id"]].copy()
        for class_id in range(probabilities.shape[1]):
            family_output[f"prob_{class_id}"] = probabilities[:, class_id]
        family_output.to_csv(output_root / f"{family_name}_inference.csv", index=False)

    progress_print("[predict] running stacker inference")
    probabilities = predict_stacker_probabilities(
        config,
        family_predictions,
        feature_names=stacker_payload["feature_names"],
    )

    predictions = manifest.copy()
    for class_id in range(probabilities.shape[1]):
        predictions[f"prob_{class_id}"] = probabilities[:, class_id]
    predictions["predicted_class_id"] = probabilities.argmax(axis=1)
    predictions["predicted_class_name"] = predictions["predicted_class_id"].map(ID_TO_CLASS_NAME)

    output_path = output_root / "ensemble_predictions.csv"
    predictions.to_csv(output_path, index=False)

    if "class_id" in predictions.columns and predictions["class_id"].ge(0).all():
        labels = list(range(len(CLASS_NAME_TO_ID)))
        names = [ID_TO_CLASS_NAME[label] for label in labels]
        metrics = {
            **compute_scan_metrics(predictions["class_id"].to_numpy(dtype=np.int64), probabilities, labels, names),
            **compute_group_metrics(predictions, probabilities, labels, names),
        }
        save_json(output_root / "ensemble_metrics.json", metrics)

    record_step(
        config,
        "predict",
        "completed",
        outputs=[str(output_path)],
        details={
            "dataset_root": str(dataset_root) if dataset_root is not None else "",
            "manifest_path": str(manifest_path) if manifest_path is not None else "",
            "families": family_names,
        },
    )
    update_artifact_index(config)
    progress_print(f"[predict] completed -> {output_path}")
    return predictions
