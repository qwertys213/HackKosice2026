from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

# Allow direct execution via `python scripts/pretrain_mae.py ...`.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from afm_ensemble.mae import LightweightMaskedAutoencoder, extract_encoder_state_dict
from afm_ensemble.manifest import load_manifest
from afm_ensemble.preprocessing import build_whole_input
from afm_ensemble.runtime import build_runtime_config, initialize_experiment, record_step, update_artifact_index
from afm_ensemble.utils import choose_device, ensure_dir, progress_print, save_json, set_seed, slugify


EXPECTED_CHANNELS = ("zsensor", "amplitudeerror", "height", "phase")


class AFMMAEDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, config: dict[str, Any]):
        self.frame = frame.reset_index(drop=True)
        self.config = config

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.frame.iloc[index].to_dict()
        image = build_whole_input(row, self.config)
        return {
            "inputs": torch.from_numpy(image.astype("float32", copy=False)),
            "sample_id": row["sample_id"],
            "class_id": int(row.get("class_id", -1)),
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Self-supervised MAE pretraining for AFM scans")
    parser.add_argument("--config", default="configs/afm_ensemble.yaml", help="Path to the YAML config file.")
    parser.add_argument("--experiment", default="mae_pretrain", help="Experiment id under artifacts/afm_ensemble/experiments.")
    parser.add_argument("--profile", default="", help="Optional profile overlay from configs/profiles.")
    parser.add_argument(
        "--family",
        default="convnext_small_whole",
        help="Whole-image family whose backbone config should be pretrained.",
    )
    parser.add_argument(
        "--model-name",
        default="",
        help="Optional timm model name override. If provided, it supersedes --family.",
    )
    parser.add_argument(
        "--encoder-pretrained",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Whether to initialize the encoder from timm pretrained weights.",
    )
    parser.add_argument("--epochs", type=int, default=20, help="Number of MAE pretraining epochs.")
    parser.add_argument("--batch-size", type=int, default=0, help="Batch size. Defaults to config training.batch_size.")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="AdamW learning rate.")
    parser.add_argument("--weight-decay", type=float, default=5e-5, help="AdamW weight decay.")
    parser.add_argument("--mask-ratio", type=float, default=0.75, help="Fraction of 16x16 patches to mask.")
    parser.add_argument("--patch-size", type=int, default=16, help="Mask patch size in pixels.")
    parser.add_argument("--decoder-dim", type=int, default=256, help="Decoder hidden width.")
    parser.add_argument("--num-workers", type=int, default=-1, help="Dataloader workers. Defaults to config training.num_workers.")
    parser.add_argument("--save-every", type=int, default=0, help="Optional epoch interval for additional rolling checkpoints.")
    return parser


def _resolve_model_settings(config: dict[str, Any], family_name: str, model_name_override: str) -> tuple[str, bool]:
    family_config = config["families"].get(family_name, {})
    if family_config and family_config.get("type") != "whole_image":
        raise ValueError(f"Family '{family_name}' must be a whole_image family for MAE pretraining.")
    model_name = model_name_override or family_config.get("model_name")
    if not model_name:
        raise ValueError("A timm model_name is required. Pass --model-name or a valid whole-image --family.")
    pretrained = bool(family_config.get("pretrained", False))
    return model_name, pretrained


def _validate_config_for_mae(config: dict[str, Any], patch_size: int) -> None:
    required_channels = tuple(config["data"].get("required_channels", ()))
    if required_channels != EXPECTED_CHANNELS:
        raise ValueError(
            "MAE pretraining expects config.data.required_channels to be exactly "
            f"{list(EXPECTED_CHANNELS)} so encoder channel semantics stay aligned with finetuning. "
            f"Got {list(required_channels)}."
        )
    image_size = int(config["preprocessing"]["whole_image_size"])
    if image_size % patch_size != 0:
        raise ValueError(
            f"whole_image_size={image_size} must be divisible by patch_size={patch_size}."
        )


def _save_checkpoint(
    path: Path,
    model: LightweightMaskedAutoencoder,
    optimizer: AdamW,
    scheduler: CosineAnnealingLR,
    epoch: int,
    epoch_loss: float,
    config: dict[str, Any],
    family_name: str,
    model_name: str,
    encoder_pretrained: bool,
    args: argparse.Namespace,
    history: list[dict[str, Any]],
) -> None:
    torch.save(
        {
            "family_name": family_name,
            "model_name": model_name,
            "encoder_pretrained": encoder_pretrained,
            "image_size": int(config["preprocessing"]["whole_image_size"]),
            "patch_size": int(args.patch_size),
            "mask_ratio": float(args.mask_ratio),
            "decoder_dim": int(args.decoder_dim),
            "required_channels": list(config["data"]["required_channels"]),
            "epoch": epoch,
            "epoch_loss": float(epoch_loss),
            "history": history,
            "encoder_state_dict": extract_encoder_state_dict(model),
            "decoder_state_dict": {key: value.detach().cpu() for key, value in model.decoder.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
        },
        path,
    )


def main() -> None:
    args = build_parser().parse_args()
    config = build_runtime_config(
        args.config,
        experiment=args.experiment or None,
        profile=args.profile or None,
        command="pretrain_mae",
        argv=list(vars(args).items()),
    )
    initialize_experiment(config)
    _validate_config_for_mae(config, args.patch_size)
    set_seed(int(config["seed"]))

    manifest = load_manifest(config)
    if manifest.empty:
        raise RuntimeError("The manifest is empty; there is no AFM data available for MAE pretraining.")

    family_name = args.family
    model_name, family_pretrained = _resolve_model_settings(config, family_name, args.model_name)
    encoder_pretrained = family_pretrained if args.encoder_pretrained is None else bool(args.encoder_pretrained)
    image_size = int(config["preprocessing"]["whole_image_size"])
    batch_size = int(args.batch_size or config["training"]["batch_size"])
    num_workers = int(config["training"]["num_workers"] if args.num_workers < 0 else args.num_workers)
    device = torch.device(choose_device(config["training"].get("device")))
    amp_enabled = bool(config["training"].get("mixed_precision", True)) and device.type == "cuda"

    dataset = AFMMAEDataset(manifest, config)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    run_name = slugify(f"{family_name}_{model_name}_ps{args.patch_size}_mr{args.mask_ratio:.2f}")
    output_dir = ensure_dir(Path(config["data"]["models_root"]) / "mae" / run_name)
    metrics_path = output_dir / "metrics.json"
    history_path = output_dir / "history.json"
    best_checkpoint_path = output_dir / "mae_best.pt"
    last_checkpoint_path = output_dir / "mae_last.pt"
    encoder_path = output_dir / "encoder_best.pt"

    progress_print(
        f"[pretrain_mae] samples={len(dataset)} model={model_name} family={family_name} "
        f"device={device} batch_size={batch_size} epochs={args.epochs} "
        f"mask_ratio={args.mask_ratio:.2f} patch_size={args.patch_size}"
    )

    model = LightweightMaskedAutoencoder(
        model_name=model_name,
        in_chans=len(config["data"]["required_channels"]),
        image_size=image_size,
        patch_size=int(args.patch_size),
        mask_ratio=float(args.mask_ratio),
        decoder_dim=int(args.decoder_dim),
        encoder_pretrained=encoder_pretrained,
    ).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, int(args.epochs)))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    history: list[dict[str, Any]] = []
    best_loss = float("inf")

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        running_loss = 0.0
        for batch_index, batch in enumerate(loader, start=1):
            images = batch["inputs"].to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp_enabled):
                outputs = model(images)
                loss = outputs["loss"]
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.detach().cpu())
            if batch_index % 10 == 0 or batch_index == len(loader):
                progress_print(
                    f"[pretrain_mae] epoch {epoch}/{args.epochs} "
                    f"batch {batch_index}/{len(loader)} loss={running_loss / batch_index:.6f}"
                )

        epoch_loss = running_loss / max(1, len(loader))
        scheduler.step()
        history.append(
            {
                "epoch": epoch,
                "loss": float(epoch_loss),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
        )
        progress_print(
            f"[pretrain_mae] epoch {epoch}/{args.epochs} "
            f"loss={epoch_loss:.6f} best_loss={min(best_loss, epoch_loss):.6f}"
        )

        _save_checkpoint(
            last_checkpoint_path,
            model,
            optimizer,
            scheduler,
            epoch,
            epoch_loss,
            config,
            family_name,
            model_name,
            encoder_pretrained,
            args,
            history,
        )

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            _save_checkpoint(
                best_checkpoint_path,
                model,
                optimizer,
                scheduler,
                epoch,
                epoch_loss,
                config,
                family_name,
                model_name,
                encoder_pretrained,
                args,
                history,
            )
            torch.save(
                {
                    "family_name": family_name,
                    "model_name": model_name,
                    "encoder_pretrained": encoder_pretrained,
                    "whole_image_size": image_size,
                    "patch_size": int(args.patch_size),
                    "mask_ratio": float(args.mask_ratio),
                    "required_channels": list(config["data"]["required_channels"]),
                    "encoder_state_dict": extract_encoder_state_dict(model),
                },
                encoder_path,
            )

        if args.save_every > 0 and epoch % int(args.save_every) == 0:
            rolling_path = output_dir / f"mae_epoch_{epoch:03d}.pt"
            _save_checkpoint(
                rolling_path,
                model,
                optimizer,
                scheduler,
                epoch,
                epoch_loss,
                config,
                family_name,
                model_name,
                encoder_pretrained,
                args,
                history,
            )

    metrics = {
        "samples": len(dataset),
        "epochs": int(args.epochs),
        "best_loss": float(best_loss),
        "last_loss": float(history[-1]["loss"]) if history else 0.0,
        "model_name": model_name,
        "family_name": family_name,
        "encoder_pretrained": encoder_pretrained,
        "image_size": image_size,
        "patch_size": int(args.patch_size),
        "mask_ratio": float(args.mask_ratio),
        "required_channels": list(config["data"]["required_channels"]),
        "output_dir": str(output_dir),
        "best_checkpoint_path": str(best_checkpoint_path),
        "encoder_checkpoint_path": str(encoder_path),
    }
    save_json(metrics_path, metrics)
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    record_step(
        config,
        "pretrain_mae",
        "completed",
        outputs=[str(best_checkpoint_path), str(encoder_path), str(metrics_path)],
        details=metrics,
    )
    update_artifact_index(config)
    progress_print(
        f"[pretrain_mae] completed best_loss={best_loss:.6f} "
        f"encoder_checkpoint={encoder_path}"
    )


if __name__ == "__main__":
    main()
