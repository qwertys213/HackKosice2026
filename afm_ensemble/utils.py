from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(path: Path, payload: Any) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_values = np.exp(shifted)
    return exp_values / np.clip(exp_values.sum(axis=1, keepdims=True), 1e-12, None)


def entropy_from_probs(probs: np.ndarray) -> np.ndarray:
    safe = np.clip(probs, 1e-12, 1.0)
    return -(safe * np.log(safe)).sum(axis=1)


def margin_from_probs(probs: np.ndarray) -> np.ndarray:
    partition = np.partition(probs, kth=-2, axis=1)
    top1 = partition[:, -1]
    top2 = partition[:, -2]
    return top1 - top2


def nll_from_logits(logits: np.ndarray, targets: np.ndarray) -> float:
    probs = softmax(logits)
    selected = probs[np.arange(len(targets)), targets]
    return float(-np.log(np.clip(selected, 1e-12, 1.0)).mean())


def stable_order_key(value: str, seed: int) -> tuple[str, str]:
    token = hashlib.sha256(f"{seed}::{value}".encode("utf-8")).hexdigest()
    return token, value


def parse_float(value: str | int | float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return None
        return float(value)
    text = str(value).strip()
    if not text:
        return None
    token = text.replace(",", ".")
    digits = []
    number_started = False
    for char in token:
        if char.isdigit() or char in ".-":
            digits.append(char)
            number_started = True
            continue
        if number_started:
            break
    if not digits:
        return None
    try:
        return float("".join(digits))
    except ValueError:
        return None


def choose_device(preference: str | None = None) -> str:
    try:
        import torch

        if preference:
            if preference == "cuda" and torch.cuda.is_available():
                return "cuda"
            if preference == "mps" and torch.backends.mps.is_available():
                return "mps"
            if preference == "cpu":
                return "cpu"
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def slugify(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_", "."} else "_" for char in value)


def flatten_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in metrics.items():
        current_key = f"{prefix}{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(flatten_metrics(f"{current_key}.", value))
        elif isinstance(value, list):
            flat[current_key] = json.dumps(value, ensure_ascii=False)
        else:
            flat[current_key] = value
    return flat


def progress_print(message: str) -> None:
    print(message, flush=True)
