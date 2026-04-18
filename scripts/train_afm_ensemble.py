from __future__ import annotations

import sys
from pathlib import Path

# Allow direct execution via `python scripts/train_afm_ensemble.py ...`.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from afm_ensemble.cli import main

KNOWN_COMMANDS = {
    "prepare_manifest",
    "build_splits",
    "train_base",
    "generate_oof",
    "train_stacker",
    "predict",
    "warm_cache",
    "train_pipeline",
    "report",
}


if __name__ == "__main__":
    if not any(argument in KNOWN_COMMANDS for argument in sys.argv[1:]) and not any(
        argument in {"-h", "--help"} for argument in sys.argv[1:]
    ):
        sys.argv.append("train_pipeline")
    main()
