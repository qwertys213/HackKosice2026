from __future__ import annotations

import runpy
import sys
from pathlib import Path

import afm_ensemble.cli as cli


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "train_afm_ensemble.py"


def _run_script(monkeypatch, argv: list[str]) -> list[list[str]]:
    observed_argv: list[list[str]] = []

    def fake_main() -> None:
        observed_argv.append(list(sys.argv))

    monkeypatch.setattr(cli, "main", fake_main)
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(SCRIPT_PATH), run_name="__main__")
    return observed_argv


def test_script_defaults_to_train_pipeline(monkeypatch):
    observed = _run_script(monkeypatch, ["train_afm_ensemble.py"])
    assert len(observed) == 1
    assert Path(observed[0][0]).name == "train_afm_ensemble.py"
    assert observed[0][1:] == ["train_pipeline"]


def test_script_preserves_explicit_subcommand(monkeypatch):
    observed = _run_script(
        monkeypatch,
        ["train_afm_ensemble.py", "--skip-existing", "train_base", "--family", "catboost_metadata"],
    )
    assert len(observed) == 1
    assert Path(observed[0][0]).name == "train_afm_ensemble.py"
    assert observed[0][1:] == ["--skip-existing", "train_base", "--family", "catboost_metadata"]


def test_script_does_not_append_command_for_help(monkeypatch):
    observed = _run_script(monkeypatch, ["train_afm_ensemble.py", "--help"])
    assert len(observed) == 1
    assert Path(observed[0][0]).name == "train_afm_ensemble.py"
    assert observed[0][1:] == ["--help"]
