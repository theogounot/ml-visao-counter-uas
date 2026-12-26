"""CLI smoke tests for Counter-UAS."""

from __future__ import annotations

import re

from typer.testing import CliRunner

from counter_uas.cli import app

runner = CliRunner()
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _plain(text: str) -> str:
    return _ANSI_RE.sub("", text)


def test_cli_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "counter-uas" in _plain(result.stdout)


def test_cli_info() -> None:
    result = runner.invoke(app, ["info", "--config", "configs/pipeline/default.yaml"])
    assert result.exit_code == 0
    assert "Loaded config" in _plain(result.stdout)


def test_cli_data_help() -> None:
    result = runner.invoke(app, ["data", "exp1", "--help"], env={"NO_COLOR": "1", "COLUMNS": "120"})
    assert result.exit_code == 0
    assert "raw-dir" in _plain(result.stdout)
