"""CLI smoke tests for Counter-UAS."""

from __future__ import annotations

from typer.testing import CliRunner

from counter_uas.cli import app

runner = CliRunner()


def test_cli_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert "counter-uas" in result.stdout


def test_cli_info() -> None:
    result = runner.invoke(app, ["info", "--config", "configs/pipeline/default.yaml"])
    assert result.exit_code == 0
    assert "Loaded config" in result.stdout


def test_cli_data_help() -> None:
    result = runner.invoke(app, ["data", "exp1", "--help"])
    assert result.exit_code == 0
    assert "raw-dir" in result.stdout
