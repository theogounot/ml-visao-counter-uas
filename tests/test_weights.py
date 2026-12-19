"""Tests for checkpoint resolution (no network)."""

from __future__ import annotations

from pathlib import Path

import pytest

from counter_uas.weights import (
    WEIGHT_FILES,
    default_repo_id,
    download_all,
    list_weights,
    resolve_weight,
)


def test_resolves_explicit_path(tmp_path: Path) -> None:
    f = tmp_path / "x.pt"
    f.write_bytes(b"0")
    assert resolve_weight(f, tmp_path / "other") == f


def test_resolves_alias_from_local_dir(tmp_path: Path) -> None:
    f = tmp_path / WEIGHT_FILES["lift_track_best"]
    f.write_bytes(b"0")
    assert resolve_weight("lift_track_best", tmp_path, download=False) == f


def test_missing_without_download_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        resolve_weight("lift_track_best", tmp_path, download=False)


def test_downloads_when_missing(tmp_path: Path) -> None:
    calls: list[tuple[str, str]] = []

    def fake(repo: str, filename: str, directory: Path) -> Path:
        calls.append((repo, filename))
        p = directory / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"1")
        return p

    p = resolve_weight("yolo26s_rgb_1280", tmp_path, repo_id="u/r", downloader=fake)
    assert p.is_file() and calls == [("u/r", "yolo26s_rgb_1280.pt")]
    # second call is served locally
    resolve_weight("yolo26s_rgb_1280", tmp_path, repo_id="u/r", downloader=fake)
    assert len(calls) == 1


def test_download_failure_wrapped(tmp_path: Path) -> None:
    def boom(repo: str, filename: str, directory: Path) -> Path:
        raise RuntimeError("404")

    with pytest.raises(FileNotFoundError, match="Hugging Face"):
        resolve_weight("custom", tmp_path, downloader=boom)
    assert download_all(tmp_path, downloader=boom) == []


def test_list_weights_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / WEIGHT_FILES["yolo26s_ir_transfer_640"]).write_bytes(b"0")
    status = list_weights(tmp_path)
    assert status["yolo26s_ir_transfer_640"] and not status["lift_track_best"]
    monkeypatch.setenv("COUNTER_UAS_HF_REPO", "a/b")
    assert default_repo_id() == "a/b"
