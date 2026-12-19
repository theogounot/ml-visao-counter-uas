"""Resolve and download Counter-UAS checkpoints (local ``weights/`` or Hugging Face Hub).

Resolution order for :func:`resolve_weight`:

1. an explicit existing file path,
2. ``<weights_dir>/<filename>`` (default ``./weights``, override with ``COUNTER_UAS_WEIGHTS``),
3. download from the Hugging Face Hub repo (default ``DEFAULT_REPO_ID``, override with
   ``COUNTER_UAS_HF_REPO``). Authentication, if ever required, is taken from the standard
   ``HF_TOKEN`` / cached login; no token is read or stored by this module.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

DEFAULT_REPO_ID = "theogounot/counter-uas-2026"
WEIGHTS_ENV = "COUNTER_UAS_WEIGHTS"
REPO_ENV = "COUNTER_UAS_HF_REPO"

#: Registry of published checkpoints: alias -> filename in ``weights/`` and on the Hub.
WEIGHT_FILES: dict[str, str] = {
    "yolo26s_rgb_1280": "yolo26s_rgb_1280.pt",
    "yolo26s_ir_transfer_640": "yolo26s_ir_transfer_640.pt",
    "yolo26s_rgb_ir_unified_640": "yolo26s_rgb_ir_unified_640.pt",
    "lift_track_best": "lift_track_best.pt",
    "rectified_flow_ir_denoiser": "rectified_flow_ir_denoiser.pt",
}


def default_weights_dir() -> Path:
    """Return the local weights directory (``$COUNTER_UAS_WEIGHTS`` or ``./weights``)."""
    return Path(os.environ.get(WEIGHTS_ENV, "weights"))


def default_repo_id() -> str:
    """Return the Hugging Face repo id (``$COUNTER_UAS_HF_REPO`` or the project default)."""
    return os.environ.get(REPO_ENV, DEFAULT_REPO_ID)


def _filename_for(name: str) -> str:
    if name in WEIGHT_FILES:
        return WEIGHT_FILES[name]
    return name if name.endswith((".pt", ".pth", ".safetensors")) else f"{name}.pt"


def _hub_download(repo_id: str, filename: str, local_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    local_dir.mkdir(parents=True, exist_ok=True)
    return Path(hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(local_dir)))


def resolve_weight(
    name: str | Path,
    weights_dir: Path | None = None,
    repo_id: str | None = None,
    download: bool = True,
    downloader: Callable[[str, str, Path], Path] | None = None,
) -> Path:
    """Return a local path to checkpoint ``name``, downloading from the Hub if missing.

    Args:
        name: Registry alias (e.g. ``"yolo26s_rgb_1280"``), a filename, or an existing path.
        weights_dir: Local cache directory; defaults to :func:`default_weights_dir`.
        repo_id: Hugging Face repo id; defaults to :func:`default_repo_id`.
        download: If ``False``, raise :class:`FileNotFoundError` instead of downloading.
        downloader: Injectable ``(repo_id, filename, local_dir) -> Path`` (used in tests).

    Raises:
        FileNotFoundError: If the file is not local and cannot/should not be downloaded.
    """
    direct = Path(name)
    if direct.is_file():
        return direct

    filename = _filename_for(str(name))
    directory = weights_dir if weights_dir is not None else default_weights_dir()
    local = directory / filename
    if local.is_file():
        return local

    repo = repo_id or default_repo_id()
    if not download:
        raise FileNotFoundError(f"{local} not found (download disabled; repo {repo})")
    fetch = downloader or _hub_download
    try:
        path = fetch(repo, filename, directory)
    except Exception as exc:  # network / auth / missing repo
        raise FileNotFoundError(
            f"Could not fetch '{filename}' from Hugging Face repo '{repo}': {exc}"
        ) from exc
    return Path(path)


def list_weights(weights_dir: Path | None = None) -> dict[str, bool]:
    """Map each registered alias to whether it is present in the local weights dir."""
    directory = weights_dir if weights_dir is not None else default_weights_dir()
    return {alias: (directory / fn).is_file() for alias, fn in WEIGHT_FILES.items()}


def download_all(
    weights_dir: Path | None = None,
    repo_id: str | None = None,
    downloader: Callable[[str, str, Path], Path] | None = None,
) -> list[Path]:
    """Fetch every registered checkpoint available on the Hub; skip those not published."""
    paths: list[Path] = []
    for alias in WEIGHT_FILES:
        try:
            paths.append(resolve_weight(alias, weights_dir, repo_id, True, downloader))
        except FileNotFoundError:
            continue
    return paths


def main() -> None:
    """``python -m counter_uas.weights``: download all published checkpoints."""
    for path in download_all():
        print(path)


if __name__ == "__main__":
    main()
