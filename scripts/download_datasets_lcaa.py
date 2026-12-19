#!/usr/bin/env python3
"""Download, verify, extract, and inspect the 4 Counter-UAS raw datasets on LCAA.

Uses only Python 3 standard library + ``curl`` + ``unzip`` so it runs cleanly on
LCAA without requiring any virtualenv packages.

Never run this to download datasets onto localhost (which has limited disk).
Run on LCAA directly under ``./data/raw``.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DEFAULT_RAW_DIR = Path("./data/raw")
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"

DUT_HF_BASE = "https://huggingface.co/datasets/aegean-ai/dut-anti-uav/resolve/main"
DUT_FILES = [
    ("detection/train.zip", "detection"),
    ("detection/val.zip", "detection"),
    ("detection/test.zip", "detection"),
    ("tracking/Anti-UAV-Tracking-V0.zip", "tracking"),
    ("tracking/Anti-UAV-Tracking-V0GT.zip", "tracking"),
]

MENDELEY_API_URL = "https://data.mendeley.com/public-api/datasets/6ghdz52pd7"

DETFLY_SHARES = {
    "Annotations": (
        "https://westlakeu-my.sharepoint.com/:f:/g/personal/"
        "zhengye_westlake_edu_cn/"
        "Em9kWPCMYm1KpFHnhVOTn9UBQfQ25m0lH67xIcULuYXYHw?e=AWZfiw"
    ),
    "JPEGImages": (
        "https://westlakeu-my.sharepoint.com/:f:/g/personal/"
        "zhengye_westlake_edu_cn/"
        "EqFYguroD9lEnVDTRkyoOJQBrHvndTQGa5f8EQurGRFUqQ?e=DXPQxN"
    ),
}

ANTI_UAV_GDRIVE_ID = "1NPYaop35ocVTYWHOYQQHn8YHsM9jmLGr"
ANTI_UAV_EXPECTED_SIZE = 6037566331


def run_cmd(cmd: list[str], *, capture: bool = False) -> str:
    """Run a subprocess command and raise on failure."""
    res = subprocess.run(
        cmd,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )
    return res.stdout if capture else ""


def curl_download(
    url: str,
    dest: Path,
    *,
    cookie_file: Path | None = None,
    resume: bool = True,
    http11: bool = False,
    quiet: bool = False,
) -> None:
    """Download a URL to ``dest`` using curl with TLS verification preserved."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part") if not resume else dest
    cmd = [
        "curl",
        "-fL",
        "--retry",
        "6",
        "--retry-delay",
        "2",
        "--retry-all-errors",
        "-A",
        USER_AGENT,
        "-o",
        str(tmp),
    ]
    if quiet:
        cmd.append("-sS")
    else:
        cmd.extend(["--progress-bar"])
    if resume and dest.exists():
        cmd.extend(["-C", "-"])
    if http11:
        cmd.append("--http1.1")
    if cookie_file is not None:
        cmd.extend(["-b", str(cookie_file)])
    cmd.append(url)
    try:
        run_cmd(cmd)
    except subprocess.CalledProcessError as exc:
        # curl exit 33 occurs when resuming an already-complete file on some servers
        if not (resume and exc.returncode == 33 and dest.exists() and dest.stat().st_size > 0):
            raise
    if tmp != dest:
        tmp.replace(dest)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_and_extract_zip(zip_path: Path, extract_dir: Path, *, keep_archive: bool) -> None:
    """Test zip integrity, extract to ``extract_dir``, and optionally remove archive."""
    print(f"[zip] Testing {zip_path.name}...")
    run_cmd(["unzip", "-tq", str(zip_path)])
    extract_dir.mkdir(parents=True, exist_ok=True)
    print(f"[zip] Extracting {zip_path.name} -> {extract_dir}...")
    run_cmd(["unzip", "-q", "-o", str(zip_path), "-d", str(extract_dir)])
    if not keep_archive:
        zip_path.unlink()
        print(f"[zip] Removed archive {zip_path.name}")


# ---------------------------------------------------------------------------
# 1. DUT Anti-UAV (Hugging Face aegean-ai/dut-anti-uav)
# ---------------------------------------------------------------------------
def download_dut(raw_dir: Path, *, keep_archives: bool) -> None:
    """Download and extract DUT Anti-UAV detection & tracking splits."""
    root = raw_dir / "dut_anti_uav"
    root.mkdir(parents=True, exist_ok=True)
    done_marker = root / ".download_complete"
    if done_marker.exists():
        print("[dut] Already marked complete; skipping.")
        return

    archives_dir = root / "_archives"
    for rel_url, subdir in DUT_FILES:
        target_dir = root / subdir
        fname = Path(rel_url).name
        zip_path = archives_dir / fname
        extracted_marker = root / f".extracted_{fname}"
        if extracted_marker.exists():
            print(f"[dut] {fname} already extracted; skipping.")
            continue
        url = f"{DUT_HF_BASE}/{rel_url}"
        if (archives_dir / f"{fname}.ok").exists() and zip_path.exists():
            print(f"[dut] {fname} already streamed via ai; skipping download.")
        else:
            print(f"[dut] Downloading {url} -> {zip_path}")
            curl_download(url, zip_path, resume=True)
        verify_and_extract_zip(zip_path, target_dir, keep_archive=keep_archives)
        (archives_dir / f"{fname}.ok").unlink(missing_ok=True)
        extracted_marker.write_text("ok\n")

    if not keep_archives and archives_dir.exists():
        with contextlib.suppress(OSError):
            archives_dir.rmdir()
    done_marker.write_text("ok\n")
    print("[dut] Complete.")


# ---------------------------------------------------------------------------
# 2. Mendeley Drone vs. Bird (DOI 10.17632/6ghdz52pd7.5)
# ---------------------------------------------------------------------------
def download_mendeley(raw_dir: Path, *, keep_archives: bool) -> None:
    """Download and extract Mendeley Drone vs. Bird Dataset.zip + metadata."""
    root = raw_dir / "mendeley_drone_bird"
    root.mkdir(parents=True, exist_ok=True)
    done_marker = root / ".download_complete"
    if done_marker.exists():
        print("[mendeley] Already marked complete; skipping.")
        return

    req = urllib.request.Request(MENDELEY_API_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        meta = json.loads(resp.read().decode("utf-8"))

    target_names = {"Dataset.zip", "data.yaml", "README.md", "Raw DataSet links .xlsx"}
    file_map = {f["filename"]: f for f in meta.get("files", []) if f["filename"] in target_names}
    if "Dataset.zip" not in file_map:
        raise RuntimeError("Dataset.zip not found in Mendeley API response.")

    for name in ("data.yaml", "README.md", "Raw DataSet links .xlsx"):
        if name in file_map:
            info = file_map[name]
            dest = root / name.replace(" ", "_")
            curl_download(info["content_details"]["download_url"], dest, resume=False, quiet=True)

    ds_info = file_map["Dataset.zip"]
    expected_size = int(ds_info["size"])
    expected_sha = ds_info["content_details"].get("sha256_hash", "")
    zip_path = root / "Dataset.zip"

    if not (zip_path.exists() and zip_path.stat().st_size == expected_size):
        print(f"[mendeley] Downloading Dataset.zip ({expected_size / 1e9:.2f} GB)...")
        curl_download(ds_info["content_details"]["download_url"], zip_path, resume=True)

    actual_size = zip_path.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(f"Mendeley Dataset.zip size mismatch: {actual_size} != {expected_size}")
    if expected_sha:
        actual_sha = sha256_file(zip_path)
        if actual_sha != expected_sha:
            raise RuntimeError(f"Mendeley Dataset.zip SHA256 mismatch: {actual_sha} != {expected_sha}")
        print(f"[mendeley] SHA-256 verified: {actual_sha[:16]}...")

    verify_and_extract_zip(zip_path, root, keep_archive=keep_archives)
    (root / "Dataset.zip.ok").unlink(missing_ok=True)
    done_marker.write_text("ok\n")
    print("[mendeley] Complete.")


# ---------------------------------------------------------------------------
# 3. Det-Fly (SharePoint v2.0 API recursive folder download)
# ---------------------------------------------------------------------------
def _sharepoint_json(url: str, cookie_file: Path) -> dict:
    out = run_cmd(
        [
            "curl",
            "-fsL",
            "--http1.1",
            "--retry",
            "6",
            "--retry-delay",
            "2",
            "--retry-all-errors",
            "-b",
            str(cookie_file),
            "-A",
            USER_AGENT,
            "-H",
            "Accept: application/json",
            url,
        ],
        capture=True,
    )
    return json.loads(out)


def _collect_sharepoint_files(
    drive_id: str,
    item_id: str,
    prefix: Path,
    cookie_file: Path,
    out_files: list[tuple[Path, int, str]],
) -> None:
    next_url: str | None = (
        f"https://westlakeu-my.sharepoint.com/_api/v2.0/drives/{drive_id}/items/{item_id}/children?$top=5000"
    )
    while next_url:
        data = _sharepoint_json(next_url, cookie_file)
        for item in data.get("value", []):
            name = item["name"]
            rel = prefix / name
            if "folder" in item:
                _collect_sharepoint_files(drive_id, item["id"], rel, cookie_file, out_files)
            else:
                dl_url = item.get("@content.downloadUrl")
                if not dl_url:
                    raise RuntimeError(f"Missing @content.downloadUrl for {rel}")
                out_files.append((rel, int(item["size"]), dl_url))
        next_url = data.get("@odata.nextLink")


def download_det_fly(raw_dir: Path, *, workers: int) -> None:
    """Download Det-Fly Annotations and JPEGImages via SharePoint v2.0 API."""
    root = raw_dir / "det_fly"
    root.mkdir(parents=True, exist_ok=True)
    done_marker = root / ".download_complete"
    if done_marker.exists():
        print("[det_fly] Already marked complete; skipping.")
        return

    with tempfile.NamedTemporaryFile(delete=False) as tf:
        cookie_file = Path(tf.name)

    try:
        all_tasks: list[tuple[Path, int, str]] = []
        for folder_name, share_url in DETFLY_SHARES.items():
            print(f"[det_fly] Indexing SharePoint folder: {folder_name}...")
            run_cmd(
                [
                    "curl",
                    "-fsL",
                    "--http1.1",
                    "--retry",
                    "6",
                    "--retry-all-errors",
                    "-c",
                    str(cookie_file),
                    "-A",
                    USER_AGENT,
                    share_url,
                    "-o",
                    "/dev/null",
                ]
            )
            b64 = base64.urlsafe_b64encode(share_url.encode("utf-8")).decode("ascii").rstrip("=")
            api_url = f"https://westlakeu-my.sharepoint.com/_api/v2.0/shares/u!{b64}/driveItem"
            meta = _sharepoint_json(api_url, cookie_file)
            drive_id = meta["parentReference"]["driveId"]
            item_id = meta["id"]
            folder_files: list[tuple[Path, int, str]] = []
            _collect_sharepoint_files(drive_id, item_id, Path(folder_name), cookie_file, folder_files)
            total_bytes = sum(sz for _, sz, _ in folder_files)
            print(f"[det_fly] Indexed {folder_name}: {len(folder_files)} files ({total_bytes / 1e9:.2f} GB)")
            all_tasks.extend(folder_files)

        pending: list[tuple[Path, int, str]] = []
        for rel, size, dl_url in all_tasks:
            dest = root / rel
            if dest.exists() and dest.stat().st_size == size:
                continue
            pending.append((rel, size, dl_url))

        print(f"[det_fly] Total files: {len(all_tasks)}, remaining to download: {len(pending)}")
        if pending:
            completed = 0
            failed: list[str] = []

            def _dl_one(task: tuple[Path, int, str]) -> tuple[Path, int]:
                rel, expected_sz, dl_url = task
                dest = root / rel
                curl_download(dl_url, dest, cookie_file=cookie_file, resume=False, http11=True, quiet=True)
                actual_sz = dest.stat().st_size
                if actual_sz != expected_sz:
                    dest.unlink(missing_ok=True)
                    raise RuntimeError(f"Size mismatch for {rel}: {actual_sz} != {expected_sz}")
                return rel, actual_sz

            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = {pool.submit(_dl_one, t): t[0] for t in pending}
                for fut in as_completed(futures):
                    rel = futures[fut]
                    try:
                        fut.result()
                        completed += 1
                        if completed % 500 == 0 or completed == len(pending):
                            print(f"[det_fly] Progress: {completed}/{len(pending)}")
                    except Exception as exc:  # noqa: BLE001
                        failed.append(f"{rel}: {exc}")

            if failed:
                raise RuntimeError(
                    f"[det_fly] {len(failed)} files failed; first 5: {failed[:5]}"
                )

        done_marker.write_text("ok\n")
        print("[det_fly] Complete.")
    finally:
        cookie_file.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 4. Anti-UAV (Google Drive Anti-UAV-RGBT.zip)
# ---------------------------------------------------------------------------
def download_anti_uav(raw_dir: Path, *, keep_archives: bool) -> None:
    """Download and extract Anti-UAV-RGBT.zip from official Google Drive link."""
    root = raw_dir / "anti_uav"
    root.mkdir(parents=True, exist_ok=True)
    done_marker = root / ".download_complete"
    if done_marker.exists():
        print("[anti_uav] Already marked complete; skipping.")
        return

    zip_path = root / "Anti-UAV-RGBT.zip"
    if not (zip_path.exists() and zip_path.stat().st_size == ANTI_UAV_EXPECTED_SIZE):
        interstitial_url = f"https://drive.google.com/uc?export=download&id={ANTI_UAV_GDRIVE_ID}"
        html = run_cmd(
            ["curl", "-fsL", "--retry", "5", "-A", USER_AGENT, interstitial_url],
            capture=True,
        )
        m_action = re.search(r'action="([^"]+)"', html)
        m_confirm = re.search(r'name="confirm"\s+value="([^"]+)"', html)
        m_uuid = re.search(r'name="uuid"\s+value="([^"]+)"', html)
        if not (m_action and m_confirm and m_uuid):
            raise RuntimeError("Could not parse Google Drive download confirmation form.")
        params = urllib.parse.urlencode(
            {
                "id": ANTI_UAV_GDRIVE_ID,
                "export": "download",
                "confirm": m_confirm.group(1),
                "uuid": m_uuid.group(1),
            }
        )
        dl_url = f"{m_action.group(1)}?{params}"
        print(f"[anti_uav] Downloading Anti-UAV-RGBT.zip ({ANTI_UAV_EXPECTED_SIZE / 1e9:.2f} GB)...")
        curl_download(dl_url, zip_path, resume=True)

    actual_size = zip_path.stat().st_size
    if actual_size != ANTI_UAV_EXPECTED_SIZE:
        raise RuntimeError(f"Anti-UAV-RGBT.zip size mismatch: {actual_size} != {ANTI_UAV_EXPECTED_SIZE}")

    verify_and_extract_zip(zip_path, root, keep_archive=keep_archives)
    (root / "Anti-UAV-RGBT.zip.ok").unlink(missing_ok=True)
    done_marker.write_text("ok\n")
    print("[anti_uav] Complete.")


# ---------------------------------------------------------------------------
# Inspection (pure stdlib image header reader + tree counts + sample snippets)
# ---------------------------------------------------------------------------
def _image_dimensions(path: Path) -> tuple[int, int] | None:
    """Return (width, height) for JPEG or PNG without external libraries."""
    try:
        with path.open("rb") as f:
            head = f.read(24)
            if head[:8] == b"\x89PNG\r\n\x1a\n" and len(head) >= 24:
                w, h = struct.unpack(">II", head[16:24])
                return w, h
            if head[:2] == b"\xff\xd8":
                f.seek(2)
                while True:
                    marker = f.read(2)
                    while marker and marker[0] != 0xFF:
                        marker = f.read(2)
                    if len(marker) < 2:
                        break
                    code = marker[1]
                    if code == 0xD9 or code == 0xDA:
                        break
                    if 0xC0 <= code <= 0xCF and code not in (0xC4, 0xC8, 0xCC):
                        data = f.read(7)
                        if len(data) < 7:
                            break
                        h, w = struct.unpack(">HH", data[3:7])
                        return w, h
                    seg_len_bytes = f.read(2)
                    if len(seg_len_bytes) < 2:
                        break
                    seg_len = struct.unpack(">H", seg_len_bytes)[0]
                    f.seek(seg_len - 2, os.SEEK_CUR)
    except OSError:
        return None
    return None


def inspect_raw_datasets(raw_dir: Path) -> None:
    """Print detailed layout, counts, image resolutions, and annotation samples."""
    for ds_name in ("dut_anti_uav", "mendeley_drone_bird", "det_fly", "anti_uav"):
        ds_dir = raw_dir / ds_name
        print("=" * 72)
        print(f"DATASET: {ds_name} ({ds_dir})")
        if not ds_dir.exists():
            print("  [MISSING]")
            continue

        top_entries = sorted(p.name for p in ds_dir.iterdir() if p.name != ".download_complete")
        print(f"  Top-level entries: {top_entries}")

        ext_counts: dict[str, int] = {}
        sample_images: list[Path] = []
        sample_annots: dict[str, Path] = {}
        subdir_counts: dict[str, int] = {}

        for dirpath, _, filenames in os.walk(ds_dir):
            rel_dir = os.path.relpath(dirpath, ds_dir)
            depth = 0 if rel_dir == "." else len(Path(rel_dir).parts)
            if depth <= 2:
                subdir_counts[rel_dir] = subdir_counts.get(rel_dir, 0) + len(filenames)
            for fn in filenames:
                if fn == ".download_complete":
                    continue
                p = Path(dirpath) / fn
                ext = p.suffix.lower()
                ext_counts[ext] = ext_counts.get(ext, 0) + 1
                if ext in (".jpg", ".jpeg", ".png") and len(sample_images) < 10:
                    sample_images.append(p)
                if ext in (".xml", ".txt", ".json", ".yaml") and ext not in sample_annots:
                    sample_annots[ext] = p

        print(f"  Extension counts: {dict(sorted(ext_counts.items()))}")
        print("  Directory sample counts (depth<=2):")
        for k in sorted(subdir_counts)[:25]:
            print(f"    {k}: {subdir_counts[k]} direct files")
        if len(subdir_counts) > 25:
            print(f"    ... ({len(subdir_counts)} total dirs at depth<=2)")

        dims = []
        for img_p in sample_images:
            wh = _image_dimensions(img_p)
            if wh:
                dims.append((img_p.relative_to(ds_dir).as_posix(), wh))
        print(f"  Sample image resolutions: {dims[:6]}")

        for ext, ann_p in sorted(sample_annots.items()):
            print(f"  Sample annotation ({ext}) -> {ann_p.relative_to(ds_dir)}:")
            try:
                snippet = ann_p.read_text(encoding="utf-8", errors="replace")[:500]
                for line in snippet.splitlines()[:15]:
                    print(f"    | {line}")
            except OSError as exc:
                print(f"    [read error: {exc}]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and inspect Counter-UAS raw datasets on LCAA.")
    parser.add_argument(
        "--dataset",
        choices=["all", "dut", "mendeley", "det_fly", "anti_uav", "inspect"],
        default="all",
        help="Which dataset stage to run.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DEFAULT_RAW_DIR,
        help="Destination raw data directory on LCAA.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Parallel worker count for Det-Fly SharePoint download.",
    )
    parser.add_argument(
        "--keep-archives",
        action="store_true",
        help="Keep .zip archives after extraction.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    raw_dir: Path = args.raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset in ("all", "dut"):
        download_dut(raw_dir, keep_archives=args.keep_archives)
    if args.dataset in ("all", "mendeley"):
        download_mendeley(raw_dir, keep_archives=args.keep_archives)
    if args.dataset in ("all", "anti_uav"):
        download_anti_uav(raw_dir, keep_archives=args.keep_archives)
    if args.dataset in ("all", "det_fly"):
        download_det_fly(raw_dir, workers=args.workers)
    if args.dataset in ("all", "inspect"):
        inspect_raw_datasets(raw_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
