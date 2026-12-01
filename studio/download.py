"""The pack catalog and downloads: fetch catalog.json, download a pack zip, verify, install.

catalog.json (in the GitHub repo, fetched from settings.catalog_url; the copy shipped with the app is the
offline fallback):
  {"format": 1, "packs": [{"id", "name", "kind", "version", "file", "size_bytes", "unpacked_bytes",
                            "sha256", "urls": [...], "description": {"en": ..., "uk": ...},
                            "recommended": "amd-rdna4" | "nvidia" | "any" | null, "optional": bool}]}

A download goes to <packs>/.downloads/<file>.part, resumes with an HTTP Range request after an
interruption, is checked against sha256, unpacked through packs.install_zip and then deleted.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from . import packs
from .settings import RESOURCES, VERSION

USER_AGENT = f"VoiceStudio/{VERSION} (+https://github.com/ResizeValue/voice-studio)"
CHUNK = 1 << 20


def _request(url: str, headers: dict | None = None):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT, **(headers or {})}),
                                  timeout=30)


def load_catalog(url: str | None) -> dict:
    """The online catalog, or the one shipped with the app when offline. Adds 'source'."""
    if url:
        try:
            with _request(url) as response:
                catalog = json.loads(response.read().decode("utf-8"))
                catalog["source"] = "online"
                return catalog
        except Exception as error:  # offline, blocked, moved: fall back, say why
            fallback_reason = f"{type(error).__name__}: {error}"
    else:
        fallback_reason = "no catalog URL"
    catalog = json.loads((RESOURCES / "catalog.json").read_text(encoding="utf-8"))
    catalog["source"] = "bundled"
    catalog["offline_reason"] = fallback_reason
    return catalog


def gpu_names() -> list:
    """Display adapters as Windows names them (no torch needed)."""
    if sys.platform != "win32":
        return []
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_VideoController).Name"], capture_output=True, text=True,
                             timeout=15, creationflags=subprocess.CREATE_NO_WINDOW).stdout
        return [line.strip() for line in out.splitlines() if line.strip()]
    except Exception:
        return []


NVIDIA_TURING_OR_LATER = ("RTX", "GTX 16")  # GeForce RTX 20-50, GTX 16xx, RTX A-series / Ada workstation cards


def hardware_profile(names: list) -> str:
    """Which GPU runtime suits this PC. AMD's Windows ROCm wheels (7.2.1) target RDNA4; the CUDA 12.8 wheels
    start at Turing, so a GTX 10xx or older card, like any other GPU, gets the CPU runtime."""
    if any("Radeon RX 9" in n for n in names):
        return "amd-rdna4"
    if any("NVIDIA" in n.upper() and any(tag in n.upper() for tag in NVIDIA_TURING_OR_LATER) for n in names):
        return "nvidia"
    return "any"


def _version(value) -> tuple:
    return tuple(int(p) if p.isdigit() else 0 for p in str(value or "0").split("."))


def merge(catalog: dict, installed: list, profile: str) -> list:
    """Catalog entries with their local state: installed / update / available, and recommended."""
    local = {p["id"]: p for p in installed if p.get("ok")}
    items = []
    for entry in catalog.get("packs", []):
        mine = local.get(entry["id"])
        state = "available" if not mine else (
            "update" if _version(mine.get("version")) < _version(entry.get("version")) else "installed")
        wanted = entry.get("recommended")
        recommended = bool(wanted) and (wanted == "any" or wanted == profile)
        if entry["id"] == "runtime-torch-cpu" and profile in ("amd-rdna4", "nvidia"):
            recommended = False  # the GPU runtime replaces it there
        items.append({**entry, "state": state, "recommended": recommended,
                      "installed_version": mine.get("version") if mine else None})
    return items


def free_bytes(folder: Path) -> int:
    folder.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(folder).free


def _segments(entry: dict) -> list:
    """Byte ranges of the assembled zip: [(start, end, urls)]. A pack bigger than a host's file limit
    (GitHub release assets: 2 GiB) is published as numbered parts, appended into one file here."""
    parts = entry.get("parts") or [{"size_bytes": entry["size_bytes"], "urls": entry["urls"]}]
    segments, offset = [], 0
    for item in parts:
        segments.append((offset, offset + int(item["size_bytes"]), item["urls"]))
        offset += int(item["size_bytes"])
    if offset != int(entry["size_bytes"]):
        raise ValueError(f"catalog entry {entry['id']}: parts add up to {offset}, not {entry['size_bytes']}")
    return segments


def fetch_pack(entry: dict, packs_dir: Path, job) -> dict:
    """Download (resuming), verify and install one catalog entry. job: .report(text), .check()."""
    downloads = packs_dir / ".downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    part = downloads / (entry["file"] + ".part")
    total = int(entry["size_bytes"])
    segments = _segments(entry)
    need = total + int(entry.get("unpacked_bytes") or total) - (part.stat().st_size if part.exists() else 0)
    if free_bytes(packs_dir) < need + (1 << 30):
        raise OSError(f"not enough disk space: {need / 1e9:.1f} GB needed in {packs_dir}")
    digest = hashlib.sha256()
    if part.exists():  # resume: the bytes already on disk join the hash first
        if part.stat().st_size > total:
            part.unlink()
        else:
            with open(part, "rb") as stream:
                for block in iter(lambda: stream.read(CHUNK * 4), b""):
                    digest.update(block)
    have = part.stat().st_size if part.exists() else 0
    started, base, last = time.monotonic(), have, 0.0
    for seg_start, seg_end, urls in segments:
        if have >= seg_end:
            continue
        errors = []
        for url in urls:  # mirrors of this segment, in order
            offset = have - seg_start  # bytes of THIS segment already on disk
            try:
                with _request(url, {"Range": f"bytes={offset}-"} if offset else None) as response:
                    if offset and response.status != 206:
                        raise OSError("the server ignored the Range request")
                    with open(part, "ab") as sink:
                        while have < seg_end:
                            job.check()
                            block = response.read(min(CHUNK, seg_end - have))
                            if not block:
                                break
                            sink.write(block)
                            digest.update(block)
                            have += len(block)
                            now = time.monotonic()
                            if now - last > 0.5:
                                speed = (have - base) / max(now - started, 1e-3)
                                left = (total - have) / max(speed, 1)
                                job.report(f"{entry['id']}: {have * 100 // total}% · {have / 1e9:.2f}/{total / 1e9:.2f}"
                                           f" GB · {speed / 1e6:.1f} MB/s · {int(left // 60)}:{int(left % 60):02d}")
                                last = now
                if have == seg_end:
                    break
                errors.append(f"{url}: stopped at {have - seg_start} of {seg_end - seg_start} bytes")
            except Exception as error:
                if type(error).__name__ == "Cancelled":
                    raise
                errors.append(f"{url}: {type(error).__name__}: {error}")
        if have != seg_end:
            raise OSError("download failed; it resumes on the next try. " + " | ".join(errors[-2:]))
    if have != total:
        raise OSError(f"download incomplete: {have} of {total} bytes")
    if digest.hexdigest() != entry["sha256"]:
        part.unlink()
        raise OSError("checksum mismatch: the download was corrupted and has been deleted; try again")
    job.report(f"{entry['id']}: installing")
    result = packs.install_zip(part, packs_dir, lambda p: job.report(f"{entry['id']}: installing {p}"))
    part.unlink()
    return result
