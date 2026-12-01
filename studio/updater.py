"""Self-update: find a newer GitHub release, download its installer, run it silently, start again.

Only an INSTALLED copy updates itself (the folder holds Inno Setup's unins000.exe); a portable copy
or a source checkout is told where the release page is. The installer is checked against the SHA-256
GitHub publishes for every release asset ("digest"), when present.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .download import CHUNK, _request
from .settings import FROZEN, LOGS, VERSION

REPO = "ResizeValue/voice-studio"
LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
UPDATES = LOGS.parent / "updates"


def _version(text: str) -> tuple:
    parts = []
    for piece in str(text).lstrip("vV").split("."):
        digits = "".join(c for c in piece if c.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def app_folder() -> Path:
    return Path(sys.executable).resolve().parent


def can_self_update() -> bool:
    return FROZEN and (app_folder() / "unins000.exe").exists()


def check(current: str = VERSION) -> dict:
    with _request(LATEST, {"Accept": "application/vnd.github+json"}) as response:
        release = json.loads(response.read().decode("utf-8"))
    tag = release.get("tag_name", "")
    setup = next((a for a in release.get("assets", []) if a["name"].endswith("-Setup.exe")), None)
    digest = (setup or {}).get("digest") or ""
    return {"current": current, "latest": tag.lstrip("vV"), "newer": _version(tag) > _version(current),
            "page": release.get("html_url"), "notes": (release.get("body") or "")[:4000],
            "setup_url": setup and setup["browser_download_url"], "setup_name": setup and setup["name"],
            "size_bytes": setup and setup["size"],
            "sha256": digest.split(":", 1)[1] if digest.startswith("sha256:") else None,
            "self_update": can_self_update(), "checked": time.strftime("%Y-%m-%d %H:%M")}


def download_setup(info: dict, job) -> str:
    """Download (resuming) the installer of `info` into %LOCALAPPDATA%/VoiceStudio/updates."""
    UPDATES.mkdir(parents=True, exist_ok=True)
    target = UPDATES / info["setup_name"]
    if target.exists() and target.stat().st_size == info["size_bytes"] and _matches(target, info.get("sha256")):
        return str(target)
    part = target.with_suffix(".part")
    have = part.stat().st_size if part.exists() else 0
    if have > info["size_bytes"]:
        part.unlink()
        have = 0
    with _request(info["setup_url"], {"Range": f"bytes={have}-"} if have else None) as response:
        if have and response.status != 206:
            part.unlink()
            have = 0
        with open(part, "ab") as sink:
            while True:
                job.check()
                block = response.read(CHUNK)
                if not block:
                    break
                sink.write(block)
                have += len(block)
                job.report(f"{have * 100 // max(info['size_bytes'], 1)}%")
    if part.stat().st_size != info["size_bytes"]:
        raise OSError("the update download stopped early; it resumes on the next try")
    if not _matches(part, info.get("sha256")):
        part.unlink()
        raise OSError("the update failed its checksum and was deleted")
    part.replace(target)
    for old in UPDATES.glob("VoiceStudio-*-Setup.exe"):  # keep only the newest installer
        if old != target:
            old.unlink(missing_ok=True)
    return str(target)


def _matches(path: Path, sha256: str | None) -> bool:
    if not sha256:
        return True  # an older release without a published digest: the size check stands alone
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(CHUNK * 4), b""):
            digest.update(block)
    return digest.hexdigest() == sha256


def run_installer(setup: str, relaunch: bool, setup_version: str | None = None) -> None:
    """Start the silent installer as its own process; the caller exits right after.

    No shell in between: a detached cmd.exe hung on `timeout` (it needs a console) in 0.3.1. Inno Setup
    closes the old exe if it is still running (/CLOSEAPPLICATIONS) and, given /RELAUNCH, starts the new
    version itself ([Run] in build/installer.iss). Never installs a version older than this one.
    """
    if setup_version and _version(setup_version) < _version(VERSION):
        raise ValueError(f"refusing to install {setup_version} over {VERSION}")
    arguments = [setup, "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", "/CURRENTUSER", "/CLOSEAPPLICATIONS"]
    if relaunch:
        arguments.append("/RELAUNCH")
    detached = 0x00000008 | 0x00000200  # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP: outlives this process
    subprocess.Popen(arguments, creationflags=detached, close_fds=True, cwd=str(UPDATES))
