"""Where things live, for a source checkout and for the installed (PyInstaller) app alike.

  resources   ui/ and workers/ shipped with the app (sys._MEIPASS when frozen, else the checkout)
  settings    %APPDATA%/VoiceStudio/settings.json (data_root, ui_language, default_engine, packs_url)
  data_root   default Documents/Voice Studio: library/ (voices, takes), packs/ (runtimes, models), cache/
  logs        %LOCALAPPDATA%/VoiceStudio/logs
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)
RESOURCES = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
APPDATA = Path(os.environ.get("APPDATA", Path.home())) / "VoiceStudio"
LOGS = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "VoiceStudio" / "logs"
SETTINGS_FILE = APPDATA / "settings.json"
VERSION = "0.6.0"
# Where the model packs can be downloaded (a public folder of zips); shown by "Download packs".
DEFAULT_PACKS_URL = "https://github.com/ResizeValue/voice-studio#model-packs"


def _documents() -> Path:
    try:  # the real Documents folder, even when it was moved to another drive
        import ctypes
        from ctypes import wintypes
        buffer = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
        ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buffer)  # CSIDL_PERSONAL
        if buffer.value:
            return Path(buffer.value)
    except Exception:
        pass
    return Path.home() / "Documents"


# The pack catalog the app reads on the Models tab; ui/../catalog.json shipped with the app is the fallback.
DEFAULT_CATALOG_URL = "https://raw.githubusercontent.com/ResizeValue/voice-studio/main/catalog.json"

DEFAULTS = {"data_root": str(_documents() / "Voice Studio"), "ui_language": "en", "default_engine": None,
            "packs_url": DEFAULT_PACKS_URL, "catalog_url": DEFAULT_CATALOG_URL, "auto_update": True}


def load() -> dict:
    settings = dict(DEFAULTS)
    if SETTINGS_FILE.exists():
        try:
            settings.update(json.loads(SETTINGS_FILE.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            pass
    return settings


def save(changes: dict) -> dict:
    current = {}
    if SETTINGS_FILE.exists():
        try:
            current = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            current = {}
    current.update(changes)
    APPDATA.mkdir(parents=True, exist_ok=True)
    temporary = SETTINGS_FILE.with_suffix(".writing")
    temporary.write_bytes((json.dumps(current, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    temporary.replace(SETTINGS_FILE)
    return load()


def data_paths(settings: dict) -> dict:
    root = Path(settings["data_root"])
    return {"root": root, "library": root / "library", "packs": root / "packs", "cache": root / "cache"}
