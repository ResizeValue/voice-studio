"""Packs: the downloadable parts of Voice Studio, discovered from <data_root>/packs/<id>/pack.json.

Two kinds, so one copy of a model works with every runtime that can run it:

  runtime   a relocatable Python with PyTorch and the engine libraries (tools/build_runtime.py)
            {"kind": "runtime", "id", "name", "family": "torch-cpu" | "torch-rocm", "device", "batch_size",
             "python": "python/python.exe", "provides": [...]}
  model     weights + licence (tools/build_model_pack.py)
            {"kind": "model", "id", "name", "engine": "qwen" | "whisper", "role": "clone" | "design" | "asr",
             "runtimes": [families], "weights": "weights", "license", "languages"}

An ENGINE is what the UI offers: an engine family with its model(s) on one installed runtime,
e.g. "Qwen3-TTS 1.7B on the AMD GPU". Engines are rebuilt on every scan.
"""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

from .settings import RESOURCES

FAMILY_ORDER = {"torch-rocm": 0, "torch-cuda": 0, "torch-cpu": 1}
SHORT = {"torch-rocm": "AMD GPU", "torch-cuda": "NVIDIA GPU", "torch-cpu": "CPU"}


def _size(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def scan(packs_dir: Path) -> list:
    packs = []
    packs_dir.mkdir(parents=True, exist_ok=True)
    for manifest_path in sorted(packs_dir.glob("*/pack.json")):
        folder = manifest_path.parent
        try:
            pack = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            packs.append({"id": folder.name, "kind": "broken", "name": folder.name, "path": str(folder),
                          "ok": False, "problem": f"pack.json: {error}"})
            continue
        pack["path"] = str(folder)
        if pack.get("kind") == "runtime":
            python = folder / pack.get("python", "python/python.exe")
            pack["python_path"] = str(python)
            pack["ok"] = python.exists()
            pack["problem"] = None if pack["ok"] else f"missing {python.name}"
        elif pack.get("kind") == "model":
            weights = folder / pack.get("weights", "weights")
            pack["weights_path"] = str(weights)
            pack["ok"] = weights.is_dir() and any(weights.iterdir())
            pack["problem"] = None if pack["ok"] else "weights folder missing or empty"
        else:
            pack["ok"], pack["problem"] = False, f"unknown kind {pack.get('kind')!r}"
        packs.append(pack)
    return packs


def engines(packs: list, cache_dir: Path) -> dict:
    """engine id -> worker spec + what it can do. ASR is the special id 'asr'."""
    runtimes = sorted([p for p in packs if p.get("kind") == "runtime" and p["ok"]],
                      key=lambda r: FAMILY_ORDER.get(r.get("family"), 9))
    models = [p for p in packs if p.get("kind") == "model" and p["ok"]]
    found: dict = {}
    base = next((m for m in models if m.get("engine") == "qwen" and m.get("role") == "clone"), None)
    design = next((m for m in models if m.get("engine") == "qwen" and m.get("role") == "design"), None)
    if base or design:
        for runtime in runtimes:
            family = runtime.get("family")
            usable = [m for m in (base, design) if m and family in m.get("runtimes", [])]
            if not usable or "qwen_tts" not in runtime.get("provides", []):
                continue
            args = ["--device", runtime.get("device", "cpu"), "--hf-home", str(cache_dir / "hf")]
            if base and base in usable:
                args += ["--base", base["weights_path"]]
            if design and design in usable:
                args += ["--design", design["weights_path"]]
            found[f"qwen@{runtime['id']}"] = {
                "label": f"Qwen3-TTS 1.7B · {SHORT.get(family, runtime.get('name'))}",
                "engine": "qwen", "runtime": runtime["id"], "python": runtime["python_path"],
                "worker": str(RESOURCES / "workers" / "qwen_worker.py"), "args": args,
                "batch_size": runtime.get("batch_size", 4), "can_clone": base in usable,
                "can_design": design in usable, "license": (base or design).get("license"),
                "languages": (base or design).get("languages")}
    whisper = next((m for m in models if m.get("engine") == "whisper"), None)
    if whisper:
        # faster-whisper runs on the CPU in every runtime; prefer the small CPU one to keep VRAM free
        runtime = next((r for r in sorted(runtimes, key=lambda r: r.get("family") != "torch-cpu")
                        if "faster_whisper" in r.get("provides", [])), None)
        if runtime:
            found["asr"] = {"label": whisper.get("name"), "engine": "whisper", "runtime": runtime["id"],
                            "python": runtime["python_path"], "worker": str(RESOURCES / "workers" / "asr_worker.py"),
                            "args": ["--model-dir", whisper["weights_path"], "--device", "cpu"]}
    return found


def missing(packs: list, found: dict) -> list:
    """Plain hints for the UI: what to download to get a working setup."""
    hints = []
    kinds = {(p.get("kind"), p.get("engine"), p.get("role")) for p in packs if p.get("ok")}
    if not any(p.get("kind") == "runtime" and p.get("ok") for p in packs):
        hints.append("no_runtime")
    if ("model", "qwen", "clone") not in kinds:
        hints.append("no_qwen_base")
    if ("model", "qwen", "design") not in kinds:
        hints.append("no_qwen_design")
    if ("model", "whisper", "asr") not in kinds:
        hints.append("no_whisper")
    if any(p.get("kind") == "model" for p in packs) and not found:
        hints.append("no_compatible_runtime")
    return hints


def install_zip(zip_path: Path, packs_dir: Path, report=lambda text: None) -> dict:
    """Unpack a pack zip (one top folder holding pack.json, or pack.json at the root) into packs/<id>."""
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        manifests = [n for n in names if n.endswith("pack.json") and n.count("/") <= 1]
        if not manifests:
            raise ValueError("not a Voice Studio pack: no pack.json at the top of the zip")
        prefix = manifests[0][: -len("pack.json")]
        manifest = json.loads(archive.read(manifests[0]).decode("utf-8"))
        pack_id = manifest.get("id") or Path(zip_path).stem
        target = packs_dir / pack_id
        staging = packs_dir / f".installing-{pack_id}"
        shutil.rmtree(staging, ignore_errors=True)
        members = [i for i in archive.infolist() if i.filename.startswith(prefix) and not i.is_dir()]
        total = sum(i.file_size for i in members) or 1
        done = 0
        for info in members:
            relative = info.filename[len(prefix):]
            if not relative or ".." in Path(relative).parts:
                continue
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, open(destination, "wb") as sink:
                shutil.copyfileobj(source, sink, 1 << 20)
            done += info.file_size
            report(f"{done * 100 // total}%")
    if target.exists():
        shutil.rmtree(target)
    staging.rename(target)
    return {"id": pack_id, "path": str(target), "name": manifest.get("name")}


def remove(packs_dir: Path, pack_id: str) -> None:
    target = packs_dir / pack_id
    if target.is_dir() and target.parent == packs_dir:
        shutil.rmtree(target)


def folder_size(path: str) -> int:
    return _size(Path(path))
