"""Packs: the downloadable parts of Voice Studio, discovered from <data_root>/packs/<id>/pack.json.

Three kinds, so one copy of a model works with every runtime that can run it:

  runtime   a relocatable Python with PyTorch and the engine libraries (tools/build_runtime.py)
            {"kind": "runtime", "id", "name", "family": "torch-cpu" | "torch-rocm" | "torch-cuda", "device", "batch_size",
             "python": "python/python.exe", "provides": [...]}
  libs      extra Python packages for one engine, put in front of a runtime's own (sys.path[0]); they
            reuse its torch, so an engine with other pins costs megabytes, not a second runtime
            {"kind": "libs", "id", "engine", "site": "site", "runtimes": [families]}
  model     weights + licence (tools/build_model_pack.py, tools/build_kokoro_packs.py, ...)
            {"kind": "model", "id", "name", "engine": "qwen" | "kokoro" | "chatterbox" | "whisper" | "deepfilter" | "resemble",
             "role": "clone" | "design" | "speak" | "asr" | "enhance" | "restore", "runtimes": [families], "weights": "weights",
             "requires_libs": <libs id>, "license", "languages", "params", "voices"}

Roles: "clone" speaks with a library voice (a reference recording), "design" makes a voice from a
description, "speak" uses the model's own built-in voices (the pack lists them), "asr" is Whisper,
"enhance" removes noise from a recording (DeepFilterNet; the special engine id "enhance", like "asr"),
"restore" is AI speech restoration (Resemble Enhance; the special engine id "restore", on the GPU when there is one).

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
# Qwen's sampling knobs, in the same shape a model pack declares its own "params"
QWEN_PARAMS = [
    {"key": "temperature", "label": {"en": "Temperature", "uk": "Температура"}, "default": 0.8, "min": 0.1, "max": 1.5, "step": 0.05},
    {"key": "top_p", "label": {"en": "Top-p"}, "default": 0.98, "min": 0.1, "max": 1.0, "step": 0.01},
    {"key": "top_k", "label": {"en": "Top-k"}, "default": 50, "min": 1, "max": 200, "step": 1},
    {"key": "max_new_tokens", "label": {"en": "Max tokens", "uk": "Макс. токенів"}, "default": 400, "min": 50, "max": 2000, "step": 10},
]
# engines whose worker is generic: workers/<engine>_worker.py --site <libs> --device <d> --weights <model>...
GENERIC_ENGINES = {"kokoro": "Kokoro 82M", "chatterbox": "Chatterbox"}
# "accent-free" cloning: the params that make an engine copy a reference's timbre but not its pronunciation.
# Qwen: the speaker embedding only (x-vector), no in-context continuation of the reference audio. Chatterbox:
# cfg_weight 0, its own advice against a reference's accent leaking into another language.
ACCENT_FREE = {"qwen": {"x_vector_only": True}, "chatterbox": {"cfg_weight": 0.0}}
SHORT = {"torch-rocm": "AMD GPU", "torch-cuda": "NVIDIA GPU", "torch-cpu": "CPU"}


def runs_on(pack: dict, family: str) -> bool:
    """Whether a model or libs pack runs on a runtime family. A pack proven on ROCm also runs on CUDA: ROCm's torch
    is the same "cuda" API, same version and Python, and no pack holds GPU code of its own. The packs-2026.12.1
    packs predate the CUDA runtime and list only torch-rocm / torch-cpu."""
    families = pack.get("runtimes") or [family]
    return family in families or (family == "torch-cuda" and "torch-rocm" in families)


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
        elif pack.get("kind") == "libs":
            site = folder / pack.get("site", "site")
            pack["site_path"] = str(site)
            pack["ok"] = site.is_dir() and any(site.iterdir())
            pack["problem"] = None if pack["ok"] else "site folder missing or empty"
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
            usable = [m for m in (base, design) if m and runs_on(m, family)]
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
                "can_design": design in usable, "can_speak": False, "license": (base or design).get("license"),
                "accent_free": ACCENT_FREE["qwen"] if base in usable else None,
                "languages": [{"code": n, "name": n} for n in (base or design).get("languages", [])],
                "params": QWEN_PARAMS, "voices": []}
    libs = {p.get("engine"): p for p in packs if p.get("kind") == "libs" and p["ok"]}
    for name, title in GENERIC_ENGINES.items():
        own = [m for m in models if m.get("engine") == name]
        extra = libs.get(name)
        if not own or not extra:
            continue
        for runtime in runtimes:
            family = runtime.get("family")
            usable = [m for m in own if runs_on(m, family)]
            if not usable or not runs_on(extra, family):
                continue
            args = ["--site", extra["site_path"], "--device", runtime.get("device", "cpu")]
            for model in usable:
                args += ["--weights", model["weights_path"]]
            languages, seen = [], set()
            for model in usable:
                for lang in model.get("languages", []):
                    item = lang if isinstance(lang, dict) else {"code": lang, "name": lang}
                    if item["code"] not in seen:
                        seen.add(item["code"])
                        languages.append(item)
            found[f"{name}@{runtime['id']}"] = {
                "label": f"{title} · {SHORT.get(family, runtime.get('name'))}", "engine": name,
                "runtime": runtime["id"], "python": runtime["python_path"],
                "worker": str(RESOURCES / "workers" / f"{name}_worker.py"), "args": args,
                "batch_size": runtime.get("batch_size", 4),
                "can_clone": any(m.get("role") == "clone" for m in usable), "can_design": False,
                "can_speak": any(m.get("role") == "speak" for m in usable),
                "accent_free": ACCENT_FREE.get(name) if any(m.get("role") == "clone" for m in usable) else None,
                "license": usable[0].get("license"), "languages": languages,
                "params": usable[0].get("params", []), "voices": [v for m in usable for v in m.get("voices", [])]}
    whisper = next((m for m in models if m.get("engine") == "whisper"), None)
    if whisper:
        # faster-whisper runs on the CPU in every runtime; prefer the small CPU one to keep VRAM free
        runtime = next((r for r in sorted(runtimes, key=lambda r: r.get("family") != "torch-cpu")
                        if "faster_whisper" in r.get("provides", [])), None)
        if runtime:
            found["asr"] = {"label": whisper.get("name"), "engine": "whisper", "runtime": runtime["id"],
                            "python": runtime["python_path"], "worker": str(RESOURCES / "workers" / "asr_worker.py"),
                            "args": ["--model-dir", whisper["weights_path"], "--device", "cpu"]}
    cleaner = next((m for m in models if m.get("engine") == "deepfilter" and m.get("role") == "enhance"), None)
    cleaner_libs = libs.get("deepfilter")
    if cleaner and cleaner_libs:
        # tiny model: the CPU, in whichever runtime is there (CPU runtime first, keeping the GPU free)
        runtime = next((r for r in sorted(runtimes, key=lambda r: r.get("family") != "torch-cpu")
                        if runs_on(cleaner, r.get("family")) and runs_on(cleaner_libs, r.get("family"))), None)
        if runtime:
            found["enhance"] = {"label": cleaner.get("name"), "engine": "deepfilter", "runtime": runtime["id"],
                                "python": runtime["python_path"],
                                "worker": str(RESOURCES / "workers" / "enhance_worker.py"),
                                "args": ["--site", cleaner_libs["site_path"], "--weights", cleaner["weights_path"],
                                         "--device", "cpu"]}
    restorer = next((m for m in models if m.get("engine") == "resemble" and m.get("role") == "restore"), None)
    restorer_libs = libs.get("resemble")
    if restorer and restorer_libs:
        # 356 M parameters, ~1 s per second of audio on an RX 9070 and ~2.6 on a CPU: the GPU runtime first
        # (runtimes are sorted GPU first), the CPU runtime otherwise (docs/restore.md)
        runtime = next((r for r in runtimes
                        if runs_on(restorer, r.get("family")) and runs_on(restorer_libs, r.get("family"))), None)
        if runtime:
            found["restore"] = {"label": restorer.get("name"), "engine": "resemble", "runtime": runtime["id"],
                                "python": runtime["python_path"],
                                "worker": str(RESOURCES / "workers" / "restore_worker.py"),
                                "args": ["--site", restorer_libs["site_path"], "--weights", restorer["weights_path"],
                                         "--device", runtime.get("device", "cpu")]}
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
    for engine in GENERIC_ENGINES:  # a model without its libraries (or the other way round) does nothing
        has_model = any(k[0] == "model" and k[1] == engine for k in kinds)
        has_libs = any(p.get("kind") == "libs" and p.get("engine") == engine and p.get("ok") for p in packs)
        if has_model != has_libs:
            hints.append(f"half_{engine}")
    if ("model", "whisper", "asr") not in kinds:
        hints.append("no_whisper")
    has_cleaner = ("model", "deepfilter", "enhance") in kinds
    if has_cleaner != any(p.get("kind") == "libs" and p.get("engine") == "deepfilter" and p.get("ok") for p in packs):
        hints.append("half_deepfilter")
    has_restorer = ("model", "resemble", "restore") in kinds
    if has_restorer != any(p.get("kind") == "libs" and p.get("engine") == "resemble" and p.get("ok") for p in packs):
        hints.append("half_resemble")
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
