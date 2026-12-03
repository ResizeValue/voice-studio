"""Build the two noise-removal ("studio clean-up") packs: the DeepFilterNet3 model and its LIBS overlay.

    python tools/build_enhance_packs.py                    # both, into packs/
    python tools/build_enhance_packs.py model --packs-dir <folder>
    python tools/build_enhance_packs.py libs  --runtime packs/runtime-torch-cpu --runtime packs/runtime-torch-rocm

deepfilternet3 (kind "model", engine "deepfilter", role "enhance")
    weights/  config.ini + checkpoints/model_120.ckpt.best: the final DeepFilterNet3 model, from
              models/DeepFilterNet3.zip of github.com/Rikorose/DeepFilterNet at the pinned COMMIT, checked against
              its SHA-256; LICENSE-MIT.txt + LICENSE-APACHE.txt (code and weights are dual MIT / Apache-2.0),
              NOTICE.txt, pack.json.

libs-enhance (kind "libs", engine "deepfilter")
    site/     a `pip --target` folder with ONLY what DeepFilterNet adds to a runtime pack: the unmodified
              `deepfilternet` 0.5.6 Python package (the model code) and loguru. Installed with --no-deps at exact
              pins: torch, numpy, scipy, soundfile and soxr come from the runtime. DeepFilterNet's Rust extension
              `deepfilterlib` is NOT installed (no CPython 3.12 wheel, numpy 1.x ABI): its STFT / ERB / feature
              normalisation are reproduced in workers/deepfilter_dsp.py, which the worker registers as `libdf`
              (docs/enhance.md). Nothing in LOCK may also be in a runtime: the build fails if it is.

The overlay is checked by importing the model code with every given runtime's Python and building DfNet. Needs uv
on PATH; the uv cache goes to a temp folder on C: and is deleted at the end unless --keep-cache.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "2026.12.1"
REPO = "Rikorose/DeepFilterNet"
COMMIT = "82b0c7ad33fc756284104053817d1e855d8d8386"  # 2023-05-23 "models: Fix zip structure", the final DFN3
MODEL_ZIP = ("models/DeepFilterNet3.zip", "49c52edc8947ae1f9bf50d81530beaf3a2c3245aeaf34b6f31ff535cd22284d2")
LICENSES = {  # repo file -> (pack file, SHA-256)
    "LICENSE-MIT": ("LICENSE-MIT.txt", "24e6bb09c928af8d8e56268082f87413247ce36b39dd5d33add2f9893968065e"),
    "LICENSE-APACHE": ("LICENSE-APACHE.txt", "1eaee808c5fb6b4e895ba30425285a5cdc5dd25bba2cd230f264c2200c331aec"),
}
MODEL_FILES = ["DeepFilterNet3/config.ini", "DeepFilterNet3/checkpoints/model_120.ckpt.best"]

# The overlay, exactly. deepfilternet's other requirements are left out on purpose: deepfilterlib (replaced by
# workers/deepfilter_dsp.py), appdirs and requests (only its model downloader, never called), packaging and sympy
# (unused at inference), numpy (from the runtime; its <2.0 pin is metadata only, inference runs on numpy 2.5).
# loguru's Windows dependencies: colorama is in every runtime, win32-setctime is not.
LOCK = ["deepfilternet==0.5.6", "loguru==0.8.0", "win32-setctime==1.2.1"]
LIBS_LICENSE = "deepfilternet: MIT (the repository: MIT or Apache-2.0); loguru: MIT; win32-setctime: MIT"
THIRD_PARTY = """libs-enhance: third-party components
====================================

site/ is a plain folder of unmodified Python distributions; each keeps its licence in site/<name>.dist-info.

- DeepFilterNet 0.5.6 (site/df), by Hendrik Schroeter. PyPI metadata: MIT. The repository,
  https://github.com/Rikorose/DeepFilterNet, dual-licenses all code and model weights under MIT or Apache-2.0
  at your option. Source: https://pypi.org/project/deepfilternet/0.5.6/
- loguru 0.8.0 (site/loguru), MIT. Source: https://pypi.org/project/loguru/0.8.0/
- win32-setctime 1.2.1 (site/win32_setctime), MIT. Source: https://pypi.org/project/win32-setctime/1.2.1/

No GPL or LGPL component is included. DeepFilterNet's Rust signal-processing library (DeepFilterLib, MIT /
Apache-2.0) is not shipped: Voice Studio's workers/deepfilter_dsp.py is a numpy re-implementation of the parts
inference needs, written from its source (libDF/src/lib.rs, libDF/src/transforms.rs, version 0.5.6).
"""
NOTICE = """DeepFilterNet3 (https://github.com/Rikorose/DeepFilterNet), commit {commit}
models/DeepFilterNet3.zip: config.ini and checkpoints/model_120.ckpt.best (epoch 120, the published final model).

Copyright (c) 2021 Hendrik Schroeter. All code and model weights of the DeepFilterNet repository are dual-licensed
under the MIT License (LICENSE-MIT.txt) or the Apache License 2.0 (LICENSE-APACHE.txt), at your option.

Paper: H. Schroeter, T. Rosenkranz, A. N. Escalante-B., A. Maier, "DeepFilterNet: Perceptually Motivated
Real-Time Speech Enhancement", INTERSPEECH 2023.
"""
UA = {"User-Agent": "voice-studio-pack-builder"}


def run(*command, env=None, capture=False):
    print("+", " ".join(map(str, command)), flush=True)
    result = subprocess.run(list(map(str, command)), check=True, env=env, capture_output=capture, text=capture)
    return result.stdout if capture else None


def _size(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def _write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".json.writing")
    temporary.write_bytes((json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    temporary.replace(path)


def _norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _download(path: str, sha256: str) -> bytes:
    url = f"https://github.com/{REPO}/raw/{COMMIT}/{path}"
    print(f"  {url}", flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise RuntimeError(f"{url}: SHA-256 {digest}, expected {sha256}")
    return data


# ---------------------------------------------------------------- model pack

def build_model(packs_dir: Path) -> Path:
    out = packs_dir / "deepfilternet3"
    if out.exists():
        raise SystemExit(f"{out} exists; remove it first")
    staging = packs_dir / ".building-deepfilternet3"
    shutil.rmtree(staging, ignore_errors=True)
    weights = staging / "weights"
    archive = zipfile.ZipFile(io.BytesIO(_download(*MODEL_ZIP)))
    names = set(archive.namelist())
    for name in MODEL_FILES:
        if name not in names:
            raise RuntimeError(f"{MODEL_ZIP[0]} has no {name}")
        target = weights / name.split("/", 1)[1]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(name))
    for source, (name, sha256) in LICENSES.items():
        (staging / name).write_bytes(_download(source, sha256))
    (staging / "NOTICE.txt").write_bytes(NOTICE.format(commit=COMMIT).encode("utf-8"))
    manifest = {"format": 1, "kind": "model", "id": "deepfilternet3",
                "name": "DeepFilterNet3 (noise removal)", "engine": "deepfilter", "role": "enhance",
                "requires_libs": "libs-enhance", "runtimes": ["torch-cpu", "torch-rocm", "torch-cuda"],
                "license": "MIT OR Apache-2.0", "source": f"https://github.com/{REPO}", "revision": COMMIT,
                "weights": "weights", "sample_rate": 48000, "device": "cpu",
                "params": {"atten_lim_db": {"default": None, "min": 0, "max": 100},
                           "post_filter": {"default": False}},
                "version": VERSION, "size_bytes": 0}
    manifest["size_bytes"] = _size(staging)
    _write_json(staging / "pack.json", manifest)
    staging.rename(out)
    print(f"MODEL PACK READY {out} {manifest['size_bytes'] / 1e6:.1f} MB", flush=True)
    return out


# ---------------------------------------------------------------- libs overlay

def _runtime_python(runtime: Path) -> Path:
    python = runtime / "python" / "python.exe"
    if not python.is_file():
        raise SystemExit(f"runtime Python not found: {python}")
    return python


def _freeze(python: Path, env) -> dict:
    text = run("uv", "pip", "freeze", "--python", python, env=env, capture=True)
    found = {}
    for line in text.splitlines():
        line = line.strip().lstrip("﻿")
        name = re.split(r"\s*(?:==|@)\s*", line)[0]
        if name:
            found[_norm(name)] = line
    return found


# Import the model code the way the worker does (shims included) and build DfNet with the default config.
CHECK = r"""
import sys, types
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
import torch, numpy, deepfilter_dsp
sys.modules['libdf'] = deepfilter_dsp
stub = types.ModuleType('df.io'); sys.modules['df.io'] = stub
for name in ('load_audio', 'save_audio', 'resample', 'get_resample_params'): setattr(stub, name, None)
from loguru import logger; logger.remove()
from df.config import config
config.load(None, allow_defaults=True); config.set('DEVICE', 'cpu', str, 'train')
from df.model import ModelParams, init_model
import df
p = ModelParams()
model = init_model(deepfilter_dsp.DF(p.sr, p.fft_size, p.hop_size, p.nb_erb, p.min_nb_freqs))
assert torch.__file__.startswith(sys.base_prefix), torch.__file__
assert numpy.__file__.startswith(sys.base_prefix), numpy.__file__
assert df.__file__.startswith(sys.argv[1]), df.__file__
print('overlay ok', torch.__version__, numpy.__version__, 'deepfilternet', df.version,
      sum(t.numel() for t in model.parameters()), 'parameters')
"""


def build_libs(packs_dir: Path, runtimes: list, env) -> Path:
    out = packs_dir / "libs-enhance"
    if out.exists():
        raise SystemExit(f"{out} exists; remove it first")
    pythons = [_runtime_python(r) for r in runtimes]
    shared = {}
    for python in pythons:
        shared.update(_freeze(python, env))
    clash = [p for p in LOCK if _norm(p.split("==")[0]) in shared]
    if clash:
        raise SystemExit(f"these are already in a runtime and must not be in the overlay: {clash}")
    staging = packs_dir / ".building-libs-enhance"
    shutil.rmtree(staging, ignore_errors=True)
    site = staging / "site"
    run("uv", "pip", "install", "--python", pythons[0], "--target", site, "--no-deps", "--no-compile", *LOCK,
        env=env)
    shutil.rmtree(site / "bin", ignore_errors=True)  # console scripts point at the build interpreter
    shutil.rmtree(site / "Scripts", ignore_errors=True)
    names = sorted(p.name for p in site.glob("*.dist-info"))
    if len(names) != len(LOCK):
        raise RuntimeError(f"expected {len(LOCK)} distributions in site/, found {names}")
    run(pythons[0], "-I", "-W", "ignore", "-m", "compileall", "-q", "-j", "0", site, env=env)
    (staging / "requirements.lock.txt").write_text("\n".join(LOCK) + "\n", encoding="utf-8")
    for python in pythons:
        run(python, "-I", "-X", "utf8", "-c", CHECK, site, ROOT / "workers", env=env)
    (staging / "THIRD_PARTY.txt").write_bytes(THIRD_PARTY.encode("utf-8"))
    licence = next(iter(site.glob("deepfilternet-*.dist-info/LICENSE")), None)
    if licence is None:
        raise RuntimeError("deepfilternet's LICENSE is missing from its dist-info")
    size = _size(staging)
    manifest = {"format": 1, "kind": "libs", "id": "libs-enhance", "name": "Noise removal libraries",
                "version": VERSION, "engine": "deepfilter", "site": "site",
                "runtimes": ["torch-cpu", "torch-rocm", "torch-cuda"], "python": "cp312-win_amd64",
                "license": LIBS_LICENSE, "packages": len(names), "size_bytes": size}
    _write_json(staging / "pack.json", manifest)
    staging.rename(out)
    print(f"LIBS PACK READY {out} {size / 1e6:.1f} MB, {len(names)} distributions", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", nargs="?", default="both", choices=["both", "model", "libs"])
    parser.add_argument("--packs-dir", default=str(ROOT / "packs"))
    parser.add_argument("--runtime", action="append",
                        help="runtime pack folder(s) the overlay is checked against "
                             "(default: packs/runtime-torch-cpu and packs/runtime-torch-rocm when present)")
    parser.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "voicestudio-enhance-uvcache"))
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()
    packs_dir = Path(args.packs_dir).resolve()
    packs_dir.mkdir(parents=True, exist_ok=True)
    runtimes = [Path(r).resolve() for r in args.runtime] if args.runtime else \
        [p for p in (ROOT / "packs" / "runtime-torch-cpu", ROOT / "packs" / "runtime-torch-rocm") if p.is_dir()]
    env = {**os.environ, "UV_CACHE_DIR": args.cache, "UV_LINK_MODE": "copy", "PYTHONUTF8": "1"}
    try:
        if args.what in ("both", "libs"):
            if not runtimes:
                raise SystemExit("no runtime pack to build the overlay against; pass --runtime")
            build_libs(packs_dir, runtimes, env)
        if args.what in ("both", "model"):
            build_model(packs_dir)
    finally:
        if not args.keep_cache:
            shutil.rmtree(args.cache, ignore_errors=True)


if __name__ == "__main__":
    main()
