"""Build a RUNTIME pack: a relocatable Python 3.12 with PyTorch and the engines' libraries.

    python tools/build_runtime.py cpu  --out packs/runtime-torch-cpu
    python tools/build_runtime.py rocm --out packs/runtime-torch-rocm

A runtime pack is a folder (or a zip of it) that works wherever it is unpacked: it holds a
python-build-standalone interpreter (installed by uv, relocatable, unlike a venv) with the packages
installed straight into it, plus pack.json. Versions are the ones verified on 2026-12-01
(docs/gpu.md). Needs uv on PATH. The download cache goes to --cache (default: a temp folder on C:),
deleted at the end unless --keep-cache.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = "3.12"
COMMON = ["qwen-tts==0.1.1", "transformers==4.57.3", "accelerate==1.12.0",
          "faster-whisper==1.2.1", "ctranslate2==4.8.3", "soundfile==0.14.0", "numpy==2.5.4",
          # av 19 dropped av.open(metadata_errors=...), which faster-whisper 1.2.1 passes (2026-12-01)
          "av==16.1.0"]
ROCM = "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1"
KINDS = {
    "cpu": {
        "id": "runtime-torch-cpu", "name": "PyTorch 2.9.1 · CPU", "family": "torch-cpu", "device": "cpu",
        "batch_size": 4, "torch": ["torch==2.9.1+cpu", "torchaudio==2.9.1+cpu"],
        "index": ["--index-url", "https://download.pytorch.org/whl/cpu", "--extra-index-url", "https://pypi.org/simple",
                  "--index-strategy", "unsafe-best-match"],
        "pins": ["torch==2.9.1+cpu", "torchaudio==2.9.1+cpu"],
        "requires": "any x64 CPU",
    },
    "rocm": {
        "id": "runtime-torch-rocm", "name": "PyTorch 2.9.1 · AMD GPU (ROCm 7.2.1)", "family": "torch-rocm",
        "device": "cuda:0", "batch_size": 8,
        "torch": [f"{ROCM}/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl",
                  f"{ROCM}/rocm_sdk_devel-7.2.1-py3-none-win_amd64.whl",
                  f"{ROCM}/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl",
                  f"{ROCM}/rocm-7.2.1.tar.gz",
                  f"{ROCM}/torch-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl",
                  f"{ROCM}/torchaudio-2.9.1%2Brocm7.2.1-cp312-cp312-win_amd64.whl"],
        "index": [],
        "pins": ["torch==2.9.1+rocm7.2.1", "torchaudio==2.9.1+rocm7.2.1"],
        "requires": "AMD Radeon RX 9000 series (RDNA4, gfx1201) with Adrenalin 26.2.2 or newer; "
                    "see AMD's ROCm on Windows compatibility matrix for other cards",
    },
    # CUDA 12.8: the oldest toolkit with Blackwell (RTX 50); its wheels start at Turing (sm_75), so a GTX 10xx
    # stays on the CPU runtime (studio/download.py hardware_profile).
    "cuda": {
        "id": "runtime-torch-cuda", "name": "PyTorch 2.9.1 · NVIDIA GPU (CUDA 12.8)", "family": "torch-cuda",
        "device": "cuda:0", "batch_size": 8, "torch": ["torch==2.9.1+cu128", "torchaudio==2.9.1+cu128"],
        "index": ["--index-url", "https://download.pytorch.org/whl/cu128", "--extra-index-url", "https://pypi.org/simple",
                  "--index-strategy", "unsafe-best-match"],
        "pins": ["torch==2.9.1+cu128", "torchaudio==2.9.1+cu128"],
        "requires": "NVIDIA GeForce GTX 16 / RTX 20 series or newer (Turing and later) with driver 570 or newer",
    },
}


def run(*command, env=None):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), check=True, env=env)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "voicestudio-uvcache"))
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()
    spec = KINDS[args.kind]
    out = Path(args.out).resolve()
    if out.exists():
        sys.exit(f"{out} exists; remove it first")
    env = {**os.environ, "UV_CACHE_DIR": args.cache, "UV_LINK_MODE": "copy", "PYTHONUTF8": "1"}

    run("uv", "python", "install", PYTHON, env=env)
    found = subprocess.run(["uv", "python", "find", PYTHON, "--managed-python"], check=True, env=env,
                           capture_output=True, text=True).stdout.strip()
    home = Path(found).parent
    print("standalone Python:", home, flush=True)
    shutil.copytree(home, out / "python")
    for marker in (out / "python").rglob("EXTERNALLY-MANAGED"):
        marker.unlink()  # this copy is ours to install into
    python = out / "python" / "python.exe"

    run("uv", "pip", "install", "--python", python, *spec["index"], *spec["torch"], env=env)
    constraints = out / "constraints.txt"
    constraints.write_text("\n".join(spec["pins"]) + "\n", encoding="utf-8")
    run("uv", "pip", "install", "--python", python, "-c", constraints, *COMMON, env=env)
    constraints.unlink()

    check = ("import torch, qwen_tts, faster_whisper, soundfile; "
             "print('torch', torch.__version__, 'gpu', torch.cuda.is_available())")
    run(python, "-I", "-c", check, env=env)
    freeze = subprocess.run(["uv", "pip", "freeze", "--python", str(python)], check=True, env=env,
                            capture_output=True, text=True).stdout
    (out / "requirements.lock.txt").write_text(freeze, encoding="utf-8")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    manifest = {"format": 1, "kind": "runtime", "id": spec["id"], "name": spec["name"], "version": "2026.12.1",
                "family": spec["family"], "device": spec["device"], "batch_size": spec["batch_size"],
                "python": "python/python.exe", "provides": ["qwen_tts", "faster_whisper"],
                "requires": spec["requires"], "platform": "windows-x64", "size_bytes": size,
                "license": "PyTorch BSD-3-Clause; Python PSF; package licenses in python/Lib/site-packages"}
    (out / "pack.json").write_bytes((json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"RUNTIME READY {out} {size / 1e9:.2f} GB", flush=True)
    if not args.keep_cache:
        shutil.rmtree(args.cache, ignore_errors=True)


if __name__ == "__main__":
    main()
