"""Build the Chatterbox packs from scratch: the libs overlay and the two model packs.

    python tools/build_chatterbox_packs.py libs  --out packs/libs-chatterbox
    python tools/build_chatterbox_packs.py model en           --out packs/chatterbox-en
    python tools/build_chatterbox_packs.py model multilingual --out packs/chatterbox-multilingual
    python tools/build_chatterbox_packs.py all   --packs packs          # all three

LIBS pack ("kind": "libs"): a plain `pip --target` folder, `site/`, that the worker puts FIRST on sys.path
(workers/chatterbox_worker.py --site). It carries chatterbox-tts and only the libraries a runtime pack lacks;
torch, torchaudio, transformers, numpy, librosa... come from the runtime (runtime-torch-cpu and
runtime-torch-rocm: the same CPython 3.12 win_amd64, so one overlay serves both). Every package is installed
with --no-deps at an exact pin, so nothing can drag torch into the overlay. `data/pkuseg/` holds the Chinese
word-segmenter model, which pkuseg would otherwise download from GitHub on first use.

MODEL packs: exactly the files each model loads with from_local(), from ResembleAI/chatterbox at a pinned
commit, each checked against its pinned SHA-256. Downloads go to a temp folder (default on C:) first.

Needs uv and git on PATH. The uv cache lives in a temp folder on C: and is deleted at the end.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "2026.12.2"
RUNTIMES = {"torch-cpu": ROOT / "packs/runtime-torch-cpu/python/python.exe",
            "torch-rocm": ROOT / "packs/runtime-torch-rocm/python/python.exe"}

CHATTERBOX_COMMIT = "ab55923c27757c90cfcc407baa57dc25a7d25217"  # resemble-ai/chatterbox master, 2026-11-04
PERTH_COMMIT = "ff1c8ac55a976971245cdd53c18d6131ca00d993"  # resemble-ai/Perth master (1.1.0), 2026-09-01
# Every pin and why it is there. All are installed with --no-deps.
LIBS = [
    # PyPI 0.1.7 (2026-03) predates Multilingual V3 (t3_model="v3", from_local(..., t3_model=...)), the removal
    # of the alignment analyzer and the trailing-token trim; master is the final archived code (the project was
    # retired in 2026-08), so a commit pin is the newest code there will ever be.
    f"chatterbox-tts @ git+https://github.com/resemble-ai/chatterbox@{CHATTERBOX_COMMIT}",
    # PyPI 1.0.1 imports pkg_resources, which setuptools 81+ removed (the runtimes have 84.2.1): perth then sets
    # PerthImplicitWatermarker = None and every Chatterbox model fails to construct. Master (1.1.0, the version
    # chatterbox's own pyproject asks for) dropped pkg_resources and the matplotlib/pyrubberband imports.
    f"resemble-perth @ git+https://github.com/resemble-ai/Perth@{PERTH_COMMIT}",
    "s3tokenizer==0.3.0",  # newest; chatterbox subclasses its S3TokenizerV2 (weights come from s3gen)
    # s3tokenizer.utils imports onnx at module import (only for its onnx2torch converter, never called here);
    # newest onnx, which accepts the runtime's protobuf 7.
    "onnx==1.23.2",
    "ml-dtypes==0.7.0",  # onnx dependency
    "conformer==0.3.2",  # upstream pin (the S3Gen encoder blocks)
    # upstream pin: S3Gen's decoder uses diffusers' LoRACompatibleLinear / Attention, deprecated and removed in
    # diffusers 1.0. Works with the runtime's huggingface-hub 0.36.2.
    "diffusers==0.29.0",
    "omegaconf==2.3.0",  # S3Gen flow config (DictConfig); 2.3.0 is the newest stable release
    "antlr4-python3-runtime==4.9.3",  # omegaconf 2.3 requires antlr4 4.9.*
    "spacy-pkuseg==1.0.2",  # Chinese word segmentation before Cangjie encoding (upstream dependency)
    "srsly==2.5.6",  # pkuseg dependency; the 2.x line vendors ujson/msgpack/ruamel/cloudpickle (3.x does not)
]
# Deliberately NOT in the overlay (they come from the runtime, verified working): torch 2.9.1, torchaudio
# 2.9.1, transformers 4.57.3 (upstream pins 5.2.0, but after the analyzer removal T3 only uses LlamaModel and
# four logits warpers, which are the same in 4.57), huggingface-hub 0.36.2, tokenizers 0.22.2, safetensors
# 0.8.0 (upstream 0.5.3), numpy 2.5.4 (upstream <2 on py<3.13, a 2025 leftover: the runtime's scipy/numba/torch
# are built against numpy 2), librosa 1.0.1 (upstream 0.11.0; load/resample/filters.mel unchanged), einops,
# scipy, soundfile, pyyaml, pydub, tqdm.
# Deliberately EXCLUDED: pykakasi (GPL-3.0-or-later; Japanese is not offered without it), dicta-onnx (Hebrew
# niqqud; pins onnxruntime 1.21.1 and fetches its model at first use; upstream does not install it either),
# russian-text-stresser (spaCy + pymorphy2 stack; optional upstream since 2025-12), gradio, pyloudnorm and the
# Turbo/Nano models (not shipped).
PKUSEG_MODEL = ("https://github.com/explosion/spacy-pkuseg/releases/download/v0.0.26/spacy_ontonotes.zip",
                "b216e7f92de7ae285aeab8feba2faa8ea8216e5995ff6fb3d391cc8356db1bfe")

HF_REPO = "ResembleAI/chatterbox"
HF_REVISION = "5bb1f6ee58e50c3b8d408bc82a6d3740c2db6e18"  # 2026-06-10, the Multilingual V3 release
MIT = """MIT License

Copyright (c) 2025 Resemble AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
LANGUAGES = [("en", "English"), ("ar", "Arabic"), ("da", "Danish"), ("de", "German"), ("el", "Greek"),
             ("es", "Spanish"), ("fi", "Finnish"), ("fr", "French"), ("he", "Hebrew"), ("hi", "Hindi"),
             ("it", "Italian"), ("ko", "Korean"), ("ms", "Malay"), ("nl", "Dutch"), ("no", "Norwegian"),
             ("pl", "Polish"), ("pt", "Portuguese"), ("ru", "Russian"), ("sv", "Swedish"), ("sw", "Swahili"),
             ("tr", "Turkish"), ("zh", "Chinese")]  # the 23 of the model minus Japanese (see pykakasi above)
PARAMS = [
    {"key": "exaggeration", "label": {"en": "Emotion", "uk": "Емоційність"}, "default": 0.5, "min": 0.25,
     "max": 2.0, "step": 0.05},
    {"key": "cfg_weight", "label": {"en": "Pace / guidance", "uk": "Темп / наслідування"}, "default": 0.5,
     "min": 0.0, "max": 1.0, "step": 0.05},
    {"key": "temperature", "label": {"en": "Variation", "uk": "Варіативність"}, "default": 0.8, "min": 0.05,
     "max": 5.0, "step": 0.05},
    {"key": "watermark", "type": "bool", "default": True, "label": {"en": "Watermark", "uk": "Водяний знак"}},
]
MODELS = {
    "en": {
        "id": "chatterbox-en", "name": "Chatterbox (voice cloning, emotion)", "variant": "en",
        "languages": [{"code": "en", "name": "English"}],
        "files": {"ve.safetensors": "f0921cab452fa278bc25cd23ffd59d36f816d7dc5181dd1bef9751a7fb61f63c",
                  "t3_cfg.safetensors": "914cb1696f47527fe8852ca8f1fe1fa63cb34f76f9c715e84e067b744dd0da81",
                  "s3gen.safetensors": "2b78103c654207393955e4900aac14a12de8ef25f4b09424f1ef91941f161d4e",
                  "tokenizer.json": "d71e3a44eabb1784df9a68e9f95b251ecbf1a7af6a9f50835856b2ca9d8c14a5",
                  "conds.pt": "6552d70568833628ba019c6b03459e77fe71ca197d5c560cef9411bee9d87f4e"}},
    "multilingual": {
        "id": "chatterbox-multilingual", "name": "Chatterbox Multilingual V3 (voice cloning, 22 languages)",
        "variant": "multilingual", "t3_checkpoint": "t3_mtl23ls_v3.safetensors",
        "languages": [{"code": c, "name": n} for c, n in LANGUAGES],
        "files": {"ve.pt": "4b16d836bc598509860f6fa068165a8bb5e9ac84f05582dfcf278a5a372879f1",
                  "t3_mtl23ls_v3.safetensors": "5abca8321ede76f8e61f1cc0d19aea6c946b28871017ce8726f8a69203f05953",
                  "s3gen.pt": "9b9ff07e60b20c136e2b1b3d7563a24604e8d2c4c267888d1ee929dd0151d2a3",
                  "grapheme_mtl_merged_expanded_v1.json":
                      "69632f47220a788a52ce2661d096453c5655e9bf25289d89a8d832c46ee07dbf",
                  "Cangjie5_TC.json": "7073fd9de919443ae88e0bd2449917a65fe54898a4413ed1edcc4b67f28bce8c",
                  "conds.pt": "6552d70568833628ba019c6b03459e77fe71ca197d5c560cef9411bee9d87f4e"}},
}


def remove_tree(folder: Path) -> None:
    """rmtree that also deletes read-only files (uv's git checkouts mark their pack files read-only)."""
    def clear(function, path, _):
        os.chmod(path, 0o666)
        function(path)
    if Path(folder).exists():
        shutil.rmtree(folder, onexc=clear)


def run(*command, env=None):
    print("+", " ".join(map(str, command)), flush=True)
    subprocess.run(list(map(str, command)), check=True, env=env)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, target: Path, expected: str) -> None:
    """Resumable download, checked against its SHA-256 (a stale partial file is fetched again)."""
    if target.exists() and sha256(target) == expected:
        print("  have", target.name, flush=True)
        return
    for attempt in (1, 2):
        done = target.stat().st_size if target.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
        with urllib.request.urlopen(request, timeout=60) as response, open(target, "ab" if done else "wb") as sink:
            if done and response.status != 206:
                sink.truncate(0)
            shutil.copyfileobj(response, sink, 1 << 22)
        if sha256(target) == expected:
            print("  got ", target.name, target.stat().st_size, flush=True)
            return
        target.unlink()
    raise SystemExit(f"{target.name}: SHA-256 mismatch after download")


def folder_size(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def write_manifest(out: Path, manifest: dict) -> None:
    manifest["size_bytes"] = folder_size(out)
    (out / "pack.json").write_bytes((json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"PACK READY {out} {manifest['size_bytes'] / 1e9:.2f} GB", flush=True)


def build_libs(out: Path, cache: Path, keep_cache: bool) -> None:
    if out.exists():
        sys.exit(f"{out} exists; remove it first")
    python = RUNTIMES["torch-cpu"] if RUNTIMES["torch-cpu"].exists() else RUNTIMES["torch-rocm"]
    if not python.exists():
        sys.exit("no runtime pack found: the overlay is resolved for its interpreter (CPython 3.12 win_amd64)")
    env = {**os.environ, "UV_CACHE_DIR": str(cache), "UV_LINK_MODE": "copy", "PYTHONUTF8": "1"}
    site = out / "site"
    try:
        run("uv", "pip", "install", "--python", python, "--target", site, "--no-deps", "--no-compile", *LIBS,
            env=env)
    finally:
        if not keep_cache:
            remove_tree(cache)
    shutil.rmtree(site / "bin", ignore_errors=True)  # console-script launchers with this machine's paths
    for forbidden in ("torch", "torchaudio", "numpy", "transformers"):
        if (site / forbidden).exists():
            sys.exit(f"{forbidden} landed in the overlay; it must come from the runtime")

    with tempfile.TemporaryDirectory() as temporary:
        archive = Path(temporary) / "spacy_ontonotes.zip"
        download(PKUSEG_MODEL[0], archive, PKUSEG_MODEL[1])
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(out / "data" / "pkuseg" / "spacy_ontonotes")

    for family, runtime in RUNTIMES.items():  # both runtimes import the overlay; -B keeps __pycache__ out
        if runtime.exists():
            check = (f"import sys; sys.path.insert(0, r'{site}'); import chatterbox, perth, torch; "
                     "assert perth.PerthImplicitWatermarker is not None; "
                     f"print('{family}', 'chatterbox', chatterbox.__version__, 'torch', torch.__version__)")
            run(runtime, "-I", "-B", "-X", "utf8", "-c", check)

    lock = "\n".join(LIBS) +"\n# data/pkuseg/spacy_ontonotes: " + " sha256=".join(PKUSEG_MODEL) + "\n"
    (out / "requirements.lock.txt").write_text(lock, encoding="utf-8")
    (out / "LICENSES.txt").write_text(
        "libs-chatterbox: each package's licence is in site/<package>.dist-info/.\n"
        "chatterbox-tts MIT (Resemble AI) | resemble-perth MIT (Resemble AI) | s3tokenizer Apache-2.0 |\n"
        "onnx Apache-2.0 | ml-dtypes Apache-2.0 | conformer MIT | diffusers Apache-2.0 | omegaconf BSD-3-Clause |\n"
        "antlr4-python3-runtime BSD-3-Clause | spacy-pkuseg MIT | srsly MIT (vendored ujson BSD, msgpack Apache-2.0,\n"
        "ruamel.yaml MIT, cloudpickle BSD-3-Clause) | data/pkuseg/spacy_ontonotes: Explosion's pkuseg model from\n"
        "the spacy-pkuseg v0.0.26 release (MIT repository; the model spaCy's MIT zh_core_web pipelines use).\n"
        "No GPL component is included (pykakasi, GPL-3.0, is deliberately left out).\n", encoding="utf-8")
    write_manifest(out, {
        "format": 1, "kind": "libs", "id": "libs-chatterbox", "name": "Chatterbox libraries", "version": VERSION,
        "engine": "chatterbox", "site": "site", "data": "data", "runtimes": ["torch-cpu", "torch-rocm", "torch-cuda"],
        "python": "cp312-win_amd64",
        "license": "MIT (chatterbox-tts, resemble-perth, conformer, spacy-pkuseg, srsly); Apache-2.0 (s3tokenizer, "
                   "onnx, ml-dtypes, diffusers); BSD-3-Clause (omegaconf, antlr4). No GPL. See LICENSES.txt",
        "source": f"https://github.com/resemble-ai/chatterbox/tree/{CHATTERBOX_COMMIT}"})


def build_model(kind: str, out: Path, download_dir: Path | None) -> None:
    spec = dict(MODELS[kind])
    if out.exists():
        sys.exit(f"{out} exists; remove it first")
    files = spec.pop("files")
    staging = download_dir or Path(tempfile.gettempdir()) / f"voicestudio-{spec['id']}"
    staging.mkdir(parents=True, exist_ok=True)
    base = f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}"
    for name, expected in files.items():
        download(f"{base}/{name}", staging / name, expected)
    weights = out / "weights"
    weights.mkdir(parents=True)
    for name in files:
        # move when the staging folder is ours; copy when the caller handed in a shared download folder
        (shutil.copy2 if download_dir else shutil.move)(str(staging / name), str(weights / name))
    if not download_dir:
        shutil.rmtree(staging, ignore_errors=True)
    (out / "LICENSE.txt").write_text(
        MIT + f"\nModel weights: https://huggingface.co/{HF_REPO} at {HF_REVISION} (model card: license: mit).\n"
              "Outputs carry Resemble AI's Perth watermark unless the worker is told watermark=false.\n",
        encoding="utf-8")
    write_manifest(out, {
        "format": 1, "kind": "model", "id": spec["id"], "name": spec["name"], "engine": "chatterbox",
        "role": "clone", "variant": spec["variant"], **({"t3_checkpoint": spec["t3_checkpoint"]}
                                                        if "t3_checkpoint" in spec else {}),
        "requires_libs": "libs-chatterbox", "runtimes": ["torch-rocm", "torch-cuda", "torch-cpu"], "license": "MIT",
        "source": f"https://huggingface.co/{HF_REPO}", "revision": HF_REVISION, "weights": "weights",
        "languages": spec["languages"], "params": PARAMS, "sample_rate": 24000, "version": VERSION})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["libs", "model", "all"])
    parser.add_argument("kind", nargs="?", choices=list(MODELS))
    parser.add_argument("--out", help="pack folder (libs / model)")
    parser.add_argument("--packs", default=str(ROOT / "packs"), help="packs folder (all)")
    parser.add_argument("--download-dir", help="reuse a folder of already downloaded weight files")
    parser.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "voicestudio-uvcache-chatterbox"))
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()
    download_dir = Path(args.download_dir) if args.download_dir else None
    if args.what == "libs":
        build_libs(Path(args.out).resolve(), Path(args.cache), args.keep_cache)
    elif args.what == "model":
        if not args.kind:
            parser.error("model needs a kind: en or multilingual")
        build_model(args.kind, Path(args.out).resolve(), download_dir)
    else:
        packs = Path(args.packs).resolve()
        build_libs(packs / "libs-chatterbox", Path(args.cache), args.keep_cache)
        for kind, spec in MODELS.items():
            build_model(kind, packs / spec["id"], download_dir)


if __name__ == "__main__":
    main()
