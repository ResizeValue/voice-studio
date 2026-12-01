"""Build the two Kokoro packs from scratch: the model pack and its LIBS overlay.

    python tools/build_kokoro_packs.py                     # both, into packs/
    python tools/build_kokoro_packs.py model --packs-dir <folder>
    python tools/build_kokoro_packs.py libs  --runtime packs/runtime-torch-cpu --runtime packs/runtime-torch-rocm
    python tools/build_kokoro_packs.py resolve             # print what Kokoro needs beyond the runtime

kokoro-82m (kind "model")
    weights/  config.json, kokoro-v1_0.pth, voices/*.pt (all 54), VOICES.md (grades), README.md,
              downloaded from huggingface.co/hexgrad/Kokoro-82M at the pinned REVISION and checked
              against the repo's SHA-256; LICENSE.txt (Apache-2.0), NOTICE.txt (CC BY voice data), pack.json
    with the voice list, languages and parameters (workers/kokoro_catalog.py) so the app needs no worker
    to show them.

libs-kokoro (kind "libs")
    site/     a `pip --target` folder with ONLY what Kokoro adds to a runtime pack (kokoro, misaki, spaCy +
              en_core_web_sm, phonemizer + espeak-ng, the Chinese G2P). The worker puts it first on sys.path
              and takes torch / numpy / transformers from the runtime, so the overlay serves the CPU and the
              ROCm runtime alike (same CPython 3.12 win_amd64). Nothing in LOCK may also be in a runtime:
              the build fails if it is.

Every version is pinned (LOCK, the spaCy model URL, the HF revision). `resolve` re-runs the resolver
against a runtime's own versions and shows the difference to LOCK, for the next upgrade. Needs uv on
PATH; the uv cache goes to a temp folder on C: and is deleted at the end unless --keep-cache.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workers"))
import kokoro_catalog  # noqa: E402  (pure Python: languages, voices, params)

VERSION = "2026.12.2"
REPO = "hexgrad/Kokoro-82M"
REVISION = "f3ff3571791e39611d31c381e3a41a3af07b4987"  # main on 2025-04-10, the v1.0 release
MODEL_FILES = ["config.json", "kokoro-v1_0.pth", "VOICES.md", "README.md"]  # + every voices/*.pt

# Top-level requirements, for `resolve`. kokoro pulls misaki[en]; [zh] adds Mandarin; Japanese is listed by
# hand (see JA below).
TOP = ["kokoro==0.9.4", "misaki[en,zh]==0.9.4", "pyopenjtalk-plus", "fugashi", "unidic-lite", "jaconv", "mojimoji"]
# The overlay, exactly: everything the resolver adds to the runtime (2026-12-01), minus what Kokoro
# never imports offline (hf-xet: HF downloads; spacy-curated-transformers, curated-*: only for the
# en_core_web_trf model, Kokoro uses en_core_web_sm).
LOCK = [
    "kokoro==0.9.4", "misaki==0.9.4", "loguru==0.8.0", "win32-setctime==1.2.1", "addict==2.4.0",
    # English G2P: spaCy + its parts
    "spacy==3.8.18", "spacy-legacy==3.0.12", "spacy-loggers==1.0.5", "thinc==8.3.14", "blis==1.3.4",
    "catalogue==2.0.10", "confection==1.3.4", "cymem==2.0.16", "murmurhash==1.0.16", "preshed==3.0.15",
    "srsly==2.5.6", "wasabi==1.1.3", "weasel==1.0.1", "cloudpathlib==0.26.0", "smart-open==10.0.1",
    "wrapt==2.5.2", "num2words==0.5.14", "docopt==0.6.2",
    # espeak-ng: the English out-of-vocabulary fallback and the G2P of es / fr / hi / it / pt-br
    "phonemizer-fork==3.3.2", "espeakng-loader==0.2.4", "dlinfo==2.0.0", "attrs==26.1.0", "segments==2.4.0",
    "csvw==4.2.0", "babel==2.19.0", "isodate==0.7.2", "jsonschema==4.26.0",
    "jsonschema-specifications==2025.9.1", "referencing==0.37.0", "rpds-py==2026.9.1", "language-tags==1.3.2",
    "rdflib==7.6.0", "pyparsing==3.3.3", "rfc3986==1.5.0", "termcolor==3.3.0", "uritemplate==4.2.0",
    # Mandarin G2P
    "jieba==0.42.1", "pypinyin==0.55.0", "pypinyin-dict==0.9.0", "cn2an==0.5.24", "proces==0.1.7",
    "ordered-set==4.1.0",
]
# Japanese (misaki[ja]): misaki's default "cutlet" G2P (fugashi + unidic-lite) is what Kokoro v1.0 was trained
# with, and misaki.ja imports pyopenjtalk at module level. pyopenjtalk itself is an sdist that downloads its
# dictionary on first use; pyopenjtalk-plus (same module name) ships a win_amd64 wheel with the dictionary
# inside and needs SudachiPy. ~555 MB of the overlay is Japanese; JA = [] drops it (and the ja voices).
JA = ["fugashi==1.5.2", "unidic-lite==1.0.8", "jaconv==0.5.0", "mojimoji==0.0.13",
      "pyopenjtalk-plus==0.4.1.post10", "sudachipy==0.7.0", "sudachidict-core==20261015"]
# misaki's English G2P calls `spacy.cli.download` (pip, online) when the model is missing: preinstall it.
SPACY_MODEL = ("https://github.com/explosion/spacy-models/releases/download/"
               "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl")
LIBS_LICENSE = ("kokoro, misaki: Apache-2.0; spaCy, thinc, en_core_web_sm: MIT; phonemizer-fork: GPL-3.0-or-later; "
                "espeak-ng (in espeakng-loader): GPL-3.0-or-later; num2words: LGPL-2.1; jieba, pypinyin, cn2an: MIT; "
                "fugashi, pyopenjtalk-plus, jaconv: MIT; unidic-lite: MIT (UniDic: BSD/GPL/LGPL); SudachiPy, "
                "SudachiDict, mojimoji: Apache-2.0; the rest MIT / BSD / Apache-2.0 / PSF, each in site/*.dist-info")
THIRD_PARTY = """libs-kokoro: third-party components with copyleft licences
==========================================================

The overlay is a plain folder of unmodified Python distributions (site/); each one keeps its own licence in
site/<name>.dist-info. These are under the GNU licences, whose terms apply to this pack:

- espeak-ng (site/espeakng_loader/espeak-ng.dll and espeak-ng-data), GPL-3.0-or-later.
  Source: https://github.com/espeak-ng/espeak-ng ; the build packaged here:
  https://github.com/thewh1teagle/espeakng-loader (espeakng-loader 0.2.4)
- phonemizer-fork 3.3.2 (site/phonemizer), GPL-3.0-or-later. Source: https://pypi.org/project/phonemizer-fork/3.3.2/
- num2words 0.5.14 (site/num2words), LGPL-2.1. Source: https://pypi.org/project/num2words/0.5.14/
- UniDic 2.1.2 in unidic-lite 1.0.8 (site/unidic_lite/dicdir), triple-licensed BSD-3-Clause / GPL-2.0 / LGPL-2.1
  (used here under BSD, see dicdir/BSD).

The GPL-3.0 text is in GPL-3.0.txt. Voice Studio runs these as a separate process (the Kokoro worker) and
does not link them into the app.
"""
APACHE_SOURCES = "packs/runtime-*/python/Lib/site-packages/transformers-*.dist-info/licenses/LICENSE"
NOTICE = """Kokoro-82M (https://huggingface.co/hexgrad/Kokoro-82M), revision {revision}
Model weights and voices: Apache-2.0, by hexgrad (LICENSE.txt).

Some voices were trained on data published under CC BY; the repo's VOICES.md credits them:
- ff_siwis: the SIWIS French Speech Synthesis Database, https://datashare.ed.ac.uk/handle/10283/2353 (CC BY 4.0)
- jf_gongitsune, jf_nezumi, jf_tebukuro, jm_kumo: readings from the koniwa corpus,
  https://github.com/koniwa/koniwa (CC BY)
"""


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


# ---------------------------------------------------------------- model pack

def _fetch(url: str, target: Path, sha256: str | None, size: int | None) -> None:
    if target.is_file() and (size is None or target.stat().st_size == size) and sha256 and \
            hashlib.sha256(target.read_bytes()).hexdigest() == sha256:
        return  # a resumed build keeps what it already has
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    request = urllib.request.Request(url, headers={"User-Agent": "voice-studio-pack-builder"})
    with urllib.request.urlopen(request, timeout=120) as response, open(partial, "wb") as sink:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            sink.write(chunk)
    if size is not None and partial.stat().st_size != size:
        raise RuntimeError(f"{url}: {partial.stat().st_size} bytes, expected {size}")
    if sha256 and digest.hexdigest() != sha256:
        raise RuntimeError(f"{url}: SHA-256 {digest.hexdigest()}, expected {sha256}")
    partial.replace(target)


def build_model(packs_dir: Path, download_dir: Path) -> Path:
    out = packs_dir / "kokoro-82m"
    if out.exists():
        raise SystemExit(f"{out} exists; remove it first")
    api = f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true"
    with urllib.request.urlopen(urllib.request.Request(api, headers={"User-Agent": "voice-studio-pack-builder"}),
                                timeout=60) as response:
        listing = json.load(response)
    if listing.get("sha") != REVISION:
        raise RuntimeError(f"HF answered revision {listing.get('sha')}, expected {REVISION}")
    files = {s["rfilename"]: s for s in listing["siblings"]}
    wanted = MODEL_FILES + sorted(n for n in files if n.startswith("voices/") and n.endswith(".pt"))
    for name in wanted:
        entry = files[name]
        lfs = entry.get("lfs") or {}
        print(f"  {name} ({entry.get('size', 0) / 1e6:.1f} MB)", flush=True)
        _fetch(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}", download_dir / name,
               lfs.get("sha256"), entry.get("size"))
    staging = packs_dir / ".building-kokoro-82m"
    shutil.rmtree(staging, ignore_errors=True)
    weights = staging / "weights"
    for name in wanted:
        target = weights / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(download_dir / name, target)
    apache = sorted(ROOT.glob(APACHE_SOURCES))
    if not apache:
        raise SystemExit("no Apache-2.0 licence text found (it is taken from a runtime pack's transformers)")
    shutil.copyfile(apache[0], staging / "LICENSE.txt")
    (staging / "NOTICE.txt").write_bytes(NOTICE.format(revision=REVISION).encode("utf-8"))
    voices = kokoro_catalog.voices(weights)
    if len(voices) != len([n for n in wanted if n.startswith("voices/")]):
        raise RuntimeError("voice list does not match the voice files")
    languages = [{"code": lang["code"], "name": lang["name"]} for lang in kokoro_catalog.LANGUAGES
                 if lang["kokoro"] != "j" or JA]
    manifest = {"format": 1, "kind": "model", "id": "kokoro-82m", "name": "Kokoro 82M (fast, built-in voices)",
                "engine": "kokoro", "role": "speak", "requires_libs": "libs-kokoro",
                "runtimes": ["torch-cpu", "torch-rocm", "torch-cuda"], "license": "Apache-2.0",
                "source": f"https://huggingface.co/{REPO}", "revision": REVISION, "weights": "weights",
                "languages": languages, "voices": [v for v in voices if v["language"] in
                                                   {lang["code"] for lang in languages}],
                "params": kokoro_catalog.PARAMS, "sample_rate": kokoro_catalog.SAMPLE_RATE,
                "version": VERSION, "size_bytes": 0}
    manifest["size_bytes"] = _size(staging)
    _write_json(staging / "pack.json", manifest)
    staging.rename(out)
    print(f"MODEL PACK READY {out} {manifest['size_bytes'] / 1e6:.0f} MB, {len(manifest['voices'])} voices", flush=True)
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


def resolve(runtime: Path, env) -> list:
    """Run the resolver with the runtime's versions as constraints; return what the runtime lacks."""
    freeze = _freeze(_runtime_python(runtime), env)
    work = Path(tempfile.mkdtemp(prefix="kokoro-resolve-"))
    try:
        constraints = []
        for name, line in freeze.items():
            if name in ("pip",) or "@" in line:
                continue
            constraints.append(re.sub(r"\+\w[\w.]*$", "", line))  # torch==2.9.1+cpu -> torch==2.9.1
        for name in ("torch", "torchaudio"):
            if not any(c.startswith(f"{name}==") for c in constraints):
                constraints.append(f"{name}==2.9.1")
        (work / "constraints.txt").write_text("\n".join(constraints) + "\n", encoding="utf-8")
        (work / "requirements.in").write_text("\n".join(TOP + JA) + "\n", encoding="utf-8")
        text = run("uv", "pip", "compile", work / "requirements.in", "-c", work / "constraints.txt",
                   "--python-version", "3.12", "--python-platform", "x86_64-pc-windows-msvc", "--no-header",
                   "--no-annotate", "-q", env=env, capture=True)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return [line.strip() for line in text.splitlines()
            if line.strip() and _norm(line.split("==")[0]) not in freeze]


def build_libs(packs_dir: Path, runtimes: list, env) -> Path:
    out = packs_dir / "libs-kokoro"
    if out.exists():
        raise SystemExit(f"{out} exists; remove it first")
    pythons = [_runtime_python(r) for r in runtimes]
    shared = {}
    for python in pythons:
        shared.update(_freeze(python, env))
    clash = [p for p in LOCK + JA if _norm(p.split("==")[0]) in shared]
    if clash:
        raise SystemExit(f"these are already in a runtime and must not be in the overlay: {clash}")
    staging = packs_dir / ".building-libs-kokoro"
    shutil.rmtree(staging, ignore_errors=True)
    site = staging / "site"
    # --python only picks the interpreter tags (cp312 win_amd64) and builds the two sdists (jieba, docopt);
    # --target writes into site/ and never into the runtime.
    run("uv", "pip", "install", "--python", pythons[0], "--target", site, "--no-deps", "--no-compile",
        *LOCK, *JA, f"en_core_web_sm @ {SPACY_MODEL}", env=env)
    shutil.rmtree(site / "bin", ignore_errors=True)  # console scripts point at the build interpreter
    # bytecode now (CPython 3.12 in both runtimes): a faster first start, and no SyntaxWarnings from old
    # sources (jieba) on the worker's stderr
    run(pythons[0], "-I", "-W", "ignore", "-m", "compileall", "-q", "-j", "0", site, env=env)
    names = sorted(p.name for p in site.glob("*.dist-info"))
    (staging / "requirements.lock.txt").write_text(
        "\n".join(LOCK + JA + [f"en_core_web_sm @ {SPACY_MODEL}"]) + "\n", encoding="utf-8")
    check = ("import sys; sys.path.insert(0, sys.argv[1]); "
             "import torch, numpy, kokoro, misaki.en, misaki.zh, misaki.espeak, spacy; "
             + ("import misaki.ja; misaki.ja.JAG2P(); " if JA else "") + ""
             "nlp = spacy.load('en_core_web_sm'); "
             "assert torch.__file__.startswith(sys.base_prefix), torch.__file__; "
             "assert numpy.__file__.startswith(sys.base_prefix), numpy.__file__; "
             "print('overlay ok', torch.__version__, kokoro.__version__, spacy.__version__)")
    offline = {**env, "HF_HUB_OFFLINE": "1", "PYTHONUTF8": "1"}
    for python in pythons:
        run(python, "-I", "-X", "utf8", "-c", check, site, env=offline)
    (staging / "THIRD_PARTY.txt").write_bytes(THIRD_PARTY.encode("utf-8"))
    gpl = next(iter(site.glob("phonemizer_fork-*.dist-info/licenses/LICENSE")), None)
    if gpl is None:
        raise RuntimeError("the GPL-3.0 text (phonemizer-fork's LICENSE) is missing")
    shutil.copyfile(gpl, staging / "GPL-3.0.txt")
    size = _size(staging)
    manifest = {"format": 1, "kind": "libs", "id": "libs-kokoro", "name": "Kokoro libraries", "version": VERSION,
                "engine": "kokoro", "site": "site", "runtimes": ["torch-cpu", "torch-rocm", "torch-cuda"],
                "python": "cp312-win_amd64", "license": LIBS_LICENSE, "packages": len(names),
                "size_bytes": size}
    _write_json(staging / "pack.json", manifest)
    staging.rename(out)
    print(f"LIBS PACK READY {out} {size / 1e6:.0f} MB, {len(names)} distributions", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", nargs="?", default="both", choices=["both", "model", "libs", "resolve"])
    parser.add_argument("--packs-dir", default=str(ROOT / "packs"))
    parser.add_argument("--runtime", action="append",
                        help="runtime pack folder(s) the overlay is checked against "
                             "(default: packs/runtime-torch-cpu and packs/runtime-torch-rocm when present)")
    parser.add_argument("--download", help="where the weights are downloaded first (default: a temp folder "
                                           "beside the packs, removed after a successful build)")
    parser.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "voicestudio-kokoro-uvcache"))
    parser.add_argument("--keep-cache", action="store_true")
    args = parser.parse_args()
    packs_dir = Path(args.packs_dir).resolve()
    packs_dir.mkdir(parents=True, exist_ok=True)
    runtimes = [Path(r).resolve() for r in args.runtime] if args.runtime else \
        [p for p in (ROOT / "packs" / "runtime-torch-cpu", ROOT / "packs" / "runtime-torch-rocm") if p.is_dir()]
    env = {**os.environ, "UV_CACHE_DIR": args.cache, "UV_LINK_MODE": "copy", "PYTHONUTF8": "1"}
    try:
        if args.what == "resolve":
            extra = resolve(runtimes[0], env)
            lock = {_norm(p.split("==")[0]): p for p in LOCK + JA}
            for line in extra:
                name = _norm(line.split("==")[0])
                mark = "  " if lock.get(name) == line else ("~ " if name in lock else "+ ")
                print(mark + line)
            for name in sorted(set(lock) - {_norm(p.split("==")[0]) for p in extra}):
                print("- " + lock[name])
            print("(+ new, ~ other version, - in LOCK but not resolved; hf-xet and curated-* are left out on purpose)")
            return
        if args.what in ("both", "libs"):
            if not runtimes:
                raise SystemExit("no runtime pack to build the overlay against; pass --runtime")
            build_libs(packs_dir, runtimes, env)
        if args.what in ("both", "model"):
            download = Path(args.download) if args.download else packs_dir / ".download-kokoro-82m"
            build_model(packs_dir, download)
            if not args.download:
                shutil.rmtree(download, ignore_errors=True)
    finally:
        if not args.keep_cache:
            shutil.rmtree(args.cache, ignore_errors=True)


if __name__ == "__main__":
    main()
