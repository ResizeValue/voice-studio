"""Build the two speech-restoration packs: the Resemble Enhance model and its LIBS overlay.

    python tools/build_restore_packs.py                    # both, into packs/
    python tools/build_restore_packs.py model --packs-dir <folder> [--checkpoint <already downloaded .pt>]
    python tools/build_restore_packs.py libs  --runtime packs/runtime-torch-cpu --runtime packs/runtime-torch-rocm

resemble-enhance (kind "model", engine "resemble", role "restore")
    weights/  hparams.yaml + enhancer_stage2.safetensors: the published "enhancer_stage2" run of
              huggingface.co/ResembleAI/resemble-enhance at the pinned HF_REVISION. The DeepSpeed checkpoint
              (ds/G/default/mp_rank_00_model_states.pt, checked against its SHA-256) is opened with
              torch.load(weights_only=True), and only its "module" state dict (fp16, 356 M parameters: the
              denoiser, the latent CFM and the UnivNet vocoder) is re-saved as safetensors, so the app never
              unpickles a downloaded file. LICENSE.txt (MIT), NOTICE.txt, pack.json.

libs-restore (kind "libs", engine "resemble")
    site/     ONLY the inference code of resemble_enhance, vendored from github.com/resemble-ai/resemble-enhance at
              the pinned COMMIT (each file checked by SHA-256). The pip package hard-requires deepspeed, gradio,
              matplotlib, celluloid, ptflops, resampy and omegaconf: none of them is installed. Training,
              data and download modules are left out, and five files get small, listed patches (PATCHES) that
              guard or drop imports only needed for training plots and DeepSpeed, plus one numpy-2 fix
              (float() of a 1-element array in the CFM time mapping); site/PATCHES.diff shows them.
              torch, torchaudio, numpy, scipy, rich, tqdm, PyYAML, safetensors and soxr come from the runtime.

The overlay is checked by importing the vendored code with every given runtime's Python, building the Enhancer from
the pack's hparams.yaml and comparing its state-dict keys and shapes with the safetensors file. The weights download
goes to a temp folder (on C:) and is deleted at the end unless --keep-download.
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = "2026.12.1"
REPO = "resemble-ai/resemble-enhance"
COMMIT = "8e978149bfe8abab3eb77d965d579a111afdb0ff"  # 2024-12-03 "Support force gaussian prior for CFM model, ..."
HF_REPO = "ResembleAI/resemble-enhance"
HF_REVISION = "4e3510ce4a8391159f665903544c5150bee7b2cb"  # 2023-12-21, the only published weights
HF_FILES = {  # repo file -> (pack file under weights/, SHA-256)
    "enhancer_stage2/hparams.yaml": ("hparams.yaml",
                                     "80c3f15bc5a5b2cacf2c698699a0f6599d62911c0d53e1d6dee895c0d7cbaeac"),
}
CHECKPOINT = ("enhancer_stage2/ds/G/default/mp_rank_00_model_states.pt",
              "f9d035f318de3e6d919bc70cf7ad7d32b4fe92ec5cbe0b30029a27f5db07d9d6", 713176232)
SAFETENSORS = "enhancer_stage2.safetensors"
LICENSE_SHA = "f4f7ca80af15e1d06a99e92e268b4294b116c71e1ca10d7bcc02c36ff22b94b7"  # LICENSE (MIT, Resemble AI)

# The inference path of resemble_enhance at COMMIT, file -> SHA-256 (LF line ends, as in the GitHub archive).
# Left out on purpose: train.py / __main__.py (DeepSpeed, training loop), data/ (training data pipeline), utils/
# (DeepSpeed engine, training loop, plots), enhancer/inference.py + enhancer/download.py (a pickle loader and a
# downloader: the worker builds the model itself from the pack), univnet/discriminator.py (GAN training only).
SOURCES = {
    "__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "common.py": "675da1829bea4d8cac20a253e452dfbe546599c6886f99979d43be2578fa3916",
    "hparams.py": "f0ab1195a3e6a7869e2f1ad3279f064df57717fa6486540375ed816b00290194",
    "melspec.py": "b80ddfad3e0cb10a583eead8436b63729803e3990b6d96601104d688105c32e5",
    "inference.py": "e70f97b2203879185c4c136fbee519cddf65290264f5ac2d8bbb4f9b7e93d32e",
    "denoiser/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "denoiser/denoiser.py": "08fb8ad44cde940ad78776d7ca140dfefb113e172be7515878f39b8b1457d7e3",
    "denoiser/hparams.py": "ab3abc1ca8f2814edd7e5a3461d78637a4c8e6c76ad1cfd2a89f86cf95b428f6",
    "denoiser/unet.py": "13da1f566436e2416ca34010b595a26831fd39c1b1e296db6560fe0df4036aa5",
    "denoiser/inference.py": "986f565b978e35dfc84ab917130165cb74c98dc1bf38545281d64f469c556ac2",
    "enhancer/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "enhancer/enhancer.py": "6e6d6ece0df0f02d94c3fdf12ddd6d569f36bfd21d89f0bc81b7257166a66670",
    "enhancer/hparams.py": "a74036ab7b8a031d7501486a7de2e9a6de9acae6520c91e4c81e4624f8f39c89",
    "enhancer/lcfm/__init__.py": "cb74de38d184a307ca9a9156859a4699daf960300034130660ebc616bf32a1de",
    "enhancer/lcfm/cfm.py": "e2a920d0d0dcbbaef08c6fd8fbba21fa03fc06641224db6941a9327bae3b5db2",
    "enhancer/lcfm/irmae.py": "10ff0e32d24b55caa7b0af02002645621d815a178e05abb7760cdde7d3ec87fd",
    "enhancer/lcfm/lcfm.py": "97ed3982a8c94a7070c9a3295f764610387191776a13fd504279abdcdd475dd5",
    "enhancer/lcfm/wn.py": "649d0c55699a0363e9e9e661b761faed98f6f3f394b022380e4fff547956eb8d",
    "enhancer/univnet/__init__.py": "e217a0bce1ed367d7dd8feedbe2d67a77e99256e161f64a887542a828109ec1a",
    "enhancer/univnet/univnet.py": "c13501d780081ae8d46e2aac80cb9b88c262e053533368d11f8f14b3e31266b7",
    "enhancer/univnet/lvcnet.py": "75a6cd226c087afbc7ebb79c58bd0a0a7e4c5ae4ec70760442e1e1a8ecb672cb",
    "enhancer/univnet/amp.py": "ea3e584f47ae835bfebbd6036b8ef7ed4fe9b01b3559453024256772991f7beb",
    "enhancer/univnet/mrstft.py": "394ce2d1a5ea90bf1922bb02ad849783edc82f1ce868d760d3de33308cb7337e",
    "enhancer/univnet/alias_free_torch/__init__.py": "d5e4587b0a372029705f55ff1c35bf6e08763a483de36e33f391e10af7dd4f71",
    "enhancer/univnet/alias_free_torch/filter.py": "3534e2fe065399c9332541e6f9b600bbef8dde9fe8ad0a753b79b4346d4cd633",
    "enhancer/univnet/alias_free_torch/resample.py": "7f0fcf223b03d260930f86cb21d2a21932ed7930687ca0570b566fc27bb114b2",
}
_PLT = "import matplotlib.pyplot as plt\n"
_PLT_GUARDED = ("try:  # [Voice Studio] training plots only; matplotlib is not installed\n"
                "    import matplotlib.pyplot as plt\n"
                "except ImportError:\n"
                "    plt = None\n")
# file -> [(old, new)]: each `old` must occur exactly once in the pinned file. Only imports change, plus
# Enhancer.summarize (pandas.DataFrame.to_markdown needs `tabulate`; it only feeds an INFO log line).
PATCHES = {
    "hparams.py": [(
        "from omegaconf import OmegaConf\n",
        "try:  # [Voice Studio] only HParams.from_yaml / save use it; the worker reads hparams.yaml with PyYAML\n"
        "    from omegaconf import OmegaConf\n"
        "except ImportError:\n"
        "    OmegaConf = None\n")],
    "denoiser/inference.py": [(
        "from .train import Denoiser, HParams\n",
        "from .denoiser import Denoiser  # [Voice Studio] not .train, which imports DeepSpeed\n"
        "from .hparams import HParams\n")],
    "enhancer/enhancer.py": [
        (_PLT + "import pandas as pd\n", _PLT_GUARDED),
        ("from ..utils.distributed import global_leader_only\nfrom ..utils.train_loop import TrainLoop\n",
         "TrainLoop = None  # [Voice Studio] utils/ (DeepSpeed, training loop) is not vendored; training only\n\n\n"
         "def global_leader_only(fn):  # [Voice Studio] DeepSpeed rank gate of a training plot: a no-op here\n"
         "    return fn\n\n\n"),
        ("        df = pd.DataFrame(rows)\n        return df.to_markdown(index=False)\n",
         "        # [Voice Studio] plain text, not pandas.to_markdown (which needs tabulate)\n"
         "        return \"\\n\".join(f\"{r['name']}: {r['trainable']:,} trainable / {r['total']:,} total\" for r in rows)\n"),
    ],
    "enhancer/lcfm/cfm.py": [
        (_PLT, _PLT_GUARDED),
        # numpy 2.x (the runtimes have 2.5) no longer converts a 1-element 1-D array with float()
        ("        a = float(scipy.optimize.fsolve(lambda a: h(1 / n, a) - 0.5, x0=0))\n",
         "        a = float(scipy.optimize.fsolve(lambda a: h(1 / n, a) - 0.5, x0=0)[0])  # [Voice Studio] numpy 2\n"),
    ],
    "enhancer/lcfm/lcfm.py": [(_PLT, _PLT_GUARDED)],
}
LIBS_LICENSE = "MIT (resemble-enhance); parts adapted under Apache-2.0 (alias-free-torch) and MIT (ParallelWaveGAN, BigVGAN)"
THIRD_PARTY = """libs-restore: third-party components
====================================

site/resemble_enhance is the inference code of Resemble Enhance, vendored from
https://github.com/{repo} at commit {commit} (2024-12-03).
Copyright (c) 2023 Resemble AI, MIT License (LICENSE-resemble-enhance.txt, also site/resemble_enhance/LICENSE).

Only the files the inference needs are included; training, data, DeepSpeed and download modules are not.
Five files carry small patches marked "[Voice Studio]": imports used only for training plots, DeepSpeed and a
pandas summary are guarded or dropped, and one float() of a 1-element numpy array (an error on numpy 2) takes
element [0]. site/PATCHES.diff is the complete difference to the upstream files.

Inside it, as stated in the upstream file headers:
- enhancer/univnet/alias_free_torch/: adapted from https://github.com/junjun3518/alias-free-torch, Apache License
  2.0 (LICENSE-APACHE-2.0.txt).
- enhancer/univnet/mrstft.py: Copyright 2019 Tomoki Hayashi, MIT License (from ParallelWaveGAN).
- enhancer/univnet/amp.py: "Refer from https://github.com/NVIDIA/BigVGAN" (BigVGAN: MIT License).
- enhancer/univnet/lvcnet.py: "refer from https://github.com/zceng/LVCNet".

No GPL or LGPL component is included. No third-party package is installed: torch, torchaudio, numpy, scipy, rich,
tqdm, PyYAML, safetensors and soxr come from the runtime pack.
"""
NOTICE = """Resemble Enhance (https://github.com/{repo}), weights from https://huggingface.co/{hf_repo}
at revision {revision}: the "enhancer_stage2" run (hparams.yaml and ds/G/default/mp_rank_00_model_states.pt).

The DeepSpeed checkpoint's "module" state dict is stored unchanged (fp16) as weights/{safetensors}; nothing else
of the checkpoint (DeepSpeed bookkeeping) is kept.

Copyright (c) 2023 Resemble AI. Code and weights are released under the MIT License (LICENSE.txt; the model card
on Hugging Face declares "license: mit").
"""
UA = {"User-Agent": "voice-studio-pack-builder"}


def run(*command, capture=False):
    print("+", " ".join(map(str, command)), flush=True)
    result = subprocess.run(list(map(str, command)), check=True, capture_output=capture, text=capture)
    return result.stdout if capture else None


def _size(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def _write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".json.writing")
    temporary.write_bytes((json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    temporary.replace(path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _fetch(url: str, timeout: int = 120) -> bytes:
    print(f"  {url}", flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as response:
        return response.read()


def _fetch_to(url: str, target: Path) -> None:
    print(f"  {url} -> {target}", flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as response, \
            open(target, "wb") as sink:
        shutil.copyfileobj(response, sink, 1 << 22)


def _checked(data: bytes, sha256: str, what: str) -> bytes:
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise RuntimeError(f"{what}: SHA-256 {digest}, expected {sha256}")
    return data


def _runtime_python(runtime: Path) -> Path:
    python = runtime / "python" / "python.exe"
    if not python.is_file():
        raise SystemExit(f"runtime Python not found: {python}")
    return python


def _upstream() -> dict:
    """The pinned upstream files, relative path -> bytes, each checked."""
    archive = zipfile.ZipFile(io.BytesIO(_fetch(f"https://github.com/{REPO}/archive/{COMMIT}.zip")))
    prefix = f"resemble-enhance-{COMMIT}/"
    files = {"LICENSE": _checked(archive.read(prefix + "LICENSE"), LICENSE_SHA, "LICENSE")}
    for name, sha256 in SOURCES.items():
        files[name] = _checked(archive.read(prefix + "resemble_enhance/" + name), sha256, name)
    return files


# ---------------------------------------------------------------- model pack

# Run with a runtime's Python: open the DeepSpeed checkpoint with the safe unpickler, keep "module", save safetensors.
CONVERT = r"""
import sys, torch
from safetensors.torch import save_file
state = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
module = state["module"]
assert all(isinstance(v, torch.Tensor) for v in module.values())
save_file({k: v.contiguous() for k, v in module.items()}, sys.argv[2],
          metadata={"source": sys.argv[3], "global_steps": str(state.get("global_steps"))})
print("converted", len(module), "tensors,", sum(v.numel() for v in module.values()), "parameters,",
      sorted({str(v.dtype) for v in module.values()}))
"""


def build_model(packs_dir: Path, python: Path, checkpoint: Path | None, download_dir: Path) -> Path:
    out = packs_dir / "resemble-enhance"
    if out.exists():
        raise SystemExit(f"{out} exists; remove it first")
    staging = packs_dir / ".building-resemble-enhance"
    shutil.rmtree(staging, ignore_errors=True)
    weights = staging / "weights"
    weights.mkdir(parents=True)
    base = f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}/"
    for source, (name, sha256) in HF_FILES.items():
        (weights / name).write_bytes(_checked(_fetch(base + source), sha256, source))
    if checkpoint is None:
        download_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = download_dir / "mp_rank_00_model_states.pt"
        if not checkpoint.is_file() or checkpoint.stat().st_size != CHECKPOINT[2]:
            _fetch_to(base + CHECKPOINT[0], checkpoint)
    digest = _sha256_file(checkpoint)
    if digest != CHECKPOINT[1]:
        raise RuntimeError(f"{checkpoint}: SHA-256 {digest}, expected {CHECKPOINT[1]}")
    run(python, "-I", "-c", CONVERT, checkpoint, weights / SAFETENSORS, f"{HF_REPO}@{HF_REVISION}/{CHECKPOINT[0]}")
    licence = _upstream()["LICENSE"]
    (staging / "LICENSE.txt").write_bytes(licence)
    (staging / "NOTICE.txt").write_bytes(NOTICE.format(repo=REPO, hf_repo=HF_REPO, revision=HF_REVISION,
                                                       safetensors=SAFETENSORS).encode("utf-8"))
    manifest = {"format": 1, "kind": "model", "id": "resemble-enhance",
                "name": "Resemble Enhance (speech restoration)", "engine": "resemble", "role": "restore",
                "requires_libs": "libs-restore", "runtimes": ["torch-cpu", "torch-rocm", "torch-cuda"],
                "license": "MIT", "source": f"https://huggingface.co/{HF_REPO}", "revision": HF_REVISION,
                "code_revision": f"https://github.com/{REPO}@{COMMIT}",
                "weights": "weights", "sample_rate": 48000, "model_rate": 44100,
                "params": {"mode": {"default": "enhance", "choices": ["enhance", "denoise"]},
                           "lambd": {"default": 0.9, "min": 0.0, "max": 1.0},
                           "tau": {"default": 0.5, "min": 0.0, "max": 1.0},
                           "nfe": {"default": 64, "min": 1, "max": 128},
                           "solver": {"default": "midpoint", "choices": ["midpoint", "rk4", "euler"]}},
                "version": VERSION, "size_bytes": 0}
    manifest["size_bytes"] = _size(staging)
    _write_json(staging / "pack.json", manifest)
    staging.rename(out)
    print(f"MODEL PACK READY {out} {manifest['size_bytes'] / 1e6:.1f} MB", flush=True)
    return out


# ---------------------------------------------------------------- libs overlay

# Import the vendored code the way the worker does, build the Enhancer from hparams.yaml and compare its state dict
# with the safetensors header (keys and shapes; nothing is loaded). argv: site, weights folder (may not exist yet).
CHECK = r"""
import sys, dataclasses
from pathlib import Path, PurePosixPath
sys.path.insert(0, sys.argv[1])
import torch, numpy, yaml, resemble_enhance
from resemble_enhance.enhancer.enhancer import Enhancer
from resemble_enhance.enhancer.hparams import HParams
from resemble_enhance.inference import inference_chunk, merge_chunks, remove_weight_norm_recursively
assert torch.__file__.startswith(sys.base_prefix), torch.__file__
assert resemble_enhance.__file__.startswith(sys.argv[1]), resemble_enhance.__file__
for banned in ("deepspeed", "gradio", "celluloid", "ptflops", "omegaconf", "pandas"):  # matplotlib: guarded
    assert banned not in sys.modules, f"{banned} was imported"
weights = Path(sys.argv[2])
fields = {}
if (weights / "hparams.yaml").is_file():
    class Loader(yaml.SafeLoader):
        pass
    Loader.add_constructor("tag:yaml.org,2002:python/object/apply:pathlib.PosixPath",
                           lambda loader, node: PurePosixPath(*loader.construct_sequence(node)))
    fields = yaml.load((weights / "hparams.yaml").read_text(encoding="utf-8"), Loader=Loader)
    fields = {k: tuple(v) if isinstance(v, list) else v for k, v in fields.items()}
model = Enhancer(HParams(**fields))
mine = {k: tuple(v.shape) for k, v in model.state_dict().items()}
if (weights / "enhancer_stage2.safetensors").is_file():
    from safetensors import safe_open
    with safe_open(str(weights / "enhancer_stage2.safetensors"), "pt") as f:
        theirs = {k: tuple(f.get_slice(k).get_shape()) for k in f.keys()}
    # the checkpoint has the old weight_norm names; torch's parametrized weight_norm renames them on load
    rename = lambda k: (k[:-len("weight_g")] + "parametrizations.weight.original0" if k.endswith(".weight_g") else
                        k[:-len("weight_v")] + "parametrizations.weight.original1" if k.endswith(".weight_v") else k)
    theirs = {rename(k): v for k, v in theirs.items()}
    assert mine == theirs, (set(mine) ^ set(theirs), [k for k in mine if k in theirs and mine[k] != theirs[k]])
print("overlay ok", torch.__version__, "resemble_enhance", sum(t.numel() for t in model.parameters()),
      "parameters", "keys match" if (weights / "enhancer_stage2.safetensors").is_file() else "(no weights to compare)")
"""


def build_libs(packs_dir: Path, runtimes: list) -> Path:
    out = packs_dir / "libs-restore"
    if out.exists():
        raise SystemExit(f"{out} exists; remove it first")
    pythons = [_runtime_python(r) for r in runtimes]
    staging = packs_dir / ".building-libs-restore"
    shutil.rmtree(staging, ignore_errors=True)
    package = staging / "site" / "resemble_enhance"
    files = _upstream()
    diff = []
    for name in SOURCES:
        original = files[name].decode("utf-8")
        text = original
        for old, new in PATCHES.get(name, []):
            if text.count(old) != 1:
                raise RuntimeError(f"patch for {name} does not apply: {old!r} found {text.count(old)} times")
            text = text.replace(old, new)
        if text != original:
            diff += difflib.unified_diff(original.splitlines(True), text.splitlines(True),
                                         f"a/resemble_enhance/{name}", f"b/resemble_enhance/{name}")
        target = package / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(text.encode("utf-8"))
    (package / "LICENSE").write_bytes(files["LICENSE"])
    (staging / "site" / "PATCHES.diff").write_bytes("".join(diff).encode("utf-8"))
    (staging / "LICENSE-resemble-enhance.txt").write_bytes(files["LICENSE"])
    # alias_free_torch is Apache-2.0 and upstream ships no copy of the text: the identical text from the runtime
    apache = runtimes[0] / "python" / "Lib" / "site-packages" / "huggingface_hub-0.36.2.dist-info" / "licenses" / "LICENSE"
    text = apache.read_text(encoding="utf-8") if apache.is_file() else ""
    if "Apache License" not in text[:200] or "Version 2.0, January 2004" not in text[:300] \
            or "END OF TERMS AND CONDITIONS" not in text:
        raise RuntimeError(f"no Apache-2.0 licence text at {apache}")
    (staging / "LICENSE-APACHE-2.0.txt").write_bytes(text.encode("utf-8"))
    (staging / "THIRD_PARTY.txt").write_bytes(THIRD_PARTY.format(repo=REPO, commit=COMMIT).encode("utf-8"))
    run(pythons[0], "-I", "-W", "ignore", "-m", "compileall", "-q", "-j", "0", staging / "site")
    weights = packs_dir / "resemble-enhance" / "weights"
    for python in pythons:
        run(python, "-I", "-X", "utf8", "-c", CHECK, staging / "site", weights)
    size = _size(staging)
    manifest = {"format": 1, "kind": "libs", "id": "libs-restore", "name": "Speech restoration libraries",
                "version": VERSION, "engine": "resemble", "site": "site",
                "runtimes": ["torch-cpu", "torch-rocm", "torch-cuda"], "python": "cp312-win_amd64",
                "license": LIBS_LICENSE, "source": f"https://github.com/{REPO}", "revision": COMMIT,
                "packages": 1, "size_bytes": size}
    _write_json(staging / "pack.json", manifest)
    staging.rename(out)
    print(f"LIBS PACK READY {out} {size / 1e6:.2f} MB", flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("what", nargs="?", default="both", choices=["both", "model", "libs"])
    parser.add_argument("--packs-dir", default=str(ROOT / "packs"))
    parser.add_argument("--runtime", action="append",
                        help="runtime pack folder(s) the overlay is checked against; the first also converts the "
                             "checkpoint (default: packs/runtime-torch-cpu, -rocm, -cuda when present)")
    parser.add_argument("--checkpoint", help="an already downloaded mp_rank_00_model_states.pt (SHA-256 checked)")
    parser.add_argument("--download-dir", default=str(Path(tempfile.gettempdir()) / "voicestudio-restore-download"))
    parser.add_argument("--keep-download", action="store_true")
    args = parser.parse_args()
    packs_dir = Path(args.packs_dir).resolve()
    packs_dir.mkdir(parents=True, exist_ok=True)
    runtimes = [Path(r).resolve() for r in args.runtime] if args.runtime else \
        [ROOT / "packs" / f"runtime-torch-{f}" for f in ("cpu", "rocm", "cuda")
         if (ROOT / "packs" / f"runtime-torch-{f}").is_dir()]
    if not runtimes:
        raise SystemExit("no runtime pack to convert the weights / check the overlay with; pass --runtime")
    download_dir = Path(args.download_dir)
    try:
        if args.what in ("both", "model"):
            build_model(packs_dir, _runtime_python(runtimes[0]),
                        Path(args.checkpoint) if args.checkpoint else None, download_dir)
        if args.what in ("both", "libs"):
            build_libs(packs_dir, runtimes)
    finally:
        if not args.keep_download:
            shutil.rmtree(download_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
