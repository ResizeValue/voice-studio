"""Qwen3-TTS worker: VoiceDesign (a voice from a description) and Base (clone a reference).

Run with the Python of a runtime pack (it has `qwen_tts`):
    <runtime>/python/python.exe workers/qwen_worker.py --base <weights> --design <weights> --device cpu
Each 1.7B model loads on first use and stays resident (~4 GB each in bf16).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol  # noqa: E402  (redirects stdout before the heavy imports)

parser = argparse.ArgumentParser()
parser.add_argument("--base", help="weights folder of Qwen3-TTS-12Hz-1.7B-Base (cloning)")
parser.add_argument("--design", help="weights folder of Qwen3-TTS-12Hz-1.7B-VoiceDesign")
parser.add_argument("--device", default="cpu", help="cpu, cuda:0, ...")
parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 8) - 2))
parser.add_argument("--hf-home")
ARGS = parser.parse_args()
if ARGS.hf_home:
    os.environ.setdefault("HF_HOME", ARGS.hf_home)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from qwen_tts import Qwen3TTSModel  # noqa: E402

MODEL_DIRS = {kind: Path(path) for kind, path in (("base", ARGS.base), ("design", ARGS.design)) if path}
if ARGS.device == "cpu":
    torch.set_num_threads(ARGS.threads)
    torch.set_num_interop_threads(1)
else:
    # ROCm: MIOpen's solver search costs ~10 s for every new output length in the speech decoder;
    # without it the decoder takes 0.05-0.5 s (docs/gpu.md).
    torch.backends.cudnn.enabled = False

_loaded: dict = {}  # kind -> model; both 1.7B models fit together (~4 GB each, RAM or VRAM)
_prompts: dict = {}


def _model(kind: str, ctx) -> Qwen3TTSModel:
    if kind in _loaded:
        return _loaded[kind]
    path = MODEL_DIRS.get(kind)
    if path is None:
        raise RuntimeError(f"the Qwen {kind} model pack is not installed")
    if not path.is_dir():
        raise FileNotFoundError(f"model folder missing: {path}")
    ctx.progress(f"loading Qwen {kind} on {ARGS.device}")
    start = time.monotonic()
    model = Qwen3TTSModel.from_pretrained(str(path), device_map=ARGS.device, dtype=getattr(torch, ARGS.dtype),
                                          attn_implementation="sdpa", local_files_only=True)
    _loaded[kind] = model
    ctx.progress(f"model ready in {time.monotonic() - start:.0f} s")
    return model


def _sampling(params: dict) -> dict:
    return {"temperature": float(params.get("temperature", 0.8)), "top_p": float(params.get("top_p", 0.98)),
            "top_k": int(params.get("top_k", 50)), "max_new_tokens": int(params.get("max_new_tokens", 400))}


def _write(path: str, wave, rate: int) -> dict:
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    if not np.isfinite(wave).all() or wave.size == 0 or float(np.max(np.abs(wave))) < 0.002:
        raise ValueError("the model returned silent or invalid audio")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".writing.wav")
    sf.write(temporary, wave, rate, subtype="PCM_24")
    temporary.replace(target)
    return {"path": str(target), "rate": rate, "duration": round(wave.size / rate, 3)}


def info(ctx):
    return {"engine": "qwen3-tts", "torch": torch.__version__, "device": ARGS.device, "dtype": ARGS.dtype,
            "cuda": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "models": {k: v.is_dir() for k, v in MODEL_DIRS.items()},
            "languages": ["Auto", "English", "Chinese", "German", "French", "Spanish", "Italian",
                          "Portuguese", "Russian", "Japanese", "Korean"]}


def design(ctx, text: str, instruct: str, outs: list, language: str = "English", seed: int = 0, params=None):
    """len(outs) candidates of one description in ONE call; they differ by sampling, share the seed."""
    model = _model("design", ctx)
    torch.manual_seed(int(seed))
    start = time.monotonic()
    count = len(outs)
    ctx.progress(f"designing {count} candidate(s)")
    with torch.inference_mode():
        waves, rate = model.generate_voice_design(text=[text] * count, language=[language] * count,
                                                  instruct=[instruct] * count, non_streaming_mode=True,
                                                  **_sampling(params or {}))
    elapsed = round(time.monotonic() - start, 2)
    results = []
    for position, (out, wave) in enumerate(zip(outs, waves)):
        result = _write(out, wave, rate)
        result.update(seed=int(seed), batch_position=position, batch_size=count, seconds=elapsed,
                      model="Qwen3-TTS-1.7B-VoiceDesign")
        results.append(result)
    return {"drafts": results}


def _prompt(model, ref_audio: str, ref_text: str, x_vector_only: bool, ctx):
    key = (hashlib.sha256(Path(ref_audio).read_bytes()).hexdigest(), ref_text, bool(x_vector_only))
    if key not in _prompts:
        ctx.progress("reading the reference voice")
        audio, rate = sf.read(ref_audio, dtype="float32", always_2d=True)
        _prompts[key] = model.create_voice_clone_prompt(ref_audio=(audio.mean(axis=1), rate),
                                                        ref_text=ref_text or None,
                                                        x_vector_only_mode=bool(x_vector_only))[0]
    return _prompts[key]


def clone(ctx, items: list, seed: int = 0, params=None, x_vector_only: bool = False):
    """Generate every item in ONE model call (a batch fills the GPU: 8 lines ~ the time of 1-2).

    items: [{"text", "out", "ref_audio", "ref_text", "language"}] - items may use different voices.
    The batch shares one seed; the same items with the same seed reproduce the same takes.
    """
    model = _model("base", ctx)
    start = time.monotonic()
    with torch.inference_mode():
        prompts = [_prompt(model, i["ref_audio"], i.get("ref_text", ""), x_vector_only, ctx) for i in items]
        ctx.progress(f"generating {len(items)} take(s)")
        torch.manual_seed(int(seed))
        waves, rate = model.generate_voice_clone(text=[i["text"] for i in items],
                                                 language=[i.get("language") or "English" for i in items],
                                                 voice_clone_prompt=prompts, non_streaming_mode=True,
                                                 **_sampling(params or {}))
    if len(waves) != len(items):
        raise RuntimeError("the model returned an incomplete batch")
    elapsed = round(time.monotonic() - start, 2)
    results = []
    for position, (item, wave) in enumerate(zip(items, waves)):
        result = _write(item["out"], wave, rate)
        result.update(seed=int(seed), batch_position=position, batch_size=len(items), seconds=elapsed,
                      model="Qwen3-TTS-1.7B-Base")
        results.append(result)
    return {"takes": results}


def unload(ctx):
    _loaded.clear()
    _prompts.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"unloaded": True}


protocol.serve({"info": info, "design": design, "clone": clone, "unload": unload})
