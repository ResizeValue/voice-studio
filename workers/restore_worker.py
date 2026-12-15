"""Resemble Enhance worker: AI speech restoration of a voice recording (denoise, or denoise + enhance).

Run with the Python of a runtime pack plus the libs-restore overlay:
    <runtime>/python/python.exe -I -X utf8 -u workers/restore_worker.py
        --site <packs>/libs-restore/site --weights <packs>/resemble-enhance/weights --device cuda:0|cpu
The overlay holds only the inference code of resemble_enhance (vendored at a pinned commit, a few imports guarded:
tools/build_restore_packs.py); torch, torchaudio, numpy, PyYAML, safetensors, soundfile and soxr come from the
runtime. The weights are the published enhancer_stage2 state dict, stored as safetensors (no pickle is loaded).
See docs/restore.md.

Two modes, as upstream's two entry points:
- "denoise": the UNet denoiser alone (separates the voice from noise; ~5 % of the model, fast).
- "enhance": the denoiser blended in by `lambd`, then the latent conditional flow matching model (`nfe` solver
  steps, prior temperature `tau`) and the UnivNet vocoder: restores distortion and bandwidth, regenerating the
  voice at 44.1 kHz. Heavy: 356 M parameters, ~nfe/2 network passes per chunk with the midpoint solver.

Audio path: the input (any rate soundfile reads, channels averaged) is resampled to the model's 44.1 kHz with soxr,
cut into chunks overlapping by 1 s (30 s as upstream on a GPU with room; 10 s on the CPU, see _chunk_seconds: the
memory peak grows with the chunk) and restored chunk by chunk exactly as upstream's inference() does
(each chunk peak-normalised and restored, then merged with upstream's merge_chunks: the overlaps are aligned by
mel cross-correlation and cross-faded). The result is resampled to 48 kHz and cut to the input's duration, and
written as 48 kHz mono PCM_24.
"""
from __future__ import annotations

import argparse
import dataclasses
import gc
import os
import sys
import time
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol  # noqa: E402  (redirects stdout before the heavy imports)

parser = argparse.ArgumentParser()
parser.add_argument("--site", required=True, help="site folder of the libs-restore pack")
parser.add_argument("--weights", required=True, help="weights folder of the resemble-enhance pack")
parser.add_argument("--device", default="cpu", help="cpu or cuda:0 (a ROCm or CUDA runtime)")
parser.add_argument("--threads", type=int, default=max(1, min(8, (os.cpu_count() or 8) - 2)))
ARGS = parser.parse_args()
SITE, WEIGHTS = Path(ARGS.site), Path(ARGS.weights)
if not SITE.is_dir():
    protocol.fail_startup(f"libs-restore site folder missing: {SITE}")
sys.path.insert(0, str(SITE))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import soxr  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

protocol.setup_torch(torch, ARGS.device, ARGS.threads)  # ROCm: MIOpen (cudnn) stays OFF, never re-enable it

MODEL_NAME = "Resemble Enhance (enhancer_stage2)"
SAMPLE_RATE = 48000  # every output is 48 kHz mono PCM_24
MODEL_RATE = 44100  # the model's own rate (hparams wav_rate, checked at load)
OVERLAP_S = 1.0  # upstream inference(): 30 s chunks, 1 s overlap


def _chunk_seconds() -> float:
    """Chunk length by memory. Enhance mode's peak grows with the chunk: the UnivNet vocoder predicts a conv kernel
    per mel frame (~0.45 GB/s of chunk on the CPU: 14 GB at 30 s, 5.2 GB at 10 s; ~0.25 GB/s of VRAM on the GPU,
    8.8 GB at 30 s with the 1.4 GB model). CPU: 10 s. GPU: upstream's 30 s where the card has room, less on small cards."""
    if ARGS.device == "cpu":
        return 10.0
    total_gb = torch.cuda.get_device_properties(torch.device(ARGS.device)).total_memory / 2 ** 30
    return float(min(30, max(10, int((total_gb - 2.5) / 0.25 / 5) * 5)))


CHUNK_S = _chunk_seconds()
MIN_S = 0.5  # shorter inputs are padded with silence (the STFT's reflect padding needs ~1024 samples)
SAFETENSORS = "enhancer_stage2.safetensors"
SOLVERS = ("midpoint", "rk4", "euler")
PARAMS = {"mode": {"default": "enhance", "choices": ["enhance", "denoise"],
                   "help": "denoise: noise removal only (fast); enhance: also restores distortion and bandwidth"},
          "lambd": {"default": 0.9, "min": 0.0, "max": 1.0, "help": "enhance: how much of the denoiser to apply first"},
          "tau": {"default": 0.5, "min": 0.0, "max": 1.0, "help": "enhance: prior temperature"},
          "nfe": {"default": 64, "min": 1, "max": 128, "help": "enhance: solver function evaluations (speed vs quality)"},
          "solver": {"default": "midpoint", "choices": list(SOLVERS), "help": "enhance: ODE solver"}}

_state: dict = {}  # model, hp


def _read_hparams(path: Path) -> dict:
    """hparams.yaml as HParams fields. Upstream reads it with OmegaConf; the file has PosixPath tags (training data
    folders, unused here), so it is read with a safe PyYAML loader that maps them to PurePosixPath."""
    class Loader(yaml.SafeLoader):
        pass

    Loader.add_constructor("tag:yaml.org,2002:python/object/apply:pathlib.PosixPath",
                           lambda loader, node: PurePosixPath(*loader.construct_sequence(node)))
    fields = yaml.load(path.read_text(encoding="utf-8"), Loader=Loader) or {}
    return {k: tuple(v) if isinstance(v, list) else v for k, v in fields.items()}


def _load(ctx):
    if "model" in _state:
        return _state
    hparams, weights = WEIGHTS / "hparams.yaml", WEIGHTS / SAFETENSORS
    if not hparams.is_file() or not weights.is_file():
        raise FileNotFoundError(f"Resemble Enhance weights missing in {WEIGHTS} (hparams.yaml, {SAFETENSORS})")
    ctx.progress(f"loading {MODEL_NAME} on {ARGS.device}")
    start = time.monotonic()
    from safetensors.torch import load_file
    from resemble_enhance.enhancer.enhancer import Enhancer
    from resemble_enhance.enhancer.hparams import HParams
    from resemble_enhance.inference import remove_weight_norm_recursively
    known = {f.name for f in dataclasses.fields(HParams)}
    fields = _read_hparams(hparams)
    unknown = sorted(set(fields) - known)
    if unknown:
        raise RuntimeError(f"hparams.yaml has fields this code does not know: {unknown}")
    # the stage-2 state dict holds every part; nothing may be loaded from training run folders
    hp = HParams(**{**fields, "enhancer_stage1_run_dir": None, "denoiser_run_dir": None})
    if hp.wav_rate != MODEL_RATE:
        raise RuntimeError(f"unexpected model rate {hp.wav_rate}")
    model = Enhancer(hp)
    state = load_file(str(weights), device="cpu")  # fp16; copied into the fp32 model
    model.load_state_dict(state, strict=True)  # torch maps the old weight_g / weight_v names itself
    del state
    remove_weight_norm_recursively(model)  # as upstream inference() does, once
    model = model.eval().to(ARGS.device)
    gc.collect()
    _state.update(model=model, hp=hp)
    ctx.progress(f"model ready in {time.monotonic() - start:.1f} s")
    return _state


def _read(path: Path):
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1) if audio.shape[1] > 1 else audio[:, 0]
    return np.ascontiguousarray(mono, dtype=np.float32), rate, audio.shape[1]


def _restore(net, wav: np.ndarray, progress, chunk_s: float) -> np.ndarray:
    """upstream inference() on 44.1 kHz mono audio (already at the model's rate), with progress per chunk."""
    from resemble_enhance.inference import inference_chunk, merge_chunks
    length = wav.size
    padded = max(length, int(MIN_S * MODEL_RATE))
    dwav = torch.from_numpy(np.pad(wav, (0, padded - length)))
    chunk = int(MODEL_RATE * chunk_s)
    overlap = int(MODEL_RATE * OVERLAP_S)
    hop = chunk - overlap
    # upstream walks range(0, n, hop); a last chunk that lies wholly inside the previous chunk's overlap adds nothing
    # (and one shorter than the STFT window would fail), so it is skipped: the previous chunk then ends the merge
    starts = [s for s in range(0, padded, hop) if s == 0 or s + overlap < padded]
    chunks = []
    for index, s in enumerate(starts):
        chunks.append(inference_chunk(net, dwav[s:s + chunk], MODEL_RATE, ARGS.device))
        progress(index + 1, len(starts))
    if len(chunks) == 1:  # merge_chunks would fade a lone chunk out over its last second (29-30 s)
        return chunks[0][:length].float().numpy()
    out = merge_chunks(chunks, chunk, hop, sr=MODEL_RATE, length=padded)
    return out[:length].float().numpy()


def _write(path: str, audio: np.ndarray) -> tuple[Path, int]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.stem + ".writing.wav")
    clipped = int(np.count_nonzero(np.abs(audio) > 1.0))
    try:
        sf.write(str(temporary), np.clip(audio, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_24", format="WAV")
        temporary.replace(target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return target, clipped


def info(ctx):
    return {"engine": "resemble-enhance", "model": MODEL_NAME, "torch": torch.__version__, "device": ARGS.device,
            "threads": ARGS.threads, "sample_rate": SAMPLE_RATE, "model_rate": MODEL_RATE,
            "weights": (WEIGHTS / SAFETENSORS).is_file(), "params": PARAMS, "loaded": "model" in _state,
            "chunk_seconds": CHUNK_S, "overlap_seconds": OVERLAP_S}


def restore(ctx, items: list, params=None):
    """items: [{"in": path, "out": path}];
    params: {"mode": "enhance"|"denoise", "lambd": 0..1, "tau": 0..1, "nfe": 1..128, "solver": "midpoint"|"rk4"|"euler"}.

    Input: anything soundfile reads, any rate, mono or multichannel (averaged to mono).
    Output: 48 kHz mono 24-bit PCM WAV of the input's duration, written atomically.
    """
    params = params or {}
    mode = params.get("mode") or "enhance"
    if mode not in ("enhance", "denoise"):
        raise ValueError(f"mode must be 'enhance' or 'denoise', got {mode!r}")
    lambd = float(params.get("lambd", 0.9) if params.get("lambd") is not None else 0.9)
    tau = float(params.get("tau", 0.5) if params.get("tau") is not None else 0.5)
    nfe = int(params.get("nfe") or 64)
    solver = params.get("solver") or "midpoint"
    if not 0 <= lambd <= 1:
        raise ValueError(f"lambd must be 0..1, got {lambd}")
    if not 0 <= tau <= 1:
        raise ValueError(f"tau must be 0..1, got {tau}")
    if not 0 < nfe <= 128:
        raise ValueError(f"nfe must be 1..128, got {nfe}")
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")
    chunk_s = max(5.0, float(params.get("chunk_seconds") or CHUNK_S))  # a test knob
    state = _load(ctx)
    model = state["model"]
    if mode == "enhance":
        model.configurate_(nfe=nfe, solver=solver, lambd=lambd, tau=tau)
        net = model
    else:
        net = model.denoiser
    gpu = ARGS.device != "cpu"
    results = []
    for index, item in enumerate(items):
        source, target = item.get("in"), item.get("out")
        if not source or not target:
            raise ValueError(f"item {index + 1}: needs 'in' and 'out'")
        if not Path(source).is_file():
            raise FileNotFoundError(f"item {index + 1}: no such file {source}")
        start = time.monotonic()
        label = f"file {index + 1}/{len(items)}"
        wav, rate, channels = _read(Path(source))
        if wav.size == 0:
            raise ValueError(f"item {index + 1}: {Path(source).name} has no audio")
        duration = wav.size / rate
        ctx.progress(f"{label}: {Path(source).name}, {duration:.1f} s, {mode}")
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(0)  # the vocoder's noise input: the same file gives the same take
        model_in = wav if rate == MODEL_RATE else soxr.resample(wav, rate, MODEL_RATE, quality="VHQ")
        restored = _restore(net, np.ascontiguousarray(model_in, dtype=np.float32),
                            lambda done, total: ctx.progress(f"{label}: chunk {done}/{total}"), chunk_s)
        out = soxr.resample(restored, MODEL_RATE, SAMPLE_RATE, quality="VHQ")
        want = int(round(wav.size * SAMPLE_RATE / rate))  # the input's duration at 48 kHz
        out = out[:want] if out.size >= want else np.pad(out, (0, want - out.size))
        written, clipped = _write(target, out.astype(np.float32))
        result = {"out": str(written), "rate": SAMPLE_RATE, "duration": round(want / SAMPLE_RATE, 3),
                  "seconds": round(time.monotonic() - start, 3), "in_rate": rate, "in_channels": channels,
                  "mode": mode}
        if mode == "enhance":
            result.update(lambd=lambd, tau=tau, nfe=nfe, solver=solver)
        if gpu:
            result["gpu_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
        if clipped:
            result["warning"] = f"{clipped} samples over full scale were clipped"
        results.append(result)
    return {"files": results}


def unload(ctx):
    _state.clear()
    try:  # Enhancer() builds its denoiser through a functools.cache: drop that reference too
        from resemble_enhance.denoiser.inference import load_denoiser
        load_denoiser.cache_clear()
    except ImportError:
        pass
    gc.collect()
    if ARGS.device != "cpu":
        torch.cuda.empty_cache()
    return {"unloaded": True}


protocol.serve({"info": info, "restore": restore, "unload": unload})
