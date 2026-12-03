"""DeepFilterNet3 worker: removes background noise (fans, hum, room noise, keyboard) from a voice recording.

Run with the Python of a runtime pack plus the libs-enhance overlay:
    <runtime>/python/python.exe -I -X utf8 -u workers/enhance_worker.py
        --site <packs>/libs-enhance/site --weights <packs>/deepfilternet3/weights --device cpu
The overlay holds the unmodified `deepfilternet` 0.5.6 package (the model code) and loguru; torch, numpy,
scipy, soundfile and soxr come from the runtime. DeepFilterNet's Rust extension (libdf) has no CPython 3.12
wheel, so its signal processing is reproduced in numpy (workers/deepfilter_dsp.py, checked against the real
libdf) and registered as `libdf`; `df.io` (torchaudio file I/O that torchaudio 2.9 removed) is replaced by a
stub because files are read and written here with soundfile. See docs/enhance.md.

The model is small (2.4 M parameters) and runs on the CPU at ~40-50x real time. A long file is streamed through
it in chunks of CHUNK_S seconds: STFT frames, the feature normalisation, the three GRU states and the overlap-add
synthesis all continue from one chunk to the next (each chunk re-reads CONTEXT_FRAMES for the causal
convolutions), so the result equals one pass over the whole file (to float rounding, checked by
tools/test_enhance.py) while memory stays bounded whatever the length: the input is read, averaged to mono
and resampled (soxr, streaming) one second at a time and the output is written as it is produced, so the
worker holds about one chunk of audio (~0.5 GB peak for the process, model and torch included).
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol  # noqa: E402  (redirects stdout before the heavy imports)

parser = argparse.ArgumentParser()
parser.add_argument("--site", required=True, help="site folder of the libs-enhance pack")
parser.add_argument("--weights", required=True, help="weights folder of the deepfilternet3 pack")
parser.add_argument("--device", default="cpu", help="cpu (the model is tiny); cuda:0 works too")
parser.add_argument("--threads", type=int, default=max(1, min(8, (os.cpu_count() or 8) - 2)))
ARGS = parser.parse_args()
SITE, WEIGHTS = Path(ARGS.site), Path(ARGS.weights)
if not SITE.is_dir():
    protocol.fail_startup(f"libs-enhance site folder missing: {SITE}")
sys.path.insert(0, str(SITE))

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

import deepfilter_dsp as dsp  # noqa: E402

protocol.setup_torch(torch, ARGS.device, ARGS.threads)
dsp.WORKERS = ARGS.threads

MODEL_NAME = "DeepFilterNet3"
SAMPLE_RATE = 48000  # the model's rate; every output is 48 kHz mono PCM_24
CHUNK_S = 10.0  # model input per call: ~0.45 GB peak for the process (20 s: 0.65 GB, a few % faster)
CONTEXT_FRAMES = 16  # frames in front of a chunk: the convolutions see 6 frames back (10 ms each)
LOOKAHEAD_FRAMES = 8  # frames after a chunk: the model looks 2 frames ahead
PARAMS = {"atten_lim_db": {"default": None, "min": 0, "max": 100,
                           "help": "null or 0: remove all the noise; e.g. 12: lower it by 12 dB, keep some room"},
          "post_filter": {"default": False, "help": "extra suppression of very noisy passages"}}

_state: dict = {}  # model, params, alpha, widths


def _install_shims() -> None:
    """Let the unmodified deepfilternet package import on CPython 3.12 + torch 2.9 (see the module doc)."""
    sys.modules.setdefault("libdf", dsp)
    if "df.io" not in sys.modules:
        stub = types.ModuleType("df.io")

        def _unused(*_args, **_kwargs):
            raise NotImplementedError("df.io is not available in Voice Studio: files go through soundfile")

        stub.load_audio = stub.save_audio = stub.resample = stub.get_resample_params = _unused
        sys.modules["df.io"] = stub


def _load(ctx):
    if "model" in _state:
        return _state
    config_path = WEIGHTS / "config.ini"
    checkpoints = sorted((WEIGHTS / "checkpoints").glob("model_*.ckpt.best"))
    if not config_path.is_file() or not checkpoints:
        raise FileNotFoundError(f"DeepFilterNet3 weights missing in {WEIGHTS} (config.ini, checkpoints/*.ckpt.best)")
    ctx.progress(f"loading {MODEL_NAME} on {ARGS.device}")
    start = time.monotonic()
    _install_shims()
    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="WARNING")  # df logs every init step at INFO
    from df.config import config
    config.load(str(config_path), config_must_exist=True, allow_defaults=True, allow_reload=True)
    config.set("DEVICE", ARGS.device, str, "train")  # df.modules.get_device() would pick any visible GPU
    from df.model import ModelParams, init_model
    from df.utils import get_norm_alpha
    p = ModelParams()
    widths = dsp.erb_band_widths(p.sr, p.fft_size, p.nb_erb, p.min_nb_freqs)
    df_state = dsp.DF(sr=p.sr, fft_size=p.fft_size, hop_size=p.hop_size, nb_bands=p.nb_erb,
                      min_nb_erb_freqs=p.min_nb_freqs)
    model = init_model(df_state, run_df=True, train_mask=True)
    weights = torch.load(checkpoints[-1], map_location="cpu", weights_only=True)
    weights = {k.replace("clc", "df"): v for k, v in weights.items()}  # as df.checkpoint.read_cp does
    missing, unexpected = model.load_state_dict(weights, strict=False)
    unexpected = [k for k in unexpected if not (k.endswith(".h0") or "erb_comp" in k)]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint does not fit the model: missing {missing}, unexpected {unexpected}")
    model = model.to(ARGS.device).eval()
    if p.sr != SAMPLE_RATE or p.fft_size != 2 * p.hop_size:
        raise RuntimeError(f"unexpected model setup: sr {p.sr}, fft {p.fft_size}, hop {p.hop_size}")
    _state.update(model=model, p=p, widths=widths, alpha=get_norm_alpha(False), nb_df=p.nb_df,
                  pf_default=bool(p.mask_pf))
    ctx.progress(f"model ready in {time.monotonic() - start:.1f} s")
    return _state


# ------------------------------------------------------------------ audio in / out

class _Source:
    """An audio file as a 48 kHz mono stream: read in 1 s blocks, channels averaged, resampled with soxr's
    streaming resampler (the same samples as resampling the whole file), kept only as far back as still needed."""

    def __init__(self, path: Path):
        self.file = sf.SoundFile(str(path))
        self.rate, self.channels = self.file.samplerate, self.file.channels
        self.expected = self.file.frames * SAMPLE_RATE / self.rate  # for progress only
        self.buffer, self.start = np.zeros(0, np.float32), 0  # samples [start, start + len(buffer))
        self.length = None  # known at the end of the file
        self.resampler = None
        if self.rate != SAMPLE_RATE:
            try:
                import soxr  # in every runtime pack (librosa's resampler)
                self.resampler = soxr.ResampleStream(self.rate, SAMPLE_RATE, 1, dtype="float32", quality="VHQ")
            except ImportError:  # pragma: no cover - no streaming resampler: whole file, scipy
                from math import gcd
                from scipy.signal import resample_poly
                whole = self._mono(self.file.read(dtype="float32", always_2d=True))
                g = gcd(self.rate, SAMPLE_RATE)
                self.buffer = resample_poly(whole, SAMPLE_RATE // g, self.rate // g).astype(np.float32)
                self.length = self.buffer.size

    def _mono(self, block: np.ndarray) -> np.ndarray:
        return (block.mean(axis=1) if block.shape[1] > 1 else block[:, 0]).astype(np.float32, copy=False)

    def _pull(self) -> None:
        block = self._mono(self.file.read(self.rate, dtype="float32", always_2d=True))
        last = block.size < self.rate
        if self.resampler is not None:
            block = self.resampler.resample_chunk(block, last=last)
        self.buffer = np.concatenate([self.buffer, block])
        if last:
            self.length = self.start + self.buffer.size

    def ensure(self, end: int) -> None:
        while self.length is None and self.start + self.buffer.size < end:
            self._pull()

    def samples(self, lo: int, hi: int) -> np.ndarray:
        """Samples [lo, hi) at 48 kHz, zeros before 0 and after the end (lo must not be released yet)."""
        self.ensure(hi)
        part = np.zeros(hi - lo, np.float32)
        a = max(lo, self.start)
        b = min(hi, self.start + self.buffer.size)
        if max(lo, 0) < self.start:
            raise RuntimeError(f"samples from {lo} were already released (the buffer starts at {self.start})")
        if b > a:
            part[a - lo:b - lo] = self.buffer[a - self.start:b - self.start]
        return part

    def release(self, before: int) -> None:
        drop = min(max(0, before - self.start), self.buffer.size)
        if drop:
            self.buffer = self.buffer[drop:].copy()
            self.start += drop

    def close(self) -> None:
        self.file.close()


class _Sink:
    """48 kHz mono PCM_24 WAV written as it is produced, to a temporary name replaced at the end."""

    def __init__(self, path: str):
        self.target = Path(path)
        self.target.parent.mkdir(parents=True, exist_ok=True)
        self.temporary = self.target.with_name(self.target.stem + ".writing.wav")
        self.file = sf.SoundFile(str(self.temporary), "w", SAMPLE_RATE, 1, subtype="PCM_24", format="WAV")
        self.written = self.clipped = 0

    def write(self, block: np.ndarray) -> None:
        self.clipped += int(np.count_nonzero(np.abs(block) > 1.0))
        self.file.write(np.clip(block, -1.0, 1.0))
        self.written += block.size

    def finish(self) -> Path:
        self.file.close()
        self.temporary.replace(self.target)
        return self.target

    def abort(self) -> None:
        self.file.close()
        self.temporary.unlink(missing_ok=True)


# ------------------------------------------------------------------ the model, chunk by chunk

def _gru(module, x, h, start: int, split: int):
    """SqueezedGRU_S.forward with a carried state: the recurrence runs from position `start` (the positions before
    are context for the convolutions and come out as zeros) and the state after position split - 1 is returned."""
    y = module.linear_in(x)
    seg = y[:, start:]
    if start < split < y.shape[1]:
        first, h_split = module.gru(seg[:, :split - start], h)
        second, _ = module.gru(seg[:, split - start:], h_split)
        seg = torch.cat([first, second], dim=1)
    else:
        seg, h_split = module.gru(seg, h)
    if start:
        seg = torch.cat([seg.new_zeros(seg.shape[0], start, seg.shape[2]), seg], dim=1)
    out = module.linear_out(seg)
    if module.gru_skip is not None:
        out = out + module.gru_skip(x)
    return out, h_split


def _forward(model, spec, feat_erb, feat_spec, h: dict, start: int, split: int):
    """DfNet.forward of deepfilternet 0.5.6 (df/deepfilternet3.py), with its three GRUs resumable (see _gru).

    Everything else in the model is causal convolution over at most 6 past frames plus a 2-frame look-ahead, so
    a chunk that starts CONTEXT_FRAMES early and resumes the GRU states gives the one-piece result.
    """
    feat_spec = feat_spec.squeeze(1).permute(0, 3, 1, 2)
    feat_erb = model.pad_feat(feat_erb)
    feat_spec = model.pad_feat(feat_spec)
    enc = model.enc
    e0 = enc.erb_conv0(feat_erb)
    e1 = enc.erb_conv1(e0)
    e2 = enc.erb_conv2(e1)
    e3 = enc.erb_conv3(e2)
    c0 = enc.df_conv0(feat_spec)
    c1 = enc.df_conv1(c0)
    cemb = enc.df_fc_emb(c1.permute(0, 2, 3, 1).flatten(2))
    emb = enc.combine(e3.permute(0, 2, 3, 1).flatten(2), cemb)
    emb, h_enc = _gru(enc.emb_gru, emb, h.get("enc"), start, split)

    dec = model.erb_dec
    b, _, t, f8 = e3.shape
    emb_d, h_erb = _gru(dec.emb_gru, emb, h.get("erb"), start, split)
    emb_d = emb_d.view(b, t, f8, -1).permute(0, 3, 1, 2)
    e3 = dec.convt3(dec.conv3p(e3) + emb_d)
    e2 = dec.convt2(dec.conv2p(e2) + e3)
    e1 = dec.convt1(dec.conv1p(e1) + e2)
    m = dec.conv0_out(dec.conv0p(e0) + e1)
    spec_m = model.mask(spec, m)

    dfd = model.df_dec
    c, h_df = _gru(dfd.df_gru, emb, h.get("df"), start, split)
    if dfd.df_skip is not None:
        c = c + dfd.df_skip(emb)
    c0 = dfd.df_convp(c0).permute(0, 2, 3, 1)
    c = dfd.df_out(c).view(b, t, dfd.df_bins, dfd.df_out_ch) + c0
    spec_e = model.df_op(spec.clone(), model.df_out_transform(c))
    spec_e[..., model.nb_df:, :] = spec_m[..., model.nb_df:, :]
    if model.post_filter:
        beta, eps = model.post_filter_beta, 1e-12
        mask = (torch.view_as_complex(spec_e.contiguous()).abs()
                / torch.view_as_complex(spec.contiguous()).abs().add(eps)).clamp(eps, 1)
        mask_sin = mask * torch.sin(np.pi * mask / 2).clamp_min(eps)
        pf = (1 + beta) / (1 + beta * mask.div(mask_sin).pow(2))
        spec_e = spec_e * pf.unsqueeze(-1)
    return spec_e, {"enc": h_enc, "erb": h_erb, "df": h_df}


def _denoise(source: _Source, sink: _Sink, atten_lim_db, post_filter: bool, progress,
             chunk_s: float = CHUNK_S) -> int:
    """DeepFilterNet's enhance(pad=True) on a stream: source (48 kHz mono) -> sink, same length; returns it.

    Frames, feature normalisation, GRU states and synthesis all continue from chunk to chunk, so the result is
    the one-piece result (to float rounding) while only about one chunk of audio is held in memory.
    """
    state = _state
    model, p, widths, alpha, nb_df = state["model"], state["p"], state["widths"], state["alpha"], state["nb_df"]
    n, hop = p.fft_size, p.hop_size
    delay = n - hop  # the STFT round trip delays by n - hop; enhance() pads n samples and cuts this off
    stft, synth = dsp.Stft(n, hop), dsp.Stft(n, hop)
    lim = 10 ** (-abs(float(atten_lim_db)) / 20) if atten_lim_db else None
    model.post_filter = bool(post_filter)
    core = max(1, int(round(chunk_s * SAMPLE_RATE / hop)))
    norms = (dsp.MeanNorm(p.nb_erb, alpha).state, dsp.UnitNorm(nb_df, alpha).state)  # states in front of r0
    hidden: dict = {}  # GRU states in front of the chunk's first core frame
    written = 0  # synthesized samples so far (the delayed stream)
    c0 = 0
    while True:
        source.ensure((c0 + core + LOOKAHEAD_FRAMES) * hop)
        if source.length is not None:  # the end is known: enhance() pads n zeros, analysis drops a partial hop
            frames = (source.length + n) // hop
            if source.length == 0 or c0 >= frames:
                break
            c1, r1 = min(frames, c0 + core), min(frames, c0 + core + LOOKAHEAD_FRAMES)
        else:
            frames, c1 = None, c0 + core
            r1 = c1 + LOOKAHEAD_FRAMES
        r0 = max(0, c0 - CONTEXT_FRAMES)
        spec = stft.frames_of(source.samples(r0 * hop, r1 * hop), source.samples(r0 * hop - delay, r0 * hop))
        mean_norm, unit_norm = dsp.MeanNorm(p.nb_erb, alpha), dsp.UnitNorm(nb_df, alpha)
        mean_norm.state, unit_norm.state = norms[0].copy(), norms[1].copy()
        erb = dsp.erb_db(spec, widths)
        nxt = (c1 - CONTEXT_FRAMES) - r0  # the norm states in front of the next chunk's first frame
        if nxt > 0:
            norms = (mean_norm.trajectory(erb[:nxt])[-1].copy(),
                     dsp._smooth(np.abs(spec[:nxt, :nb_df]).astype(np.float32), unit_norm.state, alpha)[-1].copy())
        erb_feat = mean_norm(erb)
        spec_feat = unit_norm(spec[:, :nb_df])
        with torch.inference_mode():
            spec_t = torch.view_as_real(torch.from_numpy(spec)).unsqueeze(0).unsqueeze(0).to(ARGS.device)
            erb_t = torch.from_numpy(erb_feat).unsqueeze(0).unsqueeze(0).to(ARGS.device)
            feat_t = torch.view_as_real(torch.from_numpy(spec_feat)).unsqueeze(0).unsqueeze(0).to(ARGS.device)
            enhanced, hidden = _forward(model, spec_t, erb_t, feat_t, hidden, c0 - r0, c1 - r0)
            enhanced = torch.view_as_complex(enhanced.squeeze(0).squeeze(0).float().cpu().contiguous()).numpy()
        final = enhanced[c0 - r0:c1 - r0]
        if lim is not None:
            final = spec[c0 - r0:c1 - r0] * lim + final * (1 - lim)
        block = synth.synthesis(final)
        lo, hi = written, written + block.size  # positions in the delayed stream; keep [delay, delay + length)
        end = hi if source.length is None else min(hi, delay + source.length)  # before the end: hi < length
        if end > max(lo, delay):
            sink.write(block[max(lo, delay) - lo:end - lo])
        written = hi
        source.release((c1 - CONTEXT_FRAMES) * hop - delay)
        if progress:
            progress(min(1.0, c1 * hop / max(1.0, source.expected)) if frames is None else c1 / frames)
        c0 = c1
    return sink.written


def info(ctx):
    return {"engine": "deepfilternet3", "model": MODEL_NAME, "torch": torch.__version__, "device": ARGS.device,
            "threads": ARGS.threads, "sample_rate": SAMPLE_RATE, "weights": (WEIGHTS / "config.ini").is_file(),
            "params": PARAMS, "loaded": "model" in _state,
            "chunk_seconds": CHUNK_S}


def enhance(ctx, items: list, params=None):
    """items: [{"in": path, "out": path}]; params: {"atten_lim_db": float|null, "post_filter": bool}.

    Input: anything soundfile reads (WAV, FLAC, OGG...), any rate, mono or multichannel (averaged to mono).
    Output: 48 kHz mono 24-bit PCM WAV of the same duration, written atomically.
    """
    params = params or {}
    atten = params.get("atten_lim_db")
    atten = None if atten in (None, "", 0) else float(atten)
    if atten is not None and not (0 < abs(atten) <= 100):
        raise ValueError(f"atten_lim_db must be null or 0..100 dB, got {atten}")
    post_filter = bool(params.get("post_filter", False))
    chunk_s = max(5.0, float(params.get("chunk_seconds") or CHUNK_S))  # a test knob (tools/test_enhance.py)
    _load(ctx)
    results = []
    for index, item in enumerate(items):
        source, target = item.get("in"), item.get("out")
        if not source or not target:
            raise ValueError(f"item {index + 1}: needs 'in' and 'out'")
        if not Path(source).is_file():
            raise FileNotFoundError(f"item {index + 1}: no such file {source}")
        start = time.monotonic()
        label = f"file {index + 1}/{len(items)}"
        last = [-1]

        def progress(fraction, label=label, last=last):
            percent = int(fraction * 100)
            if percent >= last[0] + 10 or (percent == 100 and last[0] < 100):
                last[0] = percent
                ctx.progress(f"{label}: {percent}%")

        stream = _Source(Path(source))
        sink = None
        try:
            ctx.progress(f"{label}: {Path(source).name}, {stream.expected / SAMPLE_RATE:.1f} s")
            sink = _Sink(target)
            length = _denoise(stream, sink, atten, post_filter, progress, chunk_s)
            if length == 0:
                raise ValueError(f"item {index + 1}: {Path(source).name} has no audio")
            written = sink.finish()
        except BaseException:
            if sink is not None:
                sink.abort()
            raise
        finally:
            stream.close()
        result = {"out": str(written), "rate": SAMPLE_RATE, "duration": round(length / SAMPLE_RATE, 3),
                  "seconds": round(time.monotonic() - start, 3), "in_rate": stream.rate,
                  "in_channels": stream.channels, "atten_lim_db": atten, "post_filter": post_filter}
        if sink.clipped:
            result["warning"] = f"{sink.clipped} samples over full scale were clipped"
        results.append(result)
    return {"files": results}


def unload(ctx):
    _state.clear()
    gc.collect()
    return {"unloaded": True}


protocol.serve({"info": info, "enhance": enhance, "unload": unload})
