"""End-to-end check of the noise-removal worker (DeepFilterNet3) through the app's own client (studio.workers.Worker).

    runtimes\\app\\Scripts\\python.exe tools\\test_enhance.py [--out <folder>] [--packs <packs folder>]
        [--runtime cpu|rocm|cuda] [--reference <python with deepfilternet + deepfilterlib>] [--no-long]

1. Noisy inputs from two library voices (library/voices/apc-faction-v1 and bass-male-casting-v1): pink noise at
   5 dB SNR (written as 44.1 kHz stereo WAV), 50 Hz mains hum with harmonics at 10 dB (24 kHz mono WAV) and a
   fan (band noise + blade tones, slowly swelling) at 5 dB (48 kHz mono FLAC), keyboard typing at 10 dB, pink and
   fan again at 0 dB, each
   with silence around the speech; one with a Cyrillic file name.
2. workers/enhance_worker.py on the CPU: first-call latency, speed (x real time), SI-SDR against the clean voice
   before / after, the noise floor in the pauses before / after; atten_lim_db = 12 and the post-filter on one case.
3. A ~10-minute narration (every library voice, looped, noise changing every 40 s; 44.1 kHz stereo FLAC) in a
   fresh worker: speed and the worker's peak memory. A 100 s excerpt is cleaned chunked (default) and in one
   piece: the worker streams the model state across chunks, so the two must agree (difference < -50 dB).
4. Whisper (workers/asr_worker.py, whisper-small, CPU runtime) scores the clean, the noisy and the cleaned take
   against the transcript (voice.json reference_text).
5. --reference: the official DeepFilterNet pipeline (pip deepfilternet 0.5.6 + the Rust deepfilterlib, e.g. a
   CPython 3.11 venv) cleans the 48 kHz inputs too; its output is compared with the worker's (difference in dB).

Before / after WAVs for listening stay in --out; results.json has every number.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for stream in (sys.stdout, sys.stderr):
    stream.reconfigure(encoding="utf-8", errors="backslashreplace")

from studio.workers import Worker  # noqa: E402

RATE = 48000
RUNTIMES = {"cpu": "runtime-torch-cpu", "rocm": "runtime-torch-rocm", "cuda": "runtime-torch-cuda"}
VOICES = ["apc-faction-v1", "bass-male-casting-v1"]
NOISES = {  # name: (SNR dB, file rate, channels, format, subtype)
    "pink": (5.0, 44100, 2, "WAV", "PCM_16"),
    "hum": (10.0, 24000, 1, "WAV", "PCM_16"),
    "fan": (5.0, 48000, 1, "FLAC", "PCM_24"),
    "keys": (10.0, 48000, 1, "WAV", "PCM_24"),  # typing: clicks and thocks, ~7 a second
    "pink0": (0.0, 48000, 1, "WAV", "PCM_16"),  # harder: where the noise costs Whisper words
    "fan0": (0.0, 48000, 1, "WAV", "PCM_16"),
}
PAD_S = 0.75  # silence around each voice line: where the noise floor is measured


# ------------------------------------------------------------------ signals

def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst:
        return x.astype(np.float32)
    g = gcd(src, dst)
    return resample_poly(x, dst // g, src // g, axis=0).astype(np.float32)


def pink(n: int, rng) -> np.ndarray:
    spectrum = rng.standard_normal(n // 2 + 1) + 1j * rng.standard_normal(n // 2 + 1)
    f = np.fft.rfftfreq(n, 1 / RATE)
    spectrum *= 1 / np.sqrt(np.maximum(f, 20.0))
    x = np.fft.irfft(spectrum, n)
    return (x / np.std(x)).astype(np.float32)


def hum(n: int, rng) -> np.ndarray:
    t = np.arange(n) / RATE
    x = np.zeros(n)
    for k in range(1, 21):  # 50 Hz mains with rectifier-like harmonics, odd ones stronger
        amp = (1.0 if k % 2 else 0.45) / k ** 0.8
        drift = 1 + 0.02 * np.sin(2 * np.pi * 0.13 * t + rng.uniform(0, 6.28))
        x += amp * drift * np.sin(2 * np.pi * 50 * k * t + rng.uniform(0, 6.28))
    return (x / np.std(x)).astype(np.float32)


def fan(n: int, rng) -> np.ndarray:
    t = np.arange(n) / RATE
    band = sosfilt(butter(2, [60, 4000], btype="band", fs=RATE, output="sos"), rng.standard_normal(n))
    band = sosfilt(butter(1, 900, btype="low", fs=RATE, output="sos"), band) * 0.7 + band * 0.3
    band /= np.std(band)
    blades = sum(np.sin(2 * np.pi * 87 * k * t + rng.uniform(0, 6.28)) / k for k in range(1, 7))
    x = (band + 0.35 * blades / np.std(blades)) * (1 + 0.15 * np.sin(2 * np.pi * 0.4 * t))
    return (x / np.std(x)).astype(np.float32)


def keys(n: int, rng) -> np.ndarray:
    x = np.zeros(n)
    click_hp = butter(2, 1500, btype="high", fs=RATE, output="sos")
    thock_bp = butter(2, [200, 900], btype="band", fs=RATE, output="sos")
    t = np.arange(int(0.04 * RATE)) / RATE
    at = int(rng.exponential(RATE / 7))
    while at < n - t.size:
        click = sosfilt(click_hp, rng.standard_normal(t.size)) * np.exp(-t / 0.004)
        thock = sosfilt(thock_bp, rng.standard_normal(t.size)) * np.exp(-t / 0.012)
        x[at:at + t.size] += rng.uniform(0.4, 1.0) * (click + 0.8 * thock)
        at += int(rng.exponential(RATE / 7)) + int(0.03 * RATE)
    return (x / np.std(x)).astype(np.float32)


GENERATORS = {"pink": pink, "hum": hum, "fan": fan, "keys": keys, "pink0": pink, "fan0": fan}


def active_power(clean: np.ndarray) -> float:
    frames = clean[:clean.size // 960 * 960].reshape(-1, 960)
    energy = (frames ** 2).mean(axis=1)
    return float(energy[energy > energy.max() * 1e-4].mean())


def mix(clean: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    gain = np.sqrt(active_power(clean) / (np.mean(noise ** 2) * 10 ** (snr_db / 10)))
    return (clean + noise * gain).astype(np.float32)


def si_sdr(estimate: np.ndarray, reference: np.ndarray) -> float:
    n = min(estimate.size, reference.size)
    e, r = estimate[:n].astype(np.float64), reference[:n].astype(np.float64)
    target = np.dot(e, r) / np.dot(r, r) * r
    return float(10 * np.log10(np.sum(target ** 2) / max(np.sum((e - target) ** 2), 1e-20)))


def quiet_mask(clean: np.ndarray) -> np.ndarray:
    """20 ms frames where the clean voice is digital silence (< -70 dBFS)."""
    frames = clean[:clean.size // 960 * 960].reshape(-1, 960)
    return 10 * np.log10((frames ** 2).mean(axis=1) + 1e-20) < -70


def floor_db(x: np.ndarray, mask: np.ndarray) -> float:
    frames = x[:mask.size * 960].reshape(-1, 960)[:mask.size]
    if not mask.any():
        return float("nan")
    return float(10 * np.log10((frames[mask] ** 2).mean() + 1e-20))


def lag(a: np.ndarray, b: np.ndarray, window: int = 2400) -> int:
    """Best alignment of a against b within +-window samples (0 = aligned)."""
    n = min(a.size, b.size, RATE * 10)
    best, best_lag = -1.0, 0
    for shift in range(-window, window + 1, 8):
        x = a[max(0, shift):n + min(0, shift)]
        y = b[max(0, -shift):n - max(0, shift)]
        m = min(x.size, y.size)
        c = float(np.dot(x[:m], y[:m]))
        if c > best:
            best, best_lag = c, shift
    return best_lag


def read48(path: Path) -> np.ndarray:
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return resample(audio.mean(axis=1), rate, RATE)


def peak_working_set(pid: int) -> int:
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    handle = ctypes.windll.kernel32.OpenProcess(0x0410, False, pid)  # QUERY_INFORMATION | VM_READ
    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    try:
        ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
    finally:
        ctypes.windll.kernel32.CloseHandle(handle)
    return int(counters.PeakWorkingSetSize)


# ------------------------------------------------------------------ the test

def make_inputs(out: Path, rng) -> list:
    cases = []
    for voice in VOICES:
        folder = ROOT / "library" / "voices" / voice
        meta = json.loads((folder / "voice.json").read_text(encoding="utf-8"))
        clean, rate = sf.read(str(folder / "reference.wav"), dtype="float32", always_2d=True)
        clean48 = resample(clean.mean(axis=1), rate, RATE)
        pad = np.zeros(int(PAD_S * RATE), np.float32)
        clean48 = np.concatenate([pad, clean48, pad])
        short = voice.split("-")[0]
        sf.write(str(out / f"{short}_clean.wav"), clean48, RATE, subtype="PCM_24")
        for noise, (snr, file_rate, channels, fmt, subtype) in NOISES.items():
            noisy48 = mix(clean48, GENERATORS[noise](clean48.size, rng), snr)
            peak = float(np.max(np.abs(noisy48)))
            if peak > 0.95:  # keep headroom; scale clean the same way for the metrics
                noisy48 *= 0.95 / peak
            data = resample(noisy48, RATE, file_rate)
            if channels == 2:
                data = np.stack([data, data * 0.98], axis=1)
            name = f"{short}_{noise}" if not (short == "apc" and noise == "fan") else "голос_apc_fan"
            path = out / f"{name}_noisy.{fmt.lower()}"
            sf.write(str(path), data, file_rate, format=fmt, subtype=subtype)
            cases.append({"name": name, "voice": voice, "noise": noise, "snr": snr, "input": path,
                          "clean": out / f"{short}_clean.wav", "text": meta["reference_text"],
                          "language": meta.get("language", "English"), "rate": file_rate, "channels": channels})
    return cases


def make_long(out: Path, rng, minutes: float = 10.0) -> tuple:
    lines = []
    for folder in sorted((ROOT / "library" / "voices").iterdir()):
        if (folder / "reference.wav").is_file():
            audio, rate = sf.read(str(folder / "reference.wav"), dtype="float32", always_2d=True)
            lines.append(resample(audio.mean(axis=1), rate, RATE))
    gap = np.zeros(RATE, np.float32)
    pieces, total, i = [], 0, 0
    while total < minutes * 60 * RATE:
        pieces += [lines[i % len(lines)], gap]
        total += lines[i % len(lines)].size + gap.size
        i += 1
    clean = np.concatenate(pieces)
    speech = active_power(clean)
    noise = np.zeros(clean.size, np.float32)
    segment = 40 * RATE
    ramp = np.linspace(0, 1, RATE, dtype=np.float32)
    for k, start in enumerate(range(0, clean.size, segment)):
        kind = ["pink", "hum", "fan"][k % 3]
        snr = NOISES[kind][0]
        n = min(segment + RATE, clean.size - start)
        part = GENERATORS[kind](n, rng) * np.sqrt(speech / 10 ** (snr / 10))
        if start:
            part[:RATE] *= ramp[:min(RATE, n)]
        if start + segment < clean.size:
            part[segment:] *= ramp[::-1][:n - segment]
        noise[start:start + n] += part
    noisy = clean + noise
    noisy *= 0.9 / float(np.max(np.abs(noisy)))
    clean_scaled = clean * (0.9 / float(np.max(np.abs(clean + noise))))
    path = out / "long_noisy.flac"
    stereo = resample(noisy, RATE, 44100)
    sf.write(str(path), np.stack([stereo, stereo], axis=1), 44100, format="FLAC", subtype="PCM_16")
    excerpt = out / "seam_noisy.wav"
    sf.write(str(excerpt), noisy[:100 * RATE], RATE, subtype="FLOAT")
    return path, clean_scaled, excerpt


def reference_run(python: str, weights: Path, jobs: list) -> None:
    """Official DeepFilterNet 0.5.6 (with the Rust libdf) on 48 kHz mono files: [(in, out, atten, pf)]."""
    script = r"""
import json, sys, numpy as np, soundfile as sf, torch
from df.enhance import init_df, enhance
weights, jobs = sys.argv[1], json.loads(sys.argv[2])
models = {}
for src, dst, atten, pf in jobs:
    if pf not in models:
        models[pf] = init_df(weights, post_filter=pf, log_level="ERROR", log_file=None)
    model, state, _ = models[pf]
    audio, rate = sf.read(src, dtype="float32", always_2d=True)
    assert rate == 48000, rate
    out = enhance(model, state, torch.from_numpy(audio.mean(axis=1)[None].copy()), atten_lim_db=atten)
    sf.write(dst, out[0].numpy(), 48000, subtype="FLOAT")
    print("reference", dst, flush=True)
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONIOENCODING"}
    subprocess.run([python, "-I", "-X", "utf8", "-c", script, str(weights), json.dumps([[str(a), str(b), c, d] for a, b, c, d in jobs])],
                   check=True, env=env)


def diff_db(a: np.ndarray, b: np.ndarray) -> float:
    """Level of the difference relative to b, in dB (more negative = closer)."""
    n = min(a.size, b.size)
    return float(10 * np.log10(np.sum((a[:n] - b[:n]) ** 2) / max(np.sum(b[:n] ** 2), 1e-20) + 1e-20))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "runtimes" / "bench" / "enhance"))
    parser.add_argument("--packs", default=str(ROOT / "packs"))
    parser.add_argument("--runtime", default="cpu", choices=RUNTIMES)
    parser.add_argument("--reference", help="a Python with deepfilternet 0.5.6 + deepfilterlib (CPython <= 3.11)")
    parser.add_argument("--no-long", action="store_true")
    args = parser.parse_args()
    out, packs = Path(args.out), Path(args.packs)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.pop("PYTHONIOENCODING", None)  # the app does not set it: encoding bugs must show
    weights = packs / "deepfilternet3" / "weights"
    python = str(ROOT / "packs" / RUNTIMES[args.runtime] / "python" / "python.exe")
    spec = {"python": python, "worker": str(ROOT / "workers" / "enhance_worker.py"),
            "args": ["--site", str(packs / "libs-enhance" / "site"), "--weights", str(weights), "--device", "cpu"]}
    rng = np.random.default_rng(20261203)
    results = {"runtime": args.runtime, "cases": [], "variants": []}
    failures = []

    print("making inputs ...", flush=True)
    cases = make_inputs(out, rng)

    worker = Worker("enhance_test", spec)
    try:
        start = time.monotonic()
        info = worker.call("info")
        results["start_info_s"] = round(time.monotonic() - start, 2)
        print(f"start + info: {results['start_info_s']} s; torch {info['torch']}, threads {info['threads']}")
        first = True
        for case in cases:
            target = out / f"{case['name']}_cleaned.wav"
            start = time.monotonic()
            reply = worker.call("enhance", {"items": [{"in": str(case["input"]), "out": str(target)}]})
            wall = time.monotonic() - start
            item = reply["files"][0]
            if first:
                results["first_call_s"] = round(wall, 2)
                first = False
            clean = read48(case["clean"])
            noisy = read48(case["input"])
            cleaned, rate = sf.read(str(target), dtype="float32")
            info_out = sf.info(str(target))
            assert rate == RATE and info_out.channels == 1 and info_out.subtype == "PCM_24", info_out
            if abs(cleaned.size - noisy.size) > 2:
                failures.append(f"{case['name']}: length {cleaned.size} vs input {noisy.size}")
            mask = quiet_mask(clean)
            row = {"name": case["name"], "noise": case["noise"], "snr_in": case["snr"],
                   "input": f"{case['rate']} Hz x{case['channels']}", "audio_s": item["duration"],
                   "seconds": item["seconds"], "x_realtime": round(item["duration"] / item["seconds"], 1),
                   "si_sdr_noisy": round(si_sdr(noisy, clean), 2), "si_sdr_cleaned": round(si_sdr(cleaned, clean), 2),
                   "floor_noisy_db": round(floor_db(noisy, mask), 1), "floor_cleaned_db": round(floor_db(cleaned, mask), 1),
                   "lag_samples": lag(cleaned, clean), "out": str(target)}
            results["cases"].append(row)
            print(f"  {row['name']:16} {row['input']:12} SI-SDR {row['si_sdr_noisy']:6.2f} -> {row['si_sdr_cleaned']:6.2f} dB"
                  f"  floor {row['floor_noisy_db']:6.1f} -> {row['floor_cleaned_db']:6.1f} dBFS"
                  f"  {row['x_realtime']:5.1f}x RT  lag {row['lag_samples']}", flush=True)
        # the two parameters: on one 5 dB case, and atten_lim_db = 20 on the 0 dB cases (where Whisper suffers)
        variants = [("bass_pink", "atten12", {"atten_lim_db": 12}), ("bass_pink", "postfilter", {"post_filter": True}),
                    ("bass_pink", "atten12_postfilter", {"atten_lim_db": 12, "post_filter": True})]
        variants += [(c["name"], "atten20", {"atten_lim_db": 20}) for c in cases if c["snr"] <= 0]
        for name, label, params in variants:
            case = next(c for c in cases if c["name"] == name)
            clean, noisy = read48(case["clean"]), read48(case["input"])
            mask = quiet_mask(clean)
            target = out / f"{name}_cleaned_{label}.wav"
            worker.call("enhance", {"items": [{"in": str(case["input"]), "out": str(target)}], "params": params})
            cleaned, _ = sf.read(str(target), dtype="float32")
            row = {"name": f"{name} {label}", "case": name, "params": params,
                   "si_sdr_noisy": round(si_sdr(noisy, clean), 2), "si_sdr_cleaned": round(si_sdr(cleaned, clean), 2),
                   "floor_cleaned_db": round(floor_db(cleaned, mask), 1),
                   "floor_noisy_db": round(floor_db(noisy, mask), 1), "out": str(target)}
            results["variants"].append(row)
            print(f"  {row['name']:30} SI-SDR {row['si_sdr_noisy']:6.2f} -> {row['si_sdr_cleaned']:6.2f} dB  floor "
                  f"{row['floor_noisy_db']} -> {row['floor_cleaned_db']} dBFS", flush=True)
        try:
            worker.call("enhance", {"items": [{"in": str(out / "missing.wav"), "out": str(out / "x.wav")}]})
            failures.append("a missing input did not fail")
        except Exception as error:
            print(f"  missing input refused: {error}")
        results["peak_working_set_mb_short"] = round(peak_working_set(worker._process.pid) / 2 ** 20)
        print("  unload:", worker.call("unload"))
    finally:
        worker.stop()

    if not args.no_long:
        print("making the long input ...", flush=True)
        long_path, long_clean, seam_path = make_long(out, rng)
        worker = Worker("enhance_test_long", spec)
        try:
            chunk_s = float(worker.call("info")["chunk_seconds"])
            base = peak_working_set(worker._process.pid)
            start = time.monotonic()
            reply = worker.call("enhance", {"items": [{"in": str(long_path), "out": str(out / "long_cleaned.wav")}]},
                                on_progress=lambda text: print("   ..", text, flush=True))
            wall = time.monotonic() - start
            item = reply["files"][0]
            peak = peak_working_set(worker._process.pid)
            cleaned, _ = sf.read(str(out / "long_cleaned.wav"), dtype="float32")
            noisy = read48(long_path)
            results["long"] = {"audio_s": item["duration"], "seconds": item["seconds"], "wall_s": round(wall, 1),
                               "x_realtime": round(item["duration"] / item["seconds"], 1),
                               "peak_working_set_mb": round(peak / 2 ** 20), "idle_working_set_mb": round(base / 2 ** 20),
                               "si_sdr_noisy": round(si_sdr(noisy, long_clean), 2),
                               "si_sdr_cleaned": round(si_sdr(cleaned, long_clean), 2),
                               "floor_noisy_db": round(floor_db(noisy, quiet_mask(long_clean)), 1),
                               "floor_cleaned_db": round(floor_db(cleaned, quiet_mask(long_clean)), 1)}
            print("  long:", json.dumps(results["long"]), flush=True)
            # seams: the 100 s excerpt chunked (30 s chunks) and in one piece
            chunked, whole = out / "seam_cleaned_chunked.wav", out / "seam_cleaned_whole.wav"
            worker.call("enhance", {"items": [{"in": str(seam_path), "out": str(chunked)}]})
            worker.call("enhance", {"items": [{"in": str(seam_path), "out": str(whole)}],
                                    "params": {"chunk_seconds": 1000}})
            a, _ = sf.read(str(chunked), dtype="float32")
            b, _ = sf.read(str(whole), dtype="float32")
            joins = []
            for t in np.arange(chunk_s, 100, chunk_s):
                lo, hi = int((t - 0.5) * RATE), int((t + 0.5) * RATE)
                joins.append(round(diff_db(a[lo:hi], b[lo:hi]), 1))
            results["seam"] = {"diff_db_overall": round(diff_db(a, b), 1), "diff_db_at_joins": joins,
                               "max_abs_diff": float(np.max(np.abs(a - b)))}
            print("  seam (chunked vs one piece):", json.dumps(results["seam"]), flush=True)
            if max(joins) > -50:
                failures.append(f"chunk joins differ from the one-piece result by {max(joins)} dB")
        finally:
            worker.stop()

    if args.reference:
        print("official DeepFilterNet for comparison ...", flush=True)
        jobs = []
        for case in cases:
            if case["rate"] == RATE and case["channels"] == 1:
                jobs.append((case["input"], out / f"ref_{case['name']}.wav", None, False))
        bass = next(c for c in cases if c["name"] == "bass_pink")
        mono48 = out / "ref_bass_pink_input48.wav"
        sf.write(str(mono48), read48(bass["input"]), RATE, subtype="FLOAT")
        jobs += [(mono48, out / "ref_bass_pink_atten12_postfilter.wav", 12, True)]
        if not args.no_long:
            jobs.append((out / "seam_noisy.wav", out / "ref_seam.wav", None, False))
        reference_run(args.reference, weights, jobs)
        compare = []
        worker = Worker("enhance_test_ref", spec)
        try:
            for src, dst, atten, pf in jobs:
                mine = out / f"mine_{Path(dst).name}"
                params = {"atten_lim_db": atten, "post_filter": pf}
                worker.call("enhance", {"items": [{"in": str(src), "out": str(mine)}], "params": params})
                pairs = [("chunked", mine)]
                if Path(src).name == "seam_noisy.wav":
                    whole = out / "mine_ref_seam_whole.wav"
                    worker.call("enhance", {"items": [{"in": str(src), "out": str(whole)}],
                                            "params": {**params, "chunk_seconds": 1000}})
                    pairs.append(("one piece", whole))
                theirs, _ = sf.read(str(dst), dtype="float32")
                for label, path in pairs:
                    ours, _ = sf.read(str(path), dtype="float32")
                    compare.append({"file": Path(dst).name, "worker": label, "diff_db": round(diff_db(ours, theirs), 1),
                                    "max_abs_diff": float(np.max(np.abs(ours[:theirs.size] - theirs[:ours.size])))})
                    print(f"  {Path(dst).name:40} {label:9} worker vs official: {compare[-1]['diff_db']} dB, "
                          f"max |diff| {compare[-1]['max_abs_diff']:.2e}", flush=True)
                    path.unlink()
                Path(dst).unlink()
        finally:
            worker.stop()
        mono48.unlink(missing_ok=True)
        results["reference"] = compare

    print("Whisper word check ...", flush=True)
    asr = Worker("enhance_test_asr", {"python": str(ROOT / "packs" / "runtime-torch-cpu" / "python" / "python.exe"),
                                      "worker": str(ROOT / "workers" / "asr_worker.py"),
                                      "args": ["--model-dir", str(ROOT / "packs" / "whisper-small" / "weights"),
                                               "--device", "cpu"]})
    try:
        for case, row in zip(cases, results["cases"]):
            scores = {}
            for label, path in (("clean", case["clean"]), ("noisy", case["input"]), ("cleaned", Path(row["out"]))):
                heard = asr.call("check", {"path": str(path), "text": case["text"], "language": case["language"]})
                scores[label] = heard["score"]
                scores[f"{label}_heard"] = heard["heard"]
            row["whisper"] = scores
            print(f"  {case['name']:16} clean {scores['clean']:.3f}  noisy {scores['noisy']:.3f}  "
                  f"cleaned {scores['cleaned']:.3f}", flush=True)
        for row in results["variants"]:
            case = next(c for c in cases if c["name"] == row["case"])
            row["whisper"] = asr.call("check", {"path": row["out"], "text": case["text"], "language": case["language"]})
            print(f"  {row['name']:30} {row['whisper']['score']:.3f}  {row['whisper']['heard']}", flush=True)
    finally:
        asr.stop()
    results["whisper_mean"] = {}
    for group, rows in (("5-10 dB", [r for r in results["cases"] if r["snr_in"] > 0]),
                        ("0 dB", [r for r in results["cases"] if r["snr_in"] <= 0])):
        means = {k: round(float(np.mean([r["whisper"][k] for r in rows])), 3) for k in ("clean", "noisy", "cleaned")}
        atten = [v["whisper"]["score"] for v in results["variants"] if v["name"].endswith("atten20")
                 and any(v["case"] == r["name"] for r in rows)]
        if atten:
            means["cleaned_atten20"] = round(float(np.mean(atten)), 3)
        results["whisper_mean"][group] = means
        print(f"  mean word score, {group} SNR: {json.dumps(means)}")
    gate = results["whisper_mean"]["5-10 dB"]
    if gate["cleaned"] + 0.01 < gate["noisy"]:  # at 0 dB full removal can cost words: reported, not gated
        failures.append(f"Whisper hears the cleaned 5-10 dB files worse ({gate['cleaned']} < {gate['noisy']})")

    for name in ("seam_noisy.wav", "seam_cleaned_whole.wav", "seam_cleaned_chunked.wav"):  # long_* has the same
        (out / name).unlink(missing_ok=True)
    (out / "results.json").write_bytes(json.dumps(results, ensure_ascii=False, indent=2).encode("utf-8"))
    print("\n| case | input | SI-SDR noisy -> cleaned (dB) | pause floor noisy -> cleaned (dBFS) | x real time | Whisper noisy -> cleaned |")
    print("|---|---|---|---|---|---|")
    for row in results["cases"]:
        w = row.get("whisper", {})
        print(f"| {row['name']} ({row['noise']}, {row['snr_in']:.0f} dB) | {row['input']} | {row['si_sdr_noisy']} -> "
              f"{row['si_sdr_cleaned']} | {row['floor_noisy_db']} -> {row['floor_cleaned_db']} | {row['x_realtime']} | "
              f"{w.get('noisy', 0):.3f} -> {w.get('cleaned', 0):.3f} |")
    print(f"\nwavs and results.json in {out}")
    if failures:
        print("FAILURES:\n  " + "\n  ".join(failures))
        sys.exit(1)


if __name__ == "__main__":
    main()
