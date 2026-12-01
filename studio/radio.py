"""Post-processing presets: clean (normalised) and two military radio treatments.

The radio chain is the one The Outpost's squad voices shipped with
(`tools/audio/build_qwen_hard_radio_pack.py`, recipe `docs/audio/qwen-hard-radio-v2.json`):
band-pass, presence peak, 6:1 / 9:1 compression, asymmetric clip, an 8 kHz
channel with coarse quantisation, hum, dropouts, PTT crack and squelch.
Output is 48 kHz mono PCM16, peak -1.5 dBFS.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import butter, iirpeak, resample_poly, sosfiltfilt, tf2sos

RATE = 48000
PEAK_DBFS = -1.5
SPEECH_RMS = 0.1  # about -20 dBFS of speech before the channel noise

PROFILES = {
    "radio_hard": {
        "band_hz": [450, 2900], "filter_order": 5, "presence_hz": 1550, "presence_gain": 0.85,
        "compression_threshold": 0.075, "compression_ratio": 6.0, "preamp_drive": 5.0,
        "clip_negative": -0.38, "clip_positive": 0.32, "digital_sample_rate": 8000, "quantization_bits": 9,
        "channel_snr_db": 23, "interference_hz": 87, "interference_depth": 0.035,
        "dropout_count_per_second": 0, "dropout_ms": 0, "lead_ms": 65, "tail_ms": 145,
        "ptt_dbfs": -18, "opening_squelch_dbfs": -30, "closing_squelch_dbfs": -25,
    },
    "radio_distressed": {
        "band_hz": [600, 2450], "filter_order": 5, "presence_hz": 1650, "presence_gain": 1.15,
        "compression_threshold": 0.055, "compression_ratio": 9.0, "preamp_drive": 8.0,
        "clip_negative": -0.32, "clip_positive": 0.25, "digital_sample_rate": 8000, "quantization_bits": 7,
        "channel_snr_db": 17, "interference_hz": 103, "interference_depth": 0.09,
        "dropout_count_per_second": 2.2, "dropout_ms": 3.5, "lead_ms": 75, "tail_ms": 175,
        "ptt_dbfs": -16, "opening_squelch_dbfs": -26, "closing_squelch_dbfs": -21,
    },
}
PRESETS = ["clean", *PROFILES]  # labels: studio/i18n.py "preset.<key>"


def _db(value):
    return 10 ** (value / 20)


def _rms(wave):
    return float(np.sqrt(np.mean(np.square(wave, dtype=np.float64))))


def _band(wave, low, high, order=3):
    return sosfiltfilt(butter(order, [low, high], btype="bandpass", fs=RATE, output="sos"), wave)


def _fades(wave, ms=4):
    wave = wave.copy()
    n = min(round(ms * RATE / 1000), len(wave) // 2)
    if n:
        wave[:n] *= np.linspace(0, 1, n)
        wave[-n:] *= np.linspace(1, 0, n)
    return wave


def _load48(path: str) -> np.ndarray:
    wave, rate = sf.read(path, dtype="float64", always_2d=True)
    wave = wave.mean(axis=1)
    if rate != RATE:
        g = math.gcd(rate, RATE)
        wave = resample_poly(wave, RATE // g, rate // g)
    return wave


def _radio(dry: np.ndarray, s: dict, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    low, high = s["band_hz"]
    voice = _band(dry, low, high, s["filter_order"])
    b, a = iirpeak(s["presence_hz"], Q=1.7, fs=RATE)
    voice += s["presence_gain"] * sosfiltfilt(tf2sos(b, a), voice)
    env = gaussian_filter1d(maximum_filter1d(np.abs(voice), size=round(RATE * .01)), sigma=RATE * .0025)
    voice *= np.minimum(1, np.maximum(env / s["compression_threshold"], 1e-5) ** (1 / s["compression_ratio"] - 1))
    voice *= .13 / max(_rms(voice), 1e-9)
    voice = np.clip(voice * s["preamp_drive"], s["clip_negative"], s["clip_positive"])
    voice -= np.mean(voice)
    g = math.gcd(RATE, s["digital_sample_rate"])
    encoded = resample_poly(voice, s["digital_sample_rate"] // g, RATE // g)
    encoded /= max(float(np.max(np.abs(encoded))), 1e-9)
    steps = 2 ** (s["quantization_bits"] - 1) - 1
    voice = resample_poly(np.round(encoded * steps) / steps, RATE // g, s["digital_sample_rate"] // g)[:len(dry)]
    voice = _band(voice, low, high, s["filter_order"])
    t = np.arange(len(voice)) / RATE
    voice *= 1 - s["interference_depth"] * (.5 + .5 * np.sin(2 * np.pi * s["interference_hz"] * t))
    count, n = round(len(voice) / RATE * s["dropout_count_per_second"]), round(RATE * s["dropout_ms"] / 1000)
    if count and n:
        for at in rng.integers(round(.08 * RATE), max(round(.08 * RATE) + 1, len(voice) - n), size=count):
            m = min(n, len(voice) - at)
            voice[at:at + m] *= 1 - .7 * np.sin(np.linspace(0, np.pi, m)) ** 2
    voice = _fades(voice * SPEECH_RMS / max(_rms(voice), 1e-9), 3)
    lead, tail = round(s["lead_ms"] * RATE / 1000), round(s["tail_ms"] * RATE / 1000)
    out = np.zeros(lead + len(voice) + tail)
    out[lead:lead + len(voice)] = voice
    noise = _band(rng.normal(size=len(out)), 450, 3900, 3)
    out += noise * SPEECH_RMS * _db(-s["channel_snr_db"]) / max(_rms(noise), 1e-9)
    n = round(.024 * RATE)
    crack = _band(rng.normal(size=n), 600, 7000, 2) * np.exp(-np.arange(n) / (RATE * .004))
    at = round(.007 * RATE)
    out[at:at + n] += crack * _db(s["ptt_dbfs"]) / max(float(np.max(np.abs(crack))), 1e-9)
    for at, n, level in [(0, lead, s["opening_squelch_dbfs"]), (lead + len(voice), tail, s["closing_squelch_dbfs"])]:
        burst = _band(rng.normal(size=n), 650, 6500, 2)
        shape = np.sin(np.linspace(0, np.pi, n)) ** 1.25
        if at:
            shape *= np.exp(-np.linspace(0, 1.3, n))
        burst *= shape
        out[at:at + n] += burst * _db(level) / max(float(np.max(np.abs(burst))), 1e-9)
    return _fades(out, 3)


def render(source: str, preset: str, target: str) -> dict:
    dry = _load48(source)
    if preset == "clean":
        out = _fades(dry, 4)
    elif preset in PROFILES:
        seed = int.from_bytes(hashlib.sha256((source + "/" + preset).encode()).digest()[:4], "little")
        out = _radio(dry, PROFILES[preset], seed)
    else:
        raise ValueError(f"unknown preset {preset!r}")
    peak = float(np.max(np.abs(out)))
    if not np.isfinite(out).all() or peak < 1e-4:
        raise ValueError("silent or invalid audio")
    # Clean takes are peak-normalised; radio keeps its fixed speech level and is only limited,
    # so every radio take of a batch sits at the same loudness.
    out *= _db(PEAK_DBFS) / peak if preset == "clean" else min(1.0, _db(PEAK_DBFS) / peak)
    sf.write(target, out.astype(np.float32), RATE, subtype="PCM_16")
    return {"path": target, "duration": round(len(out) / RATE, 3)}
