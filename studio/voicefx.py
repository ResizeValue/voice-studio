"""The "studio" chain for a spoken recording: what an engineer does to a voice track after noise removal.

    high-pass 75 Hz (rumble, desk thumps, mains hum's fundamental)
    de-esser (5-10 kHz band ducked only where it pokes out of the voice)
    compressor (3:1, threshold 10 dB under the voice, 10 ms / 150 ms)
    loudness to about -16 LUFS for speech (the gated speech RMS is put at -19 dBFS)
    peak limiter at -1 dBFS (look-ahead, no clipping)

Noise removal itself is DeepFilterNet's job (workers/enhance_worker.py); this chain does not remove noise,
it only must not pump it up. Everything here is numpy/scipy on 48 kHz mono float32.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import minimum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfilt, sosfiltfilt

RATE = 48000
TARGET_SPEECH_DBFS = -19.0
CEILING_DBFS = -1.0


def _envelope(x: np.ndarray, attack_ms: float, release_ms: float) -> np.ndarray:
    """Peak-ish envelope with separate attack and release (one-pole smoothing of |x|), vectorised in blocks."""
    level = np.abs(x).astype(np.float64)
    # a 1 ms block maximum first keeps the per-sample loop short: the envelope is then smoothed per block
    block = RATE // 1000
    count = int(np.ceil(level.size / block))
    padded = np.pad(level, (0, count * block - level.size))
    blocks = padded.reshape(count, block).max(axis=1)
    a = np.exp(-1.0 / max(attack_ms, 0.1))
    r = np.exp(-1.0 / max(release_ms, 0.1))
    out = np.empty_like(blocks)
    value = 0.0
    for i, v in enumerate(blocks):
        coef = a if v > value else r
        value = coef * value + (1 - coef) * v
        out[i] = value
    return np.repeat(out, block)[: level.size]


def _speech_rms(x: np.ndarray) -> float:
    """RMS of the voiced part (frames within 20 dB of the loudest), not of the pauses."""
    frame = int(RATE * 0.03)
    count = x.size // frame
    if count < 2:
        return float(np.sqrt(np.mean(np.square(x)))) + 1e-9
    levels = np.sqrt(np.mean(np.square(x[: count * frame].reshape(count, frame), dtype=np.float64), axis=1)) + 1e-9
    loud = levels[levels > np.percentile(levels, 95) * 0.1]
    return float(np.sqrt(np.mean(np.square(loud))))


def high_pass(x: np.ndarray, hz: float = 75.0) -> np.ndarray:
    return sosfiltfilt(butter(2, hz, btype="highpass", fs=RATE, output="sos"), x)


def de_ess(x: np.ndarray, amount_db: float = 6.0) -> np.ndarray:
    """Duck the sibilance band where it is louder than a speech-relative threshold, by up to amount_db."""
    band = sosfilt(butter(2, [5000, 10000], btype="bandpass", fs=RATE, output="sos"), x)
    band_env = _envelope(band, 1.0, 60.0)
    full_env = _envelope(x, 5.0, 120.0)
    # sibilance = the band carries much of the broadband energy; a normal vowel keeps it far lower
    ratio = band_env / (full_env + 1e-9)
    excess = np.clip((ratio - 0.35) / 0.35, 0.0, 1.0)
    gain = 1.0 - (1.0 - 10 ** (-amount_db / 20)) * excess
    return x - band * (1.0 - gain)


def compress(x: np.ndarray, ratio: float = 3.0, below_speech_db: float = 10.0) -> np.ndarray:
    threshold = 20 * np.log10(_speech_rms(x) * np.sqrt(2)) - below_speech_db
    env_db = 20 * np.log10(_envelope(x, 10.0, 150.0) + 1e-9)
    over = np.maximum(env_db - threshold, 0.0)
    gain_db = -over * (1.0 - 1.0 / ratio)
    return x * 10 ** (gain_db / 20)


def normalise(x: np.ndarray, speech_dbfs: float = TARGET_SPEECH_DBFS) -> np.ndarray:
    return x * (10 ** (speech_dbfs / 20) / _speech_rms(x))


def limit(x: np.ndarray, ceiling_dbfs: float = CEILING_DBFS, lookahead_ms: float = 5.0) -> np.ndarray:
    ceiling = 10 ** (ceiling_dbfs / 20)
    need = np.minimum(1.0, ceiling / (np.abs(x) + 1e-12))
    width = max(1, int(RATE * lookahead_ms / 1000))
    gain = minimum_filter1d(need, size=2 * width + 1, mode="nearest")
    gain = uniform_filter1d(gain, size=width, mode="nearest")
    gain = np.minimum(gain, need)  # the smoothing must never let a peak through
    return x * gain


def studio(x: np.ndarray) -> np.ndarray:
    """The whole chain; input and output 48 kHz mono float32."""
    if x.size < RATE // 10:
        return x.astype(np.float32)
    y = high_pass(x.astype(np.float64))
    y = de_ess(y)
    y = compress(y)
    y = normalise(y)
    y = limit(y)
    return y.astype(np.float32)
