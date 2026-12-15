"""Repair stages of the voice chain: the problems a home voice-over has, fixed rather than mixed.

    voice_activity   where the voice is: voiced frames (pitch found by normalised autocorrelation) widened to
                     keep the unvoiced consonants around them
    declick          mouth clicks, lip smacks, tongue ticks: short HF bursts far above their surroundings,
                     cut out and re-filled by least-squares AR interpolation (LSAR), so nothing is left silent
    clean_pauses     breaths, swallows and smacks between phrases: everything outside the voice, lowered
    clarity          the take's own long-term speech spectrum matched to a broadcast-voice target (boomy and
                     muddy mics cut, the 2-5 kHz intelligibility band lifted), as one linear-phase filter

All functions take and return 48 kHz mono float64 of the same length. They report what they did (counts,
fractions, the correction curve) so the Studio tab can show it.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_toeplitz
from scipy.ndimage import binary_closing, binary_dilation, median_filter, uniform_filter1d
from scipy.signal import butter, firwin2, oaconvolve, resample_poly, sosfilt, sosfiltfilt

RATE = 48000
HOP = RATE // 100  # 10 ms analysis hop


def _db(v):
    return 20 * np.log10(np.maximum(v, 1e-12))


# ---------------------------------------------------------------------------------------------- voice activity
def voice_activity(x: np.ndarray) -> dict:
    """Per 10 ms frame: level (dB), voicing (0..1), voiced (bool), speech (voiced widened 150 ms both ways).

    Voicing is the normalised autocorrelation peak at 70-400 Hz on the signal low-passed to 1 kHz and taken at
    8 kHz; a breath, a smack or a hiss has no pitch, a vowel has. "speech" keeps the consonants that hang on
    the vowels ("s" in "so", "ts" at the end of "lots")."""
    low = resample_poly(sosfiltfilt(butter(4, 1000, fs=RATE, output="sos"), x), 1, 6)  # 8 kHz
    win, hop = 320, 80  # 40 ms window, 10 ms hop at 8 kHz
    count = max(1, (low.size - win) // hop + 1)
    idx = np.arange(win)[None, :] + hop * np.arange(count)[:, None]
    frames = low[np.minimum(idx, low.size - 1)] * np.hanning(win)
    spec = np.fft.rfft(frames, 1024, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, axis=1)[:, :win]
    lags = slice(8000 // 400, 8000 // 70 + 1)
    voicing = np.clip(ac[:, lags].max(axis=1) / (ac[:, 0] + 1e-12), 0, 1)
    full = x[: count * HOP] if x.size >= count * HOP else np.pad(x, (0, count * HOP - x.size))
    level = _db(np.sqrt(np.mean(full.reshape(count, HOP) ** 2, axis=1)))
    loud = np.percentile(level, 95)
    voiced = (voicing > 0.45) & (level > loud - 35)
    voiced = binary_closing(voiced, structure=np.ones(3))  # one-frame dropouts inside a vowel
    speech = binary_dilation(voiced, structure=np.ones(31))  # +-150 ms
    return {"level": level, "voicing": voicing, "voiced": voiced, "speech": speech, "loud_db": float(loud)}


def _frames_to_samples(mask: np.ndarray, size: int, fade_ms: float = 15.0) -> np.ndarray:
    """A 0/1 frame mask as a smooth per-sample gain curve (raised-cosine-ish edges)."""
    centres = np.arange(mask.size) * HOP + HOP / 2
    curve = np.interp(np.arange(size), centres, mask.astype(float))
    width = max(1, int(RATE * fade_ms / 1000))
    return uniform_filter1d(curve, width, mode="nearest")


# ---------------------------------------------------------------------------------------------- de-click
def _lsar_fill(seg: np.ndarray, g0: int, g1: int, order: int = 32) -> np.ndarray:
    """Least-squares AR interpolation of seg[g0:g1] from the samples around it (Janssen et al.)."""
    left, right = seg[:g0], seg[g1:]
    r = np.zeros(order + 1)
    for part in (left, right):
        if part.size > order:
            full = np.correlate(part, part, mode="full")[part.size - 1: part.size + order]
            r += full
    if r[0] <= 0:
        return seg
    r[0] *= 1.0001  # a touch of regularisation
    try:
        a = np.concatenate([[1.0], -solve_toeplitz(r[:order], r[1: order + 1])])
    except np.linalg.LinAlgError:
        return seg
    gap = g1 - g0
    rows = np.arange(g0, g1 + order)  # every prediction error that touches a missing sample
    rows = rows[rows < seg.size]
    cols = rows[:, None] - np.arange(order + 1)[None, :]
    valid = cols >= 0
    coef = np.where(valid, a[None, :], 0.0)
    cols = np.clip(cols, 0, seg.size - 1)
    missing = (cols >= g0) & (cols < g1) & valid
    known_part = np.where(missing | ~valid, 0.0, coef * seg[cols]).sum(axis=1)
    A = np.zeros((rows.size, gap))
    r_idx, k_idx = np.nonzero(missing)
    np.add.at(A, (r_idx, cols[r_idx, k_idx] - g0), coef[r_idx, k_idx])
    fill, *_ = np.linalg.lstsq(A, -known_part, rcond=None)
    out = seg.copy()
    out[g0:g1] = fill
    return out


def declick(x: np.ndarray, sensitivity: float = 50.0, max_ms: float = 3.0, activity: dict | None = None):
    """Find and repair mouth clicks. Returns (repaired, number of clicks).

    A click is a burst of the 2 kHz+ band at most `max_ms` long that stands `threshold` dB over the band's
    median of the surrounding 20 ms. Inside a loud vowel the bar is 8 dB higher: a click there is masked, and
    a glottal pulse must not be taken for one. sensitivity 0..100 maps to 26..10 dB."""
    if x.size < RATE // 10:
        return x, 0
    threshold_db = 26.0 - 0.16 * float(sensitivity)
    hp = sosfilt(butter(4, 2000, btype="highpass", fs=RATE, output="sos"), x)
    block = 12  # 0.25 ms
    count = hp.size // block
    env = np.abs(hp[: count * block]).reshape(count, block).max(axis=1)
    background = median_filter(env, size=81, mode="nearest") + 1e-9  # 20 ms
    ratio_db = _db(env / background)
    act = activity or voice_activity(x)
    frame_of_block = np.minimum((np.arange(count) * block) // HOP, act["level"].size - 1)
    in_vowel = act["voiced"][frame_of_block] & (act["level"][frame_of_block] > act["loud_db"] - 12)
    floor = 10 ** ((act["loud_db"] - 55) / 20)  # nothing below the noise that matters
    candidate = (ratio_db > threshold_db + np.where(in_vowel, 8.0, 0.0)) & (env > floor)
    if not candidate.any():
        return x, 0
    # group candidate blocks (gaps of <= 0.5 ms joined) and keep the short ones
    idx = np.flatnonzero(candidate)
    groups = np.split(idx, np.flatnonzero(np.diff(idx) > 2) + 1)
    y = x.copy()
    pad, context, fixed = RATE // 2000, 1024, 0  # 0.5 ms around, 21 ms of context each side
    max_blocks = max_ms * RATE / 1000 / block
    for g in groups:
        if (g[-1] - g[0] + 1) > max_blocks:
            continue  # longer than a click: a consonant, leave it
        start = max(0, g[0] * block - pad)
        end = min(x.size, (g[-1] + 1) * block + pad)
        lo, hi = max(0, start - context), min(x.size, end + context)
        if start - lo < 64 or hi - end < 64:
            continue
        y[lo:hi] = _lsar_fill(y[lo:hi], start - lo, end - lo)
        fixed += 1
    return y, fixed


# ---------------------------------------------------------------------------------------------- pauses
def clean_pauses(x: np.ndarray, amount_db: float = 18.0, activity: dict | None = None):
    """Lower everything outside the voice (breaths, smacks, swallows, chair creaks) by `amount_db`.
    Returns (cleaned, fraction of the take that was treated as pause)."""
    if amount_db <= 0 or x.size < RATE // 10:
        return x, 0.0
    act = activity or voice_activity(x)
    keep = _frames_to_samples(act["speech"], x.size)
    gain = 10 ** (-amount_db / 20) + (1 - 10 ** (-amount_db / 20)) * keep
    return x * gain, float(1.0 - act["speech"].mean())


# ---------------------------------------------------------------------------------------------- clarity
# 1/3-octave centres and a broadcast-voice target (dB, relative): the international long-term average
# speech spectrum (Byrne et al. 1994) with the rumble below 100 Hz rolled off and the 2-5 kHz
# intelligibility band lifted 2-3 dB, the way a voice-over is usually tuned.
BANDS = np.array([63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500,
                  3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000], dtype=float)
TARGET = np.array([28.0, 36.5, 47.5, 54.0, 55.8, 57.6, 59.4, 60.0, 61.4, 61.6, 59.4, 56.0, 54.0, 52.0, 51.0,
                   51.4, 52.1, 50.1, 49.0, 47.5, 44.2, 42.3, 39.6, 37.0, 33.0])


def band_levels(x: np.ndarray, activity: dict | None = None) -> np.ndarray:
    """Long-term spectrum of the voiced part, in dB per 1/3-octave band."""
    act = activity or voice_activity(x)
    mask = _frames_to_samples(act["voiced"], x.size, fade_ms=1) > 0.5
    voiced = x[mask] if mask.sum() > RATE else x
    n = 8192
    count = max(1, voiced.size // (n // 2) - 1)
    power = np.zeros(n // 2 + 1)
    window = np.hanning(n)
    for i in range(count):
        chunk = voiced[i * n // 2: i * n // 2 + n]
        if chunk.size < n:
            chunk = np.pad(chunk, (0, n - chunk.size))
        power += np.abs(np.fft.rfft(chunk * window)) ** 2
    freqs = np.fft.rfftfreq(n, 1 / RATE)
    out = []
    for f in BANDS:
        sel = (freqs >= f / 2 ** (1 / 6)) & (freqs < f * 2 ** (1 / 6))
        out.append(10 * np.log10(power[sel].sum() + 1e-20))
    return np.array(out)


def clarity_curve(levels: np.ndarray, amount: float = 70.0, max_boost: float = 6.0, max_cut: float = 12.0):
    """Correction in dB per band: target minus the take, both matched over 300 Hz-3 kHz, smoothed over
    neighbouring bands, limited, and scaled by amount (0..100 %)."""
    mid = (BANDS >= 300) & (BANDS <= 3000)
    diff = (TARGET - TARGET[mid].mean()) - (levels - levels[mid].mean())
    smooth = np.convolve(np.pad(diff, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")
    return np.clip(smooth, -max_cut, max_boost) * (float(amount) / 100.0)


def _fir(gains_db: np.ndarray, taps: int = 4095) -> np.ndarray:
    freqs = np.concatenate([[0], BANDS, [RATE / 2]])
    gains = np.concatenate([[gains_db[0]], gains_db, [gains_db[-1]]])
    return firwin2(taps, freqs, 10 ** (gains / 20), fs=RATE, window="hann")


def clarity(x: np.ndarray, amount: float = 70.0, activity: dict | None = None):
    """Apply the take's own correction curve. Returns (filtered, curve dB per band)."""
    if amount <= 0 or x.size < RATE:
        return x, np.zeros(BANDS.size)
    curve = clarity_curve(band_levels(x, activity), amount)
    h = _fir(curve)
    y = oaconvolve(x, h)[(h.size - 1) // 2: (h.size - 1) // 2 + x.size]  # linear phase, delay removed
    return y, curve


def response_db(curve: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    """The correction at arbitrary frequencies (for the curve the UI draws)."""
    return np.interp(np.log10(freqs), np.log10(BANDS), curve)
