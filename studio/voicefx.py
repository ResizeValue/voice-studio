"""The studio voice chain: repair first (what is wrong with the take), then what a broadcast engineer
puts on a spoken track. Every stage can be switched off.

    denoise     DeepFilterNet (a worker: studio/api.py runs it; here it is only described)
    restore     AI speech restoration, Resemble Enhance (a worker, on the GPU when there is one): the voice
                is regenerated as studio speech, so mouth noise, room and a muffled mic go with the noise
    declick     mouth clicks and lip smacks cut out and re-filled (studio/voicerepair.py)
    pauses      breaths, smacks and swallows between phrases lowered (voice activity, not a level gate)
    highpass    low cut: rumble, desk thumps, mains hum's fundamental
    clarity     the take's own spectrum matched to a broadcast voice: boom and mud cut, 2-5 kHz lifted
    eq          four bands for taste: body (low shelf), mud (bell), presence (bell), air (high shelf)
    deesser     the "s" and "sh" band ducked only where it pokes out of the voice
    compressor  evens the voice out (soft knee, threshold relative to the voice's own level)
    warmth      gentle tube-like saturation, 2x oversampled
    loudness    integrated loudness to a LUFS target (ITU-R BS.1770-4 K-weighting and gating)
    limiter     true-peak ceiling (4x oversampled detection, look-ahead)

STAGES describes every stage and parameter for the UI (it renders them by reflection; labels live in
ui/i18n.js as fx.<stage>.*). A chain is {stage_id: {"on": bool, param: value}}; missing values take the
stage defaults, so old chains keep working when a parameter is added. PRESETS are full chains.
Everything here is numpy/scipy on 48 kHz mono float32/float64 and keeps the length of the signal.
"""
from __future__ import annotations

import copy

import numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.signal import butter, lfilter, resample_poly, sosfilt, sosfreqz

from . import voicerepair

RATE = 48000


def _p(pid, lo, hi, step, default, unit=""):
    return {"id": pid, "min": lo, "max": hi, "step": step, "default": default, "unit": unit}


def _choice(pid, options, default, unit=""):
    return {"id": pid, "options": options, "default": default, "unit": unit}


STAGES = [
    {"id": "denoise", "on": True, "worker": True,
     "params": [_p("reduce_db", 6, 100, 1, 100, "dB")]},
    {"id": "restore", "on": True, "worker": True,
     "params": [_p("strength", 0, 100, 5, 90, "%"), _p("freedom", 0, 100, 5, 50, "%"),
                _choice("quality", [16, 32, 64], 64, "")]},
    {"id": "declick", "on": True,
     "params": [_p("sensitivity", 0, 100, 1, 50, "%"), _p("max_ms", 1, 6, 0.5, 3, "ms")]},
    {"id": "pauses", "on": True,
     "params": [_p("amount", 0, 40, 1, 24, "dB")]},
    {"id": "highpass", "on": True,
     "params": [_p("freq", 40, 200, 1, 80, "Hz"), _choice("slope", [12, 24], 24, "dB/oct")]},
    {"id": "clarity", "on": True,
     "params": [_p("amount", 0, 100, 1, 70, "%")]},
    {"id": "eq", "on": True,
     "params": [_p("low_freq", 60, 300, 5, 120, "Hz"), _p("low_gain", -12, 12, 0.5, 0, "dB"),
                _p("mud_freq", 150, 800, 10, 300, "Hz"), _p("mud_gain", -12, 12, 0.5, 0, "dB"),
                _p("presence_freq", 1500, 8000, 100, 4000, "Hz"), _p("presence_gain", -12, 12, 0.5, 1, "dB"),
                _p("air_freq", 6000, 16000, 250, 10000, "Hz"), _p("air_gain", -12, 12, 0.5, 1.5, "dB")]},
    {"id": "deesser", "on": True,
     "params": [_p("freq", 4000, 9000, 100, 6500, "Hz"), _p("amount", 0, 12, 0.5, 6, "dB")]},
    {"id": "compressor", "on": True,
     "params": [_p("threshold", 0, 24, 1, 10, "dB"), _p("ratio", 1.5, 8, 0.5, 2.5, ":1"),
                _p("attack", 1, 50, 1, 8, "ms"), _p("release", 30, 500, 10, 150, "ms")]},
    {"id": "warmth", "on": False,
     "params": [_p("drive", 0, 100, 1, 10, "%")]},
    {"id": "loudness", "on": True,
     "params": [_choice("target", [-14, -16, -19, -23], -16, "LUFS")]},
    {"id": "limiter", "on": True,
     "params": [_p("ceiling", -6, -0.1, 0.1, -1, "dBTP"), _p("release", 20, 300, 10, 80, "ms")]},
]
ORDER = [stage["id"] for stage in STAGES]
_BY_ID = {stage["id"]: stage for stage in STAGES}


def default_chain() -> dict:
    return {s["id"]: {"on": s["on"], **{p["id"]: p["default"] for p in s["params"]}} for s in STAGES}


def _preset(changes: dict) -> dict:
    chain = default_chain()
    for stage, values in changes.items():
        chain[stage].update(values)
    return chain


# Full chains. "youtube" is the default: a clear, present voice-over at YouTube's loudness. Every preset repairs
# first (clicks, pauses, the take's own tonal balance); they differ in how they finish the voice.
PRESETS = {
    "natural": _preset({"restore": {"on": False}, "pauses": {"amount": 15}, "clarity": {"amount": 50},
                        "eq": {"presence_gain": 0.5, "air_gain": 1}, "deesser": {"amount": 4},
                        "compressor": {"ratio": 2, "threshold": 8}, "loudness": {"target": -16}}),
    "youtube": _preset({"highpass": {"freq": 85}, "clarity": {"amount": 75},
                        "eq": {"presence_gain": 1.5, "air_gain": 2}, "compressor": {"ratio": 2.5, "threshold": 10},
                        "loudness": {"target": -14}}),
    "podcast": _preset({"clarity": {"amount": 65}, "eq": {"presence_gain": 1, "air_gain": 1},
                        "compressor": {"ratio": 3, "threshold": 10}, "loudness": {"target": -16}}),
    "radio": _preset({"highpass": {"freq": 60}, "pauses": {"amount": 30}, "clarity": {"amount": 60},
                      "eq": {"low_freq": 100, "low_gain": 2.5, "mud_gain": -2, "presence_freq": 3000,
                             "presence_gain": 2, "air_gain": 1.5},
                      "deesser": {"amount": 7}, "compressor": {"ratio": 4, "threshold": 14, "attack": 5},
                      "warmth": {"on": True, "drive": 25}, "loudness": {"target": -14}}),
}
DEFAULT_PRESET = "youtube"


def normalise_chain(chain: dict | None) -> dict:
    """Fill a (possibly partial or older) chain with the defaults and clamp every value to its range."""
    out = default_chain()
    for stage_id, values in (chain or {}).items():
        if stage_id not in out or not isinstance(values, dict):
            continue
        spec = _BY_ID[stage_id]
        if "on" in values:
            out[stage_id]["on"] = bool(values["on"])
        for p in spec["params"]:
            if p["id"] not in values:
                continue
            try:
                value = float(values[p["id"]])
            except (TypeError, ValueError):
                continue
            if "options" in p:
                value = min(p["options"], key=lambda o: abs(o - value))
            else:
                value = min(max(value, p["min"]), p["max"])
            out[stage_id][p["id"]] = value
    return out


def spec() -> dict:
    return {"stages": copy.deepcopy(STAGES), "presets": copy.deepcopy(PRESETS), "default_preset": DEFAULT_PRESET}


# ---------------------------------------------------------------------------------------------- helpers
def _db(value):
    return 20 * np.log10(np.maximum(value, 1e-9))


def _block_env(x: np.ndarray, attack_ms: float, release_ms: float, block: int = RATE // 1000) -> np.ndarray:
    """Envelope of |x| with separate attack and release, computed on 1 ms block maxima and interpolated back
    to every sample (a smooth gain curve, no 1 ms steps)."""
    level = np.abs(x)
    count = int(np.ceil(level.size / block))
    blocks = np.pad(level, (0, count * block - level.size)).reshape(count, block).max(axis=1)
    a = np.exp(-1.0 / max(attack_ms, 0.1))
    r = np.exp(-1.0 / max(release_ms, 0.1))
    out = np.empty(count)
    value = 0.0
    for i, v in enumerate(blocks.tolist()):
        coef = a if v > value else r
        value = coef * value + (1 - coef) * v
        out[i] = value
    return _blocks_to_samples(out, level.size, block)


def _blocks_to_samples(values: np.ndarray, size: int, block: int = RATE // 1000) -> np.ndarray:
    centres = np.arange(values.size) * block + block / 2
    return np.interp(np.arange(size), centres, values)


def _frame_levels(x: np.ndarray, ms: float = 30.0) -> np.ndarray:
    frame = int(RATE * ms / 1000)
    count = x.size // frame
    if count < 1:
        return np.array([_db(np.sqrt(np.mean(np.square(x)) + 1e-18))])
    return _db(np.sqrt(np.mean(np.square(x[: count * frame].reshape(count, frame)), axis=1)))


def _speech_rms(x: np.ndarray) -> float:
    """RMS of the voiced part (frames within 20 dB of the loudest), not of the pauses."""
    levels = 10 ** (_frame_levels(x) / 20)
    loud = levels[levels > np.percentile(levels, 95) * 0.1]
    return float(np.sqrt(np.mean(np.square(loud)))) + 1e-9


def _noise_floor_db(x: np.ndarray) -> float:
    return float(np.percentile(_frame_levels(x), 10))


# RBJ audio-EQ cookbook biquads, as one sos row each
def _row(b, a):
    b, a = np.asarray(b, float), np.asarray(a, float)
    return np.concatenate([b / a[0], a / a[0]])


def _bell(freq, gain_db, q):
    A, w = 10 ** (gain_db / 40), 2 * np.pi * freq / RATE
    alpha = np.sin(w) / (2 * q)
    return _row([1 + alpha * A, -2 * np.cos(w), 1 - alpha * A], [1 + alpha / A, -2 * np.cos(w), 1 - alpha / A])


def _shelf(freq, gain_db, high: bool):
    A, w = 10 ** (gain_db / 40), 2 * np.pi * freq / RATE
    cos, alpha = np.cos(w), np.sin(w) / 2 * np.sqrt(2)  # shelf slope S = 1
    root = 2 * np.sqrt(A) * alpha
    if high:
        b = [A * ((A + 1) + (A - 1) * cos + root), -2 * A * ((A - 1) + (A + 1) * cos), A * ((A + 1) + (A - 1) * cos - root)]
        a = [(A + 1) - (A - 1) * cos + root, 2 * ((A - 1) - (A + 1) * cos), (A + 1) - (A - 1) * cos - root]
    else:
        b = [A * ((A + 1) - (A - 1) * cos + root), 2 * A * ((A - 1) - (A + 1) * cos), A * ((A + 1) - (A - 1) * cos - root)]
        a = [(A + 1) + (A - 1) * cos + root, -2 * ((A - 1) + (A + 1) * cos), (A + 1) + (A - 1) * cos - root]
    return _row(b, a)


def _highpass_sos(s: dict) -> np.ndarray:
    return butter(int(s["slope"]) // 6, s["freq"], btype="highpass", fs=RATE, output="sos")


def _eq_sos(s: dict) -> np.ndarray | None:
    rows = []
    if abs(s["low_gain"]) > 0.01:
        rows.append(_shelf(s["low_freq"], s["low_gain"], high=False))
    if abs(s["mud_gain"]) > 0.01:
        rows.append(_bell(s["mud_freq"], s["mud_gain"], 1.2))
    if abs(s["presence_gain"]) > 0.01:
        rows.append(_bell(s["presence_freq"], s["presence_gain"], 1.0))
    if abs(s["air_gain"]) > 0.01:
        rows.append(_shelf(s["air_freq"], s["air_gain"], high=True))
    return np.array(rows) if rows else None


# ---------------------------------------------------------------------------------------------- stages
def high_pass(x, s):
    return sosfilt(_highpass_sos(s), x)


def equalise(x, s):
    sos = _eq_sos(s)
    return x if sos is None else sosfilt(sos, x)


def de_ess(x, s):
    """Duck the sibilance band where it carries much of the broadband energy, by up to `amount` dB."""
    if s["amount"] <= 0:
        return x
    lo, hi = s["freq"] / 1.45, min(s["freq"] * 1.6, RATE / 2 * 0.95)
    band = sosfilt(butter(2, [lo, hi], btype="bandpass", fs=RATE, output="sos"), x)
    ratio = _block_env(band, 1.0, 60.0) / (_block_env(x, 5.0, 120.0) + 1e-9)
    excess = np.clip((ratio - 0.35) / 0.35, 0.0, 1.0)
    gain = 1.0 - (1.0 - 10 ** (-s["amount"] / 20)) * excess
    return x - band * (1.0 - gain)


def compress(x, s):
    """Soft-knee (6 dB) compressor; threshold = `threshold` dB under the voice's own peak level."""
    threshold = _db(_speech_rms(x) * np.sqrt(2)) - s["threshold"]
    env_db = _db(_block_env(x, s["attack"], s["release"]))
    over, knee = env_db - threshold, 6.0
    slope = 1.0 - 1.0 / s["ratio"]
    gain_db = np.where(over <= -knee / 2, 0.0,
                       np.where(over >= knee / 2, -slope * over, -slope * (over + knee / 2) ** 2 / (2 * knee)))
    return x * 10 ** (gain_db / 20)


def warmth(x, s):
    """Tube-like saturation: an asymmetric tanh (even harmonics) at 2x the rate, the voice put at -12 dBFS
    first so `drive` means the same on every recording. drive 0 is transparent."""
    drive = s["drive"] / 100.0
    if drive <= 0:
        return x
    k, bias = 0.05 + drive * 3.0, 0.15 * drive
    scale = 0.25 / _speech_rms(x)
    up = resample_poly(x * scale, 2, 1)
    shaped = (np.tanh(k * (up + bias)) - np.tanh(k * bias)) / (k * (1 - np.tanh(k * bias) ** 2))
    y = resample_poly(shaped, 1, 2)[: x.size] / scale
    return sosfilt(butter(1, 20, btype="highpass", fs=RATE, output="sos"), y)  # the bias leaves a little DC


# ITU-R BS.1770-4 K-weighting at 48 kHz
_K_SHELF = ([1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, 0.73248077421585])
_K_HIGHPASS = ([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621])


def integrated_lufs(x: np.ndarray) -> float:
    y = lfilter(*_K_HIGHPASS, lfilter(*_K_SHELF, x))
    block, step = int(0.4 * RATE), int(0.1 * RATE)
    if y.size < block:
        return float(-0.691 + 10 * np.log10(np.mean(np.square(y)) + 1e-12))
    starts = np.arange(0, y.size - block + 1, step)
    squares = np.square(y)
    cumulative = np.concatenate([[0.0], np.cumsum(squares)])
    z = (cumulative[starts + block] - cumulative[starts]) / block
    loud = z[-0.691 + 10 * np.log10(z + 1e-12) > -70]
    if loud.size == 0:
        return -70.0
    relative = -0.691 + 10 * np.log10(np.mean(loud)) - 10
    gated = loud[-0.691 + 10 * np.log10(loud + 1e-12) > relative]
    return float(-0.691 + 10 * np.log10(np.mean(gated if gated.size else loud)))


def true_peak_db(x: np.ndarray) -> float:
    return float(_db(np.max(np.abs(resample_poly(x, 4, 1))) if x.size else 0.0))


def limit(x, s):
    """True-peak limiter: the gain each sample needs (from 4x oversampled peaks), held over a 5 ms look-ahead,
    recovering with `release`, and never above what the sample itself needs."""
    ceiling = 10 ** (s["ceiling"] / 20)
    up = np.abs(resample_poly(x, 4, 1))[: x.size * 4]
    up = np.pad(up, (0, x.size * 4 - up.size), mode="edge") if up.size < x.size * 4 else up
    need = np.minimum(1.0, ceiling / (up.reshape(x.size, 4).max(axis=1) + 1e-12))
    look = int(RATE * 0.005)
    held = minimum_filter1d(need, size=2 * look + 1, mode="nearest")
    block = RATE // 1000
    count = int(np.ceil(held.size / block))
    blocks = np.pad(held, (0, count * block - held.size), constant_values=1.0).reshape(count, block).min(axis=1)
    release = np.exp(-1.0 / max(s["release"], 1.0))
    out = np.empty(count)
    gain = 1.0
    for i, want in enumerate(blocks.tolist()):
        gain = want if want < gain else release * gain + (1 - release) * want
        out[i] = gain
    return x * np.minimum(_blocks_to_samples(out, x.size, block), need)


_STAGE_FN = {"highpass": high_pass, "eq": equalise, "deesser": de_ess, "compressor": compress, "warmth": warmth}


def process(x: np.ndarray, chain: dict | None = None, progress=None, report: dict | None = None) -> np.ndarray:
    """Run every enabled stage after the worker stages (noise removal, AI restoration), which the caller runs.
    `report` (a dict) receives what the repair stages did: clicks, pause share, the clarity curve."""
    chain = normalise_chain(chain if chain is not None else PRESETS[DEFAULT_PRESET])
    report = report if report is not None else {}
    if x.size < RATE // 10:
        return x.astype(np.float32)
    y = x.astype(np.float64)
    activity = None
    for stage_id in ORDER:
        s = chain[stage_id]
        if _BY_ID[stage_id].get("worker") or not s["on"]:
            continue
        if progress:
            progress(stage_id)
        if stage_id in ("declick", "pauses", "clarity") and activity is None:
            activity = voicerepair.voice_activity(y)
        if stage_id == "declick":
            y, report["clicks"] = voicerepair.declick(y, s["sensitivity"], s["max_ms"], activity)
        elif stage_id == "pauses":
            y, report["pause_share"] = voicerepair.clean_pauses(y, s["amount"], activity)
        elif stage_id == "clarity":
            y, curve_db = voicerepair.clarity(y, s["amount"], activity)
            report["clarity_db"] = [round(float(v), 2) for v in curve_db]
        elif stage_id in _STAGE_FN:
            y = _STAGE_FN[stage_id](y, s)
        elif stage_id == "loudness":
            y = y * 10 ** ((s["target"] - integrated_lufs(y)) / 20)
        elif stage_id == "limiter":
            y = limit(y, s)
            for _ in range(3 if chain["loudness"]["on"] else 0):  # the limiter takes a little loudness back
                miss = chain["loudness"]["target"] - integrated_lufs(y)
                if abs(miss) <= 0.2:
                    break
                y = limit(y * 10 ** (miss / 20), s)
    if not chain["limiter"]["on"]:
        y = np.clip(y, -1.0, 1.0)
    return y.astype(np.float32)


def measure(x: np.ndarray) -> dict:
    """What the Studio tab shows before and after: loudness, true peak, the room and the voice."""
    if x.size < RATE // 10:
        return {}
    x = x.astype(np.float64)
    return {"lufs": round(integrated_lufs(x), 1), "true_peak": round(true_peak_db(x), 1),
            "noise_db": round(_noise_floor_db(x), 1), "speech_db": round(float(_db(_speech_rms(x))), 1)}


def curve(chain: dict | None, points: int = 160, clarity_levels=None) -> dict:
    """The frequency response of the low cut + clarity + EQ (what the UI draws), in dB at log-spaced
    frequencies. clarity_levels: the take's band levels (voicerepair.band_levels), when a take is chosen."""
    chain = normalise_chain(chain)
    freqs = np.geomspace(20, 20000, points)
    total = np.zeros(points)
    if chain["clarity"]["on"] and clarity_levels is not None:
        bands = voicerepair.clarity_curve(np.asarray(clarity_levels), chain["clarity"]["amount"])
        total += voicerepair.response_db(bands, freqs)
    if chain["highpass"]["on"]:
        total += _db(np.abs(sosfreqz(_highpass_sos(chain["highpass"]), worN=freqs, fs=RATE)[1]))
    sos = _eq_sos(chain["eq"]) if chain["eq"]["on"] else None
    if sos is not None:
        total += _db(np.abs(sosfreqz(sos, worN=freqs, fs=RATE)[1]))
    return {"freqs": [round(float(f), 1) for f in freqs], "db": [round(float(v), 2) for v in np.maximum(total, -48)]}


def studio(x: np.ndarray) -> np.ndarray:
    """The default chain (kept for callers of the 0.6 API)."""
    return process(x, PRESETS[DEFAULT_PRESET])
