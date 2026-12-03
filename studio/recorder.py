"""Microphone recording and recording analysis (levels, room noise, clipping).

Recording runs in the app process through PortAudio (sounddevice), not in the page: the WebView would need a
browser permission prompt and gives no device choice. Devices are listed through WASAPI (full names, the
device's own mix rate), falling back to MME. A take is kept in memory as float32 mono at the device rate and
written as 48 kHz 24-bit WAV.
"""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

RATE = 48000
MAX_SECONDS = 20 * 60  # memory guard: 20 min of float32 mono at 48 kHz is ~230 MB
SILENT_DB = -120.0


def _db(value: float) -> float:
    return float(20 * np.log10(max(value, 1e-6)))


def devices() -> list:
    """Input devices: [{"id", "name", "default"}]. WASAPI first (full names); MME when WASAPI has none."""
    import sounddevice as sd
    apis = sd.query_hostapis()
    order = sorted(range(len(apis)), key=lambda i: {"Windows WASAPI": 0, "MME": 1}.get(apis[i]["name"], 9))
    for index in order:
        api = apis[index]
        if api["name"] not in ("Windows WASAPI", "MME"):
            continue
        found = []
        for device_id in api["devices"]:
            info = sd.query_devices(device_id)
            if info["max_input_channels"] > 0 and "Sound Mapper" not in info["name"]:
                found.append({"id": device_id, "name": info["name"], "default": device_id == api["default_input_device"]})
        if found:
            found.sort(key=lambda d: not d["default"])
            return found
    return []


class Recorder:
    """One recording at a time. start() -> level() while it runs -> stop() returns the samples."""

    def __init__(self):
        self._stream = None
        self._blocks: list = []
        self._lock = threading.Lock()
        self._peak = 0.0
        self._rms = 0.0
        self._clipped = 0
        self._frames = 0
        self._rate = RATE
        self._started = 0.0
        self.error = None

    @property
    def active(self) -> bool:
        return self._stream is not None

    def start(self, device_id) -> None:
        import sounddevice as sd
        self.cancel()
        info = sd.query_devices(device_id) if device_id is not None else sd.query_devices(kind="input")
        self._rate = int(info["default_samplerate"])
        channels = max(1, min(2, int(info["max_input_channels"])))
        self._blocks, self._peak, self._rms, self._clipped, self._frames, self.error = [], 0.0, 0.0, 0, 0, None

        def callback(indata, frames, _time, status):
            mono = indata.mean(axis=1) if indata.shape[1] > 1 else indata[:, 0]
            peak = float(np.max(np.abs(mono))) if frames else 0.0
            with self._lock:
                if self._frames >= MAX_SECONDS * self._rate:
                    return
                self._blocks.append(mono.astype(np.float32, copy=True))
                self._frames += frames
                self._peak = max(self._peak * 0.85, peak)  # a meter that falls back slowly
                self._rms = float(np.sqrt(np.mean(np.square(mono)))) if frames else 0.0
                self._clipped += int(np.count_nonzero(np.abs(indata) >= 0.999))

        self._stream = sd.InputStream(device=device_id, channels=channels, samplerate=self._rate, dtype="float32",
                                      blocksize=int(self._rate * 0.03), callback=callback)
        self._stream.start()
        self._started = time.monotonic()

    def level(self) -> dict:
        with self._lock:
            return {"active": self.active, "seconds": round(self._frames / self._rate, 1),
                    "peak_db": round(_db(self._peak), 1), "rms_db": round(_db(self._rms), 1),
                    "clipped": self._clipped, "full": self._frames >= MAX_SECONDS * self._rate}

    def stop(self) -> tuple:
        """(samples float32 mono at 48 kHz, analysis) of what was recorded."""
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop()
            stream.close()
        with self._lock:
            blocks, rate, self._blocks = self._blocks, self._rate, []
        wave = np.concatenate(blocks) if blocks else np.zeros(0, dtype=np.float32)
        if rate != RATE and wave.size:
            divisor = np.gcd(RATE, rate)
            wave = resample_poly(wave, RATE // divisor, rate // divisor).astype(np.float32)
        return wave, analyse(wave)

    def cancel(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        with self._lock:
            self._blocks = []


def analyse(wave: np.ndarray, rate: int = RATE) -> dict:
    """Levels of a voice recording and what is wrong with it, for the UI.

    noise_db: the room between words (10th percentile of 30 ms frames); speech_db: the voice (95th percentile);
    verdicts: no_signal, too_quiet, clipping, noisy, short, good.
    """
    if wave.size == 0:
        return {"duration": 0.0, "verdicts": ["no_signal"]}
    frame = int(rate * 0.03)
    count = max(1, wave.size // frame)
    frames = wave[: count * frame].reshape(count, frame) if wave.size >= frame else wave.reshape(1, -1)
    levels = 20 * np.log10(np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1)) + 1e-9)
    peak = float(np.max(np.abs(wave)))
    clipped = int(np.count_nonzero(np.abs(wave) >= 0.999))
    noise, speech = float(np.percentile(levels, 10)), float(np.percentile(levels, 95))
    result = {"duration": round(wave.size / rate, 2), "peak_db": round(_db(peak), 1), "noise_db": round(noise, 1),
              "speech_db": round(speech, 1), "snr_db": round(speech - noise, 1), "clipped": clipped}
    verdicts = []
    # a working microphone hisses at -70..-95 dBFS between words; far below that is digital silence (a muted mic,
    # Windows privacy blocking desktop apps): a click or two may still raise the peak, so the voice level decides
    if peak < 10 ** (-60 / 20) or speech < -65:
        verdicts.append("no_signal")
    else:
        if speech < -32:
            verdicts.append("too_quiet")
        if clipped > wave.size * 0.0002 or peak >= 0.999:
            verdicts.append("clipping")
        if noise > -50 or speech - noise < 30:
            verdicts.append("noisy")
    if result["duration"] < 5 and "no_signal" not in verdicts:
        verdicts.append("short")
    result["verdicts"] = verdicts or ["good"]
    return result


def trim_silence(wave: np.ndarray, rate: int = RATE, pad_ms: int = 200) -> np.ndarray:
    """Cut the silence before the first and after the last word (keeps pad_ms of room tone)."""
    if wave.size == 0:
        return wave
    frame = int(rate * 0.02)
    count = wave.size // frame
    if count < 3:
        return wave
    levels = 20 * np.log10(np.sqrt(np.mean(np.square(wave[: count * frame].reshape(count, frame)), axis=1)) + 1e-9)
    noise, speech = np.percentile(levels, 10), np.percentile(levels, 95)
    gate = noise + max(6.0, (speech - noise) * 0.25)
    loud = np.flatnonzero(levels > gate)
    if loud.size == 0:
        return wave
    pad = int(rate * pad_ms / 1000)
    start = max(0, loud[0] * frame - pad)
    end = min(wave.size, (loud[-1] + 1) * frame + pad)
    return wave[start:end]


def write(path: Path, wave: np.ndarray, rate: int = RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(wave, -1, 1), rate, subtype="PCM_24")


def load(path: str) -> np.ndarray:
    """Any file soundfile reads (WAV, FLAC, OGG, MP3) as float32 mono at 48 kHz."""
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    wave = wave.mean(axis=1)
    if rate != RATE:
        divisor = np.gcd(RATE, rate)
        wave = resample_poly(wave, RATE // divisor, rate // divisor).astype(np.float32)
    return wave
