"""DeepFilterNet's signal processing (libdf, DeepFilterLib 0.5.6) in numpy, for the enhance worker.

The `deepfilternet` Python package needs `libdf`, a Rust extension (pip: DeepFilterLib) with wheels only for
CPython 3.8-3.11 and built against numpy 1.x. The model code itself is plain PyTorch; libdf only supplies the
STFT, the ERB band layout and the two feature normalisations. This module reproduces them from the Rust source
(libDF/src/lib.rs, transforms.rs of DeepFilterLib 0.5.6) and is checked against the real libdf by
tools/test_enhance.py --reference (the same features and the same enhanced audio to float precision).

It is registered as `libdf` in sys.modules by workers/enhance_worker.py, so the unmodified `deepfilternet`
package imports it; the worker itself uses the vectorised helpers (`Stft`, `erb_db`, `MeanNorm`, `UnitNorm`)
so a long file is processed in chunks with the normalisation state carried across them.
"""
from __future__ import annotations

import numpy as np

try:  # scipy is in every runtime pack (librosa needs it); numpy is the fallback
    from scipy import fft as _fft
    from scipy.signal import lfilter as _lfilter
except ImportError:  # pragma: no cover
    _fft, _lfilter = None, None

MEAN_NORM_INIT = (-60.0, -90.0)
UNIT_NORM_INIT = (0.001, 0.0001)
WORKERS = 1  # FFT threads; the worker sets it from --threads


def _rfft(x: np.ndarray) -> np.ndarray:
    if _fft is not None:
        return _fft.rfft(x, axis=-1, workers=WORKERS)
    return np.fft.rfft(x, axis=-1)


def _irfft(x: np.ndarray, n: int) -> np.ndarray:
    if _fft is not None:
        return _fft.irfft(x, n=n, axis=-1, workers=WORKERS)
    return np.fft.irfft(x, n=n, axis=-1)


# ------------------------------------------------------------------ band layout and window

def _freq2erb(freq_hz):
    return np.float32(9.265) * np.log1p(np.float32(freq_hz) / np.float32(24.7 * 9.265))


def _erb2freq(n_erb):
    return np.float32(24.7 * 9.265) * (np.exp(np.float32(n_erb) / np.float32(9.265)) - np.float32(1.0))


def erb_band_widths(sr: int, fft_size: int, nb_bands: int, min_nb_freqs: int) -> np.ndarray:
    """Number of FFT bins per ERB band (libdf erb_fb), summing to fft_size // 2 + 1. f32 maths like Rust."""
    nyq = sr // 2
    freq_width = np.float32(sr) / np.float32(fft_size)
    erb_low, erb_high = _freq2erb(0.0), _freq2erb(float(nyq))
    step = (erb_high - erb_low) / np.float32(nb_bands)
    widths = [0] * nb_bands
    prev, over = 0, 0
    for i in range(1, nb_bands + 1):
        f = _erb2freq(erb_low + np.float32(i) * step)
        fb = int(np.floor(np.float32(f / freq_width) + np.float32(0.5)))  # f32::round: half away from zero
        nb = fb - prev - over
        if nb < min_nb_freqs:
            over = min_nb_freqs - nb
            nb = min_nb_freqs
        else:
            over = 0
        widths[i - 1] = nb
        prev = fb
    widths[-1] += 1
    too_large = sum(widths) - (fft_size // 2 + 1)
    if too_large > 0:
        widths[-1] -= too_large
    return np.asarray(widths, dtype=np.int64)


def vorbis_window(fft_size: int) -> np.ndarray:
    half = fft_size // 2
    i = np.arange(fft_size, dtype=np.float64)
    s = np.sin(0.5 * np.pi * (i + 0.5) / half)
    return np.sin(0.5 * np.pi * s * s).astype(np.float32)


def _offsets(widths: np.ndarray) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(widths)[:-1]]).astype(np.int64)


# ------------------------------------------------------------------ vectorised STFT with state

class Stft:
    """libdf's analysis / synthesis: Vorbis window, hop = frame, 1/(N^2/(2 hop)) normalisation on analysis.

    Frame t of a stream sees samples [(t-1) hop, (t+1) hop) (for N = 2 hop), the first frame zeros before the
    signal, exactly like the Rust frame loop. `analysis` / `synthesis` keep their memory between calls, so a
    signal fed in pieces gives the same frames as in one go.
    """

    def __init__(self, fft_size: int = 960, hop_size: int = 480):
        assert hop_size * 2 <= fft_size
        self.n, self.hop = fft_size, hop_size
        self.window = vorbis_window(fft_size)
        self.wnorm = np.float32(1.0 / (fft_size ** 2 / (2 * hop_size)))
        self.reset()

    def reset(self) -> None:
        self.a_mem = np.zeros(self.n - self.hop, np.float32)
        self.s_mem = np.zeros(self.n - self.hop, np.float32)

    def frames_of(self, samples: np.ndarray, memory: np.ndarray) -> np.ndarray:
        """Spectra of the whole frames in `samples` given the preceding n-hop samples (no state change)."""
        count = len(samples) // self.hop
        extended = np.concatenate([memory, samples[:count * self.hop]]).astype(np.float32, copy=False)
        if count == 0:
            return np.zeros((0, self.n // 2 + 1), np.complex64)
        view = np.lib.stride_tricks.sliding_window_view(extended, self.n)[::self.hop][:count]
        return (_rfft(view * self.window) * self.wnorm).astype(np.complex64)

    def analysis(self, samples: np.ndarray) -> np.ndarray:
        """[T*hop] float -> [T, N/2+1] complex64; a remainder shorter than a hop is dropped (as libdf does)."""
        count = len(samples) // self.hop
        spec = self.frames_of(samples, self.a_mem)
        extended = np.concatenate([self.a_mem, np.asarray(samples[:count * self.hop], np.float32)])
        self.a_mem = extended[len(extended) - (self.n - self.hop):].copy()
        return spec

    def synthesis(self, spec: np.ndarray) -> np.ndarray:
        """[T, N/2+1] complex -> [T*hop] float32, overlap-added with the previous call's tail."""
        count = spec.shape[0]
        frames = (_irfft(spec, self.n) * self.n).astype(np.float32) * self.window  # realfft: unnormalised
        out = np.zeros(count * self.hop + self.n - self.hop, np.float32)
        out[:self.n - self.hop] += self.s_mem
        for k in range(self.n // self.hop):  # a few strided adds instead of a frame loop
            part = frames[:, k * self.hop:(k + 1) * self.hop]
            out[k * self.hop:k * self.hop + count * self.hop] += part.reshape(-1)
        self.s_mem = out[count * self.hop:].copy()
        return out[:count * self.hop]


# ------------------------------------------------------------------ features

def erb_db(spec: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """Mean power per ERB band in dB: [..., F] complex -> [..., E] float32 (libdf erb(db=True))."""
    power = spec.real.astype(np.float32) ** 2 + spec.imag.astype(np.float32) ** 2
    bands = np.add.reduceat(power, _offsets(widths), axis=-1) / widths.astype(np.float32)
    return (np.log10(bands + np.float32(1e-10)) * np.float32(10.0)).astype(np.float32)


def _smooth(values: np.ndarray, state: np.ndarray, alpha: float) -> np.ndarray:
    """s_t = a s_{t-1} + (1-a) x_t over axis 0 of [T, F] from s_{-1} = state; returns every s_t."""
    alpha = np.float32(alpha)
    if _lfilter is not None:
        b, a = np.array([1.0 - alpha], np.float32), np.array([1.0, -alpha], np.float32)
        zi = (alpha * state)[None, :].astype(np.float32)
        out, _ = _lfilter(b, a, values, axis=0, zi=zi)
        return out.astype(np.float32, copy=False)
    out = np.empty_like(values, dtype=np.float32)
    s = state.astype(np.float32).copy()
    for t in range(values.shape[0]):
        s = values[t] * (1 - alpha) + s * alpha
        out[t] = s
    return out


class MeanNorm:
    """Exponential mean normalisation of the ERB dB features (band_mean_norm_erb), state kept across calls."""

    def __init__(self, nb_erb: int, alpha: float):
        self.alpha = alpha
        self.state = np.linspace(MEAN_NORM_INIT[0], MEAN_NORM_INIT[1], nb_erb, dtype=np.float32)

    def __call__(self, erb: np.ndarray) -> np.ndarray:  # [T, E]
        if erb.shape[0] == 0:
            return erb.astype(np.float32)
        s = _smooth(erb, self.state, self.alpha)
        self.state = s[-1].copy()
        return ((erb - s) / np.float32(40.0)).astype(np.float32)

    def trajectory(self, erb: np.ndarray) -> np.ndarray:
        return _smooth(erb, self.state, self.alpha)


class UnitNorm:
    """Exponential unit normalisation of the complex DF features (band_unit_norm), state kept across calls."""

    def __init__(self, nb_freqs: int, alpha: float):
        self.alpha = alpha
        self.state = np.linspace(UNIT_NORM_INIT[0], UNIT_NORM_INIT[1], nb_freqs, dtype=np.float32)

    def __call__(self, spec: np.ndarray) -> np.ndarray:  # [T, F] complex
        if spec.shape[0] == 0:
            return spec.astype(np.complex64)
        s = _smooth(np.abs(spec).astype(np.float32), self.state, self.alpha)
        self.state = s[-1].copy()
        return (spec / np.sqrt(s)).astype(np.complex64)


# ------------------------------------------------------------------ the libdf module surface

class DF:
    """libdf.DF: the STFT state plus the band layout (only what the deepfilternet package calls)."""

    def __init__(self, sr: int, fft_size: int, hop_size: int, nb_bands: int = 32, min_nb_erb_freqs: int = 1):
        self._sr, self._stft = sr, Stft(fft_size, hop_size)
        self._widths = erb_band_widths(sr, fft_size, nb_bands, min_nb_erb_freqs)

    def analysis(self, audio, reset: bool = True):  # [C, T] -> [C, T/hop, F]
        out = []
        for channel in np.asarray(audio, np.float32):
            if reset:
                self._stft.reset()
            out.append(self._stft.analysis(channel))
        return np.stack(out)

    def synthesis(self, spec, reset: bool = True):  # [C, T, F] -> [C, T*hop]
        out = []
        for channel in np.asarray(spec, np.complex64):
            if reset:
                self._stft.reset()
            out.append(self._stft.synthesis(channel))
        return np.stack(out)

    def erb_widths(self):
        return self._widths.copy()

    def fft_window(self):
        return self._stft.window.copy()

    def sr(self):
        return self._sr

    def fft_size(self):
        return self._stft.n

    def hop_size(self):
        return self._stft.hop

    def nb_erb(self):
        return len(self._widths)

    def reset(self):
        self._stft.reset()


def erb(input, erb_fb, db: bool = True):
    spec = np.asarray(input)
    if db:
        return erb_db(spec, np.asarray(erb_fb, np.int64))
    power = spec.real ** 2 + spec.imag ** 2
    widths = np.asarray(erb_fb, np.int64)
    return (np.add.reduceat(power, _offsets(widths), axis=-1) / widths).astype(np.float32)


def erb_inv(input, erb_fb):
    return np.repeat(np.asarray(input, np.float32), np.asarray(erb_fb, np.int64), axis=-1)


def erb_norm(erb, alpha: float, state=None):  # [C, T, E]
    erb = np.asarray(erb, np.float32)
    out = np.empty_like(erb)
    for c in range(erb.shape[0]):
        norm = MeanNorm(erb.shape[-1], alpha)
        if state is not None:
            norm.state = np.asarray(state, np.float32)[c].copy()
        out[c] = norm(erb[c])
    return out


def unit_norm(spec, alpha: float, state=None):  # [C, T, F]
    spec = np.asarray(spec, np.complex64)
    out = np.empty_like(spec)
    for c in range(spec.shape[0]):
        norm = UnitNorm(spec.shape[-1], alpha)
        if state is not None:
            norm.state = np.asarray(state, np.float32)[c].copy()
        out[c] = norm(spec[c])
    return out


def unit_norm_init(num_freq_bins: int):
    return np.linspace(UNIT_NORM_INIT[0], UNIT_NORM_INIT[1], num_freq_bins, dtype=np.float32).reshape(1, -1)
