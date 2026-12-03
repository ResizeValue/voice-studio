# Noise removal ("studio clean-up") with DeepFilterNet3

Status: built and tested 2026-12-03 on the CPU runtime (Ryzen 7 9700X). The worker also starts and gives the same output
with `--device cpu` on the ROCm runtime's Python. The CUDA runtime was not installed on the test PC, but it has the same
CPython 3.12 and torch 2.9.1, and the worker never touches a GPU when run with `--device cpu`.

**Verdict:** DeepFilterNet3 removes broadband room and fan noise, mains hum and synthetic keyboard typing from a voice
recording on the CPU at about **50x real time**: a 10-minute narration takes about 12 s. The worker's peak memory is
**about 0.46 GB whatever the file length**. Its output matches the official DeepFilterNet pipeline to within **-114 to
-122 dB**, which is float rounding. It adds 1.5 MB of libraries and an 8.7 MB model to a runtime pack.

## What is shipped

| Pack | Kind | Size | Contents |
|---|---|---|---|
| `deepfilternet3` | model, engine `deepfilter`, role `enhance`, `requires_libs: libs-enhance` | 8.7 MB | `weights/config.ini`, `weights/checkpoints/model_120.ckpt.best`, LICENSE-MIT.txt, LICENSE-APACHE.txt, NOTICE.txt |
| `libs-enhance` | libs, engine `deepfilter`, `site/` | 1.5 MB | `deepfilternet` 0.5.6 (unmodified), `loguru` 0.8.0, `win32-setctime` 1.2.1; THIRD_PARTY.txt |

Both packs are built by `tools/build_enhance_packs.py`. Every input is pinned:

- **Weights:** `models/DeepFilterNet3.zip` of github.com/Rikorose/DeepFilterNet at commit
  `82b0c7ad33fc756284104053817d1e855d8d8386` (2023-05-23, "models: Fix zip structure"). This is the final DFN3 model,
  and the zip's SHA-256 is checked.
- **Licence texts:** taken from that commit and checked by SHA-256.
- **Libraries:** installed with `--no-deps` at exact pins.
- **Overlap check:** the build fails if a package in the overlay is also in a runtime.
- **Import check:** the overlay is imported with the CPU and the ROCm runtime's Python.

Pack version: 2026.12.1.

Files in the app repository:

- `workers/enhance_worker.py`: the worker.
- `workers/deepfilter_dsp.py`: libdf in numpy (see below).
- `tools/build_enhance_packs.py`: builds both packs.
- `tools/test_enhance.py`: the end-to-end test.

## The worker

```
<runtime>/python/python.exe -I -X utf8 -u workers/enhance_worker.py
    --site <packs>/libs-enhance/site --weights <packs>/deepfilternet3/weights --device cpu [--threads N]
```

`--threads` defaults to min(8, logical CPUs - 2). Commands use the line-JSON protocol of `workers/protocol.py`:

- **`info`** → `{"engine": "deepfilternet3", "model": "DeepFilterNet3", "torch", "device", "threads", "sample_rate": 48000,
  "weights": bool, "params": {...}, "loaded": bool, "chunk_seconds": 10.0}`. It answers at once; the model loads on
  the first `enhance`.
- **`enhance`**, with `items: [{"in": path, "out": path}]` and
  `params: {"atten_lim_db": float|null, "post_filter": bool}`, returns
  `{"files": [{"out", "rate": 48000, "duration", "seconds", "in_rate", "in_channels", "atten_lim_db", "post_filter", "warning"?}]}`.
  - **Input:** anything libsndfile reads (WAV, FLAC, OGG, ...), at any sample rate. More than one channel is averaged to mono.
  - **Output:** 48 kHz mono 24-bit PCM WAV with the input's duration and no time shift. The STFT delay is compensated,
    as in DeepFilterNet's `enhance(pad=True)`. The file is written to `<name>.writing.wav` and renamed when complete.
  - **`atten_lim_db`:** null or 0 removes all the noise it can. A value of e.g. 12 or 20 mixes the noisy spectrum back
    in, so the noise is lowered by at most that many dB (official semantics, 0..100).
  - **`post_filter`:** DeepFilterNet's post-filter (Valin et al.), which attenuates very noisy passages a little more.
  - **Progress:** reported every 10 % as `file i/n: NN%`.
  - **Errors:** a missing file, a file with no audio, or a bad `atten_lim_db` fails the request with a message, and the
    worker keeps running.
  - **Test knob:** `params.chunk_seconds` exists only for tests.
- **`unload`** drops the model. **`quit`** works as in every worker.

### How DeepFilterNet runs on CPython 3.12 + torch 2.9.1 (the route chosen)

The pip package `deepfilternet` 0.5.6 is plain PyTorch model code. It has three problems on our runtimes:

1. **No `deepfilterlib` wheel for CPython 3.12.** It requires `deepfilterlib` (`libdf`), a Rust/PyO3 extension. PyPI has
   win_amd64 wheels only for cp38-cp311, and the last release, 0.5.6, is from 2023. Building the sdist needs a Rust
   toolchain, and it links rust-numpy against the numpy 1.x C API, while the runtimes ship numpy 2.5.4.
2. **Removed torchaudio API.** `df/__init__` imports `df.enhance`, which imports `df.io`. That module imports
   `torchaudio.backend.common.AudioMetaData`, which torchaudio 2.9 no longer has.
3. **Its metadata pins `numpy<2.0` and `packaging<24`.** This metadata is never enforced, because we install with
   `--no-deps`.

`libdf` only supplies the parts around the network:

- the STFT: a Vorbis window, hop = N/2, and a 1/(N²/2hop) analysis normalisation;
- the ERB band layout;
- the ERB-dB features with an exponential mean normalisation;
- the complex DF features with an exponential unit normalisation.

These are ~150 lines of numpy. `workers/deepfilter_dsp.py` reproduces them from the Rust source (`libDF/src/lib.rs`,
`transforms.rs` of DeepFilterLib 0.5.6). The worker registers that module as `sys.modules["libdf"]`, and it registers a
stub as `df.io` because audio I/O is done with soundfile. The `deepfilternet` package stays unmodified.

The numpy code was checked against the real libdf, in a CPython 3.11 venv with deepfilterlib 0.5.6, using four
configurations:

| Check | Result |
|---|---|
| ERB widths, window, chunked `reset=False` analysis, `erb_inv` | identical |
| Analysis | ≤ 2.3e-7 relative |
| Synthesis | ≤ 1.2e-7 |
| `erb` | ≤ 7.6e-6 dB |
| `erb_norm`, `unit_norm` | ≤ 4e-7 |

The whole pipeline was also compared with the official `df.enhance.enhance()` in that venv; see Quality below.

### Long files: streaming, not chunk-and-crossfade

**The first version did not stream state.** It ran the model on 30 s chunks with 3 s of pre-roll and a 0.48 s
crossfade. Against a one-piece run, the difference was -27 to -34 dB for ~20 s after each join. DFN3's GRUs keep a
long-term noise estimate, and 3 s of pre-roll does not rebuild it. That gave no clicks, but the outputs were not the
same.

**The worker now streams exactly.** All recurrent and stateful parts continue from one 10 s chunk to the next:

- the STFT frames;
- both feature normalisation states;
- the three GRU hidden states (`_forward` is `DfNet.forward` with resumable GRUs);
- the overlap-add synthesis.

Everything else in DFN3 is causal convolution over at most 6 past frames, plus a 2-frame look-ahead. Each chunk
therefore re-reads 16 frames of context and runs 8 frames past its end.

**Results:**

- **Chunked vs one piece:** 100 s cleaned in 10 s chunks and in one piece gives the same 24-bit samples (max |diff|
  1.2e-7).
- **vs the official one-piece `enhance()`:** -118.7 dB.

**Bounded memory.** The input is read, averaged and resampled one second at a time with soxr's streaming resampler,
which gives the same samples as a one-shot resample. The output is written as it is produced, so memory does not grow
with the file length.

| Chunk length | Peak working set, 10-min file | Speed |
|---|---|---|
| 5 s | 0.38 GB | ~28x (per-call overhead) |
| **10 s** (default) | **0.46 GB** | ~50x |
| 20 s | 0.65 GB | ~54x |

The idle worker with torch loaded is 0.25 GB.

### Alternatives rejected

- **Build deepfilterlib from source.** It needs a Rust toolchain on every build machine, and a numpy-2-compatible patch
  of the PyO3 binding. That is more moving parts for ~150 lines of arithmetic.
- **A CPython 3.11 runtime just for this engine.** That means another 0.4 GB+ runtime, against the "libs pack reuses the
  runtime's torch" design.
- **The official ONNX export (`DeepFilterNet3_onnx.tar.gz`) with onnxruntime.** onnxruntime 1.32 is already in every
  runtime. However, the export splits the model into `enc` / `erb_dec` / `df_dec` graphs whose padding and look-ahead
  live in the Rust `tract` driver. The same numpy pre/post-processing would be needed, plus re-implementations of the
  mask, deep filtering and post-filter steps. Its fixed GRU state also makes exact streaming harder. That route has
  more code to get wrong, and nothing to gain on a model that already runs at 50x real time in PyTorch.
- **A pure-torch re-implementation of the model.** The unmodified official package is the better provenance. Only
  `DfNet.forward` is re-stated in the worker, so the GRU state can be carried; every layer is the package's own.
- **Prebuilt binaries** (the `deep-filter` CLI and LADSPA plugin) were not considered: no downloaded .exe is executed.

## Licences

| Component | Licence |
|---|---|
| DeepFilterNet code and model weights | MIT OR Apache-2.0, at the user's choice (the repository README: "All code and model weights ... are dual-licensed"; the PyPI metadata of `deepfilternet` says MIT); both texts are in the model pack |
| loguru | MIT |
| win32-setctime | MIT |
| `workers/deepfilter_dsp.py` | MIT (Voice Studio), written from DeepFilterLib's MIT/Apache-2.0 source and credited in its docstring and in the pack's THIRD_PARTY.txt |

**There is no GPL or LGPL code in `libs-enhance`.**

## Measured (tools/test_enhance.py, 2026-12-03)

### Test setup

**Clean voices:** `library/voices/apc-faction-v1` (female, 6.7 s) and `bass-male-casting-v1` (low male, 7.5 s). Both
references are 24 kHz, padded with 0.75 s of silence. Each was mixed with:

- pink noise at 5 dB SNR, written as 44.1 kHz stereo WAV;
- 50 Hz mains hum with 20 harmonics at 10 dB SNR, as 24 kHz mono WAV;
- a fan (60-4000 Hz band noise plus 87 Hz blade tones with a slow swell) at 5 dB SNR, as 48 kHz mono FLAC;
- keyboard typing at 10 dB SNR, as 48 kHz mono WAV;
- pink noise and the fan again at 0 dB SNR.

One input has a Cyrillic file name, and the test unsets PYTHONIOENCODING.

### Metrics

- **SI-SDR:** measured against the clean voice.
- **Pause floor:** the level in the silent padding.
- **Whisper:** whisper-small on the CPU runtime (`asr_worker check`), scored against the transcript.

### Speed and memory

**Speed (CPU runtime, 8 threads, Ryzen 7 9700X):**

| Run | Speed |
|---|---|
| 10-min file, quiet PC | 11.8-12.7 s, **47-51x real time** (four runs) |
| Same file, PC busy with other sessions | 15-35x |
| Short clips | 30-45x, mostly per-file overhead (0.15-0.25 s per 7 s clip) |

**Latency:**

| Step | Time |
|---|---|
| Worker start + `info` (process start, torch import) | 1.9-2.5 s |
| First `enhance` of a 7 s clip (DeepFilterNet import, model load ~0.1 s, the clip itself) | 0.22-0.28 s |
| First call on the ROCm runtime's Python, CPU device | 1.4-2.9 s (the ROCm torch build's CPU path warms up slower) |

**Memory:** peak working set 0.41 GB after the short files and **0.46 GB** for the 10-minute file. The idle worker is 0.25 GB.

### Quality

The tables are the final run (`results.json` in the listening folder). The noise is random, so a re-run with other noise
moves single Whisper words; see the Whisper notes.

**At 5-10 dB SNR:**

| Case | SI-SDR noisy → cleaned (dB) | Pause floor noisy → cleaned (dBFS) | Whisper noisy → cleaned |
|---|---|---|---|
| apc, pink 5 dB (44.1k stereo) | 3.35 → 13.23 | -26.0 → -58.2 | 0.957 → 0.957 |
| apc, hum 10 dB (24k) | 8.28 → 17.81 | -31.0 → -51.6 | 0.957 → 0.957 |
| apc, fan 5 dB (48k FLAC) | 3.27 → 10.73 | -25.5 → -73.2 | 0.957 → 0.957 |
| apc, keyboard 10 dB | 8.26 → 20.13 | -32.5 → -49.2 | 0.957 → 0.957 |
| bass, pink 5 dB | 3.07 → 13.07 | -24.1 → -59.5 | 1.000 → 1.000 |
| bass, hum 10 dB | 7.92 → 17.31 | -28.9 → -49.1 | 1.000 → 1.000 |
| bass, fan 5 dB | 2.87 → 11.67 | -23.4 → -71.9 | 0.909 → 0.837 |
| bass, keyboard 10 dB | 7.94 → 22.24 | -31.3 → -63.7 | 1.000 → 1.000 |

**At 0 dB SNR:**

| Case | SI-SDR noisy → cleaned (dB) | Pause floor noisy → cleaned (dBFS) | Whisper noisy → cleaned | Whisper, `atten_lim_db` 20 |
|---|---|---|---|---|
| apc, pink 0 dB | -1.78 → 9.55 | -20.9 → -55.8 | 0.957 → 0.957 | 0.957 |
| apc, fan 0 dB | -1.74 → 6.23 | -20.5 → -59.6 | 0.957 → 0.933 | 0.957 |
| bass, pink 0 dB | -2.07 → 9.46 | -18.9 → -53.6 | 1.000 → 0.955 | 0.884 |
| bass, fan 0 dB | -1.98 → 7.95 | -18.5 → -61.4 | 0.622 → 0.818 | 0.909 |

**Gains:** SI-SDR improves by 7-14 dB, and the noise in pauses drops by 17-48 dB. The keyboard is "typing": 1.5 kHz+
clicks with lower thocks, about 7 a second.

**Whisper:**

- **Mean scores, final run:**

  | SNR | Clean | Noisy | Cleaned | Cleaned, atten 20 |
  |---|---|---|---|---|
  | 5-10 dB | 0.978 | 0.967 | 0.958 | |
  | 0 dB | 0.978 | 0.884 | 0.916 | 0.927 |

- **An earlier run with other noise** (without the keyboard case): 0.979 → 0.979 at 5-10 dB, and at 0 dB 0.904 → 0.856,
  with 0.890 at atten 20.
- **It is a wash at 5-10 dB.** Whisper hears the cleaned files about as well as the noisy ones. The differences are
  single words ("my signal" → "MySignal", "APC" → "ABC"), and they show up on the cleaned side about as often as on the
  noisy side.
- **At 0 dB, full removal can go either way.** Whisper is trained on noisy speech, and the residual distortion of a
  heavy clean-up sometimes costs it more than the noise did (bass fan 0 dB in the earlier run: 0.884 → 0.682).
- **`atten_lim_db` 20 was the best or equal-best for recognition in both runs.** In a sweep on the earlier run's 0 dB
  files, 12 helped as much or more (bass fan 0 dB: 0.682 → 0.844).
- **The post-filter made Whisper worse at 0 dB** in that sweep (bass fan: 0.511). It is good for the ear in pauses,
  not for recognition.
- **The test's gate:** only the 5-10 dB mean is checked (cleaned may not fall more than 0.01 below noisy). The 0 dB
  numbers are reported, not checked.

**`atten_lim_db` on bass/pink 5 dB:**

| Setting | Pause floor (dBFS) | SI-SDR (dB) |
|---|---|---|
| null (full) | -59.5 | 13.1 |
| 12 | -35.9 | 10.8 |
| post-filter | -65.7 | 13.1 |

**10-minute narration:** all 17 library voices, looped, with noise changing every 40 s between pink 5 dB, hum 10 dB and
fan 5 dB, as 44.1 kHz stereo FLAC. SI-SDR goes from 4.32 to 13.25 dB, and the pause floor from -27.9 to -55.4 dBFS.

**Against the official pipeline** (deepfilternet 0.5.6 + deepfilterlib 0.5.6 + torch 2.0.1, CPython 3.11, the same
weights; the 48 kHz cases, atten 12 + post-filter, and a 100 s excerpt in one piece and chunked): the difference is
**-113.9 to -121.9 dB** over two runs, and max |diff| is ≤ 3.9e-6.

The listening files are in `C:\Users\SolFo\VoiceStudio-upload\enhance-test\`: `*_noisy.*`, `*_cleaned*.wav`,
`*_clean.wav`, `long_noisy.flac` / `long_cleaned.wav`, and `results.json`.

## For the integrator

- **Engine and packs:** the engine id is `deepfilter`. Its model has `role: "enhance"` and needs `libs-enhance`, like
  kokoro/chatterbox's generic pattern. The pack manifest adds `"device": "cpu"`: start this worker with `--device cpu`
  on whatever runtime is installed. The GPU gives no benefit at 50x real time, and on ROCm it would mean MIOpen.
- **ROCm:** never set `HIP_VISIBLE_DEVICES=-1` / `CUDA_VISIBLE_DEVICES=-1` to "hide" the GPU on the ROCm runtime. ROCm
  torch then probes the hardware at import ("Failed to get device count", and an `offload-arch` call). A plain import
  plus `--device cpu` never queries the GPU: `df.utils.get_device()` is pinned to the worker's device through the
  config.
- **ROCm stderr noise:** the ROCm runtime sometimes prints `offload-arch failed ... No module named 'rocm_sdk_core'` to
  stderr while torch loads. This is harmless and goes to the worker log.
- **Sample rates:** any input rate is accepted, and the output is always 48 kHz mono PCM_24. To put a cleaned
  recording back into a 24 kHz voice reference, resample it afterwards.
- **Batching:** one request can carry many items. Progress is per file, every 10 %.
- **Defaults for a UI:**
  - "Clean" = `atten_lim_db: null`.
  - "Gentle" = `atten_lim_db: 12-20` (keeps a natural room tone, and is better for very noisy recordings and for Whisper).
  - Post-filter: off by default.
- **Performance:** per-file overhead is ~0.15 s, and the first call adds ~0.1 s of model load. The worker is cheap to
  keep alive (0.25 GB idle).

## Problems hit

- `deepfilterlib` has no cp312 wheel, `df.io` needs a removed torchaudio API, and `deepfilternet` pins numpy < 2. All
  three are solved as described above, without modifying the package.
- `torch.load` defaults to `weights_only=True` in torch 2.6+. The DFN3 checkpoint is a plain state dict and loads that
  way. The worker does not use `df.checkpoint.read_cp`, which calls `exit(1)` on errors.
- Hiding the GPU through environment variables made ROCm torch probe the hardware (see above), so it is not done.
- Chunking with pre-roll + crossfade left long-lived differences after each join, so it was replaced by state streaming.
- The test environment printed Cyrillic paths through a cp1252 console in the reference venv. The test now runs it
  with `-X utf8`. The worker itself was always fine: protocol.py streams are UTF-8.

## Rebuild / retest

```powershell
runtimes\app\Scripts\python.exe -I tools\build_enhance_packs.py              # both packs into packs\ (needs uv on PATH)
runtimes\app\Scripts\python.exe -I tools\test_enhance.py --out <folder>     # add --reference <py311 with deepfilternet+deepfilterlib>
```

The reference venv used here was built like this; it is not shipped:

```
uv venv --python 3.11 --managed-python
uv pip install torch==2.0.1 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cpu
uv pip install deepfilternet==0.5.6 deepfilterlib==0.5.6 "numpy<2" soundfile scipy
```
