# Voice Studio - plan

Status (2026-12-03): 0.6.0 is current (Studio tab, accent-free cloning); three engines (Qwen3-TTS, Kokoro, Chatterbox) on the CPU, an AMD RX 9000
or an NVIDIA GPU, packs downloaded and updated from inside the app, self-update.
0.3.0 downloaded packs itself. The Models tab reads `catalog.json` (GitHub raw, with
the bundled copy as the offline fallback), recommends a runtime for the GPU it finds, and downloads, joins,
verifies and installs packs. Packs are the `packs-2026.12.1` GitHub release, with zips over 2 GiB split into
parts. Verified head-less: `tools/download_test.py` interrupted and resumed downloads from GitHub, SHA-256
matched, and the downloaded CPU runtime runs.

## Done

- 0.1: window, Qwen worker (design + clone, batched), library, clone from file, radio presets, Whisper check,
  batch + export; GPU through ROCm 7.2.1 (`docs/gpu.md`).
- 0.1.1: UTF-8 in every worker stream; English / Ukrainian interface; logs/app.log.
- 0.2.0: packs (runtime + model), Models tab, settings in %APPDATA%, icon, PyInstaller exe, Inno Setup
  installer, `--selftest`, `tools/release.ps1`, `tools/zip_pack.py`.
- 0.3.0: in-app download (`studio/download.py`): catalog, GPU profile ("amd-rdna4" for Radeon RX 9xxx),
  "Download recommended", per-pack download / update, resume over HTTP Range, multi-part packs,
  disk-space check, SHA-256 check, install and cleanup; `tools/make_catalog.py`, `tools/split_parts.py`,
  `tools/download_test.py`, `tools/check_catalog.py`.

- 0.3.1: HTTPS in the frozen app (the app venv's base Python had an ssl module that failed once bundled;
  rebuilt on uv's standard CPython; tools/release.ps1 now runs `--selftest --check-update`).
- 0.3.2: self-update (`studio/updater.py`): GitHub releases/latest, background download, SHA-256 from the
  asset digest, silent Inno install started directly (a detached cmd hung on `timeout`), never a downgrade.
- 0.3.3: relaunch after the update with `--after-update` (waits, retries while fresh DLLs are locked).
  Verified: 0.3.2 `--selftest --apply-update` reinstalled itself from GitHub; the 0.3.3 setup run as the
  updater runs it installed and reopened the app.
- 0.4.0: Kokoro 82M (54 built-in voices, 9 languages) and Chatterbox (cloning, emotion, en + 22 languages)
  as generic engines: a third pack kind "libs" (extra packages put in front of a runtime's own, reusing its
  torch) + model packs that declare their languages, params and voices; the UI follows the selected engine
  (voices, languages, knobs). Catalog entries carry "requires", so a model pulls its libraries.
  Built by agents: workers/kokoro_worker.py + tools/build_kokoro_packs.py, workers/chatterbox_worker.py +
  tools/build_chatterbox_packs.py + docs/chatterbox.md. Verified through the app Api: Kokoro (CPU) and
  Chatterbox (GPU, English and Russian) with radio + Whisper; the downloaded Kokoro packs speak from their
  new folder; the frozen 0.4.0 exe's self-test answers on every engine.
- 0.5.0: NVIDIA GPUs: the `runtime-torch-cuda` pack (torch 2.9.1+cu128, Turing / GTX 16 / RTX 20 and newer,
  driver 570+), GPU profile "nvidia" (`download.hardware_profile`: an NVIDIA name with RTX or GTX 16).
  The published model and libs packs list only torch-rocm / torch-cpu, so `packs.runs_on` treats a pack proven
  on ROCm as runnable on CUDA (same torch API and version; no pack holds GPU code). `protocol.setup_torch`
  is the one GPU set-up for every worker: it refuses with a plain reason when torch sees no GPU, and turns
  MIOpen off on ROCm only (cuDNN stays on for CUDA). Verified on an AMD PC (no NVIDIA card here): the CUDA
  runtime builds, Qwen / Kokoro / Chatterbox speak on it with --device cpu, the GPU engine refuses with the
  driver message. NOT verified: generation on a real NVIDIA GPU - needs a tester.

- 0.6.0: Studio tab. Microphone recording in the app process through PortAudio (`studio/recorder.py`,
  sounddevice; WASAPI device list, live level meter, a microphone check that measures voice and room level,
  verdicts no_signal / too_quiet / clipping / noisy / short), texts to read for a voice sample (`studio/recordings.py`
  READING: en Harvard sentences, uk, ru), recordings kept in `<data>/recordings/<id>/`, file import, studio
  clean-up = DeepFilterNet3 noise removal (`workers/enhance_worker.py` + `workers/deepfilter_dsp.py`, packs
  `deepfilternet3` + `libs-enhance`, built by an agent: `docs/enhance.md`) then `studio/voicefx.py` (high-pass,
  de-ess, 3:1 compressor, speech at -19 dBFS RMS, -1 dBFS limiter), Whisper text, "make a voice" and
  "re-voice with my voice" hand-offs. Accent-free cloning: `packs.ACCENT_FREE` (Qwen x_vector_only, Chatterbox
  cfg_weight 0) behind one Speak-tab switch. Verified head-less: mic stream opens (1.5 s, nothing saved),
  fan noise -25 -> -74 dBFS after clean-up, Whisper text from a recording, Qwen accent-free take scores 1.0.
  NOT verified: Alex's own voice through the accent-free path (needs his ears), recording in the frozen app
  by a person.

## Next

- Hugging Face mirror: the repo `bsmtr/voice-studio-packs` exists and is empty. When the owner logs in the
  `hf` CLI, upload the whole zips there and add `--base-url https://huggingface.co/bsmtr/voice-studio-packs/resolve/main`
  to make_catalog (each single-part pack then has two hosts). An unused fine-grained token
  "voice-studio-packs-upload" (write access to that repo only) was created for this and can be deleted.
- The Google Drive folder "Voice Studio Packs" (with packs.json only) is superseded by the GitHub release.
- NVIDIA: confirm on a real card (a tester runs `--selftest --generate` with the CUDA runtime) and measure speed;
  GTX 10xx (Pascal) would need a cu126 runtime.
- A Ukrainian-capable engine (none of the three speaks Ukrainian).
- Kokoro on the GPU is only ~1.5-2x the CPU (MIOpen off: slow convolutions, step-by-step LSTMs).
- Chatterbox: no batching (one take per call), CPU RTF ~4.5; upstream is archived. Japanese left out (pykakasi is GPL).
- Microphone recording; waveform view and reference trimming.
- Listen: fp16 vs bf16 on the GPU (`runtimes/bench/out/`); the app uses bf16.
