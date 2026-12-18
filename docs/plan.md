# Voice Studio - plan

Status (2026-12-18): 0.8.1 is current (0.8.0's voice repair; 0.8.1 frees video memory: a button, workers end with the app); three engines (Qwen3-TTS, Kokoro, Chatterbox) on the CPU, an AMD RX 9000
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
- 0.7.0 (2026-12-06): the voice chain. `studio/voicefx.py` became nine described stages (`STAGES`: id, params
  with range/step/default/unit; the UI draws them by reflection, labels `fx.<stage>.*` in `ui/i18n.js`) and full
  `PRESETS` (natural, youtube = default, podcast, radio). DSP: Butterworth low cut (12/24 dB/oct), a downward
  expander whose threshold sits over the measured room level, RBJ shelves and bells, the split-band de-esser,
  a soft-knee compressor relative to the voice level, an asymmetric tanh at 2x the rate, BS.1770-4 integrated
  loudness (checked: a 0 dBFS 997 Hz sine reads -3.01 LUFS), a 4x-oversampled true-peak limiter with up to three
  loudness correction passes. Noise removal is cached per strength as `denoised-<dB>.wav`, so a slider change
  re-runs in about 1 s. The chain the user had last is kept in settings (`studio_chain`, `studio_preset`).
  New API: `fx_spec`, `fx_curve`, `fx_remember`, `recording_clean(rec_id, chain, preset)`, `recording_export`.
  Verified head-less on two real 15-33 s microphone takes: every preset lands on its LUFS target within
  0.3 LU at -1.0 dBTP, lengths unchanged, no NaN; the Api path (denoise + chain) 9.9 s cold and 1.2 s warm;
  Whisper hears the processed take word for word as it hears the original. NOT verified: how it sounds to a
  person (Alex's ears), the Save-as dialog in the frozen app.
- 0.8.0 (2026-12-16): voice REPAIR, after Alex rejected 0.7's chain ("it changes the sound but removes none of the
  real problems: mouth clicks, odd noises, the voice is not clear"). Measured on his takes: the room is silent
  (-90 dBFS), the problems are mouth clicks and a boomy mic (50-150 Hz the loudest band, 1-3 kHz 9 dB under it),
  and 0.7 made them worse (+2 dB at 120 Hz, +20 dB of makeup lifting the mouth noise, a gate keyed to the silent
  room). New stages, `studio/voicerepair.py`: voice activity (autocorrelation voicing at 8 kHz, widened 150 ms);
  `declick` (2 kHz+ bursts <= 3 ms over the 20 ms median, +8 dB bar inside loud vowels, LSAR fill: synthetic
  clicks in pauses removed by 56-97 dB, clean speech changed at -27 dB overall); `clean_pauses` (non-speech
  lowered 24 dB); `clarity` (voiced long-term 1/3-octave spectrum vs a Byrne-1994 LTASS target with rumble
  rolled off and 2-5 kHz lifted, smoothed, -12/+6 dB, one 4095-tap linear-phase FIR; the curve is drawn per
  take). The gate is gone; EQ defaults flat; warmth off. AI restoration: Resemble Enhance (MIT, code
  8e978149, weights HF 4e3510ce) in `workers/restore_worker.py`, packs `resemble-enhance` (713 MB fp16
  safetensors converted once from the DeepSpeed checkpoint) + `libs-restore` (vendored inference code, five
  patched files), engine id `restore` on the GPU runtime first; details `docs/restore.md`. Cached per
  settings as `restored-<...>.wav`; the job releases the TTS workers first (8.8 GB VRAM peak).
  Verified head-less on Alex's two takes through the Api on ROCm: 119-285 s cold for 54/44 s (the GPU was
  shared with other jobs), re-runs with other sliders 4 s; -14.3/-14.5 LUFS at -1.0 dBTP; Whisper hears the
  restored take as it hears the original (one word differs). NOT verified: how it sounds to Alex; CUDA.
- 0.8.1 (2026-12-18): video memory, after a user reported the app does not free it. Cause: an engine's
  process keeps its model loaded until another engine is used or the window closes (by design, for fast
  repeats), so after an AI restoration 8.8 GB stayed held; and Windows does not end child processes with their
  parent, so after a crash or a Task Manager kill a worker lived on until its current request finished. Fix:
  every worker is assigned to a Windows job object with KILL_ON_JOB_CLOSE (`studio/workers.py`), so the system
  ends them however the app ends; a "Free video memory" box in the side panel lists the loaded engines and
  stops every idle one (a worker in a request is left to finish; `WorkerPool.release_idle`). Verified with a
  dummy worker: the button stopped the idle process and kept the busy one; `taskkill /F` of the parent left
  no worker alive (the busy one had 10 minutes to go).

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
