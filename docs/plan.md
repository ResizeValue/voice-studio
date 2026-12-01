# Voice Studio - plan

Status (2026-12-01): 0.2.0 is release-ready. The app (exe, installer, portable zip) is separate from the
packs (2 runtimes, 3 models). The frozen exe and the installed copy pass `--selftest --generate`
(both runtimes, Whisper, one generation on the GPU). The installer was tested silently: install, self-test,
uninstall.

## Done

- 0.1: window, Qwen worker (design + clone, batched), library, clone from file, radio presets, Whisper check,
  batch + export; GPU through ROCm 7.2.1 (`docs/gpu.md`).
- 0.1.1: UTF-8 in every worker stream (Cyrillic text broke when the app was started from a shortcut);
  English / Ukrainian interface; app and UI errors in logs/app.log.
- 0.2.0: packs (`studio/packs.py`): runtime packs (relocatable python-build-standalone + PyTorch,
  `tools/build_runtime.py`) and model packs (`tools/build_model_pack.py`), Models tab (status, hints,
  install from zip, remove, data folder); settings in %APPDATA%; icon; PyInstaller exe; Inno Setup
  installer; `--selftest`; `tools/release.ps1`; `tools/zip_pack.py`.

## Next

- Upload the pack zips to the Google Drive folder, put its link in README (PACKS_LINK) and
  `studio/settings.py` DEFAULT_PACKS_URL if a direct folder link is preferred.
- Download packs from inside the app (a pack index with URLs + sha256; Drive needs the confirm-token dance
  for files over 100 MB, so a GitHub Release or Hugging Face host would be simpler for in-app download).
- More engines: Kokoro (fast, no cloning, Apache-2.0), Chatterbox (cloning + emotion, MIT). Check every
  licence first; XTTS-v2 (CPML) and F5-TTS (CC-BY-NC weights) are non-commercial.
- A CUDA runtime pack for NVIDIA (untested here: no NVIDIA card).
- A Ukrainian-capable engine (Qwen3-TTS has none).
- Microphone recording in the window; waveform view and reference trimming.
- Listen: fp16 vs bf16 on the GPU (`runtimes/bench/out/`); the app uses bf16.
