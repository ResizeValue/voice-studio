<p align="center"><img src="assets/icon.png" width="96" alt=""></p>

# Voice Studio

A desktop app for local text-to-speech on Windows. Write a line, pick a voice, get takes.
Everything runs offline on your own PC, on the CPU or on an AMD Radeon GPU.

- **Speak**: any saved voice, several takes per line, reproducible seeds, starring the best take.
- **Design voices from a description**: "a weathered sergeant in his fifties, low gravelly baritone…".
  You get several candidates; save the one you like as a voice.
- **Clone a voice from a recording**: 5–15 s of clean speech plus its transcript.
  Whisper can transcribe the recording for you.
- **Voice library**: names, tags, notes, favourites, reference audio. Each voice is a plain folder.
- **Batch**: paste a CSV or a text file of lines and get takes for every line. Export writes one
  `<id>.wav` per line plus a manifest.
- **Post-processing**: clean (48 kHz, normalised) and two military-radio treatments.
- **Word check**: Whisper hears each take and scores it against the text, so a garbled take stands out.
- Interface in English and Ukrainian.

Engine: [Qwen3-TTS 1.7B](https://huggingface.co/Qwen) (Base for cloning, VoiceDesign for new voices).
It speaks 10 languages: English, Chinese, German, French, Spanish, Italian, Portuguese, Russian,
Japanese and Korean.

## Install

1. Download `VoiceStudio-<version>-Setup.exe` from [Releases](../../releases). It installs for your
   user, needs no admin rights and adds a Start-menu entry. A portable zip is there too.
2. Download the **packs** you need (below) and install them: open the **Models** tab →
   **Install from .zip…**, or unpack the zips into the packs folder (**Open packs folder**).

The app itself is ~130 MB and holds no model. Models and their Python runtimes are separate packs,
so you download only what you use.

## Model packs

You need **one runtime** and **the models** you want.

| Pack | Kind | Size | What it is for |
|---|---|---|---|
| `runtime-torch-cpu` | runtime | 0.39 GB (1.3 GB unpacked) | PyTorch on the CPU. Works on any x64 PC; slow (a 2 s line takes ~10 s). |
| `runtime-torch-rocm` | runtime | 2.5 GB (7.0 GB unpacked) | PyTorch on an **AMD Radeon RX 9000** GPU (ROCm 7.2.1, Adrenalin 26.2.2+). ~8× the CPU on batches. |
| `qwen3-tts-1.7b-base` | model | 4.5 GB | Speaking with saved voices and cloning recordings. **Needed to speak.** |
| `qwen3-tts-1.7b-voicedesign` | model | 4.5 GB | Creating voices from a text description. |
| `whisper-small` | model | 0.48 GB | Optional: word check of takes and transcription of recordings. |

**Download: [the Voice Studio Packs folder on Google Drive](https://drive.google.com/drive/folders/1KjEHw501QpegFDMYZ9PypP4iGqAkS_cc)**. To speak on an AMD GPU, get `runtime-torch-rocm` + `qwen3-tts-1.7b-base`; on any other PC, get `runtime-torch-cpu` + `qwen3-tts-1.7b-base`.

Checksums (SHA-256) are in `packs.json` in the same folder.
NVIDIA GPUs: no CUDA runtime pack yet; `tools/build_runtime.py` is the place to add one.

### Measured speed (Qwen3-TTS 1.7B Base, Ryzen 7 9700X / RX 9070 XT)

| | 8 lines in one batch | per line |
|---|---|---|
| CPU | 30.5 s | 3.8 s |
| GPU (ROCm) | 3.9 s | 0.5 s |

Jobs are always batched: 8 takes or lines per model call on the GPU, 4 on the CPU. Details are in [docs/gpu.md](docs/gpu.md).

## Data

Voices, takes and packs live in the **data folder**, `Documents\Voice Studio` by default. You can change
it on the Models tab. Settings are in `%APPDATA%\VoiceStudio`, logs in `%LOCALAPPDATA%\VoiceStudio\logs`.
Uninstalling keeps your data.

Clone only your own voice, or a voice you have the right to use. The app asks you to confirm this.

## Build from source

Windows, Python 3.12 and [uv](https://docs.astral.sh/uv/):

```powershell
uv venv runtimes\app --python 3.12
uv pip install --python runtimes\app\Scripts\python.exe pywebview numpy scipy soundfile pyinstaller pillow
runtimes\app\Scripts\python.exe main.py          # run from source (data folder: see above)
powershell -File tools\release.ps1               # exe + installer (Inno Setup 6) + portable zip
```

Packs:

```powershell
python tools\build_runtime.py cpu  --out packs\runtime-torch-cpu
python tools\build_runtime.py rocm --out packs\runtime-torch-rocm
python tools\build_model_pack.py qwen-base   --source <Qwen3-TTS-12Hz-1.7B-Base>        --out packs\qwen3-tts-1.7b-base
python tools\build_model_pack.py qwen-design --source <Qwen3-TTS-12Hz-1.7B-VoiceDesign> --out packs\qwen3-tts-1.7b-voicedesign
python tools\build_model_pack.py whisper-small --source <faster-whisper-small>          --out packs\whisper-small
python tools\zip_pack.py packs\* --out <upload folder>
```

`VoiceStudio.exe --selftest [--generate]` checks an installation without opening a window and writes
`logs\selftest.json`.

### How it is put together

- `main.py`, `studio/`: the window (pywebview + Edge WebView2) and the API the page calls.
- `ui/`: plain HTML, CSS and JS. No build step. Strings are in `ui/i18n.js` and `studio/i18n.py`.
- `workers/`: one process per engine, started with the runtime pack's own Python and spoken to as
  line-delimited JSON over stdin/stdout (`workers/protocol.py`). A model with other dependencies
  becomes a new worker plus a new runtime; it is never added to the app.
- `studio/packs.py`: pack discovery. An engine is a model family on an installed runtime that supports it.

## Licences

Voice Studio is MIT. Every pack carries its own licence: Qwen3-TTS is Apache-2.0, Whisper is MIT,
PyTorch is BSD-3-Clause, and ROCm is AMD's.
