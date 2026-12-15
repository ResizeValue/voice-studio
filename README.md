<p align="center"><img src="assets/icon.png" width="96" alt=""></p>

# Voice Studio

A desktop app for local text-to-speech on Windows. Write a line, pick a voice, get takes.
Everything runs offline on your own PC: on the CPU, on an AMD Radeon RX 9000 or on an NVIDIA GPU.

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
- **Studio**: record your own voice in the app (microphone check with voice and room levels, texts to read
  for a voice sample), open any voice track, get its text from Whisper, and turn it into a voice.
- **Voice chain**: repair first, then finish, as stages you switch on and off and tune with sliders. Repair:
  AI noise removal (DeepFilterNet), **AI speech restoration** (Resemble Enhance: the voice is rebuilt as studio
  speech, so mouth noise, room and a muffled mic go away; about real time on a GPU), mouth-click removal
  (short bursts cut out and re-filled by AR interpolation), breaths and pauses lowered by voice activity, and
  **clarity**, which measures the take's own spectrum and matches it to a broadcast voice. Finish: low cut,
  four-band EQ (with its curve drawn), de-esser, compressor, tube warmth, loudness to a LUFS target (ITU-R
  BS.1770: -14 for YouTube, -16 for podcasts) and a true-peak limiter. Presets (Natural, YouTube voice-over, Podcast, Radio), loudness and peak
  measured before and after, A/B at the same moment, and "Save as" for the finished WAV. The original take is
  never changed.
- **Accent-free speech**: an option that takes only the timbre of a cloned voice, not its pronunciation
  (Qwen: speaker embedding only; Chatterbox: `cfg_weight` 0). Write or dictate a script in English and hear it
  in your own voice without your accent; the voice is a little less like you than a full clone.
- Interface in English and Ukrainian.

Engines (each is optional; install the ones you want):

| Engine | Voices | Languages | Speed on an RX 9070 XT | Notes |
|---|---|---|---|---|
| [Qwen3-TTS 1.7B](https://huggingface.co/Qwen) | your library (cloning) + voices from a description | 10: en, zh, de, fr, es, it, pt, ru, ja, ko | 8 lines in ~4 s (batched) | the only one that designs voices |
| [Kokoro 82M](https://huggingface.co/hexgrad/Kokoro-82M) | 54 built-in voices | 9: en-us, en-gb, es, fr, hi, it, pt-br, ja, zh | ~0.1× real time | tiny and fast, no cloning |
| [Chatterbox](https://github.com/resemble-ai/chatterbox) | your library (cloning) | en + 22 (multilingual model), Russian included | ~1.2× real time | emotion control; Perth watermark on by default (switchable) |

No engine speaks Ukrainian yet.

## Install

1. Download `VoiceStudio-<version>-Setup.exe` from [Releases](../../releases). It installs for your
   user, needs no admin rights and adds a Start-menu entry. A portable zip is there too.
2. Open the **Models** tab and press **Download recommended**. The app looks at your GPU, picks the
   runtime and the models, downloads them (resuming after an interruption), checks their SHA-256 and
   installs them. Each pack can also be downloaded on its own.

An installed copy **updates itself**: on start it checks the latest GitHub release, downloads a newer
installer in the background (checked against GitHub's SHA-256) and installs it when you press
**Restart and update** or close the app. You can turn this off on the Models tab.

The app itself is ~130 MB and holds no model. Models and their Python runtimes are separate packs,
so you download only what you use. A pack zip you already have installs with **Install from .zip…**.

## Model packs

You need **one runtime** and **the models** you want.

| Pack | Kind | Size | What it is for |
|---|---|---|---|
| `runtime-torch-cpu` | runtime | 0.39 GB (1.3 GB unpacked) | PyTorch on the CPU. Works on any x64 PC; slow (a 2 s line takes ~10 s). |
| `runtime-torch-rocm` | runtime | 2.5 GB (7.0 GB unpacked) | PyTorch on an **AMD Radeon RX 9000** GPU (ROCm 7.2.1, Adrenalin 26.2.2+). ~8× the CPU on batches. |
| `runtime-torch-cuda` | runtime | 3.2 GB (5.5 GB unpacked) | PyTorch on an **NVIDIA** GPU: GeForce GTX 16 / RTX 20 or newer, driver 570+ (CUDA 12.8). |
| `qwen3-tts-1.7b-base` | model | 4.5 GB | Speaking with saved voices and cloning recordings. **Needed to speak.** |
| `qwen3-tts-1.7b-voicedesign` | model | 4.5 GB | Creating voices from a text description. |
| `whisper-small` | model | 0.48 GB | Optional: word check of takes and transcription of recordings. |
| `kokoro-82m` + `libs-kokoro` | model + libraries | 0.36 + ~1 GB | Optional: Kokoro, 54 built-in voices. The libraries come along automatically. |
| `chatterbox-en` / `chatterbox-multilingual` + `libs-chatterbox` | models + libraries | 3.2 / 3.2 + 0.14 GB | Optional: Chatterbox cloning in English / 22 more languages. |
| `deepfilternet3` + `libs-enhance` | model + libraries | 8 MB + 0.2 MB | Optional: noise removal on the Studio tab (DeepFilterNet3, CPU, ~50× real time). |
| `resemble-enhance` + `libs-restore` | model + code | 713 MB + 0.04 MB | Optional: AI speech restoration on the Studio tab (Resemble Enhance, MIT; ~1× real time on an RX 9070, ~3× on a CPU). |

A **libraries** pack (`libs-*`) holds the extra Python packages one engine needs. It sits in front of the runtime's
own and reuses its PyTorch, so a new engine costs megabytes, not another runtime.

The packs are the [packs-2026.12.1 release](../../releases/tag/packs-2026.12.1) of this repository.
The app reads the list from [`catalog.json`](catalog.json) (URLs, sizes, SHA-256); the copy shipped with the
app is used when there is no network. To speak on an AMD GPU you need `runtime-torch-rocm` +
`qwen3-tts-1.7b-base`, on an NVIDIA GPU `runtime-torch-cuda` + `qwen3-tts-1.7b-base`, on any other PC
`runtime-torch-cpu` + `qwen3-tts-1.7b-base`. Every model pack runs on every runtime.
The NVIDIA runtime starts at Turing (GTX 16xx, RTX 20xx); a GTX 10xx or older card uses the CPU runtime.
It is built and checked on the CPU, but not yet confirmed on an NVIDIA card: reports are welcome.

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
uv venv runtimes\app --python 3.12 --managed-python   # a standard CPython (see tools\release.ps1)
uv pip install --python runtimes\app\Scripts\python.exe pywebview numpy scipy soundfile sounddevice pyinstaller pillow
runtimes\app\Scripts\python.exe main.py          # run from source (data folder: see above)
powershell -File tools\release.ps1               # exe + installer (Inno Setup 6) + portable zip
```

Packs:

```powershell
python tools\build_runtime.py cpu  --out packs\runtime-torch-cpu
python tools\build_runtime.py rocm --out packs\runtime-torch-rocm
python tools\build_runtime.py cuda --out packs\runtime-torch-cuda
python tools\build_model_pack.py qwen-base   --source <Qwen3-TTS-12Hz-1.7B-Base>        --out packs\qwen3-tts-1.7b-base
python tools\build_model_pack.py qwen-design --source <Qwen3-TTS-12Hz-1.7B-VoiceDesign> --out packs\qwen3-tts-1.7b-voicedesign
python tools\build_model_pack.py whisper-small --source <faster-whisper-small>          --out packs\whisper-small
python tools\zip_pack.py packs\* --out <upload folder>
python tools\split_parts.py <upload folder> --out <upload folder>\parts     # GitHub assets are <= 2 GiB
gh release upload packs-<version> <upload folder>\parts\*.zip*
python tools\make_catalog.py --index <upload folder>\packs.json --parts <upload folder>\parts\parts.json ^
    --parts-base-url https://github.com/ResizeValue/voice-studio/releases/download/packs-<version>
```

The packs are published as the `packs-<version>` release of this repository. Zips over 2 GiB are split
into `.001`, `.002`… parts, which the app joins while downloading; `catalog.json` lists the parts and the
SHA-256 of each whole zip. `python tools\download_test.py <pack> <empty folder>` downloads one pack with an
interruption, to check resuming.

`VoiceStudio.exe --selftest [--generate] [--check-update]` checks an installation without opening a window
and writes `logs\selftest.json`. `python tools\ui_snapshot.py --out <folder>` screenshots every tab in both
languages in a hidden Edge, with the real library as mock data (layout work without opening the app).

### How it is put together

- `main.py`, `studio/`: the window (pywebview + Edge WebView2) and the API the page calls.
- `ui/`: plain HTML, CSS and JS. No build step. Strings are in `ui/i18n.js` and `studio/i18n.py`.
- `workers/`: one process per engine, started with the runtime pack's own Python and spoken to as
  line-delimited JSON over stdin/stdout (`workers/protocol.py`). A model with other dependencies
  becomes a new worker plus a new runtime; it is never added to the app.
- `studio/packs.py`: pack discovery. An engine is a model family on an installed runtime that supports it.

## Licences

Voice Studio is made by **Blacksmith Forge** and released under MIT. Every pack carries its own licence:

- Qwen3-TTS and Kokoro-82M are Apache-2.0. Some of Kokoro's voices need attribution; it is in the pack's `NOTICE.txt`.
- Chatterbox, Perth and Whisper are MIT. DeepFilterNet3 is MIT or Apache-2.0.
- PyTorch is BSD-3-Clause. ROCm is AMD's; the CUDA and cuDNN libraries in `runtime-torch-cuda` are NVIDIA's
  redistributable components, shipped as the PyTorch wheels ship them.
- `libs-kokoro` contains **GPL-3.0** components: espeak-ng and phonemizer-fork. They run only inside the separate Kokoro
  worker process, never linked into the MIT app. Their licences and source links are in the pack's `THIRD_PARTY.txt`.
