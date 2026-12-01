# Chatterbox (Resemble AI) in Voice Studio

Status: engine side built and tested 2026-12-01 (`tools/test_chatterbox.py`, CPU and RX 9070 XT). UI integration
is a separate step. Chatterbox is MIT licensed. **Upstream retired it in August 2026**: the repository is an
archive with no further releases, so the pins below are final rather than temporary.

## Packs

| Pack | Kind | Size | Contents |
|---|---|---|---|
| `libs-chatterbox` | libs | 0.14 GB | `site/`: chatterbox-tts and the libraries the runtimes lack; `data/pkuseg/`: the Chinese word-segmenter model |
| `chatterbox-en` | model | 3.19 GB | the original English Chatterbox (0.5B Llama T3 + S3Gen), `ResembleAI/chatterbox@5bb1f6e` |
| `chatterbox-multilingual` | model | 3.21 GB | Multilingual **V3** (`t3_mtl23ls_v3`), same repo and revision, 22 languages |

A **libs** pack is an overlay: a plain `pip --target` folder that the worker puts first on `sys.path`. It reuses
torch, torchaudio, transformers, numpy and librosa from whichever runtime runs the worker, and it adds or shadows
only what Chatterbox needs. Both runtimes are the same CPython 3.12 win_amd64, so one overlay serves both.

Build everything with `python tools/build_chatterbox_packs.py all --packs packs`. Every package and weight file is pinned,
and every weight file is checked against its SHA-256. The uv cache is a temp folder on C:, removed at the end.

## Worker

```
<runtime>\python\python.exe -I -X utf8 -u workers\chatterbox_worker.py
    --site <packs>\libs-chatterbox\site --device cpu|cuda:0
    --weights <packs>\chatterbox-en\weights --weights <packs>\chatterbox-multilingual\weights
    [--threads N]   (CPU; default = physical cores)   [--no-warmup]   [--hf-home <dir>]
```

Pass one `--weights` for each installed Chatterbox model pack. The worker reads `../pack.json` beside each weights
folder (`id`, `variant`, `languages`). Commands:

- `info`: versions, device and GPU, the models with their languages, the parameters with ranges and defaults.
- `clone(items, seed=0, params=None)`: items are `[{"text", "out", "ref_audio", "ref_text", "language"}]`.
  `ref_text` is ignored, because Chatterbox needs no transcript. `language` is a code from the packs'
  `languages` (`en`, `ru`, …); English names are accepted too. An English item goes to `chatterbox-en` when it
  is installed, and every other language goes to the multilingual model. An item can force a model with
  `"model": "<pack id>"`. A language no model speaks (for example `uk`) is refused before any work starts.
  The worker generates one take per model call (Chatterbox has no batching), writes 24 kHz PCM_24 with an
  atomic write, and returns `{"takes": [{"path", "rate", "duration", "seconds", "rtf", "seed", "model",
  "language", "watermark", …}]}`. Each item is seeded with `seed`. The reference conditioning is cached by
  `(model, sha256(reference))`.
- `unload`.

Parameters (`params`):

| key | default | range | meaning |
|---|---|---|---|
| `exaggeration` | 0.5 | 0.25–2.0 | emotion intensity; above 0.7 is dramatic and also faster |
| `cfg_weight` | 0.5 | 0–1 | guidance; about 0.3 slows a fast speaker; 0 drops the reference accent in another language |
| `temperature` | 0.8 | 0.05–5 | sampling temperature |
| `watermark` | true | bool | Perth watermark (below) |
| `repetition_penalty`, `min_p`, `top_p` | 1.2, 0.05, 1.0 | advanced | sampling of the speech-token model |

## Watermark (Perth)

Upstream runs every take through `perth.PerthImplicitWatermarker`, Resemble AI's MIT-licensed neural watermarker.
A small network (PerthNet, 37 MB, bundled in the `resemble-perth` wheel) re-encodes the magnitude spectrogram so
that it carries an imperceptible mark. The mark is designed to survive MP3, resampling and editing.
`PerthImplicitWatermarker().get_watermark(wav, sample_rate)` returns per-frame bits. Their mean is about 1.0 on a
watermarked take and about 0 on a clean one, and `tools/test_chatterbox.py` checks both cases.
Upstream has no switch for it, but it is only a post-process. The worker keeps it ON by default and skips it when a call passes
`params={"watermark": false}`. The take then reports `"watermark": false`.

## Offline

The worker sets `HF_HUB_OFFLINE` and `TRANSFORMERS_OFFLINE` and loads both models with `from_local()`. It also redirects the two
network lookups inside chatterbox: the Cangjie table (an `hf_hub_download`) now resolves from the weights
folder, and pkuseg's default model (a GitHub download on first use) loads from `libs-chatterbox/data/pkuseg`.
A socket guard refuses, and logs, any connection to a non-loopback address. The test fails if the worker log shows
one.

## Pins and exclusions

The single source is `LIBS` in `tools/build_chatterbox_packs.py`. Every pin carries its reason there.
The overlay does not contain torch, torchaudio, transformers (4.57.3 from the runtime; upstream pins 5.2.0, but T3 only
uses `LlamaModel` and four logits warpers), numpy, librosa or safetensors. Three upstream helpers are left out.
pykakasi is GPL-3.0, so Japanese is not offered. dicta-onnx would add Hebrew niqqud, so Hebrew is read without
vowel marks. russian-text-stresser would add Russian stress marks, so Russian has no stress marks. Upstream makes
both of those optional and does not install them.

## Measured speed (2026-12-01, Ryzen 7 9700X / RX 9070 XT, quiet machine)

`tools/test_chatterbox.py`: 13 takes per runtime, about 4–6 s each, fp32. The results are in
`runtimes/bench/chatterbox/results-torch-cpu+torch-rocm.json`.

| | model load | first take | warm takes (RTF) | all 13 takes |
|---|---|---|---|---|
| CPU (8 threads) | 9–11 s | 50 s for 5.8 s (RTF 8.7) | 15–27 s per take (RTF 3.4–5.2) | 61 s audio in 274 s, RTF 4.5 |
| GPU (ROCm) | 13–16 s (including a GPU warm-up take) | 5.6 s for 4.8 s (RTF 1.2) | 3.7–6.5 s per take (RTF 0.94–1.3) | 59 s audio in 71 s, RTF 1.2 |

Notes:

- Chatterbox generates one take per call. The speech-token loop (0.5B Llama, batch 2 for CFG) runs at about
  33 ms per token on the GPU and about 100 ms on the CPU, and it is limited by kernel launches. A batch does not
  speed it up the way it does for Qwen.
- Without the warm-up at load time, the first GPU take pays about 15 s of one-off ROCm kernel set-up
  (`--no-warmup` turns the warm-up off).
- On the CPU, use the physical core count. 14 threads (logical cores) ran 2.1× slower than 8. Any other CPU load
  hurts badly: with a second torch job running, a 4 s take took 4 minutes.
- The default `max_new_tokens` is 1000 tokens, so a take is at most about 40 s. Keep a line to one or two
  sentences.

## Caveats

- Upstream is archived (retired 2026-08). Nobody upstream will fix bugs any more. One is already worked around
  in the worker: the English model crashes at `cfg_weight=0`.
- No Ukrainian. Russian works, but without stress marks. Japanese is not offered (pykakasi is GPL). Hebrew is read without
  niqqud.
- The worker keeps the reference prefix that upstream uses: 6 s for the speech tokens and 10 s for the decoder.
  The official V3 Space also trims silence with silero-vad; this worker does not.
- Whisper may transcribe Chinese in traditional characters, so the test's character score then flags a correct take.
- The ROCm runtime's `Scripts\offload-arch.exe` launcher (from the runtime pack) sometimes prints
  `ModuleNotFoundError: rocm_sdk_core` / `offload-arch failed`. It is harmless: torch still finds the GPU.
