# AI speech restoration with Resemble Enhance

Status: built and tested 2026-12-15/16 on the CPU runtime (Ryzen 7 9700X) and the ROCm runtime (Radeon RX 9000,
RDNA4). The CUDA runtime was not installed on the test PC; it has the same CPython 3.12 and torch 2.9.1 and the
worker's GPU path is plain torch "cuda", so the packs list `torch-cuda` too (untested).

**Verdict:** Resemble Enhance works in Voice Studio's runtimes without any of its heavy pip requirements. It has two
modes. `denoise` (its UNet denoiser alone) is fast everywhere: about 8x real time on the CPU and about 29x on the GPU.
`enhance` (denoiser + latent flow-matching restoration + UnivNet vocoder, 356 M parameters) regenerates the voice at
44.1 kHz. It is slow: about 1.1-1.2 s per second of audio on the RX 9000 and about 2.6 s per second on the CPU (quiet PC). It
is also memory-hungry, so the worker picks the chunk length by memory. The packs add a 680 MB model and 0.23 MB of
vendored code.

## What is shipped

| Pack | Kind | Size | Contents |
|---|---|---|---|
| `resemble-enhance` | model, engine `resemble`, role `restore`, `requires_libs: libs-restore` | 680 MB (713 MB) | `weights/hparams.yaml`, `weights/enhancer_stage2.safetensors` (fp16), LICENSE.txt (MIT), NOTICE.txt |
| `libs-restore` | libs, engine `resemble`, `site/` | 0.23 MB | `site/resemble_enhance/` (the inference code, vendored), `site/PATCHES.diff`, LICENSE-resemble-enhance.txt, LICENSE-APACHE-2.0.txt, THIRD_PARTY.txt |

Both packs are built by `tools/build_restore_packs.py`. Every input is pinned:

- **Code:** github.com/resemble-ai/resemble-enhance at commit `8e978149bfe8abab3eb77d965d579a111afdb0ff`
  (2024-12-03, "Support force gaussian prior for CFM model, fix some typing", the head of `main`). The build takes
  the GitHub archive of that commit and checks every vendored file and the LICENSE by SHA-256.
- **Weights:** huggingface.co/ResembleAI/resemble-enhance at revision `4e3510ce4a8391159f665903544c5150bee7b2cb`
  (2023-12-21, the only published weights), `enhancer_stage2/hparams.yaml` and
  `enhancer_stage2/ds/G/default/mp_rank_00_model_states.pt` (713,176,232 bytes, SHA-256
  `f9d035f3...d07d9d6`, the HF LFS oid). `ds/G/latest` (the DeepSpeed tag file) is not needed.
- **No pickle at run time.** The DeepSpeed checkpoint is opened once, at build time, with
  `torch.load(weights_only=True)`. It holds no unsafe globals (`get_unsafe_globals_in_checkpoint` is empty). Its
  `module` state dict (909 fp16 tensors: denoiser 189, lcfm 420, vocoder 294, mel_fn 3, normalizer 2, dummy 1) is
  re-saved unchanged as safetensors. The rest is DeepSpeed bookkeeping (global step 870000, ds 0.12.4) and is dropped.
- **Checks:** with the CPU and the ROCm runtime's Python, the build imports the vendored code, builds the `Enhancer`
  from the pack's hparams.yaml and compares its state-dict keys and shapes with the safetensors header. The
  checkpoint has the old `weight_g` / `weight_v` names, which torch's parametrized `weight_norm` maps on load. It
  also asserts that deepspeed, gradio, celluloid, ptflops, omegaconf and pandas are never imported.

Pack version: 2026.12.1.

Files in the app repository:

- `workers/restore_worker.py`: the worker.
- `tools/build_restore_packs.py`: builds both packs.
- `tools/test_restore.py`: the end-to-end test with a hang guard.
- `studio/packs.py`: the special engine id `restore`.

### The vendored code (why not `pip install resemble-enhance`)

The pip package (0.0.1, and the repo's setup.py) hard-requires these, among others:

- deepspeed (no Windows wheel, a training framework);
- gradio (a web UI);
- matplotlib, celluloid, ptflops (training plots and FLOP counts);
- resampy;
- omegaconf.

None of them is used to run the model. `libs-restore` therefore holds only the 26 files of the inference path:

- `common.py`, `hparams.py`, `melspec.py`, `inference.py`;
- `denoiser/`: the model, its hparams and `inference.py`;
- `enhancer/`: `enhancer.py`, `hparams.py`, `lcfm/*` and `univnet/*` without the GAN discriminator.

Training (`train.py`, `__main__.py`), `data/`, `utils/` (DeepSpeed engine, training loop), the downloader and the
pickle loader in `enhancer/inference.py` are left out. Five files carry small patches marked `[Voice Studio]`;
`site/PATCHES.diff` is the complete difference:

| File | Patch |
|---|---|
| `hparams.py` | `omegaconf` import guarded (only `from_yaml` / `save` use it) |
| `denoiser/inference.py` | imports `Denoiser` / `HParams` from `.denoiser` / `.hparams`, not from `.train` (DeepSpeed) |
| `enhancer/enhancer.py` | matplotlib guarded, pandas dropped, `utils` imports replaced by a no-op `global_leader_only` and `TrainLoop = None` (training plots only), `summarize()` returns plain text instead of `DataFrame.to_markdown` (which needs `tabulate`) |
| `enhancer/lcfm/cfm.py` | matplotlib guarded; **numpy 2 fix:** `float(fsolve(...))` becomes `float(fsolve(...)[0])`. numpy 2.5 refuses `float()` of a 1-element 1-D array, and without this the enhancer fails at the first chunk |
| `enhancer/lcfm/lcfm.py` | matplotlib guarded |

Everything else comes from the runtime: torch, torchaudio (STFT/mel, `remove_parametrizations`), numpy, scipy
(`fsolve`), rich and tqdm (imported by upstream modules), PyYAML, safetensors, soundfile and soxr. Both runtimes
already have them, so the overlay installs no third-party package.

**hparams.yaml without omegaconf.** The file was written by OmegaConf on Linux. It holds
`!!python/object/apply:pathlib.PosixPath` tags for the training data folders, which Python 3.12 on Windows cannot
instantiate. The worker reads it with a `yaml.SafeLoader` subclass that maps that one tag to `PurePosixPath`; the
folders are unused at inference. Lists become tuples, as OmegaConf's merge did. `enhancer_stage1_run_dir` and
`denoiser_run_dir` are forced to `None`, because the stage-2 state dict holds every part.

## The worker

```
<runtime>/python/python.exe -I -X utf8 -u workers/restore_worker.py
    --site <packs>/libs-restore/site --weights <packs>/resemble-enhance/weights --device cuda:0|cpu [--threads N]
```

`protocol.setup_torch` runs first. On ROCm it switches cuDNN (= MIOpen) off. The worker never enables MIOpen, and
neither it nor the test sets any MIOPEN / HIP environment variable: MIOpen once hung GPU processes unkillably until
a reboot. `--threads` defaults to min(8, logical CPUs - 2). Commands use the line-JSON protocol of
`workers/protocol.py`:

- **`info`** returns `{"engine": "resemble-enhance", "model", "torch", "device", "threads", "sample_rate": 48000,
  "model_rate": 44100, "weights": bool, "params": {...}, "loaded": bool, "chunk_seconds", "overlap_seconds": 1.0}`.
  It answers at once (start + info about 2-3 s); the model loads on the first `restore` (about 3 s, both devices).
- **`restore`** takes `items: [{"in": path, "out": path}]` and `params: {"mode": "enhance"|"denoise",
  "lambd": 0..1 (0.9), "tau": 0..1 (0.5), "nfe": 1..128 (64), "solver": "midpoint"|"rk4"|"euler"}`. It returns
  `{"files": [{"out", "rate": 48000, "duration", "seconds", "in_rate", "in_channels", "mode", "lambd", "tau", "nfe",
  "solver", "gpu_peak_mb"?, "warning"?}]}`.
  - **Input:** anything soundfile reads, at any rate. More than one channel is averaged.
  - **Resampling:** the input goes to 44.1 kHz with soxr VHQ, and the result comes back to 48 kHz the same way.
  - **Output:** 48 kHz mono PCM_24, **exactly the input's duration** (checked to one sample), written to
    `<name>.writing.wav` and renamed when complete. The level follows the input: upstream peak-normalises each
    chunk and restores its peak.
  - **Chunks:** chunks overlap by 1 s. Each chunk goes through upstream's `inference_chunk`, and the chunks are
    joined by upstream's `merge_chunks`: the overlaps are aligned by mel cross-correlation and cross-faded. This is
    upstream's `inference()` with progress messages (`file i/n: chunk k/m`).
  - **Short inputs:** shorter than 0.5 s, the input is padded with silence and the result trimmed. Upstream's STFT
    reflect padding fails below ~1024 samples.
  - **Tail chunk:** a tail chunk that lies wholly inside the previous overlap is skipped. Upstream would run it, and
    one shorter than the STFT window crashes.
  - **Single chunk:** a lone chunk is not passed through `merge_chunks`, which would fade it out over its last
    second.
  - **Reproducible:** `torch.manual_seed(0)` before each file (the vocoder's noise input), so the same file gives
    the same take on a device.
  - **Errors:** bad parameter ranges, a missing file or an empty file fail the request with a message; the worker
    keeps running. **Test knob:** `params.chunk_seconds`, at least 5.
- **`unload`** drops the model, clears upstream's `functools.cache` that holds the denoiser, and empties the CUDA
  cache. **`quit`** works as in every worker.

### Chunk length = memory

In `enhance` mode the peak grows linearly with the chunk. UnivNet's LVC blocks predict a full conv kernel for every
mel frame: for a 30 s chunk that is (96 x 192 x 3 x 4 layers) per frame x 3150 frames, about 2.8 GB of fp32 per
block.

| Device | Chunk | Peak |
|---|---|---|
| CPU | 30 s (upstream's default) | **14.1 GB** working set |
| CPU | 10 s | 5.2 GB working set |
| RX 9000 (16 GB), ROCm | 30 s | 8.8 GB VRAM allocated by torch, 5.7 GB host working set |

So the worker picks the chunk length by device:

- **CPU:** 10 s.
- **GPU:** 30 s when the card has room, otherwise `(VRAM GB - 2.5) / 0.25`, rounded down to 5 s steps, within
  10-30 s. That gives 30 s on 16 GB, 20 s on 8 GB and 10 s on 6 GB.

A 10 s chunk costs ~7 % more compute on a 44 s file (more overlap) and adds joins. Each join is upstream's own
aligned 1 s crossfade. `denoise` mode is light whatever the chunk (2.4 GB host peak with the whole model loaded on
the GPU, 4.3 GB on the CPU, because the full 356 M model is in memory either way).

## Measured (tools/test_restore.py, 2026-12-15/16)

**Input:** a 44.4 s, 48 kHz mono voice recording (a private recording, not in the repository; kept local). The outputs are in
`C:\Users\SolFo\VoiceStudio-upload\restore-test\`. **Defaults throughout:** lambd 0.9, tau 0.5, nfe 64, midpoint
solver.

| Runtime | Mode | Restore time | s per s of audio | Notes |
|---|---|---|---|---|
| CPU, 8 threads, quiet PC, 30 s chunks | enhance | 117.5 s | **2.65** | first run, before the peer jobs started |
| CPU, PC busy (peer GPU/CPU jobs, 85 % CPU load), 30 s chunks | enhance | 212 s | 4.79 | |
| CPU, PC busy, 10 s chunks | enhance | 571 s | 12.9 | heavy contention; memory 5.2 GB (the number this run was for) |
| CPU, quiet | denoise | 7.3 s | 0.16 | |
| CPU, busy | denoise | 5.3 s | 0.12 | |
| ROCm, RX 9000, 30 s chunks, first call | enhance | 56.4 s | 1.27 | includes GPU kernel warm-up |
| ROCm, same worker, second call | enhance | 47.2 s | **1.06** | |
| ROCm, first call | denoise | 7.8 s | 0.18 | warm-up |
| ROCm, second call | denoise | 1.5 s | **0.035** | 29x real time |

**Re-run of the final worker on ROCm** (device-chosen chunk = 30 s on the 16 GB card, PC under 85-100 % CPU load
from peer jobs, GPU free):

| Mode | First call | Second call | Peak VRAM (torch) | Host working set |
|---|---|---|---|---|
| denoise | 5.7 s (0.13 s/s) | 2.2 s (0.049 s/s) | 5.6 GB | 2.4 GB |
| enhance | 66.5 s (1.50 s/s) | 53.5 s (**1.21 s/s**) | 8.8 GB | 3.6 GB |

**Still to measure:** the CPU speed with the final 10 s chunks on a quiet PC. Expect about 2.8 s/s: 2.65 s/s at 30 s
chunks, plus ~7 % for the extra overlap. The only 10 s run so far was under 100 % load from peer jobs.

**Levels:** input peak -16.8 dBFS and RMS -40.7 dBFS. `denoise` comes out at -16.8 / -40.7, `enhance` at
-16.8 / -39.8: the regenerated voice has a slightly fuller RMS at the same peak. No clipping, and every output has
the input's duration to the sample.

**Nothing hung.** Every ROCm worker answered `quit` and was gone within 5 s. The test kills any worker that is
silent for 180 s on a GPU (600 s on the CPU) and checks that the process is gone. That guard never fired.

**Why the GPU is only ~2.5x the CPU in `enhance`.** MIOpen is off, so the convolutions run torch's generic HIP
kernels: im2col + rocBLAS, and the slow dilated / transposed paths. A per-part profile of one 30 s chunk was attempted
on ROCm. It overlapped a peer session's GPU job and its numbers swung 70-107 s per chunk, so it is not evidence.
Within those runs the time sat in the CFM solver (nfe/2 = 32 midpoint steps of the WaveNet) and in the vocoder.
`nfe` is the user's speed lever: nfe 32 halves the CFM part. It was not measured cleanly; upstream's own default for
`enhance()` is nfe 32 and its app's is 64. fp16 / bf16 autocast was not measured.

## Licences

| Component | Licence |
|---|---|
| resemble-enhance code (vendored) and weights | MIT, Copyright (c) 2023 Resemble AI (repo LICENSE; the HF model card says `license: mit`) |
| `enhancer/univnet/alias_free_torch/` inside it | Apache-2.0, adapted from junjun3518/alias-free-torch. Upstream refers to an `incl_licenses` folder that the repo does not have, so the build copies the Apache-2.0 text from the runtime's `huggingface_hub` dist-info (the same licence text) as LICENSE-APACHE-2.0.txt |
| `enhancer/univnet/mrstft.py` | MIT, Copyright 2019 Tomoki Hayashi (ParallelWaveGAN), per its header |
| `enhancer/univnet/amp.py`, `lvcnet.py` | headers say "Refer from" NVIDIA/BigVGAN (MIT) and zceng/LVCNet; listed in THIRD_PARTY.txt |

**There is no GPL or LGPL code in either pack.**

## For the integrator

- **Engine:** the engine id is `restore` (`studio/packs.py`, next to `enhance`). The model has `engine: "resemble"`
  and `role: "restore"` and needs `libs-restore`.
- **Runtime choice:** unlike `enhance`, it takes the GPU runtime first (runtimes are sorted GPU first) with that
  runtime's device, and falls back to the CPU runtime.
- **Missing pack hint:** `missing()` has no `half_resemble` hint yet. That needs a UI string, so it was left to the
  lead.
- **Catalog:** suggested `tools/make_catalog.py` entries, not added because the release tooling belongs to the lead.
  Add `resemble-enhance` and `libs-restore` to ORDER after `libs-enhance`, with INFO:
  - `resemble-enhance`: `{"recommended": None, "optional": True, "description": {"en": "AI speech restoration
    (Studio tab): removes noise and rebuilds a muffled or band-limited voice as studio-quality 44.1 kHz speech.
    Large (0.7 GB); best on a GPU.", "uk": "ШІ-відновлення мовлення (вкладка «Студія»): прибирає шум і відновлює
    глухий або вузькосмуговий голос до студійної якості 44,1 кГц. Велика (0,7 ГБ); найкраще на відеокарті."}}`
  - `libs-restore`: `{"recommended": None, "optional": True, "description": {"en": "Code the speech restoration
    needs. Downloaded with it.", "uk": "Код для відновлення мовлення. Завантажується разом із ним."}}`
- **UI defaults:**
  - "Clean (fast)" = `mode: denoise`.
  - "Restore" = `mode: enhance` with lambd 0.9, tau 0.5, nfe 64.
  - Offer nfe 32 as "faster". Lower `lambd` leaves more of the original texture in; `tau` near 0 follows the input
    more closely, near 1 regenerates more freely.
- **Expected times:**
  - `enhance` is ~1x real time on an RX 9000 and ~2.6x real time on a fast CPU (a 1-minute take: ~1 minute on the
    GPU, ~2.5-3 minutes on the CPU).
  - Show progress: the worker reports every chunk.
  - Keep the worker alive between files on the GPU: the first call pays ~10 s of kernel warm-up.
- **Memory:** the idle worker with the model loaded holds ~1.4 GB in fp32. Unload it when the user leaves the
  Studio tab, or before a TTS job on the same GPU: the restore worker plus Qwen will not both fit comfortably in
  16 GB during an `enhance` run (8.8 GB peak).
- **ROCm stderr noise:** `offload-arch failed ... No module named 'rocm_sdk_core'` at torch import is harmless, as
  in `enhance.md`.

## Rebuild / retest

```powershell
runtimes\app\Scripts\python.exe -I tools\build_restore_packs.py [--checkpoint <downloaded .pt>]   # both packs into packs\
runtimes\app\Scripts\python.exe -I tools\test_restore.py --input <wav> --out <folder> [--runtime cpu --runtime rocm] [--warm]
```
