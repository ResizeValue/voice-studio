"""Chatterbox worker (Resemble AI, MIT): voice cloning with emotion control, English + 22 languages.

Run with the Python of a runtime pack (torch, torchaudio, transformers, numpy, librosa...) plus the
libs-chatterbox overlay, which adds chatterbox-tts and the libraries the runtime lacks:

    <runtime>/python/python.exe -I -X utf8 -u workers/chatterbox_worker.py --site <packs/libs-chatterbox/site>
        --device cpu|cuda:0 --weights <packs/chatterbox-en/weights> [--weights <packs/chatterbox-multilingual/weights>]

--weights is repeatable: one per installed Chatterbox model pack. The worker reads the pack.json next to
each weights folder (its id, "variant" and "languages"), so the caller never needs to know the model kinds.
A model loads on first use and stays resident (~3 GB each in fp32, RAM or VRAM).

Everything runs offline: HF_HUB_OFFLINE is set, models load with from_local(), and the two lookups that
reach for the network in chatterbox (the Cangjie table through hf_hub_download, the pkuseg segmenter
model through a GitHub download) are pointed at the local files. A socket guard refuses any connection
to a non-loopback address, so a regression fails loudly instead of downloading.

Watermark: Chatterbox runs every take through Resemble's Perth neural watermarker (imperceptible, meant to
survive MP3 and editing; detectable with perth.PerthImplicitWatermarker().get_watermark). It is ON by
default, as upstream ships it; params={"watermark": false} skips it for that call.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol  # noqa: E402  (redirects stdout before the heavy imports)

parser = argparse.ArgumentParser()
parser.add_argument("--site", required=True, help="site folder of the libs-chatterbox pack")
parser.add_argument("--weights", action="append", default=[],
                    help="weights folder of a Chatterbox model pack (repeatable; ../pack.json says which model)")
parser.add_argument("--device", default="cpu", help="cpu, cuda:0, ...")
# Physical cores, not logical: on the 8C/16T Ryzen 7 9700X, 14 threads ran the T3 loop at 2.1x the time of 8.
parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 8) // 2))
parser.add_argument("--hf-home")
parser.add_argument("--no-warmup", action="store_true", help="skip the short warm-up take after a GPU load")
ARGS = parser.parse_args()

SITE = Path(ARGS.site).resolve()
if not (SITE / "chatterbox").is_dir():
    raise SystemExit(f"--site {SITE} does not hold the chatterbox package (libs-chatterbox pack missing?)")
sys.path.insert(0, str(SITE))  # the overlay wins over the runtime's site-packages (it SHADOWS by design)
PKUSEG_MODEL = SITE.parent / "data" / "pkuseg" / "spacy_ontonotes"
if ARGS.hf_home:
    os.environ.setdefault("HF_HOME", ARGS.hf_home)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["TQDM_DISABLE"] = "1"  # the T3 loop draws a tqdm bar per take into the log otherwise
os.environ["PKUSEG_HOME"] = str(PKUSEG_MODEL.parent)


def _guard_network() -> None:
    """Refuse every connection that leaves the machine: the worker must never download at use time."""
    def local(address) -> bool:
        host = address[0] if isinstance(address, tuple) and address else address
        return isinstance(host, str) and (host in ("localhost", "::1") or host.startswith("127."))

    original_connect, original_connect_ex = socket.socket.connect, socket.socket.connect_ex

    def refuse(address):
        message = f"chatterbox worker is offline: blocked a connection to {address!r}"
        print(message, file=sys.stderr, flush=True)  # in the worker log even if a library swallows the error
        raise OSError(message)

    def connect(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6) and not local(address):
            refuse(address)
        return original_connect(self, address)

    def connect_ex(self, address):
        if self.family in (socket.AF_INET, socket.AF_INET6) and not local(address):
            refuse(address)
        return original_connect_ex(self, address)

    socket.socket.connect, socket.socket.connect_ex = connect, connect_ex


_guard_network()

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

import chatterbox  # noqa: E402
import chatterbox.models.tokenizers.tokenizer as cb_tokenizer  # noqa: E402
import perth  # noqa: E402
from chatterbox.mtl_tts import SUPPORTED_LANGUAGES, ChatterboxMultilingualTTS  # noqa: E402
from chatterbox.tts import ChatterboxTTS  # noqa: E402


def _local_hub_file(repo_id=None, filename=None, cache_dir=None, **_):
    """chatterbox's MTL tokenizer fetches Cangjie5_TC.json with hf_hub_download(cache_dir=<weights>); the
    file ships in the weights folder itself, so resolve it there and never touch the hub."""
    path = Path(cache_dir or "") / filename
    if not path.is_file():
        raise FileNotFoundError(f"{filename} is not in the model pack ({path})")
    return str(path)


def _init_segmenter(self):
    """pkuseg() with no argument downloads its default model from GitHub on first use; a folder path as
    model_name loads that folder instead (bundled in the libs pack, data/pkuseg/spacy_ontonotes)."""
    try:
        from spacy_pkuseg import pkuseg
        self.segmenter = pkuseg(model_name=str(PKUSEG_MODEL)) if PKUSEG_MODEL.is_dir() else None
    except ImportError:
        self.segmenter = None
    if self.segmenter is None:
        print("pkuseg model missing: Chinese text is not word-segmented", file=sys.stderr, flush=True)


cb_tokenizer.hf_hub_download = _local_hub_file
cb_tokenizer.ChineseCangjieConverter._init_segmenter = _init_segmenter

if ARGS.device == "cpu":
    torch.set_num_threads(ARGS.threads)
    torch.set_num_interop_threads(1)
else:
    # ROCm: MIOpen's solver search costs seconds for every new conv shape (S3Gen's decoder and HiFiGAN
    # see a new length every take); without it the convs run through the plain kernels (docs/gpu.md).
    torch.backends.cudnn.enabled = False

SAMPLE_RATE = 24000  # S3GEN_SR: every Chatterbox model writes 24 kHz
LANGUAGE_NAMES = dict(SUPPORTED_LANGUAGES)
# Each entry: key, default, min, max, step (None for bool). The UI ranges are the official demo's sliders.
PARAMS = [
    {"key": "exaggeration", "default": 0.5, "min": 0.25, "max": 2.0, "step": 0.05,
     "label": {"en": "Emotion", "uk": "Емоційність"},
     "help": "emotion intensity; 0.5 is neutral, 0.7+ dramatic (and faster: lower cfg_weight to compensate)"},
    {"key": "cfg_weight", "default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
     "label": {"en": "Pace / guidance", "uk": "Темп / наслідування"},
     "help": "classifier-free guidance; ~0.3 slows a fast speaker; 0 drops the reference accent "
             "when the text language differs from the reference"},
    {"key": "temperature", "default": 0.8, "min": 0.05, "max": 5.0, "step": 0.05,
     "label": {"en": "Variation", "uk": "Варіативність"},
     "help": "sampling temperature of the speech-token model"},
    {"key": "watermark", "type": "bool", "default": True,
     "label": {"en": "Watermark", "uk": "Водяний знак"},
     "help": "Resemble Perth imperceptible watermark on every take (upstream default)"},
]
ADVANCED = [
    {"key": "repetition_penalty", "default": 1.2, "min": 1.0, "max": 2.0, "step": 0.05},
    {"key": "min_p", "default": 0.05, "min": 0.0, "max": 1.0, "step": 0.01},
    {"key": "top_p", "default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01},
]
LIMITS = {p["key"]: p for p in PARAMS + ADVANCED if "min" in p}


class _NoWatermark:
    def apply_watermark(self, wav, sample_rate=None, **_):
        return wav


def _read_pack(folder: Path) -> dict:
    manifest_path = folder.parent / "pack.json"
    manifest = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    variant = manifest.get("variant")
    if variant is None:  # a bare weights folder (a dev checkout): tell the model by its checkpoint
        variant = "multilingual" if any(folder.glob("t3_mtl*.safetensors")) else "en"
    languages = manifest.get("languages") or (
        [{"code": "en", "name": "English"}] if variant == "en"
        else [{"code": c, "name": n} for c, n in LANGUAGE_NAMES.items()])
    return {"id": manifest.get("id") or f"chatterbox-{variant}", "name": manifest.get("name") or variant,
            "variant": variant, "t3": manifest.get("t3_checkpoint", "t3_mtl23ls_v3.safetensors"),
            "revision": manifest.get("revision"), "path": folder, "languages": languages}


MODELS = [_read_pack(Path(p).resolve()) for p in ARGS.weights]
_loaded: dict = {}  # model id -> ChatterboxTTS | ChatterboxMultilingualTTS
_conds: dict = {}  # (model id, sha256 of the reference) -> Conditionals
_real_watermarker = None


def _load(spec: dict, ctx):
    global _real_watermarker
    if spec["id"] in _loaded:
        return _loaded[spec["id"]]
    if not spec["path"].is_dir():
        raise FileNotFoundError(f"model folder missing: {spec['path']}")
    ctx.progress(f"loading {spec['name']} on {ARGS.device}")
    start = time.monotonic()
    if spec["variant"] == "en":
        model = ChatterboxTTS.from_local(spec["path"], ARGS.device)
    else:
        model = ChatterboxMultilingualTTS.from_local(spec["path"], ARGS.device, t3_model=spec["t3"])
    _real_watermarker = _real_watermarker or model.watermarker
    model.watermarker = _real_watermarker  # one Perth net for every model
    if ARGS.device != "cpu" and not ARGS.no_warmup and model.conds is not None:
        # The first take on ROCm pays ~15 s of one-off kernel set-up; spend it here, on the built-in voice.
        ctx.progress("warming up the GPU")
        model.watermarker = _NoWatermark()
        with torch.inference_mode():
            if spec["variant"] == "en":
                model.generate("Ready.", exaggeration=0.5, cfg_weight=0.5)
            else:
                model.generate("Ready.", language_id="en", exaggeration=0.5, cfg_weight=0.5)
        model.watermarker = _real_watermarker
    _loaded[spec["id"]] = model
    ctx.progress(f"model ready in {time.monotonic() - start:.0f} s")
    return model


def _language_code(language) -> str:
    text = str(language or "en").strip()
    lowered = text.lower()
    if lowered in LANGUAGE_NAMES:
        return lowered
    for code, name in LANGUAGE_NAMES.items():  # accept "English", "Russian" as well as the codes
        if name.lower() == lowered:
            return code
    if lowered in ("auto", ""):
        return "en"
    return lowered


def _pick(item: dict) -> dict:
    """The model for one item: item["model"] (a pack id) if given, else the first model that speaks the
    language, preferring the English-only model for English (the original Chatterbox)."""
    if not MODELS:
        raise RuntimeError("no Chatterbox model pack is installed")
    if item.get("model"):
        for spec in MODELS:
            if spec["id"] == item["model"]:
                return spec
        raise ValueError(f"unknown Chatterbox model {item['model']!r}")
    code = _language_code(item.get("language"))
    speakers = [m for m in MODELS if any(lang["code"] == code for lang in m["languages"])]
    if not speakers:
        offered = sorted({lang["code"] for m in MODELS for lang in m["languages"]})
        raise ValueError(f"Chatterbox does not speak {item.get('language')!r}; installed languages: "
                         f"{', '.join(offered)}")
    speakers.sort(key=lambda m: m["variant"] != "en")
    return speakers[0]


def _number(params: dict, key: str) -> float:
    limit = LIMITS[key]
    value = float(params.get(key, limit["default"]))
    if not limit["min"] <= value <= limit["max"]:
        raise ValueError(f"{key}={value} is outside {limit['min']}..{limit['max']}")
    return value


def _conditionals(model, spec: dict, ref_audio: str, ctx):
    key = (spec["id"], hashlib.sha256(Path(ref_audio).read_bytes()).hexdigest())
    if key not in _conds:
        ctx.progress("reading the reference voice")
        model.prepare_conditionals(ref_audio, exaggeration=0.5)
        if len(_conds) >= 32:
            _conds.pop(next(iter(_conds)))
        _conds[key] = model.conds
    return _conds[key]


def _write(path: str, wave, rate: int) -> dict:
    wave = np.asarray(wave, dtype=np.float32).reshape(-1)
    if not np.isfinite(wave).all() or wave.size == 0 or float(np.max(np.abs(wave))) < 0.002:
        raise ValueError("the model returned silent or invalid audio")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".writing.wav")
    sf.write(temporary, np.clip(wave, -1.0, 1.0), rate, subtype="PCM_24")
    temporary.replace(target)
    return {"path": str(target), "rate": rate, "duration": round(wave.size / rate, 3)}


def info(ctx):
    languages, seen = [], set()
    for spec in MODELS:
        for lang in spec["languages"]:
            if lang["code"] not in seen:
                seen.add(lang["code"])
                languages.append({**lang, "models": [m["id"] for m in MODELS
                                                     if any(x["code"] == lang["code"] for x in m["languages"])]})
    cuda = torch.cuda.is_available()
    return {"engine": "chatterbox", "chatterbox": chatterbox.__version__, "torch": torch.__version__,
            "transformers": __import__("transformers").__version__, "device": ARGS.device,
            "threads": torch.get_num_threads() if ARGS.device == "cpu" else None,
            "cuda": cuda, "gpu": torch.cuda.get_device_name(0) if cuda else None,
            "site": str(SITE), "offline": True, "sample_rate": SAMPLE_RATE,
            "models": [{"id": m["id"], "name": m["name"], "variant": m["variant"], "path": str(m["path"]),
                        "available": m["path"].is_dir(), "loaded": m["id"] in _loaded,
                        "revision": m["revision"], "languages": [x["code"] for x in m["languages"]]}
                       for m in MODELS],
            "languages": languages, "params": PARAMS, "advanced_params": ADVANCED,
            "batching": "none: Chatterbox generates one take per model call; clone() loops over items",
            "max_take_seconds": 40, "watermark": "Resemble Perth (implicit neural), on by default"}


def clone(ctx, items: list, seed: int = 0, params=None):
    """One take per item, in order. items: [{"text", "out", "ref_audio", "ref_text", "language"}]
    (ref_text is ignored: Chatterbox needs no transcript). Each item is seeded with `seed` before it is
    generated, so the same item with the same seed reproduces the same take on the same device."""
    params = params or {}
    sampling = {key: _number(params, key) for key in ("exaggeration", "cfg_weight", "temperature",
                                                      "repetition_penalty", "min_p", "top_p")}
    watermark = params.get("watermark", True)
    watermark = watermark if isinstance(watermark, bool) else str(watermark).lower() not in ("0", "false", "no")
    plan = [(item, _pick(item)) for item in items]  # fail before any work on an unknown language
    results = []
    for position, (item, spec) in enumerate(plan):
        model = _load(spec, ctx)
        if not str(item.get("text", "")).strip():
            raise ValueError(f"item {position + 1} has no text")
        if not item.get("ref_audio") or not Path(item["ref_audio"]).is_file():
            raise FileNotFoundError(f"reference audio missing: {item.get('ref_audio')}")
        model.conds = _conditionals(model, spec, item["ref_audio"], ctx)
        model.watermarker = _real_watermarker if watermark else _NoWatermark()
        ctx.progress(f"take {position + 1}/{len(plan)}")
        torch.manual_seed(int(seed))
        start = time.monotonic()
        with torch.inference_mode():
            if spec["variant"] == "en":
                # Upstream bug: ChatterboxTTS.generate sends ONE text row when cfg_weight == 0, but T3.inference
                # always builds a two-row (CFG) start token, so the concat fails. A vanishing weight keeps the
                # two rows and gives cond + 1e-6 * (cond - uncond), i.e. guidance off.
                wave = model.generate(item["text"], **{**sampling, "cfg_weight": sampling["cfg_weight"] or 1e-6})
            else:
                wave = model.generate(item["text"], language_id=_language_code(item.get("language")), **sampling)
        elapsed = round(time.monotonic() - start, 2)
        result = _write(item["out"], wave.squeeze(0).cpu().numpy(), model.sr)
        result.update(seed=int(seed), seconds=elapsed, rtf=round(elapsed / max(result["duration"], 1e-3), 2),
                      model=spec["id"], language=_language_code(item.get("language")), watermark=watermark,
                      batch_position=position, batch_size=len(plan))
        results.append(result)
    return {"takes": results}


def unload(ctx):
    _loaded.clear()
    _conds.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"unloaded": True}


protocol.serve({"info": info, "clone": clone, "unload": unload})
