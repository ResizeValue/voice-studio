"""Kokoro-82M worker: fast speech with the model's built-in voices (54 voices, 9 languages).

Run with the Python of a runtime pack plus the libs-kokoro overlay:
    <runtime>/python/python.exe -I -X utf8 -u workers/kokoro_worker.py
        --site <packs>/libs-kokoro/site --weights <packs>/kokoro-82m/weights --device cpu|cuda:0
The overlay holds only what Kokoro adds (kokoro, misaki, spaCy, espeak-ng, the CJK G2P); torch, numpy and
transformers come from the runtime. Everything loads from local folders: no Hugging Face lookups, no
spaCy model download. One KModel is shared by one KPipeline per language, both cached until `unload`.
"""
from __future__ import annotations

import argparse
import gc
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol  # noqa: E402  (redirects stdout before the heavy imports)
import kokoro_catalog as catalog  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--site", required=True, help="site folder of the libs-kokoro pack")
parser.add_argument("--weights", required=True, help="weights folder of the kokoro-82m pack")
parser.add_argument("--device", default="cpu", help="cpu, cuda:0, ...")
parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 8) - 2))
ARGS = parser.parse_args()
SITE, WEIGHTS = Path(ARGS.site), Path(ARGS.weights)
if not SITE.is_dir():
    raise SystemExit(f"libs-kokoro site folder missing: {SITE}")
sys.path.insert(0, str(SITE))
# offline by construction: the model, config and voices are passed as local files
for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
    os.environ.setdefault(key, "1")

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

_kokoro = None  # the kokoro module: imported on first use (~10 s: it pulls transformers and spaCy), so
                # `info` answers at once


def _lib():
    global _kokoro
    if _kokoro is None:
        from loguru import logger
        logger.remove()
        logger.add(sys.stderr, level="WARNING")  # kokoro logs every chunk at DEBUG
        import kokoro
        _kokoro = kokoro
    return _kokoro


REPO_ID = "hexgrad/Kokoro-82M"  # only a name here: it silences KPipeline's warning and selects the v1.0 G2P
MODEL_NAME = "Kokoro-82M"
if ARGS.device == "cpu":
    torch.set_num_threads(ARGS.threads)
    torch.set_num_interop_threads(1)
else:
    torch.backends.cudnn.enabled = False  # ROCm: no MIOpen solver searches (docs/gpu.md)

_model = None
_pipelines: dict = {}  # kokoro lang letter -> KPipeline
_voices: dict = {}  # voice spec -> style tensor (CPU float)
# Kokoro chunks English itself by phoneme count (<= 510). The other languages are split by KPipeline only at
# ASCII . ! ? every ~400 characters and a piece over 510 phonemes is truncated, so they are pre-split here.
_LINE_LIMIT = {"j": 90, "z": 90}
_DEFAULT_LIMIT = 220


def _load_model(ctx):
    global _model
    if _model is None:
        config, weights = WEIGHTS / "config.json", WEIGHTS / "kokoro-v1_0.pth"
        for path in (config, weights):
            if not path.is_file():
                raise FileNotFoundError(f"Kokoro model file missing: {path}")
        ctx.progress(f"loading Kokoro on {ARGS.device}")
        start = time.monotonic()
        _model = _lib().KModel(repo_id=REPO_ID, config=str(config), model=str(weights)).to(ARGS.device).eval()
        ctx.progress(f"model ready in {time.monotonic() - start:.1f} s")
    return _model


def _pipeline(letter: str, ctx):
    if letter not in _pipelines:
        model = _load_model(ctx)
        ctx.progress(f"loading the {catalog.BY_LETTER[letter]['name']} text front end")
        _pipelines[letter] = _lib().KPipeline(lang_code=letter, repo_id=REPO_ID, model=model)
    return _pipelines[letter]


def _voice(spec: str):
    """'af_heart', or a mix 'af_bella,af_sky' (Kokoro averages the styles)."""
    if spec not in _voices:
        packs = []
        for voice in [v.strip() for v in spec.split(",") if v.strip()]:
            path = WEIGHTS / "voices" / f"{Path(voice).name}.pt"
            if not path.is_file():
                raise ValueError(f"unknown Kokoro voice {voice!r}")
            packs.append(torch.load(path, map_location="cpu", weights_only=True).float())
        if not packs:
            raise ValueError("no voice given")
        _voices[spec] = packs[0] if len(packs) == 1 else torch.mean(torch.stack(packs), dim=0)
    return _voices[spec]


def _default_voice(letter: str) -> str:
    voices = [v for v in catalog.voices(WEIGHTS) if v["id"].startswith(letter)]
    if not voices:
        raise ValueError(f"no voice for {catalog.BY_LETTER[letter]['name']}")
    preferred = {"a": "af_heart", "b": "bf_emma"}.get(letter)
    return preferred if any(v["id"] == preferred for v in voices) else voices[0]["id"]


def _lines(text: str, limit: int) -> str:
    """Pack sentences into lines of <= limit characters (longer ones split at commas, then at spaces)."""
    out = []
    for paragraph in re.split(r"\n+", text):
        sentences = [s for s in re.split(r"(?<=[.!?…;:。！？；：])\s*", paragraph.strip()) if s]
        pieces = []
        for sentence in sentences:
            while len(sentence) > limit:
                cut = max((m.end() for m in re.finditer(r"[,，、]\s*", sentence[:limit])), default=0)
                if cut < limit // 3:
                    cut = sentence.rfind(" ", 0, limit) + 1 or limit
                pieces.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if sentence:
                pieces.append(sentence)
        line = ""
        for piece in pieces:
            if line and len(line) + 1 + len(piece) > limit:
                out.append(line)
                line = piece
            else:
                line = f"{line} {piece}".strip() if line else piece
        if line:
            out.append(line)
    return "\n".join(out)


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


def _available(letter: str) -> bool:
    import importlib.util
    needs = {"j": ("pyopenjtalk", "fugashi", "unidic_lite"), "z": ("jieba", "pypinyin", "cn2an")}.get(
        letter, ("espeakng_loader", "phonemizer"))
    if letter in "ab":
        needs = ("spacy", "en_core_web_sm")
    return all(importlib.util.find_spec(name) is not None for name in needs)


def info(ctx):
    cuda = torch.cuda.is_available()
    return {"engine": "kokoro", "model": MODEL_NAME, "torch": torch.__version__, "device": ARGS.device,
            "cuda": cuda, "gpu": torch.cuda.get_device_name(0) if cuda else None,
            "sample_rate": catalog.SAMPLE_RATE, "weights": WEIGHTS.is_dir(),
            "languages": [{**lang, "available": _available(lang["kokoro"])} for lang in catalog.LANGUAGES],
            "voices": catalog.voices(WEIGHTS), "params": catalog.PARAMS,
            "loaded": {"model": _model is not None, "pipelines": sorted(_pipelines)}}


def speak(ctx, items: list, seed: int = 0, params=None):
    """items: [{"text", "out", "voice", "language", "speed"}]; one take per item, 24 kHz PCM_24.

    language: a code from info()["languages"] (en-us, en-gb, es, fr-fr, hi, it, pt-br, ja, zh), default the
    voice's own; voice: an id (af_heart) or a comma-separated mix, default the language's best voice;
    speed: 0.5-2.0, from the item, else params["speed"], else 1.0. Long texts are split into pieces and
    the pieces concatenated. Each item is seeded with `seed` (Kokoro's vocoder draws noise).
    """
    params = params or {}
    results = []
    for index, item in enumerate(items):
        text = (item.get("text") or "").strip()
        if not text:
            raise ValueError(f"item {index + 1}: empty text")
        voice = (item.get("voice") or "").strip()
        language = item.get("language")
        if language:
            letter = catalog.lang_letter(language)
        elif voice:
            letter = catalog.lang_letter(voice[:1])
        else:
            letter = "a"
        voice = voice or _default_voice(letter)
        speed = float(item.get("speed") or params.get("speed") or 1.0)
        speed = min(2.0, max(0.5, speed))
        pipeline = _pipeline(letter, ctx)
        style = _voice(voice)
        if letter not in "ab":
            text = _lines(text, _LINE_LIMIT.get(letter, _DEFAULT_LIMIT))
        ctx.progress(f"take {index + 1}/{len(items)}: {voice}")
        start = time.monotonic()
        torch.manual_seed(int(seed))
        pieces, truncated = [], 0
        with torch.inference_mode():
            for result in pipeline(text, voice=style, speed=speed, split_pattern=r"\n+"):
                if result.audio is None:
                    continue
                truncated += len(result.phonemes or "") >= 510
                pieces.append(result.audio.detach().float().cpu().numpy().reshape(-1))
                if len(pieces) > 1:
                    ctx.progress(f"take {index + 1}/{len(items)}: piece {len(pieces)}")
        if not pieces:
            raise ValueError(f"item {index + 1}: no speakable text for {catalog.BY_LETTER[letter]['name']}")
        elapsed = round(time.monotonic() - start, 3)
        result = _write(item["out"], np.concatenate(pieces), catalog.SAMPLE_RATE)
        result.update(seed=int(seed), seconds=elapsed, model=MODEL_NAME, voice=voice,
                      language=catalog.BY_LETTER[letter]["code"], speed=speed, pieces=len(pieces))
        if truncated:
            result["warning"] = f"{truncated} piece(s) reached Kokoro's 510-phoneme limit and were cut"
        results.append(result)
    return {"takes": results}


def unload(ctx):
    global _model
    _pipelines.clear()
    _voices.clear()
    _model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {"unloaded": True}


protocol.serve({"info": info, "speak": speak, "unload": unload})
