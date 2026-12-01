"""faster-whisper worker: transcribe a take and score it against the intended text.

A recognition score helps find a garbled take; it is not a listening test.
"""
from __future__ import annotations

import argparse
import difflib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocol  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--model-dir", required=True, help="a faster-whisper (CTranslate2) model folder")
parser.add_argument("--device", default="cpu")
ARGS = parser.parse_args()

from faster_whisper import WhisperModel  # noqa: E402

LANG_CODES = {"english": "en", "chinese": "zh", "german": "de", "french": "fr", "spanish": "es", "italian": "it",
              "portuguese": "pt", "russian": "ru", "japanese": "ja", "korean": "ko", "ukrainian": "uk"}
_model = {}


def _whisper(ctx):
    if "m" not in _model:
        ctx.progress("loading Whisper")
        _model["m"] = WhisperModel(ARGS.model_dir, device=ARGS.device, compute_type="int8", local_files_only=True)
    return _model["m"]


def _words(text: str) -> list:
    return re.findall(r"[^\W_]+", text.lower().replace("'", "").replace("’", ""))


def check(ctx, path: str, text: str, language: str = "English"):
    code = LANG_CODES.get((language or "").lower())
    segments, info = _whisper(ctx).transcribe(path, language=code, beam_size=5, condition_on_previous_text=False)
    heard = " ".join(s.text.strip() for s in segments).strip()
    score = difflib.SequenceMatcher(None, _words(text), _words(heard), autojunk=False).ratio()
    return {"heard": heard, "score": round(score, 3), "language": info.language}


protocol.serve({"check": check})
