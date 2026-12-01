"""What Kokoro-82M offers: its languages, its voices and its parameters. Pure Python, no model imports.

Shared by workers/kokoro_worker.py (the `info` reply) and tools/build_kokoro_packs.py (pack.json), so the
app can show the choices from the pack manifest without starting the worker.

Voice ids follow the repo's convention `<lang letter><f|m>_<name>` (af_heart = American English, female);
the quality grade comes from the repo's VOICES.md, copied into the pack's weights folder.
"""
from __future__ import annotations

import re
from pathlib import Path

# code: what speak() accepts in item["language"] (Kokoro's own aliases, KPipeline.ALIASES);
# kokoro: the KPipeline lang_code; g2p: what turns the text into phonemes.
LANGUAGES = [
    {"code": "en-us", "name": "English (US)", "kokoro": "a", "g2p": "misaki"},
    {"code": "en-gb", "name": "English (UK)", "kokoro": "b", "g2p": "misaki"},
    {"code": "es", "name": "Spanish", "kokoro": "e", "g2p": "espeak-ng"},
    {"code": "fr-fr", "name": "French", "kokoro": "f", "g2p": "espeak-ng"},
    {"code": "hi", "name": "Hindi", "kokoro": "h", "g2p": "espeak-ng"},
    {"code": "it", "name": "Italian", "kokoro": "i", "g2p": "espeak-ng"},
    {"code": "pt-br", "name": "Portuguese (Brazil)", "kokoro": "p", "g2p": "espeak-ng"},
    {"code": "ja", "name": "Japanese", "kokoro": "j", "g2p": "misaki (pyopenjtalk)"},
    {"code": "zh", "name": "Chinese (Mandarin)", "kokoro": "z", "g2p": "misaki (jieba, pypinyin)"},
]
BY_LETTER = {language["kokoro"]: language for language in LANGUAGES}
BY_CODE = {language["code"]: language for language in LANGUAGES}

PARAMS = [
    {"key": "speed", "label": {"en": "Speed", "uk": "Швидкість"}, "default": 1.0, "min": 0.5, "max": 2.0,
     "step": 0.05},
]

SAMPLE_RATE = 24000


def lang_letter(code: str) -> str:
    """'en-us' / 'a' / 'English (US)' -> 'a'. Raises ValueError for a language Kokoro does not speak."""
    value = (code or "").strip()
    lowered = value.lower()
    if lowered in BY_LETTER:
        return lowered
    if lowered in BY_CODE:
        return BY_CODE[lowered]["kokoro"]
    for language in LANGUAGES:
        if language["name"].lower() == lowered:
            return language["kokoro"]
    raise ValueError(f"Kokoro does not speak {code!r}; languages: {', '.join(BY_CODE)}")


def _grades(voices_md: Path) -> dict:
    """voice id -> 'Overall Grade' from the repo's VOICES.md tables (None where a table has no grade)."""
    grades: dict = {}
    if not voices_md.is_file():
        return grades
    column = None
    for line in voices_md.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            column = None if not line.strip() else column
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if cells and cells[0] == "Name":
            column = cells.index("Overall Grade") if "Overall Grade" in cells else -1
            continue
        if not cells or set(cells[0]) <= set("- "):
            continue
        voice = cells[0].replace("*", "").replace("\\", "").strip()
        if not re.fullmatch(r"[a-z]{2}_[a-z0-9]+", voice):
            continue
        grade = cells[column].replace("*", "").strip() if column is not None and 0 <= column < len(cells) else ""
        grades[voice] = grade or None
    return grades


def voices(weights: Path) -> list:
    """Every voices/*.pt in the weights folder, in the repo's order (by language, then id)."""
    weights = Path(weights)
    grades = _grades(weights / "VOICES.md")
    order = {language["kokoro"]: position for position, language in enumerate(LANGUAGES)}
    found = []
    for path in sorted((weights / "voices").glob("*.pt")):
        voice = path.stem
        letter, gender = voice[:1], voice[1:2]
        language = BY_LETTER.get(letter)
        found.append({"id": voice, "name": voice.split("_", 1)[-1].replace("_", " ").title(),
                      "language": language["code"] if language else None,
                      "gender": {"f": "female", "m": "male"}.get(gender),
                      "grade": grades.get(voice)})
    found.sort(key=lambda v: (order.get(v["id"][:1], 99), v["id"]))
    return found
