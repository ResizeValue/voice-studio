"""Recordings: the user's own voice takes (from the microphone or an imported file), kept beside the library.

    <data>/recordings/<id>/recording.json   name, created, origin (mic | file), source_file, text, language,
                                            analysis (studio/recorder.analyse), clean {denoised, created, analysis}
    <data>/recordings/<id>/raw.wav          48 kHz 24-bit mono, as recorded (silence trimmed for mic takes)
    <data>/recordings/<id>/clean.wav        after noise removal + the studio chain, when made

READING holds the texts the Studio tab offers to read aloud for a voice sample: varied sounds in about
15-20 s, the length the cloning engines like best. The English lists are Harvard sentences (IEEE 1969,
public domain); the others were written for this app.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

from . import recorder
from .library import new_id

READING = {
    "en": [
        "The birch canoe slid on the smooth planks. Glue the sheet to the dark blue background. It's easy to tell "
        "the depth of a well. These days a chicken leg is a rare dish. Rice is often served in round bowls. "
        "The juice of lemons makes fine punch.",
        "Welcome back. Today I want to show you something we have been building for a while. It started as a "
        "small idea, and then it grew. Let's take a closer look at how it works, what changed, and what comes next.",
        "The boy was there when the sun rose. A rod is used to catch pink salmon. The source of the huge river is "
        "the clear spring. Kick the ball straight and follow through. Help the woman get back to her feet. "
        "A pot of tea helps to pass the evening.",
    ],
    "uk": [
        "Сьогодні я покажу, над чим ми працювали останні тижні. Почнемо з головного, а потім розберемо деталі. "
        "Якщо щось буде незрозуміло, напишіть у коментарях, і я відповім кожному.",
        "Жовтий хмизняк шелестів під ногами, а в долині ще стояв туман. Ми вирушили рано, щоб до полудня дійти "
        "до річки. Вітер змінився, і небо швидко потемніло.",
        "Цифри не брешуть: за місяць ми виправили сто двадцять помилок. Частину знайшли гравці, частину знайшли "
        "автоматичні тести. Дякую всім, хто надсилав звіти, це справді допомагає.",
    ],
    "ru": [
        "Сегодня я покажу, над чем мы работали последние недели. Начнём с главного, а потом разберём детали. "
        "Если что-то будет непонятно, напишите в комментариях, и я отвечу каждому.",
        "Жёлтый листопад шуршал под ногами, а в долине ещё стоял туман. Мы вышли рано, чтобы к полудню дойти до "
        "реки. Ветер переменился, и небо быстро потемнело.",
        "Цифры не врут: за месяц мы исправили сто двадцать ошибок. Часть нашли игроки, часть нашли "
        "автоматические тесты. Спасибо всем, кто присылал отчёты, это правда помогает.",
    ],
}
# the voice language a reading language gives (Qwen's names; it has no Ukrainian, so Auto)
VOICE_LANGUAGE = {"en": "English", "uk": "Auto", "ru": "Russian"}


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class Recordings:
    def __init__(self, root: Path):
        self.root = Path(root)

    def _folder(self, rec_id: str) -> Path:
        folder = self.root / rec_id
        if folder.parent != self.root or not rec_id:
            raise ValueError("bad recording id")
        return folder

    def _read(self, rec_id: str) -> dict:
        folder = self._folder(rec_id)
        item = json.loads((folder / "recording.json").read_text(encoding="utf-8"))
        item["path"] = str(folder / "raw.wav")
        item["clean_path"] = str(folder / "clean.wav") if (folder / "clean.wav").exists() else None
        item["folder"] = str(folder)
        return item

    def _write(self, item: dict) -> dict:
        folder = self._folder(item["id"])
        folder.mkdir(parents=True, exist_ok=True)
        stored = {k: v for k, v in item.items() if k not in ("path", "clean_path", "folder")}
        temporary = folder / "recording.json.tmp"
        temporary.write_bytes((json.dumps(stored, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
        temporary.replace(folder / "recording.json")
        return self._read(item["id"])

    def list(self) -> list:
        if not self.root.is_dir():
            return []
        items = []
        for meta in self.root.glob("*/recording.json"):
            try:
                items.append(self._read(meta.parent.name))
            except (OSError, ValueError, json.JSONDecodeError):
                continue
        return sorted(items, key=lambda r: r.get("created", ""), reverse=True)

    def get(self, rec_id: str) -> dict:
        return self._read(rec_id)

    def create(self, wave: np.ndarray, name: str, origin: str, text: str = "", language: str = "",
               source_file: str | None = None) -> dict:
        rec_id = new_id("r")
        recorder.write(self._folder(rec_id) / "raw.wav", wave)
        return self._write({"id": rec_id, "name": name, "created": _now(), "origin": origin, "source_file": source_file,
                            "text": text, "language": language, "analysis": recorder.analyse(wave), "clean": None})

    def update(self, rec_id: str, changes: dict) -> dict:
        item = self._read(rec_id)
        for key in ("name", "text", "language", "clean"):
            if key in changes:
                item[key] = changes[key]
        return self._write(item)

    def delete(self, rec_id: str) -> None:
        shutil.rmtree(self._folder(rec_id), ignore_errors=True)
