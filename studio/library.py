"""The voice library and the takes on disk.

library/
  voices/<voice_id>/voice.json + reference.wav     a saved voice
  drafts/<draft_id>.wav + .json                    VoiceDesign candidates not saved yet
  takes/<take_id>/take.json + take.wav (+ fx)      every generated line
Everything is plain files: a voice folder can be copied to another machine.
"""
from __future__ import annotations

import json
import re
import secrets
import shutil
import time
from pathlib import Path

import soundfile as sf


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".writing")
    temporary.write_bytes((json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    temporary.replace(path)


def slug(text: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return value[:40] or "voice"


def new_id(prefix: str) -> str:
    return f"{prefix}{time.strftime('%Y%m%d-%H%M%S')}-{secrets.token_hex(2)}"


class Library:
    def __init__(self, root: str):
        self.root = Path(root)
        for name in ("voices", "drafts", "takes", "exports"):
            (self.root / name).mkdir(parents=True, exist_ok=True)

    # ---- voices -------------------------------------------------------------------------------
    def voices(self) -> list:
        items = []
        for path in sorted((self.root / "voices").glob("*/voice.json")):
            try:
                voice = _read(path)
            except (OSError, json.JSONDecodeError):
                continue
            voice["reference_path"] = str(path.parent / voice.get("reference", "reference.wav"))
            items.append(voice)
        items.sort(key=lambda v: (not v.get("favorite"), v.get("name", "").lower()))
        return items

    def voice(self, voice_id: str) -> dict:
        path = self.root / "voices" / voice_id / "voice.json"
        if not path.exists():
            raise KeyError(f"no voice {voice_id!r}")
        voice = _read(path)
        voice["reference_path"] = str(path.parent / voice.get("reference", "reference.wav"))
        return voice

    def create_voice(self, name: str, reference_wav: str, reference_text: str, **fields) -> dict:
        voice_id = slug(name)
        base, index = voice_id, 2
        while (self.root / "voices" / voice_id).exists():
            voice_id, index = f"{base}-{index}", index + 1
        folder = self.root / "voices" / voice_id
        folder.mkdir(parents=True)
        wave, rate = sf.read(reference_wav, dtype="float32", always_2d=True)
        sf.write(folder / "reference.wav", wave.mean(axis=1), rate, subtype="PCM_24")
        voice = {"id": voice_id, "name": name, "reference": "reference.wav", "reference_text": reference_text,
                 "tags": [], "notes": "", "favorite": False, "language": "English", "created": _now(),
                 "duration": round(len(wave) / rate, 2), **fields}
        _write(folder / "voice.json", voice)
        return self.voice(voice_id)

    def update_voice(self, voice_id: str, changes: dict) -> dict:
        path = self.root / "voices" / voice_id / "voice.json"
        voice = _read(path)
        for key in ("name", "tags", "notes", "favorite", "language", "reference_text", "description"):
            if key in changes:
                voice[key] = changes[key]
        voice["updated"] = _now()
        _write(path, voice)
        return self.voice(voice_id)

    def delete_voice(self, voice_id: str) -> None:
        folder = self.root / "voices" / voice_id
        if folder.is_dir() and folder.parent == self.root / "voices":
            shutil.rmtree(folder)

    # ---- drafts (VoiceDesign candidates) ------------------------------------------------------
    def draft_path(self, draft_id: str) -> Path:
        return self.root / "drafts" / f"{draft_id}.wav"

    def save_draft_meta(self, draft_id: str, meta: dict) -> None:
        _write(self.root / "drafts" / f"{draft_id}.json", meta)

    def drafts(self) -> list:
        items = []
        for path in sorted((self.root / "drafts").glob("*.json"), reverse=True):
            meta = _read(path)
            wav = path.with_suffix(".wav")
            if wav.exists():
                meta["path"] = str(wav)
                items.append(meta)
        return items

    def drop_draft(self, draft_id: str) -> None:
        for suffix in (".wav", ".json"):
            (self.root / "drafts" / f"{draft_id}{suffix}").unlink(missing_ok=True)

    def promote_draft(self, draft_id: str, name: str) -> dict:
        meta = _read(self.root / "drafts" / f"{draft_id}.json")
        voice = self.create_voice(name, str(self.draft_path(draft_id)), meta["text"], origin="design",
                                  description=meta.get("instruct", ""), language=meta.get("language", "English"),
                                  seed=meta.get("seed"), model=meta.get("model"))
        self.drop_draft(draft_id)
        return voice

    # ---- takes --------------------------------------------------------------------------------
    def take_folder(self, take_id: str) -> Path:
        return self.root / "takes" / take_id

    def save_take(self, take: dict) -> dict:
        _write(self.take_folder(take["id"]) / "take.json", take)
        return self._decorate(take)

    def _decorate(self, take: dict) -> dict:
        folder = self.take_folder(take["id"])
        take["path"] = str(folder / "take.wav")
        take["fx_paths"] = {name: str(folder / f"{name}.wav") for name in take.get("fx", [])
                            if (folder / f"{name}.wav").exists()}
        return take

    def takes(self, voice_id: str | None = None, batch: str | None = None, limit: int = 300) -> list:
        items = []
        for path in sorted((self.root / "takes").glob("*/take.json"), reverse=True):
            try:
                take = _read(path)
            except (OSError, json.JSONDecodeError):
                continue
            if voice_id and take.get("voice_id") != voice_id:
                continue
            if batch is not None and take.get("batch") != batch:
                continue
            if not (path.parent / "take.wav").exists():
                continue
            items.append(self._decorate(take))
            if len(items) >= limit:
                break
        return items

    def take(self, take_id: str) -> dict:
        return self._decorate(_read(self.take_folder(take_id) / "take.json"))

    def update_take(self, take_id: str, changes: dict) -> dict:
        take = _read(self.take_folder(take_id) / "take.json")
        take.update(changes)
        return self.save_take(take)

    def delete_take(self, take_id: str) -> None:
        folder = self.take_folder(take_id)
        if folder.is_dir() and folder.parent == self.root / "takes":
            shutil.rmtree(folder)

    def batches(self) -> list:
        names: dict[str, int] = {}
        for path in (self.root / "takes").glob("*/take.json"):
            try:
                name = _read(path).get("batch")
            except (OSError, json.JSONDecodeError):
                continue
            if name:
                names[name] = names.get(name, 0) + 1
        return [{"name": k, "takes": v} for k, v in sorted(names.items())]
