"""Seed the library with The Outpost's approved synthetic voices (read-only on the game project).

    python tools/import_outpost_voices.py --project <path to The Outpost checkout>

Each reference .wav + its .json (reference_text, description, seed) becomes a voice in the library of
the current data root. A voice that already exists (same source file) is skipped, so it can be rerun.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from studio import settings  # noqa: E402
from studio.library import Library  # noqa: E402

PACKS = {
    "output/audio/qwen-faction-voices-v1/references": "faction-v1",
    "output/audio/qwen-male-personality-casting-v1/references": "male-casting-v1",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True)
    args = parser.parse_args()
    library = Library(str(settings.data_paths(settings.load())["library"]))
    known = {v.get("source_file") for v in library.voices()}
    added = 0
    for folder, pack in PACKS.items():
        for meta_path in sorted((Path(args.project) / folder).glob("*.json")):
            wav = meta_path.with_suffix(".wav")
            if not wav.exists() or str(wav) in known:
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            name = meta.get("persona") or meta.get("name") or meta_path.stem.split("_", 1)[-1].replace("_", " ").title()
            text = meta.get("reference_text") or meta.get("synthesis_reference_text") or ""
            if not text:
                print("skip (no reference text):", wav)
                continue
            library.create_voice(f"{name} ({pack})", str(wav), text, origin="the-outpost", source_file=str(wav),
                                 description=meta.get("description", ""), language=meta.get("language", "English"),
                                 seed=meta.get("seed"), tags=["the-outpost", pack])
            added += 1
            print("added", name, pack)
    print(f"{added} voices added; library has {len(library.voices())}")


if __name__ == "__main__":
    main()
