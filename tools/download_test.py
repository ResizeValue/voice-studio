"""Download a pack from the catalog into a throw-away folder, interrupting it once to test resuming.

    python tools/download_test.py whisper-small <empty folder> [--stop-at-mb 100]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from studio import download, packs  # noqa: E402
from studio.jobs import Cancelled  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class FakeJob:
    def __init__(self, stop_at: int | None, part: Path):
        self.stop_at, self.part, self.last = stop_at, part, ""

    def report(self, text: str) -> None:
        if text.split("·")[0] != self.last.split("·")[0] or time.monotonic() % 5 < 0.6:
            print("  ", text, flush=True)
        self.last = text

    def check(self) -> None:
        if self.stop_at and self.part.exists() and self.part.stat().st_size >= self.stop_at:
            raise Cancelled()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pack")
    parser.add_argument("folder")
    parser.add_argument("--stop-at-mb", type=int, default=100)
    args = parser.parse_args()
    catalog = json.loads((ROOT / "catalog.json").read_text(encoding="utf-8"))
    entry = next(e for e in catalog["packs"] if e["id"] == args.pack)
    folder = Path(args.folder)
    part = folder / ".downloads" / (entry["file"] + ".part")
    start = time.monotonic()
    try:
        download.fetch_pack(entry, folder, FakeJob(args.stop_at_mb * 1_000_000, part))
        print("no interruption happened (the pack is smaller than --stop-at-mb)")
    except Cancelled:
        print(f"interrupted at {part.stat().st_size / 1e6:.0f} MB; resuming", flush=True)
        download.fetch_pack(entry, folder, FakeJob(None, part))
    found = {p["id"]: p["ok"] for p in packs.scan(folder)}
    print(f"installed: {found} in {time.monotonic() - start:.0f} s; leftover download: {part.exists()}")
    sys.exit(0 if found.get(args.pack) else 1)


if __name__ == "__main__":
    main()
