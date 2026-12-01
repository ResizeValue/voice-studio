"""Cut pack zips into parts a host accepts (GitHub release assets: at most 2 GiB each).

    python tools/split_parts.py <upload folder> --out <upload folder>/parts

A zip under the limit is hard-linked as its own single part. Writes (adds to) <out>/parts.json:
{file: [{"name", "size_bytes", "sha256"}]}. The app appends the parts back into the zip while
downloading (studio/download.py); the whole zip's sha256 stays the check that matters.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

LIMIT = 1_900_000_000  # under GitHub's 2 GiB asset limit with room to spare


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    table_path = out / "parts.json"
    # zips cut earlier (and since deleted) keep their rows: a new pack adds to the table, never replaces it
    table = json.loads(table_path.read_text(encoding="utf-8")) if table_path.exists() else {}
    for zip_path in sorted(Path(args.folder).glob("*.zip")):
        size = zip_path.stat().st_size
        parts = []
        if size <= LIMIT:
            target = out / zip_path.name
            if not target.exists():
                os.link(zip_path, target)
            parts.append({"name": target.name, "size_bytes": size,
                          "sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
        else:
            with open(zip_path, "rb") as source:
                index = 1
                while True:
                    block = source.read(LIMIT)
                    if not block:
                        break
                    name = f"{zip_path.name}.{index:03d}"
                    (out / name).write_bytes(block)
                    parts.append({"name": name, "size_bytes": len(block), "sha256": hashlib.sha256(block).hexdigest()})
                    index += 1
        table[zip_path.name] = parts
        print(zip_path.name, "->", [p["name"] for p in parts], flush=True)
    table_path.write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
