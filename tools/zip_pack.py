"""Zip packs for distribution: <out>/<id>-<version>.zip with one top folder <id>/ holding pack.json.

    python tools/zip_pack.py packs/runtime-torch-cpu packs/qwen3-tts-1.7b-base ... --out <folder>

Weights (.safetensors, .bin, .pt, .onnx) are STORED (they do not compress); everything else is
deflated. __pycache__ folders are left out (Python rebuilds them). Each zip is verified by reading
its table of contents and every member's CRC. Writes <out>/packs.json: id, name, kind, file, size, sha256.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

STORED = {".safetensors", ".bin", ".pt", ".onnx", ".gguf"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("packs", nargs="+")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / "packs.json"
    index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
    for folder in map(Path, args.packs):
        manifest = json.loads((folder / "pack.json").read_text(encoding="utf-8"))
        target = out / f"{manifest['id']}-{manifest.get('version', '0')}.zip"
        temporary = target.with_suffix(".writing")
        files = [p for p in sorted(folder.rglob("*")) if p.is_file() and "__pycache__" not in p.parts]
        print(f"{target.name}: {len(files)} files", flush=True)
        with zipfile.ZipFile(temporary, "w", allowZip64=True) as archive:
            for index_number, path in enumerate(files, 1):
                method = zipfile.ZIP_STORED if path.suffix.lower() in STORED else zipfile.ZIP_DEFLATED
                archive.write(path, f"{manifest['id']}/{path.relative_to(folder).as_posix()}", compress_type=method,
                              compresslevel=6 if method == zipfile.ZIP_DEFLATED else None)
                if index_number % 2000 == 0:
                    print(f"  {index_number}/{len(files)}", flush=True)
        with zipfile.ZipFile(temporary) as archive:
            bad = archive.testzip()
            if bad:
                raise SystemExit(f"CRC check failed in {temporary}: {bad}")
        temporary.replace(target)
        index[manifest["id"]] = {"id": manifest["id"], "name": manifest.get("name"), "kind": manifest.get("kind"),
                                 "version": manifest.get("version"), "file": target.name,
                                 "size_bytes": target.stat().st_size, "sha256": sha256(target)}
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"ZIP READY {target} {target.stat().st_size / 1e9:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
