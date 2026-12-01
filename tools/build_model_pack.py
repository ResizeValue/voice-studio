"""Build a MODEL pack: weights + pack.json + licence, ready to zip or to use in place.

    python tools/build_model_pack.py qwen-base   --source <Qwen3-TTS-12Hz-1.7B-Base folder>  --out packs/qwen3-tts-1.7b-base --link
    python tools/build_model_pack.py qwen-design --source <...-VoiceDesign folder>          --out packs/qwen3-tts-1.7b-voicedesign --link
    python tools/build_model_pack.py whisper-small --source <faster-whisper-small folder>  --out packs/whisper-small --link

--link hard-links the weight files instead of copying them (same drive only): the pack costs no disk,
and deleting the pack later removes only the links.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

QWEN_LANGUAGES = ["Auto", "English", "Chinese", "German", "French", "Spanish", "Italian", "Portuguese", "Russian",
                  "Japanese", "Korean"]
MIT_WHISPER = """MIT License

Copyright (c) 2022 OpenAI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
PRESETS = {
    "qwen-base": {
        "id": "qwen3-tts-1.7b-base", "name": "Qwen3-TTS 1.7B Base (voice cloning)", "engine": "qwen",
        "role": "clone", "runtimes": ["torch-rocm", "torch-cuda", "torch-cpu"], "license": "Apache-2.0",
        "source": "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base", "revision": "fd4b254389122332181a7c3db7f27e918eec64e3",
        "languages": QWEN_LANGUAGES, "license_text": "apache"},
    "qwen-design": {
        "id": "qwen3-tts-1.7b-voicedesign", "name": "Qwen3-TTS 1.7B VoiceDesign (voices from a description)",
        "engine": "qwen", "role": "design", "runtimes": ["torch-rocm", "torch-cuda", "torch-cpu"], "license": "Apache-2.0",
        "source": "https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "revision": "5ecdb67327fd37bb2e042aab12ff7391903235d3", "languages": QWEN_LANGUAGES, "license_text": "apache"},
    "whisper-small": {
        "id": "whisper-small", "name": "Whisper small (word check, transcription)", "engine": "whisper",
        "role": "asr", "runtimes": ["torch-cpu", "torch-rocm", "torch-cuda"], "license": "MIT",
        "source": "https://huggingface.co/Systran/faster-whisper-small", "languages": ["99 languages"],
        "license_text": "mit"},
}
SKIP = {".cache", "download_metadata.json"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("preset", choices=PRESETS)
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--link", action="store_true")
    parser.add_argument("--apache", help="a copy of the Apache-2.0 licence text (default: found in a runtime pack)")
    args = parser.parse_args()
    spec = dict(PRESETS[args.preset])
    source, out = Path(args.source), Path(args.out).resolve()
    if out.exists():
        raise SystemExit(f"{out} exists; remove it first")
    weights = out / "weights"
    size = 0
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if relative.parts[0] in SKIP or path.is_dir():
            continue
        target = weights / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if args.link:
            os.link(path, target)
        else:
            shutil.copy2(path, target)
        size += path.stat().st_size
    licence = spec.pop("license_text")
    if licence == "mit":
        (out / "LICENSE.txt").write_text(MIT_WHISPER, encoding="utf-8")
    else:
        candidates = [Path(args.apache)] if args.apache else sorted(
            Path(__file__).resolve().parents[1].glob("packs/runtime-*/python/Lib/site-packages/transformers-*.dist-info/licenses/LICENSE"))
        if not candidates or not candidates[0].exists():
            raise SystemExit("no Apache-2.0 licence text found; pass --apache <file>")
        shutil.copyfile(candidates[0], out / "LICENSE.txt")
    manifest = {"format": 1, "kind": "model", **spec, "weights": "weights", "version": "2026.12.1",
                "size_bytes": size}
    (out / "pack.json").write_bytes((json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"MODEL PACK READY {out} {size / 1e9:.2f} GB ({'hard links' if args.link else 'copied'})")


if __name__ == "__main__":
    main()
