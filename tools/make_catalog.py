"""Write catalog.json (repo root) from the zips' packs.json and the local packs' pack.json.

    python tools/make_catalog.py --index <upload folder>/packs.json --base-url https://huggingface.co/<user>/<repo>/resolve/main

The catalog lists every pack with its download URL(s), size, unpacked size, sha256, a description in
each UI language and whether it is recommended (for every PC, for an AMD RDNA4 GPU or for an NVIDIA Turing-or-later GPU).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["runtime-torch-rocm", "runtime-torch-cuda", "runtime-torch-cpu", "qwen3-tts-1.7b-base", "qwen3-tts-1.7b-voicedesign", "whisper-small",
         "kokoro-82m", "libs-kokoro", "chatterbox-en", "chatterbox-multilingual", "libs-chatterbox", "deepfilternet3",
         "libs-enhance", "resemble-enhance", "libs-restore"]
INFO = {
    "runtime-torch-rocm": {"recommended": "amd-rdna4", "optional": False,
                           "license": "PyTorch BSD-3 · ROCm (AMD) · Python PSF", "description": {
        "en": "Runtime for AMD Radeon RX 9000 GPUs (ROCm 7.2.1, Adrenalin 26.2.2 or newer). About 8x faster than the CPU.",
        "uk": "Рушій для відеокарт AMD Radeon RX 9000 (ROCm 7.2.1, Adrenalin 26.2.2 або новіший). Приблизно в 8 разів швидший за CPU."}},
    "runtime-torch-cuda": {"recommended": "nvidia", "optional": False,
                           "license": "PyTorch BSD-3 · CUDA, cuDNN (NVIDIA) · Python PSF", "description": {
        "en": "Runtime for NVIDIA GPUs: GeForce GTX 16 / RTX 20 series or newer, driver 570 or newer (CUDA 12.8). Many times faster than the CPU.",
        "uk": "Рушій для відеокарт NVIDIA: GeForce GTX 16 / RTX 20 або новіші, драйвер 570 або новіший (CUDA 12.8). У рази швидший за CPU."}},
    "runtime-torch-cpu": {"recommended": "any", "optional": False,
                          "license": "PyTorch BSD-3 · Python PSF", "description": {
        "en": "Runtime that works on any x64 PC, on the processor. Slower: a short line takes about 10 seconds.",
        "uk": "Рушій, що працює на будь-якому x64 ПК, на процесорі. Повільніший: коротка репліка — близько 10 секунд."}},
    "qwen3-tts-1.7b-base": {"recommended": "any", "optional": False, "description": {
        "en": "The speech model: speaks with your saved voices and clones recordings. Needed to speak.",
        "uk": "Модель мовлення: озвучує збереженими голосами і клонує записи. Потрібна для озвучки."}},
    "qwen3-tts-1.7b-voicedesign": {"recommended": "any", "optional": True, "description": {
        "en": "Creates new voices from a text description.",
        "uk": "Створює нові голоси з текстового опису."}},
    "kokoro-82m": {"recommended": None, "optional": True, "description": {
        "en": "Kokoro: very fast speech with 54 built-in voices in 9 languages (English, Spanish, French, Hindi, Italian, Portuguese, Japanese, Chinese). No cloning.",
        "uk": "Kokoro: дуже швидка озвучка, 54 вбудовані голоси, 9 мов (англійська, іспанська, французька, гінді, італійська, португальська, японська, китайська). Без клонування."}},
    "libs-kokoro": {"recommended": None, "optional": True, "description": {
        "en": "Libraries Kokoro needs (text-to-phoneme for every language). Downloaded with Kokoro. Includes espeak-ng (GPL-3.0), see THIRD_PARTY.txt.",
        "uk": "Бібліотеки для Kokoro (перетворення тексту на фонеми для всіх мов). Завантажуються разом із Kokoro. Містить espeak-ng (GPL-3.0), див. THIRD_PARTY.txt."}},
    "chatterbox-en": {"recommended": None, "optional": True, "description": {
        "en": "Chatterbox (English): clones a voice from a recording, with an emotion control. Output carries an inaudible Perth watermark (can be turned off).",
        "uk": "Chatterbox (англійська): клонує голос із запису, з регулятором емоційності. Вихід має нечутний водяний знак Perth (можна вимкнути)."}},
    "chatterbox-multilingual": {"recommended": None, "optional": True, "description": {
        "en": "Chatterbox in 22 more languages, Russian included (no Ukrainian). Clones a voice from a recording.",
        "uk": "Chatterbox ще 22 мовами, зокрема російською (української немає). Клонує голос із запису."}},
    "libs-chatterbox": {"recommended": None, "optional": True, "description": {
        "en": "Libraries Chatterbox needs. Downloaded with a Chatterbox model.",
        "uk": "Бібліотеки для Chatterbox. Завантажуються разом із моделлю Chatterbox."}},
    "deepfilternet3": {"recommended": "any", "optional": True, "description": {
        "en": "Noise removal for your recordings (Studio tab): fans, hum, room noise, keyboard. Tiny and fast, on the CPU.",
        "uk": "Шумозаглушення для ваших записів (вкладка «Студія»): вентилятор, гул, шум кімнати, клавіатура. Маленьке і швидке, на процесорі."}},
    "resemble-enhance": {"recommended": None, "optional": True, "description": {
        "en": "AI speech restoration (Studio tab, Resemble Enhance): rebuilds a home voice-over as studio speech; mouth noise, room and a muffled mic go away. 0.7 GB; about real time on a GPU, three times slower on a CPU.",
        "uk": "ШІ-реставрація мовлення (вкладка «Студія», Resemble Enhance): перебудовує домашній запис голосу в студійний; зникають звуки рота, кімната й глухість мікрофона. 0,7 ГБ; на відеокарті приблизно в реальному часі, на процесорі утричі повільніше."}},
    "libs-restore": {"recommended": None, "optional": True, "description": {
        "en": "Code the AI speech restoration needs. Downloaded with it.",
        "uk": "Код для ШІ-реставрації мовлення. Завантажується разом із нею."}},
    "libs-enhance": {"recommended": "any", "optional": True, "description": {
        "en": "Libraries the noise removal needs. Downloaded with it.",
        "uk": "Бібліотеки для шумозаглушення. Завантажуються разом із ним."}},
    "whisper-small": {"recommended": "any", "optional": True, "description": {
        "en": "Checks that each take says the right words and transcribes recordings for cloning.",
        "uk": "Перевіряє, що кожен дубль каже правильні слова, і розпізнає записи для клонування."}},
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True, help="packs.json written by tools/zip_pack.py")
    parser.add_argument("--base-url", action="append", default=[], help="whole-file host; repeat for mirrors")
    parser.add_argument("--parts", help="parts.json from tools/split_parts.py (for a host with a file limit)")
    parser.add_argument("--parts-base-url", help="where those parts are published (e.g. a GitHub release)")
    parser.add_argument("--packs", action="append", help="folder of local packs, for the unpacked sizes; repeatable "
                        "(default: <repo>/packs)")
    args = parser.parse_args()
    index = json.loads(Path(args.index).read_text(encoding="utf-8"))
    parts_table = json.loads(Path(args.parts).read_text(encoding="utf-8")) if args.parts else {}
    if not args.base_url and not parts_table:
        raise SystemExit("give --base-url and/or --parts with --parts-base-url")
    # a pack whose folder is gone (built elsewhere, uploaded, deleted) keeps the unpacked size it was published with
    previous = {}
    if (ROOT / "catalog.json").exists():
        previous = {p["id"]: p for p in json.loads((ROOT / "catalog.json").read_text(encoding="utf-8")).get("packs", [])}
    entries = []
    for pack_id in ORDER + sorted(set(index) - set(ORDER)):
        if pack_id not in index:
            continue
        item = index[pack_id]
        manifest_path = next((Path(folder) / pack_id / "pack.json" for folder in (args.packs or [str(ROOT / "packs")])
                              if (Path(folder) / pack_id / "pack.json").exists()), None)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path else {}
        entry = {
            "id": pack_id, "name": item["name"], "kind": item["kind"], "version": item["version"],
            "file": item["file"], "size_bytes": item["size_bytes"],
            "unpacked_bytes": (manifest.get("size_bytes") or previous.get(pack_id, {}).get("unpacked_bytes")
                               or item["size_bytes"]), "sha256": item["sha256"],
            "urls": [f"{base.rstrip('/')}/{item['file']}" for base in args.base_url],
            "license": manifest.get("license"), **INFO.get(pack_id, {"recommended": None, "optional": True,
                                                                    "description": {}})}
        if manifest.get("requires_libs"):
            entry["requires"] = [manifest["requires_libs"]]  # the app downloads these along with the model
        parts = parts_table.get(item["file"])
        if parts:
            if sum(p["size_bytes"] for p in parts) != item["size_bytes"]:
                raise SystemExit(f"{item['file']}: parts do not add up to the zip size")
            base = args.parts_base_url.rstrip("/")
            # each part: the parts host first; a whole-file mirror cannot serve a part, so none is listed
            entry["parts"] = [{"size_bytes": p["size_bytes"], "urls": [f"{base}/{p['name']}"]} for p in parts]
            if len(parts) == 1:  # a single part IS the whole file: keep both hosts as mirrors
                entry["parts"][0]["urls"] += entry["urls"]
        entries.append(entry)
    catalog = {"format": 1, "updated": time.strftime("%Y-%m-%d"), "packs": entries}
    (ROOT / "catalog.json").write_bytes((json.dumps(catalog, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"catalog.json: {len(entries)} packs")


if __name__ == "__main__":
    main()
