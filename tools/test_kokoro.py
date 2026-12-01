"""End-to-end check of the Kokoro worker through the app's own client (studio.workers.Worker).

    runtimes\\app\\Scripts\\python.exe tools\\test_kokoro.py [--runtime cpu|rocm ...] [--out <folder>]

For every runtime pack (CPU and ROCm by default) it starts workers/kokoro_worker.py with the libs-kokoro
overlay and the kokoro-82m weights, calls `info`, then `speak` for three English voices, a long English
text (several pieces), French and Spanish with accented text, Mandarin and Japanese, a Ukrainian line
(Kokoro has no Cyrillic language: the expected answer is a clear error), a fixed-seed repeat, and
`unload`. Network access is made impossible for the worker (HF_HUB_OFFLINE=1 and a dead proxy), so a
lookup or a download at first use fails the test. Prints timings and the real-time factor (RTF =
generation seconds / audio seconds; < 1 is faster than real time). The wavs stay in --out to listen to.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for stream in (sys.stdout, sys.stderr):  # print Cyrillic / CJK whatever the console code page
    stream.reconfigure(encoding="utf-8", errors="backslashreplace")

from studio.workers import Worker, WorkerError  # noqa: E402

PACKS = ROOT / "packs"
RUNTIMES = {"cpu": ("runtime-torch-cpu", "cpu"), "rocm": ("runtime-torch-rocm", "cuda:0"), "cuda": ("runtime-torch-cuda", "cuda:0")}
LINE = "The relay tower went quiet an hour ago, so we are moving up the ridge before the storm hits."
LONG = (
    "Command, this is Outpost Seven. We have reached the northern ridge and the relay tower is in sight. "
    "The wind picked up about twenty minutes ago, and visibility is down to a few hundred metres. "
    "Two of the supply crates were damaged during the drop, but the generator and the medical kit are intact. "
    "We will set up a perimeter around the tower, check the antenna array and report back within the hour. "
    "If we lose contact, assume we have taken shelter in the old maintenance bunker on the eastern slope. "
    "Requesting a weather update and confirmation of the extraction window for tomorrow morning. Outpost Seven, out."
)
CASES = [  # name, voice, language, text
    ("en_af_heart", "af_heart", "en-us", LINE),
    ("en_am_michael", "am_michael", "en-us", LINE),
    ("en_bf_emma", "bf_emma", "en-gb", LINE),
    ("en_long_af_bella", "af_bella", "en-us", LONG),
    ("fr_ff_siwis", "ff_siwis", "fr-fr",
     "Ça y est : l'été dernier, nous sommes allés à la forêt près du château, où l'élève a déjà oublié sa clé."),
    ("fr_long_ff_siwis", "ff_siwis", "fr-fr",
     "Bonjour à tous. Nous sommes arrivés au poste avancé juste avant la tempête, et le vent souffle déjà très fort. "
     "Les caisses de ravitaillement ont été déposées près de la tour de communication, mais deux d'entre elles sont "
     "abîmées. Le générateur fonctionne encore, heureusement, et l'équipe médicale a vérifié chaque soldat. "
     "Demain matin, si le ciel se dégage, nous reprendrons la route vers le nord, à travers la vallée gelée. "
     "En attendant, restez à l'écoute : nous enverrons un nouveau rapport dès que la liaison sera rétablie."),
    ("es_em_alex", "em_alex", "es", "¿Dónde está la estación? Mañana será un día fantástico, señor Muñoz."),
    ("zh_zf_xiaoxiao", "zf_xiaoxiao", "zh", "今天天气很好，我们一起去公园散步吧。"),
    ("ja_jf_alpha", "jf_alpha", "ja", "こんにちは。今日はとてもいい天気ですね。"),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", action="append", choices=RUNTIMES)
    parser.add_argument("--out", default=str(ROOT / "runtimes" / "bench" / "kokoro"))
    args = parser.parse_args()
    out = Path(args.out)
    # the worker inherits this environment (studio.workers adds only the UTF-8 switches)
    os.environ.pop("PYTHONIOENCODING", None)
    os.environ.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HTTP_PROXY": "http://127.0.0.1:9",
                       "HTTPS_PROXY": "http://127.0.0.1:9", "ALL_PROXY": "http://127.0.0.1:9", "NO_PROXY": ""})
    summary = {}
    failures = []
    for kind in args.runtime or list(RUNTIMES):
        runtime, device = RUNTIMES[kind]
        spec = {"python": str(PACKS / runtime / "python" / "python.exe"),
                "worker": str(ROOT / "workers" / "kokoro_worker.py"),
                "args": ["--site", str(PACKS / "libs-kokoro" / "site"), "--weights",
                         str(PACKS / "kokoro-82m" / "weights"), "--device", device]}
        print(f"\n=== {kind}: {spec['python']} {spec['worker']} {' '.join(spec['args'])}", flush=True)
        worker = Worker(f"kokoro_test_{kind}", spec)
        folder = out / kind
        rows = []
        try:
            start = time.monotonic()
            info = worker.call("info")
            started = time.monotonic() - start
            print(f"start + info: {started:.1f} s; torch {info['torch']}, device {info['device']}, "
                  f"gpu {info['gpu']}, {len(info['voices'])} voices")
            print("languages:", ", ".join(f"{l['code']}({l['kokoro']}{'' if l['available'] else ' MISSING'})"
                                          for l in info["languages"]))
            print("voices[:3]:", json.dumps(info["voices"][:3], ensure_ascii=False))
            start = time.monotonic()
            warm = worker.call("speak", {"items": [{"text": "Warming up.", "voice": "af_heart",
                                                    "out": str(folder / "warmup.wav")}]},
                               on_progress=lambda text: print("   ..", text, flush=True))
            print(f"first speak (model + English front end load + first run): {time.monotonic() - start:.1f} s")
            for name, voice, language, text in CASES:
                start = time.monotonic()
                result = worker.call("speak", {"items": [{"text": text, "voice": voice, "language": language,
                                                          "out": str(folder / f"{name}.wav")}], "seed": 1})
                wall = time.monotonic() - start
                take = result["takes"][0]
                rows.append((name, take["duration"], take["seconds"], wall, take["pieces"], take.get("warning")))
                print(f"  {name:18} {take['duration']:6.2f} s audio  {take['seconds']:6.2f} s gen  "
                      f"RTF {take['seconds'] / take['duration']:.3f}  wall {wall:5.2f} s  pieces {take['pieces']}"
                      + (f"  WARNING {take['warning']}" if take.get("warning") else ""), flush=True)
            # a batch of 3 English items in one call, and the fixed-seed repeat of the first one
            batch = [{"text": LINE, "voice": v, "out": str(folder / f"batch_{v}.wav")}
                     for v in ("af_heart", "am_michael", "af_heart")]
            start = time.monotonic()
            result = worker.call("speak", {"items": batch, "seed": 1, "params": {"speed": 1.1}})
            print(f"  batch of 3 at speed 1.1: {time.monotonic() - start:.2f} s wall")
            import soundfile as sf
            first, _ = sf.read(folder / "batch_af_heart.wav")
            again, _ = sf.read(folder / "en_af_heart.wav")
            print(f"  speed 1.1 vs 1.0 duration: {len(first) / 24000:.2f} s vs {len(again) / 24000:.2f} s")
            repeat = worker.call("speak", {"items": [{"text": LINE, "voice": "af_heart", "language": "en-us",
                                                      "out": str(folder / "repeat_af_heart.wav")}], "seed": 1})
            a, _ = sf.read(folder / "en_af_heart.wav")
            b, _ = sf.read(repeat["takes"][0]["path"])
            same = len(a) == len(b) and float(abs(a - b).max()) < 1e-4
            print(f"  same seed, same take: {same} (max diff {float(abs(a - b).max()) if len(a) == len(b) else 'len'})")
            try:
                worker.call("speak", {"items": [{"text": "Добрий день, як справи?", "voice": "af_heart",
                                                 "language": "uk", "out": str(folder / "uk.wav")}]})
                print("  Ukrainian: generated (unexpected)")
            except WorkerError as error:
                print(f"  Ukrainian: refused as expected: {error}")
            print("  unload:", worker.call("unload"))
        except Exception as error:  # report and go on with the next runtime
            failures.append(f"{kind}: {type(error).__name__}: {error}")
            print("FAILED:", failures[-1], flush=True)
        finally:
            worker.stop()
        summary[kind] = rows
    print("\n| runtime | case | audio s | gen s | RTF |")
    print("|---|---|---|---|---|")
    for kind, rows in summary.items():
        for name, duration, seconds, wall, pieces, warning in rows:
            print(f"| {kind} | {name} | {duration:.2f} | {seconds:.2f} | {seconds / duration:.3f} |")
    print(f"\nwavs in {out}")
    if failures:
        print("FAILURES:\n  " + "\n  ".join(failures))
        sys.exit(1)


if __name__ == "__main__":
    main()
