"""End-to-end test of the Chatterbox engine through the app's real worker client (studio.workers.Worker).

    runtimes\\app\\Scripts\\python.exe tools\\test_chatterbox.py [--runtimes torch-cpu torch-rocm] [--quick]

For each runtime (CPU, AMD GPU) it starts workers/chatterbox_worker.py with the libs-chatterbox overlay and
every installed Chatterbox model pack, then:
  - info;
  - clones two library voices (regular-faction-v1, scouts-faction-v1; read only) on two English lines at
    exaggeration 0.5 and 1.0 (the English model), and on one Russian line (the multilingual model);
  - one take with watermark=false, and checks that Perth finds its mark in the watermarked takes only;
  - asks for Ukrainian and expects a clear refusal (no Chatterbox model speaks it);
  - hears every take with Whisper (the whisper-small pack, if installed) and scores the words.
Takes go to runtimes/bench/chatterbox/<runtime>/; timings and real-time factors are printed and saved to
runtimes/bench/chatterbox/results-<runtimes>.json.
"""
from __future__ import annotations

import argparse
import difflib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from studio.workers import LOG_DIR, Worker, WorkerError  # noqa: E402

PACKS = ROOT / "packs"
SITE = PACKS / "libs-chatterbox" / "site"
OUT = ROOT / "runtimes" / "bench" / "chatterbox"
VOICES = {name: ROOT / "library" / "voices" / f"{name}-faction-v1" / "reference.wav" for name in ("regular", "scouts")}
ENGLISH = {"contact": "Contact on the ridge, two hundred meters. Suppressing fire, now!",
           "hold": "Hold this position until the convoy is through. Nobody falls back."}
RUSSIAN = {"ru-hold": "Держать позицию, пока колонна не пройдёт. Никто не отступает."}
CHINESE = {"zh-hold": "守住阵地，等车队通过。谁也不许后退。"}
RUNTIMES = {"torch-cpu": ("runtime-torch-cpu", "cpu"), "torch-rocm": ("runtime-torch-rocm", "cuda:0"),
            "torch-cuda": ("runtime-torch-cuda", "cuda:0")}
DETECT = r"""
import sys, json
sys.path.insert(0, sys.argv[1])
import librosa, perth
marker = perth.PerthImplicitWatermarker()
out = {}
for path in sys.argv[2:]:
    wav, rate = librosa.load(path, sr=None)
    out[path] = float(marker.get_watermark(wav, sample_rate=rate).mean())
print(json.dumps(out))
"""


def model_weights() -> list:
    found = []
    for manifest in sorted(PACKS.glob("chatterbox-*/pack.json")):
        pack = json.loads(manifest.read_text(encoding="utf-8"))
        if pack.get("engine") == "chatterbox" and pack.get("kind") == "model":
            found.append(str(manifest.parent / pack.get("weights", "weights")))
    return found


def run_runtime(family: str, quick: bool) -> dict:
    pack, device = RUNTIMES[family]
    python = PACKS / pack / "python" / "python.exe"
    weights = model_weights()
    args = ["--site", str(SITE), "--device", device]
    for folder in weights:
        args += ["--weights", folder]
    spec = {"python": str(python), "worker": str(ROOT / "workers" / "chatterbox_worker.py"), "args": args}
    print(f"\n=== {family}: {python.name} {' '.join(args)}", flush=True)
    worker = Worker(f"chatterbox-test@{family}", spec)
    events = []

    def progress(text):
        events.append((round(time.monotonic() - started, 1), text))
        print(f"   [{events[-1][0]:6.1f} s] {text}", flush=True)

    report = {"family": family, "device": device, "takes": []}
    log = LOG_DIR / f"{worker.name.replace('@', '_')}.log"
    log_start = log.stat().st_size if log.exists() else 0
    try:
        started = time.monotonic()
        report["info"] = info = worker.call("info", on_progress=progress)
        report["start_seconds"] = round(time.monotonic() - started, 1)
        print(f"   info: chatterbox {info['chatterbox']} torch {info['torch']} transformers {info['transformers']} "
              f"device {info['device']} gpu {info['gpu']} threads {info['threads']}")
        print(f"   models: {[(m['id'], len(m['languages'])) for m in info['models']]}")
        has_multi = any(m["variant"] == "multilingual" for m in info["models"])
        folder = OUT / family
        folder.mkdir(parents=True, exist_ok=True)

        batches = []
        for exaggeration in ((0.5,) if quick else (0.5, 1.0)):
            items = [{"text": text, "out": str(folder / f"en-{line}-{voice}-x{exaggeration}.wav"),
                      "ref_audio": str(ref), "ref_text": "", "language": "en"}
                     for voice, ref in VOICES.items() for line, text in ENGLISH.items()]
            batches.append((f"english x{exaggeration}", items, {"exaggeration": exaggeration}))
        if has_multi:
            items = [{"text": text, "out": str(folder / f"{line}-{voice}.wav"), "ref_audio": str(ref),
                      "ref_text": "", "language": "ru"} for voice, ref in VOICES.items() for line, text in RUSSIAN.items()]
            batches.append(("russian", items, {}))
            batches.append(("chinese", [{"text": CHINESE["zh-hold"], "language": "zh", "ref_audio": str(VOICES["regular"]),
                                         "out": str(folder / "zh-hold-regular.wav")}], {}))
        batches.append(("cfg 0", [{"text": ENGLISH["hold"], "language": "en", "ref_audio": str(VOICES["scouts"]),
                                   "out": str(folder / "en-hold-scouts-cfg0.wav")}], {"cfg_weight": 0.0}))
        batches.append(("no watermark", [{"text": ENGLISH["contact"], "language": "en", "ref_audio": str(VOICES["regular"]),
                                          "out": str(folder / "en-contact-regular-nowatermark.wav")}],
                        {"watermark": False}))
        for label, items, params in batches:
            started = time.monotonic()
            events.clear()
            result = worker.call("clone", {"items": items, "seed": 0, "params": params}, on_progress=progress)
            wall = round(time.monotonic() - started, 2)
            ready = next((float(t.split()[3]) for _, t in events if t.startswith("model ready in")), None)
            for item, take in zip(items, result["takes"]):
                take.update(batch=label, text=item["text"], voice=Path(item["ref_audio"]).parent.name,
                            params=params, load_seconds=ready)
                report["takes"].append(take)
                print(f"   {label:14} {take['voice']:20} {take['duration']:5.2f} s audio  {take['seconds']:6.2f} s  "
                      f"RTF {take['rtf']:.2f}  {Path(take['path']).name}", flush=True)
            print(f"   {label}: {len(items)} take(s) in {wall} s wall" + (f" (model load {ready:.0f} s)" if ready else ""))

        try:
            worker.call("clone", {"items": [{"text": "Тримати позицію.", "language": "uk",
                                             "ref_audio": str(VOICES["regular"]), "out": str(folder / "uk.wav")}]})
            report["ukrainian"] = "UNEXPECTED: accepted"
        except WorkerError as error:
            report["ukrainian"] = f"refused: {error}"
        print(f"   ukrainian: {report['ukrainian']}")
        report["unload"] = worker.call("unload")
    finally:
        worker.stop()
    with open(log, "rb") as handle:
        handle.seek(log_start)
        report["blocked_network"] = [line for line in handle.read().decode("utf-8", "replace").splitlines()
                                     if "blocked a connection" in line]
    print(f"   network attempts blocked: {len(report['blocked_network'])} (worker log {log})")
    return report


def watermark_scores(paths: list) -> dict:
    python = PACKS / "runtime-torch-cpu" / "python" / "python.exe"
    if not python.exists():
        python = PACKS / "runtime-torch-rocm" / "python" / "python.exe"
    output = subprocess.run([str(python), "-I", "-X", "utf8", "-c", DETECT, str(SITE), *paths], check=True,
                            capture_output=True, text=True, encoding="utf-8").stdout
    return json.loads(output.strip().splitlines()[-1])


def word_scores(takes: list) -> None:
    whisper = PACKS / "whisper-small"
    python = PACKS / "runtime-torch-cpu" / "python" / "python.exe"
    if not (whisper / "weights").is_dir() or not python.exists():
        print("whisper-small or the CPU runtime is not installed: no word check")
        return
    asr = Worker("chatterbox-test-asr", {"python": str(python), "worker": str(ROOT / "workers" / "asr_worker.py"),
                                         "args": ["--model-dir", str(whisper / "weights"), "--device", "cpu"]})
    try:
        for take in takes:
            language = {"ru": "Russian", "zh": "Chinese"}.get(take["language"], "English")
            take["asr"] = asr.call("check", {"path": take["path"], "text": take["text"], "language": language})
            if take["language"] == "zh":  # the ASR score is per word; unspaced Chinese is one "word": use characters
                hanzi = lambda text: [c for c in text if "一" <= c <= "鿿"]
                take["asr"]["score"] = round(difflib.SequenceMatcher(None, hanzi(take["text"]),
                                                                     hanzi(take["asr"]["heard"])).ratio(), 3)
    finally:
        asr.stop()


def main() -> None:
    # PYTHONIOENCODING unset: a Windows console is cp1252, and the Russian lines must still print
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtimes", nargs="+", default=list(RUNTIMES), choices=list(RUNTIMES))
    parser.add_argument("--quick", action="store_true", help="one exaggeration value only")
    args = parser.parse_args()
    if not SITE.is_dir():
        sys.exit(f"missing {SITE}: build it with tools/build_chatterbox_packs.py libs")
    if not model_weights():
        sys.exit("no Chatterbox model pack in packs/")
    reports = [run_runtime(family, args.quick) for family in args.runtimes
               if (PACKS / RUNTIMES[family][0] / "python" / "python.exe").exists()]
    takes = [take for report in reports for take in report["takes"]]
    marks = watermark_scores([t["path"] for t in takes])
    for take in takes:
        take["perth"] = round(marks[take["path"]], 3)
    word_scores(takes)

    print("\n| runtime | batch | voice | audio s | gen s | RTF | Perth | words | heard |")
    print("|---|---|---|---|---|---|---|---|---|")
    for report in reports:
        for t in report["takes"]:
            heard = t.get("asr", {})
            print(f"| {report['family']} | {t['batch']} | {t['voice']} | {t['duration']:.2f} | {t['seconds']:.2f} | "
                  f"{t['rtf']:.2f} | {t['perth']:.2f} | {heard.get('score', '-')} | {heard.get('heard', '')} |")
    print("\nper runtime (all takes): ")
    for report in reports:
        audio = sum(t["duration"] for t in report["takes"])
        spent = sum(t["seconds"] for t in report["takes"])
        loads = sorted({t["load_seconds"] for t in report["takes"] if t.get("load_seconds")})
        print(f"  {report['family']:10} {len(report['takes'])} takes, {audio:.1f} s audio in {spent:.1f} s "
              f"-> RTF {spent / audio:.2f}; worker start {report['start_seconds']} s; model loads {loads} s")
    problems = []
    for take in takes:
        if take["watermark"] and take["perth"] < 0.5:
            problems.append(f"{take['path']}: watermark expected, Perth score {take['perth']}")
        if not take["watermark"] and take["perth"] > 0.5:
            problems.append(f"{take['path']}: no watermark expected, Perth score {take['perth']}")
        if take.get("asr") and take["asr"]["score"] < 0.6:
            problems.append(f"{take['path']}: Whisper heard {take['asr']['heard']!r} (score {take['asr']['score']})")
    for report in reports:
        if report["blocked_network"]:
            problems.append(f"{report['family']}: the worker tried the network: {report['blocked_network'][:3]}")
        if not report["ukrainian"].startswith("refused"):
            problems.append(f"{report['family']}: Ukrainian was not refused")
    OUT.mkdir(parents=True, exist_ok=True)
    results = OUT / f"results-{'+'.join(args.runtimes)}.json"
    results.write_bytes(json.dumps({"reports": reports, "problems": problems}, ensure_ascii=False,
                                                  indent=2).encode("utf-8"))
    print("\nPROBLEMS:\n  " + "\n  ".join(problems) if problems else "\nALL CHECKS PASSED")
    print(f"results: {results}")


if __name__ == "__main__":
    main()
