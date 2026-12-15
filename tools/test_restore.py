"""End-to-end check of the speech-restoration worker (Resemble Enhance) through the app's own client (studio.workers.Worker).

    runtimes\\app\\Scripts\\python.exe tools\\test_restore.py [--input <wav>]... [--out <folder>] [--packs <packs folder>]
        [--runtime cpu|rocm|cuda]... [--mode enhance|denoise]... [--warm]

For every runtime (default: the CPU runtime and every installed GPU runtime) a fresh worker restores every input in
every mode (default: denoise, then enhance; default input: library/voices/apc-faction-v1/reference.wav):

- start + info time, model load time, restore time, seconds per second of audio and x real time;
- the output: 48 kHz mono PCM_24, the same duration as the input (to 1 sample), its peak and RMS level next to the
  input's, and clipping;
- the worker's peak working set and, on a GPU, torch's peak allocated VRAM;
- --warm repeats each GPU restore once more in the same worker (the first call pays the GPU kernel warm-up).

Hang guard: a worker that sends nothing (no progress, no reply) for --stall seconds (GPU: 180, CPU: 600) is killed
and reported; after every runtime the worker must be gone within 5 s (it is killed otherwise, and an unkillable
process is reported). No GPU process is left running. ROCm: the worker keeps MIOpen off (protocol.setup_torch);
this test never sets any MIOPEN or HIP environment variable.

Outputs stay in --out (<input>_<runtime>_<mode>.wav); results.json has every number.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for stream in (sys.stdout, sys.stderr):
    stream.reconfigure(encoding="utf-8", errors="backslashreplace")

from studio.workers import Worker  # noqa: E402

RUNTIMES = {"cpu": ("runtime-torch-cpu", "cpu"), "rocm": ("runtime-torch-rocm", "cuda:0"),
            "cuda": ("runtime-torch-cuda", "cuda:0")}
RATE = 48000


def peak_working_set(pid: int) -> int:
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    handle = ctypes.windll.kernel32.OpenProcess(0x0410, False, pid)  # QUERY_INFORMATION | VM_READ
    counters = Counters()
    counters.cb = ctypes.sizeof(Counters)
    try:
        ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb)
    finally:
        ctypes.windll.kernel32.CloseHandle(handle)
    return int(counters.PeakWorkingSetSize)


def level_db(x: np.ndarray) -> tuple:
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0
    return round(float(20 * np.log10(max(peak, 1e-9))), 1), round(float(20 * np.log10(max(rms, 1e-9))), 1)


def alive(pid: int) -> bool:
    """Whether a process id still runs (tasklist, 5 s timeout)."""
    try:
        text = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True,
                              timeout=5).stdout
    except subprocess.TimeoutExpired:
        return True
    return str(pid) in text


class Stalled(RuntimeError):
    pass


def guarded(worker: Worker, command: str, args: dict | None, stall_s: float, log=print):
    """worker.call on a thread; kill the worker if it sends nothing for stall_s seconds (startup included)."""
    box: dict = {}
    last = [time.monotonic()]

    def progress(text):
        last[0] = time.monotonic()
        log(f"   .. {text}")
        box.setdefault("progress", []).append((round(time.monotonic() - started, 1), text))

    def target():
        try:
            box["result"] = worker.call(command, args, on_progress=progress, timeout=stall_s + 60)
        except BaseException as error:  # noqa: BLE001 - reported by the caller
            box["error"] = error

    started = time.monotonic()
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    while thread.is_alive():
        thread.join(1.0)
        if thread.is_alive() and time.monotonic() - last[0] > stall_s:
            process = worker._process
            log(f"   !! {command}: nothing for {stall_s:.0f} s - killing pid {process.pid if process else '?'}")
            if process is not None:
                process.kill()
            thread.join(10)
            raise Stalled(f"{command} stalled for {stall_s:.0f} s and was killed")
    if "error" in box:
        raise box["error"]
    return box["result"], round(time.monotonic() - started, 2), box.get("progress", [])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", help="audio file(s) to restore (default: a library voice)")
    parser.add_argument("--out", default=str(ROOT / "runtimes" / "bench" / "restore"))
    parser.add_argument("--packs", default=str(ROOT / "packs"))
    parser.add_argument("--runtime", action="append", choices=RUNTIMES)
    parser.add_argument("--mode", action="append", choices=["denoise", "enhance"])
    parser.add_argument("--warm", action="store_true", help="repeat each GPU restore once in the same worker")
    parser.add_argument("--stall", type=float, help="seconds without a message before a worker is killed "
                                                     "(default: GPU 180, CPU 600)")
    args = parser.parse_args()
    out, packs = Path(args.out), Path(args.packs)
    out.mkdir(parents=True, exist_ok=True)
    inputs = [Path(p) for p in (args.input or [ROOT / "library" / "voices" / "apc-faction-v1" / "reference.wav"])]
    runtimes = args.runtime or [r for r in RUNTIMES if (packs / RUNTIMES[r][0] / "python" / "python.exe").is_file()]
    modes = args.mode or ["denoise", "enhance"]
    results = {"inputs": [str(p) for p in inputs], "runs": [], "problems": []}

    for runtime in runtimes:
        folder, device = RUNTIMES[runtime]
        python = packs / folder / "python" / "python.exe"
        if not python.is_file():
            results["problems"].append(f"{runtime}: {python} not installed")
            continue
        spec = {"python": str(python), "worker": str(ROOT / "workers" / "restore_worker.py"),
                "args": ["--site", str(packs / "libs-restore" / "site"),
                         "--weights", str(packs / "resemble-enhance" / "weights"), "--device", device]}
        stall = args.stall or (180.0 if device != "cpu" else 600.0)
        print(f"== {runtime} ({device})", flush=True)
        worker = Worker(f"restore_test_{runtime}", spec)
        pid = None
        try:
            info, seconds, _ = guarded(worker, "info", None, stall)
            pid = worker._process.pid
            print(f"   start + info {seconds} s; torch {info['torch']}, device {info['device']}, pid {pid}", flush=True)
            base = {"runtime": runtime, "device": device, "torch": info["torch"], "start_info_s": seconds}
            for source in inputs:
                audio, rate = sf.read(str(source), dtype="float32", always_2d=True)
                mono = audio.mean(axis=1)
                for mode in modes:
                    for take in range(2 if (args.warm and device != "cpu") else 1):
                        suffix = "" if take == 0 else "_warm"
                        target = out / f"{source.stem}_{runtime}_{mode}{suffix}.wav"
                        reply, wall, progress = guarded(
                            worker, "restore", {"items": [{"in": str(source), "out": str(target)}],
                                                "params": {"mode": mode}}, stall)
                        item = reply["files"][0]
                        restored, out_rate = sf.read(str(target), dtype="float32")
                        meta = sf.info(str(target))
                        want = int(round(mono.size * RATE / rate))
                        load = next((float(t.split()[3]) for _, t in progress if t.startswith("model ready in")), None)
                        row = {**base, "input": source.name, "mode": mode, "take": "warm" if take else "first",
                               "audio_s": round(mono.size / rate, 3), "wall_s": wall, "load_s": load,
                               "restore_s": item["seconds"],
                               "s_per_audio_s": round(item["seconds"] / (mono.size / rate), 3),
                               "x_realtime": round((mono.size / rate) / item["seconds"], 2),
                               "out_rate": out_rate, "out_channels": meta.channels, "out_subtype": meta.subtype,
                               "out_samples": restored.size, "want_samples": want,
                               "in_peak_rms_db": level_db(mono), "out_peak_rms_db": level_db(restored),
                               "gpu_peak_mb": item.get("gpu_peak_mb"), "warning": item.get("warning"),
                               "peak_working_set_mb": round(peak_working_set(pid) / 2 ** 20), "out": str(target)}
                        if out_rate != RATE or meta.channels != 1 or meta.subtype != "PCM_24":
                            results["problems"].append(f"{runtime} {mode}: output {out_rate} Hz x{meta.channels} "
                                                       f"{meta.subtype}")
                        if abs(restored.size - want) > 1:
                            results["problems"].append(f"{runtime} {mode}: {restored.size} samples, want {want}")
                        results["runs"].append(row)
                        print(f"   {mode:8} {row['take']:5} {row['audio_s']:6.1f} s audio: {row['restore_s']:7.1f} s"
                              f" = {row['s_per_audio_s']:.3f} s/s ({row['x_realtime']}x RT), load {load} s, "
                              f"level in {row['in_peak_rms_db']} -> out {row['out_peak_rms_db']} dBFS (peak, RMS), "
                              f"VRAM {row['gpu_peak_mb']} MB, RAM peak {row['peak_working_set_mb']} MB", flush=True)
            try:
                guarded(worker, "restore", {"items": [{"in": str(out / "missing.wav"), "out": str(out / "x.wav")}]},
                        stall)
                results["problems"].append(f"{runtime}: a missing input did not fail")
            except Stalled:
                raise
            except Exception as error:  # noqa: BLE001
                print(f"   missing input refused: {error}")
            print("   unload:", guarded(worker, "unload", None, stall)[0])
        except Stalled as error:
            results["problems"].append(f"{runtime}: {error}")
        except Exception as error:  # noqa: BLE001
            results["problems"].append(f"{runtime}: {type(error).__name__}: {error}")
            print(f"   FAILED: {error}", flush=True)
        finally:
            process = worker._process
            pid = pid or (process.pid if process else None)
            worker.stop()  # quit, 5 s, then kill
            if pid and alive(pid):
                subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True, timeout=5)
                time.sleep(2)
                if alive(pid):
                    results["problems"].append(f"{runtime}: worker pid {pid} could not be killed")
            print(f"   worker pid {pid} {'STILL RUNNING' if pid and alive(pid) else 'exited'}", flush=True)

    (out / "results.json").write_bytes((json.dumps(results, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print(f"results: {out / 'results.json'}")
    if results["problems"]:
        print("PROBLEMS:\n  " + "\n  ".join(results["problems"]))
        sys.exit(1)
    print("ALL OK")


if __name__ == "__main__":
    main()
