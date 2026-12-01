"""Line-delimited JSON protocol shared by every model worker.

A worker is a separate process started with its model's own Python runtime, so
models with conflicting dependencies (Qwen, Kokoro, Chatterbox, a GPU torch, a
CPU torch) never share one environment. The app writes one request per line to
stdin; the worker answers on its ORIGINAL stdout:

    request   {"id": 7, "cmd": "clone", "args": {...}}
    progress  {"id": 7, "progress": "take 2/4"}
    reply     {"id": 7, "ok": true, "result": {...}}
    failure   {"id": 7, "ok": false, "error": "...", "trace": "..."}

Libraries print freely, so sys.stdout is pointed at stderr before any model
import and only this module writes to the real stdout.
"""
from __future__ import annotations

import json
import os
import sys
import traceback

# Every stream is UTF-8 whatever the Windows code page. A worker started from the desktop shortcut
# inherits no PYTHONIOENCODING, so stdin was decoded as cp1252: Cyrillic text reached the model as
# mojibake or raised UnicodeDecodeError / UnicodeEncodeError (2026-12-01).
_REAL_STDOUT = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8", buffering=1)
sys.stdin.reconfigure(encoding="utf-8", errors="strict")
sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
sys.stdout = sys.stderr


def _send(message: dict) -> None:
    _REAL_STDOUT.write(json.dumps(message, ensure_ascii=False) + "\n")
    _REAL_STDOUT.flush()


def fail_startup(message: str) -> None:
    """Refuse to start with a reason the app shows (in place of the ready line), then exit."""
    _send({"id": 0, "ok": False, "error": message})
    sys.exit(1)


def setup_torch(torch, device: str, threads: int) -> None:
    """Threads on the CPU; on a GPU, check it is really there and pick the convolution backend.

    ROCm and CUDA builds of torch both call the GPU "cuda" (torch.version.hip tells them apart).
    ROCm: MIOpen's solver search costs seconds for every new tensor shape, and every take is a new length,
    so cuDNN (= MIOpen there) is switched off (docs/gpu.md). CUDA: cuDNN is the fast path and stays on.
    """
    if device == "cpu":
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        return
    if not torch.cuda.is_available():
        if torch.version.hip:
            fail_startup(f"torch {torch.__version__} sees no AMD GPU: this runtime needs a Radeon RX 9000 and "
                         "Adrenalin 26.2.2 or newer. Use the CPU runtime on other PCs.")
        fail_startup(f"torch {torch.__version__} sees no NVIDIA GPU: this runtime needs a GeForce GTX 16 / RTX 20 "
                     "or newer and NVIDIA driver 570 or newer. Use the CPU runtime on other PCs.")
    if torch.version.hip:
        torch.backends.cudnn.enabled = False


class Context:
    def __init__(self, request_id):
        self.request_id = request_id

    def progress(self, text: str) -> None:
        _send({"id": self.request_id, "progress": text})


def serve(handlers: dict) -> None:
    """Answer requests until stdin closes or a 'quit' arrives."""
    _send({"id": 0, "ok": True, "result": {"ready": True, "pid": os.getpid()}})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError as error:
            _send({"id": -1, "ok": False, "error": f"bad request: {error}"})
            continue
        request_id = request.get("id")
        command = request.get("cmd")
        if command == "quit":
            _send({"id": request_id, "ok": True, "result": {"bye": True}})
            return
        handler = handlers.get(command)
        if handler is None:
            _send({"id": request_id, "ok": False, "error": f"unknown command {command!r}"})
            continue
        try:
            result = handler(Context(request_id), **(request.get("args") or {}))
            _send({"id": request_id, "ok": True, "result": result})
        except Exception as error:  # a worker must survive one bad request
            _send({"id": request_id, "ok": False, "error": f"{type(error).__name__}: {error}",
                   "trace": traceback.format_exc()})
