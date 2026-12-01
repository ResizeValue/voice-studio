"""Client side of workers/protocol.py: start a worker process and call it."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

from .settings import LOGS, RESOURCES

LOG_DIR = LOGS


class WorkerError(RuntimeError):
    pass


class Worker:
    def __init__(self, name: str, spec: dict):
        self.name = name
        self.spec = spec
        self._process = None
        self._lock = threading.Lock()
        self._next_id = 1
        self._pending: dict[int, queue.Queue] = {}

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def _start(self) -> None:
        python = Path(self.spec["python"])
        if not python.exists():
            raise WorkerError(f"runtime Python not found: {python}")
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log = open(LOG_DIR / f"{self.name.replace('@', '_')}.log", "a", encoding="utf-8")
        # -I: isolated - the runtime must not pick up a user site-packages or PYTHONPATH. -I also ignores
        # PYTHONUTF8 / PYTHONIOENCODING, so UTF-8 mode is switched on with -X utf8 (see workers/protocol.py)
        command = [str(python), "-I", "-X", "utf8", "-u", self.spec["worker"],
                   *map(str, self.spec.get("args", []))]
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        # UTF-8 everywhere in the child, not the Windows code page (see workers/protocol.py)
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
        self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                         text=True, encoding="utf-8", bufsize=1, cwd=str(RESOURCES),
                                         creationflags=flags, env=env)
        ready: queue.Queue = queue.Queue()
        self._pending = {0: ready}
        threading.Thread(target=self._read, args=(self._process,), daemon=True).start()
        message = ready.get(timeout=600)
        if not message.get("ok"):
            raise WorkerError(f"{self.name} failed to start: {message.get('error')} (see logs/{self.name}.log)")

    def _read(self, process) -> None:
        for line in process.stdout:
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            target = self._pending.get(message.get("id"))
            if target is not None:
                target.put(message)
        for target in list(self._pending.values()):
            target.put({"ok": False, "error": f"{self.name} worker exited (see logs/{self.name}.log)"})

    def call(self, command: str, args: dict | None = None, on_progress=None, timeout: float = 3600):
        with self._lock:  # one request at a time per worker; the job queue serializes anyway
            if not self.running:
                self._start()
            request_id = self._next_id
            self._next_id += 1
            replies: queue.Queue = queue.Queue()
            self._pending[request_id] = replies
            try:
                self._process.stdin.write(json.dumps({"id": request_id, "cmd": command, "args": args or {}},
                                                     ensure_ascii=False) + "\n")
                self._process.stdin.flush()
                while True:
                    message = replies.get(timeout=timeout)
                    if "progress" in message:
                        if on_progress:
                            on_progress(message["progress"])
                        continue
                    if message.get("ok"):
                        return message.get("result")
                    if message.get("trace"):
                        print(f"[{self.name}] {command} failed:\n{message['trace']}", file=sys.stderr, flush=True)
                    raise WorkerError(message.get("error", "unknown worker error"))
            finally:
                self._pending.pop(request_id, None)

    def stop(self) -> None:
        if self._process is None:
            return
        try:
            if self.running:
                self._process.stdin.write(json.dumps({"id": -2, "cmd": "quit"}) + "\n")
                self._process.stdin.flush()
                self._process.wait(timeout=5)
        except Exception:
            pass
        if self.running:
            self._process.kill()
        self._process = None


class WorkerPool:
    """Workers by engine id; the specs come from the installed packs (studio/packs.py engines())."""

    def __init__(self, engines: dict):
        self.engines = engines
        self._workers: dict[str, Worker] = {}

    def reset(self, engines: dict) -> None:
        self.stop_all()
        self._workers.clear()
        self.engines = engines

    def get(self, name: str) -> Worker:
        if name not in self._workers:
            spec = self.engines.get(name)
            if spec is None:
                raise WorkerError("speech check needs the Whisper model pack" if name == "asr"
                                  else f"engine {name!r} is not installed")
            self._workers[name] = Worker(name, spec)
        return self._workers[name]

    def release_others(self, keep: str) -> None:
        """Model memory is the scarce thing: keep only the runtime in use alive (ASR is small)."""
        for name, worker in self._workers.items():
            if name not in (keep, "asr"):
                worker.stop()

    def stop_all(self) -> None:
        for worker in self._workers.values():
            worker.stop()
