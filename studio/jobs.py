"""One background queue: models are heavy, so jobs run one after another."""
from __future__ import annotations

import queue
import threading
import time
import traceback

from .library import new_id


class Cancelled(Exception):
    pass


class Job:
    def __init__(self, kind: str, title: str, fn):
        self.id = new_id("j")
        self.kind, self.title, self.fn = kind, title, fn
        self.state = "queued"
        self.progress = ""
        self.result = None
        self.error = None
        self.created = time.time()
        self.finished = None
        self._cancel = threading.Event()

    def report(self, text: str) -> None:
        self.progress = text

    def check(self) -> None:
        if self._cancel.is_set():
            raise Cancelled()

    def as_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "title": self.title, "state": self.state,
                "progress": self.progress, "result": self.result, "error": self.error}


class JobQueue:
    def __init__(self):
        self._queue: queue.Queue = queue.Queue()
        self._jobs: list[Job] = []
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, kind: str, title: str, fn) -> dict:
        job = Job(kind, title, fn)
        self._jobs.append(job)
        self._queue.put(job)
        return job.as_dict()

    def cancel(self, job_id: str) -> None:
        for job in self._jobs:
            if job.id == job_id and job.state in ("queued", "running"):
                job._cancel.set()
                if job.state == "queued":
                    job.state = "cancelled"

    def list(self) -> list:
        # keep finished jobs visible for a while, drop old ones
        horizon = time.time() - 1800
        self._jobs = [j for j in self._jobs if j.finished is None or j.finished > horizon]
        return [j.as_dict() for j in self._jobs]

    def get(self, job_id: str) -> dict | None:
        return next((j.as_dict() for j in self._jobs if j.id == job_id), None)

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            if job.state == "cancelled":
                job.finished = time.time()
                continue
            job.state = "running"
            try:
                job.result = job.fn(job)
                job.state = "done"
            except Cancelled:
                job.state = "cancelled"
            except Exception as error:
                job.state = "error"
                job.error = f"{type(error).__name__}: {error}"
                traceback.print_exc()
            job.finished = time.time()
