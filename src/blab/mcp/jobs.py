"""Cancellable jobs and status snapshots for MCP requests."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Event, Lock, Thread
from time import monotonic
from typing import Any
from uuid import uuid4


@dataclass
class Job:
    id: str
    kind: str
    cancelled: Event = field(default_factory=Event)
    lock: Lock = field(default_factory=Lock)
    state: str = "running"
    progress: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None
    worker: Thread | None = None

    def report(self, progress: dict[str, Any]) -> None:
        with self.lock:
            self.progress = dict(progress)

    def inspect(self) -> dict[str, Any]:
        with self.lock:
            state = self.state
            if state == "running" and self.cancelled.is_set():
                state = "cancelling"
            return {
                "job_id": self.id,
                "kind": self.kind,
                "state": state,
                "progress": self.progress,
                "result": self.result,
                "error": self.error,
            }

    def cancel(self):
        with self.lock:
            if self.state == "running":
                self.cancelled.set()


class Jobs:
    def __init__(self):
        self._jobs: dict[str, Job] = {}
        self._lock = Lock()
        self._closed = False

    def start(self, kind, work) -> dict[str, Any]:
        job = Job(uuid4().hex, kind)

        def run():
            try:
                result = work(job)
            except (Exception, KeyboardInterrupt) as error:
                with job.lock:
                    job.state = "cancelled" if job.cancelled.is_set() else "failed"

                    if job.state == "failed":
                        job.error = str(error)
            else:
                with job.lock:
                    job.result = result
                    job.state = "cancelled" if result.get("status") == "interrupted" else "completed"

        with self._lock:
            if self._closed:
                raise RuntimeError("MCP job service is closed.")

            self._jobs[job.id] = job
            job.worker = Thread(target=run, name=f"Boundary Lab {kind}", daemon=True)
            job.worker.start()
        return job.inspect()

    def get(self, job_id: str) -> Job:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise ValueError("Unknown job ID.")
        return job

    def close(self):
        with self._lock:
            self._closed = True
            jobs = tuple(self._jobs.values())

        for job in jobs:
            job.cancel()

        deadline = monotonic() + 1.0
        for job in jobs:
            job.worker.join(timeout=max(0, deadline - monotonic()))
