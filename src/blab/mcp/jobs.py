"""Cancellable jobs and status snapshots for MCP requests."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import Event, Lock, Thread
from time import monotonic
from typing import Any
from uuid import uuid4

from blab.solve_eta import solver_status_warning


def solve_error(code: str, message: str) -> ValueError:
    # MCP transports include the exception text in tool errors.
    return ValueError(f"{code}: {message}")


def merge_solve_progress(previous, event):
    fields = {
        key: previous[key]
        for key in (
            "backend_id",
            "elapsed_s",
            "eta_s",
            "freq_hz",
            "frequency_count",
            "mesh_warnings",
            "output",
            "solved_count",
            "warning",
        )
        if key in previous
    }
    warning = solver_status_warning(event.get("message", ""))

    if warning:
        fields["warning"] = warning
    return fields | event


@dataclass
class Job:
    id: str
    kind: str
    context: dict[str, Any] = field(default_factory=dict)
    cancelled: Event = field(default_factory=Event)
    lock: Lock = field(default_factory=Lock)
    state: str = "running"
    progress: dict[str, Any] = field(default_factory=dict)
    result: dict[str, Any] | None = None
    error: str | None = None
    worker: Thread | None = None

    def report(self, progress: dict[str, Any]) -> None:
        with self.lock:
            self.progress = merge_solve_progress(self.progress, progress) if self.kind == "solve" else dict(progress)

    def inspect(self) -> dict[str, Any]:
        with self.lock:
            state = self.state
            if state == "running" and self.cancelled.is_set():
                state = "cancelling"
            return {
                **self.context,
                "job_id": self.id,
                "kind": self.kind,
                "state": state,
                "progress": self.progress.copy(),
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

    def start(self, kind, work, *, context=None) -> dict[str, Any]:
        job = Job(uuid4().hex, kind, context or {})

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
                    status = result.get("status")
                    job.state = {"interrupted": "cancelled", "failed": "failed"}.get(status, "completed")
                    job.error = result.get("error") if job.state == "failed" else None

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
            raise solve_error("unknown_job", "Unknown job ID.")
        return job

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = tuple(reversed(self._jobs.values()))
        return [job.inspect() for job in jobs]

    def close(self):
        with self._lock:
            self._closed = True
            jobs = tuple(self._jobs.values())

        for job in jobs:
            job.cancel()

        deadline = monotonic() + 1.0
        for job in jobs:
            job.worker.join(timeout=max(0, deadline - monotonic()))
