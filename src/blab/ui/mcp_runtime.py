"""Qt main-thread bridge and desktop listener lifecycle."""

from __future__ import annotations

from concurrent.futures import Future
from threading import Lock

from PySide6.QtCore import QObject, Signal, Slot

from blab.mcp.settings import McpSettings, load_settings, save_settings


class McpRuntime(QObject):
    requested = Signal(object, str, dict)

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.listener = None
        self._pending = set()
        self._lock = Lock()
        self._accepting = False
        self._error = None
        self.desktop_jobs = {}
        self.requested.connect(self._dispatch)
        window.solve_workflow.provider_preparation_failed.connect(self._solve_preparation_failed)
        window.solve_workflow.provider_preparation_cancelled.connect(self._solve_preparation_cancelled)
        window.solve_workflow.provider_solve_finished.connect(self._solve_finished)
        try:
            self.settings = load_settings()
            self._start()
        except (OSError, ValueError, TypeError) as error:
            self.settings = McpSettings()
            self._error = str(error)

    def status(self):
        if self._error:
            return self._error
        if self.listener is None:
            return "Off"
        if self.listener.listening:
            return "Listening"
        return "Starting" if self.listener.active else "Listener stopped"

    def apply(self, settings):
        changed = settings != self.settings
        if not changed and self.listener is not None and self.listener.active:
            return

        if not changed and not (settings.enabled and settings.http):
            return

        if settings.enabled and settings.http and not settings.token:
            settings = settings.with_new_token()

        save_settings(settings)
        current = self.settings
        self.settings = settings
        if (
            self.listener
            and self.listener.active
            and (current.port, current.token, current.enabled, current.http)
            == (
                settings.port,
                settings.token,
                settings.enabled,
                settings.http,
            )
        ):
            return

        self.close()
        self._error = None
        self._start()

    def _start(self):
        if not (self.settings.enabled and self.settings.http):
            return

        try:
            from blab.mcp.server import HttpListener

            if not self.settings.token:
                self.settings = self.settings.with_new_token()
                save_settings(self.settings)

            self.listener = HttpListener(self.settings, self.call, stdio_enabled=lambda: self.settings.stdio)
        except ImportError as error:
            self._error = (
                f"Could not start HTTP on port {self.settings.port}. "
                f"Install Boundary Lab’s dependencies in the Python environment used to launch it. {error}"
            )
            return
        except (OSError, ValueError) as error:
            self._error = f"Could not start HTTP on port {self.settings.port}. {error}"
            return

        with self._lock:
            self._accepting = True

    def call(self, action, arguments):
        future = Future()
        with self._lock:
            if not self._accepting:
                raise ValueError("Desktop MCP connection is closed.")

            self._pending.add(future)
            self.requested.emit(future, action, arguments)
        try:
            return future.result()
        finally:
            with self._lock:
                self._pending.discard(future)

    @Slot(object, str, dict)
    def _dispatch(self, future, action, arguments):
        if future.done():
            return

        from blab.ui.mcp_actions import dispatch

        try:
            result = dispatch(self.window, action, arguments)
        except Exception as error:
            if not future.done():
                future.set_exception(error)
        else:
            if not future.done():
                future.set_result(result)

    def _solve_preparation_failed(self, job_id, error):
        job = self.desktop_jobs.get(job_id)

        if job is not None and job["state"] != "cancelled":
            job.update(state="failed", error=error, error_code="solve_preparation_failed")
            job["progress"].update(phase="failed", stage="failed", message=error)

    def _solve_preparation_cancelled(self, job_id: str) -> None:
        job = self.desktop_jobs.get(job_id)

        if job is not None:
            job["state"] = "cancelled"
            job["progress"].update(phase="cancelled", stage="cancelled", message="Solve preparation cancelled")

    def _solve_finished(self, job_id, completion, result):
        job = self.desktop_jobs.get(job_id)
        if job is not None:
            controller = self.window.solve_controller
            job.update(
                state=completion.phase.value,
                solved_count=completion.solved_count,
                frequency_count=completion.expected_count,
                result_id=result.run_id if result else None,
                progress=controller.progress_snapshot() | {"elapsed_s": completion.elapsed_s, "eta_s": None},
            )

            if completion.phase.value == "failed":
                job.update(error=controller.last_error, error_code="solve_failed")

    def close(self):
        with self._lock:
            self._accepting = False
            for pending in self._pending:
                if not pending.done():
                    pending.set_exception(ValueError("Desktop MCP connection is closed."))

        if self.listener is not None:
            self.listener.close()
            self.listener = None
