"""Transport-independent MCP operations for projects, runs, and the desktop."""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
from threading import Lock
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, StrictBool

from blab.headless import (
    headless_project_from_payload,
    headless_solve_spec_from_payload,
    prepare_headless_solve,
    resolve_headless_backend,
    run_headless_solve,
    validation_summary,
)
from blab.mcp.jobs import Jobs, merge_solve_progress, solve_error
from blab.mcp.projects import Projects
from blab.paths import working_runs_root
from blab.solve_results.artifact import ResultRun
from blab.solve_results.catalog import CATALOG_METRICS
from blab.solve_results.queries import json_values, plane_result, query_sample, report_result

Json = dict[str, Any]


class DesktopActionArguments(BaseModel):
    """Arguments shared by desktop actions. Other fields depend on the action."""

    model_config = ConfigDict(extra="allow")

    discard: StrictBool = False
    discard_results: StrictBool = False
    overwrite: StrictBool = False


class SolveBatchItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    expected_revision: str
    project_output: str


def _frequencies(run, requested):
    frequencies = requested or list(run.completed)
    if not frequencies:
        raise ValueError("Run has no committed frequencies.")
    return frequencies


def _result_output(payload, output_path):
    if output_path is None:
        return payload if isinstance(payload, dict) else {"svg": payload}

    path = Path(output_path).resolve()
    if isinstance(payload, bytes):
        with path.open("xb") as stream:
            stream.write(payload)
        return {"artifact": str(path), "format": "png"}

    data = payload if isinstance(payload, str) else json.dumps(payload, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(data)
    return {"artifact": str(path), "format": "svg" if isinstance(payload, str) else "json"}


class Tools:
    def __init__(self, desktop=None):
        self.projects = Projects()
        self.jobs = Jobs()
        self.desktop = desktop

    def close(self):
        self.jobs.close()

    def _desktop(self, action, arguments=None):
        if self.desktop is None:
            raise ValueError("Desktop access requires a connection to the Streamable HTTP endpoint.")
        return self.desktop(action, arguments or {})

    def _snapshot(self, session_id, expected_revision):
        if session_id != "desktop":
            return self.projects.solver_snapshot(session_id, expected_revision)

        current = self._desktop("project_inspect")
        if current["revision"] != expected_revision:
            raise solve_error("revision_conflict", "Project revision changed. Read the session before retrying.")
        base = Path(current["path"]).parent if current["path"] else Path.cwd()
        return Path(current["path"]) if current["path"] else base / "untitled.blab.json", current["project"]

    def capabilities(self) -> Json:
        """List connection capabilities, available report IDs, and project formats."""
        return {
            "sessions": ["headless", "desktop"] if self.desktop else ["headless"],
            "desktop_session_id": "desktop" if self.desktop else None,
            "project_formats": [".blab", ".blab.json"],
            "reports": [*CATALOG_METRICS, "normalized-impedance", "maximum-spl", "peak-excursion"],
        }

    def solver_backends(self) -> Json:
        """List installed solver backends and their advertised capabilities."""
        from blab.solvers.registry import available_backend_infos

        return {
            "backends": [
                {"id": item.backend_id, "label": item.label, "capabilities": asdict(item.capabilities)}
                for item in available_backend_infos()
            ]
        }

    def solver_server_check(self, url: str | None = None) -> Json:
        """Check the configured desktop solver server or an explicitly supplied server URL."""
        from blab.remote import RemoteBackend

        if url is None:
            options = self._desktop("_server_options")
            return RemoteBackend(options["url"], token=options["token"] or None).check_capabilities()
        return RemoteBackend(url, token=os.environ.get("BLAB_SERVER_TOKEN")).check_capabilities()

    def project_new(self, directory: str | None = None) -> Json:
        """Create a headless project. Directory is the base for relative project paths."""
        return self.projects.new(directory)

    def project_open(self, path: str) -> Json:
        """Open a project in a new headless session, including any packaged results."""
        return self.projects.open(path)

    def project_inspect(self, session_id: str) -> Json:
        """Read a project's current payload, path, dirty flag and revision."""
        if session_id == "desktop":
            return self._desktop("project_inspect")
        return self.projects.inspect(session_id)

    def project_update(
        self, session_id: str, expected_revision: str, changes: Json, discard_results: StrictBool = False
    ) -> Json:
        """Apply project-schema fields. Collections replace the corresponding collection. Preferences merge by key."""
        if session_id == "desktop":
            return self._desktop(
                "project_update",
                {
                    "expected_revision": expected_revision,
                    "changes": changes,
                    "discard_results": discard_results,
                },
            )
        return self.projects.update(session_id, expected_revision, changes, discard_results)

    def project_save(
        self,
        session_id: str,
        expected_revision: str,
        path: str | None = None,
        include_results: bool = True,
        overwrite: StrictBool = False,
    ) -> Json:
        """Save the current revision. Enable overwrite explicitly when replacing a file."""
        if session_id == "desktop":
            return self._desktop(
                "project_save",
                {
                    "expected_revision": expected_revision,
                    "path": path,
                    "include_results": include_results,
                    "overwrite": overwrite,
                },
            )
        return self.projects.save(session_id, expected_revision, path, include_results, overwrite)

    def project_close(self, session_id: str, expected_revision: str, discard: StrictBool = False) -> Json:
        """Release a headless session. Set discard only when unsaved edits may be lost."""
        return self.projects.close(session_id, expected_revision, discard)

    @staticmethod
    def _julia(executable):
        return os.environ.get("BLAB_JULIA_EXE", executable) if executable == "julia" else executable

    def _prepare(self, path, payload, request, backend, julia_executable, server_url):
        julia_executable = self._julia(julia_executable)
        project = headless_project_from_payload(path, payload)
        spec = headless_solve_spec_from_payload({"schema_version": 1} | (request or {}))
        if server_url and backend != "beat_auto":
            raise ValueError("The configured server selects its backend. Use beat_auto.")

        backend_id = (
            "beat_remote" if server_url else resolve_headless_backend(backend, julia_executable=julia_executable)
        )
        prepared = prepare_headless_solve(
            project, spec, backend_id=backend_id, include_observation_planes=not server_url
        )
        return project, spec, backend_id, prepared

    def project_validate(
        self,
        session_id: str,
        expected_revision: str,
        request: Json | None = None,
        backend: str = "beat_auto",
        julia_executable: str = "julia",
        server_url: str | None = None,
    ) -> Json:
        """Compile and validate a revision using a headless solve-request overlay."""
        from blab.mcp.geometry import solve_warnings

        path, payload = self._snapshot(session_id, expected_revision)
        project, _, backend_id, prepared = self._prepare(path, payload, request, backend, julia_executable, server_url)
        return validation_summary(project, prepared, backend_id=backend_id) | {
            "mesh_warnings": solve_warnings(project, prepared),
        }

    def solve_start(
        self,
        session_id: str,
        expected_revision: str,
        output_dir: str | None = None,
        request: Json | None = None,
        backend: str = "beat_auto",
        server_url: str | None = None,
        julia_executable: str = "julia",
        julia_threads: str | None = None,
        mesh_warnings: Literal["reject", "continue"] = "reject",
        execution_mode: Literal["auto", "desktop", "snapshot"] = "auto",
    ) -> Json:
        """Start a desktop or snapshot solve. Auto preserves implicit desktop selection without overrides."""
        use_desktop = (
            output_dir is None
            and request is None
            and backend == "beat_auto"
            and server_url is None
            and julia_executable == "julia"
            and julia_threads is None
        )

        if execution_mode == "desktop" and (session_id != "desktop" or not use_desktop):
            raise solve_error(
                "invalid_solve_mode", "Desktop mode requires the desktop session and its solver settings."
            )

        if session_id == "desktop" and execution_mode != "snapshot" and use_desktop:
            return self._desktop(
                "operation",
                {
                    "command": "solve",
                    "expected_revision": expected_revision,
                    "mesh_warnings": mesh_warnings,
                },
            )

        path, payload = self._snapshot(session_id, expected_revision)
        return self.jobs.start(
            "solve",
            lambda job: self._solve_snapshot(
                path,
                payload,
                output_dir or working_runs_root() / f"mcp-{job.id}",
                session_id=session_id,
                revision=expected_revision,
                request=request,
                backend=backend,
                julia_executable=julia_executable,
                julia_threads=julia_threads,
                server_url=server_url,
                mesh_warnings=mesh_warnings,
                report=job.report,
                stop_requested=job.cancelled.is_set,
            ),
            context={
                "execution_mode": "snapshot",
                "session_id": session_id,
                "revision": expected_revision,
                "project_path": str(path),
            },
        )

    def _solve_snapshot(
        self,
        path,
        payload,
        output,
        *,
        session_id,
        revision,
        request,
        backend,
        julia_executable,
        julia_threads,
        server_url,
        mesh_warnings,
        report,
        stop_requested,
    ):
        from blab.mcp.geometry import solve_warnings

        output = Path(output).resolve()
        report({"event": "preparing", "output": str(output), "solved_count": 0})
        project, spec, backend_id, prepared = self._prepare(
            path, payload, request, backend, julia_executable, server_url
        )
        warnings = solve_warnings(project, prepared)

        if warnings["near_coincident_vertices"] or warnings.get("topology", {}).get("has_warnings"):
            report({"backend_id": backend_id, "mesh_warnings": warnings})

            if mesh_warnings == "reject":
                raise solve_error("mesh_warnings", "Mesh warnings require repair or mesh_warnings=continue.")

        remote = None

        if server_url:
            from blab.remote import RemoteBackend

            remote = RemoteBackend(server_url, token=os.environ.get("BLAB_SERVER_TOKEN"))

        if stop_requested():
            return {"status": "interrupted", "output": str(output)}

        try:
            result = run_headless_solve(
                project,
                prepared,
                output_dir=output,
                backend_id=backend_id,
                public_request=spec.raw,
                julia_executable=self._julia(julia_executable),
                julia_threads=julia_threads,
                event_callback=report,
                backend=remote,
                stop_requested=stop_requested,
            )
        except KeyboardInterrupt:
            result = {"status": "interrupted", "output": str(output)}

        if session_id != "desktop" and (output / "manifest.json").is_file() and ResultRun(output).completed:
            self.projects.record_run(session_id, revision, output)
        return result

    def solve_batch(
        self,
        items: list[SolveBatchItem],
        backend: str = "beat_auto",
        julia_executable: str = "julia",
        julia_threads: str | None = None,
        mesh_warnings: Literal["reject", "continue"] = "reject",
    ) -> Json:
        """Queue revision-checked headless projects and save each completed solve to a new .blab file."""
        if not items or any(item.session_id == "desktop" for item in items):
            raise ValueError("Supply at least one headless project session.")

        targets = [Path(item.project_output).resolve() for item in items]

        if len(set(targets)) != len(targets) or any(path.suffix.lower() != ".blab" for path in targets):
            raise ValueError("Each batch item requires a distinct .blab output path.")

        snapshots = [self._snapshot(item.session_id, item.expected_revision) for item in items]
        for target in targets:
            if target.exists():
                raise FileExistsError(f"Project already exists: {target}")

        def solve(job):
            from blab.mcp.solution import packaged_session
            from blab.project.package import write_package

            rows = [
                {
                    "session_id": item.session_id,
                    "revision": item.expected_revision,
                    "project_path": str(path),
                    "project_output": str(target),
                    "state": "queued",
                }
                for item, (path, _), target in zip(items, snapshots, targets, strict=True)
            ]
            lock = Lock()

            def publish():
                job.report({"items": [row.copy() for row in rows]})

            for index, (item, (path, payload), target, row) in enumerate(
                zip(items, snapshots, targets, rows, strict=True)
            ):
                if job.cancelled.is_set():
                    break

                output = working_runs_root() / f"mcp-{job.id}" / str(index + 1)
                with lock:
                    row.update(state="running", run_path=str(output))
                    publish()

                def report(event, row=row):
                    # The engine may report stderr from a different thread.
                    with lock:
                        if row["state"] == "running":
                            row["progress"] = merge_solve_progress(row.get("progress", {}), event)
                            publish()

                try:
                    result = self._solve_snapshot(
                        path,
                        payload,
                        output,
                        session_id=item.session_id,
                        revision=item.expected_revision,
                        request=None,
                        backend=backend,
                        julia_executable=julia_executable,
                        julia_threads=julia_threads,
                        server_url=None,
                        mesh_warnings=mesh_warnings,
                        report=report,
                        stop_requested=job.cancelled.is_set,
                    )

                    if result.get("status") == "interrupted":
                        completion = {"state": "cancelled"}
                    else:
                        write_package(target, payload, session=packaged_session(ResultRun(output)), overwrite=False)
                        completion = {"state": "completed"}
                except Exception as error:
                    completion = {"state": "failed", "error": str(error)}

                with lock:
                    row.update(completion)
                    publish()

            with lock:
                for row in rows:
                    if row["state"] == "queued":
                        row["state"] = "cancelled"
                publish()

            if any(row["state"] == "cancelled" for row in rows):
                return {"status": "interrupted", "items": rows}

            if any(row["state"] == "failed" for row in rows):
                return {"status": "failed", "error": "One or more batch items failed.", "items": rows}
            return {"items": rows}

        return self.jobs.start("solve_batch", solve, context={"execution_mode": "snapshot"})

    def job_list(self) -> Json:
        """List jobs known to this server, including desktop solves on Streamable HTTP."""
        desktop_jobs = self._desktop("operation", {"command": "list"})["jobs"] if self.desktop else []
        return {"jobs": desktop_jobs + self.jobs.list()}

    def job_status(self, job_id: str) -> Json:
        """Read job state, latest progress, error, and output artifacts."""
        if job_id.startswith("desktop-"):
            return self._desktop("operation", {"command": "status", "job_id": job_id})
        return self.jobs.get(job_id).inspect()

    def job_cancel(self, job_id: str) -> Json:
        """Request cooperative cancellation, preserving already committed solve samples."""
        if job_id.startswith("desktop-"):
            return self._desktop("operation", {"command": "stop", "job_id": job_id})

        job = self.jobs.get(job_id)
        job.cancel()
        return job.inspect()

    def session_results(
        self,
        session_id: str,
        quantity: str | None = None,
        frequency_hz: float | None = None,
        domain_id: str | None = None,
        field: str | None = None,
        output_path: str | None = None,
    ) -> Json:
        """Inspect or read canonical data from open packaged projects and the live desktop run."""
        from blab.mcp.solution import solution_quantity, solution_summary

        if session_id == "desktop":
            result = self._desktop(
                "session_results",
                {
                    "quantity": quantity,
                    "frequency_hz": frequency_hz,
                    "domain_id": domain_id,
                    "field": field,
                },
            )
        else:
            solved = self.projects.solved_system(session_id)
            result = (
                solution_summary(solved)
                if quantity is None and domain_id is None
                else solution_quantity(solved, quantity, frequency_hz, domain_id, field)
            )
        return _result_output(result, output_path)

    def _result_run(self, path, session_id):
        run = ResultRun(Path(path))
        if session_id is not None:
            settings = self.project_inspect(session_id)["project"]
            original = run.project
            project_settings = original.get("project_preferences") or {}
            presentation_keys = {
                "normalized_channel_correction",
                "polar_smoothing",
                "horizontal_normalization_angle",
                "vertical_normalization_angle",
                "spin_horizontal_reference_angle",
                "spin_vertical_reference_angle",
                "spl_max_db",
                "spl_min_db",
                "isobar_contour_step_db",
            }
            current = settings.get("project_preferences") or {}
            run.project = original | {
                "channel_config_by_name": settings["channel_config_by_name"],
                "max_spl_limits_by_channel": settings["max_spl_limits_by_channel"],
                "project_preferences": project_settings
                | {key: current[key] for key in presentation_keys & current.keys()},
            }
        return run

    def results_inspect(self, run_path: str, diagnostics_frequency_hz: float | None = None) -> Json:
        """List committed samples, quantities, domains, channels, saved planes and optional diagnostics."""
        run = ResultRun(Path(run_path))
        payload = run.inspect() | {
            "channel_by_port": run.channel_by_port,
            "saved_planes": run.project.get("observation_planes", []),
        }
        if diagnostics_frequency_hz is not None:
            payload["diagnostics"] = run.metadata(diagnostics_frequency_hz)["diagnostics"]
        return payload

    def results_domain(
        self,
        run_path: str,
        domain_id: str,
        field: str,
        group: Literal["coordinates", "topology"] | None = None,
        output_path: str | None = None,
    ) -> Json:
        """Read one coordinate or topology array and optionally save it as a JSON artifact."""
        run = ResultRun(Path(run_path))
        values = json_values(run.domain_array(domain_id, field, group))
        return _result_output({"domain": domain_id, "field": field, "values": values}, output_path)

    def results_query(
        self,
        run_path: str,
        quantity: str,
        frequencies_hz: list[float] | None = None,
        indices: dict[str, int] | None = None,
        excitation: str | None = None,
        response: str | None = None,
        view: Literal["raw", "magnitude", "phase", "spl", "peak-excursion"] = "raw",
        uncorrected: bool = False,
        output_path: str | None = None,
        session_id: str | None = None,
    ) -> Json:
        """Read a quantity using raw excitation or synthesized channel/system response and optional axis indices."""

        if excitation and response:
            raise ValueError("Choose excitation or response.")

        if uncorrected and not response:
            raise ValueError("Uncorrected mode requires a synthesized response.")

        run = self._result_run(run_path, session_id)
        indices = tuple((indices or {}).items())
        samples = [
            query_sample(
                run,
                hz,
                quantity,
                indices=indices,
                excitation=excitation,
                response=response,
                uncorrected=uncorrected,
                view=view,
            )
            for hz in _frequencies(run, frequencies_hz)
        ]
        return _result_output({"quantity": quantity, "samples": samples}, output_path)

    def results_report(
        self,
        run_path: str,
        metric: str,
        frequencies_hz: list[float] | None = None,
        spherical: bool = False,
        response: str | None = None,
        uncorrected: bool = False,
        format: Literal["json", "svg", "png"] = "json",
        output_path: str | None = None,
        session_id: str | None = None,
    ) -> Json:
        """Calculate a result report for a desktop plot or the balloon and optionally write an artifact."""

        if metric not in self.capabilities()["reports"]:
            raise ValueError("Unknown report metric.")

        if format == "png" and output_path is None:
            raise ValueError("Choose an output path for the PNG image.")

        run = self._result_run(run_path, session_id)
        payload = report_result(
            run,
            metric,
            _frequencies(run, frequencies_hz),
            spherical=spherical,
            response=response,
            uncorrected=uncorrected,
            output_format=format,
        )
        return _result_output(payload, output_path)

    def results_directivity(
        self,
        path: str,
        frequencies_hz: list[float] | None = None,
        angles_deg: list[float] | None = None,
        channels: list[str] | None = None,
        output_path: str | None = None,
    ) -> Json:
        """Query nearest saved frequencies, complex pressure, SPL and −6 dB beamwidth from a run or .blab project."""
        from blab.mcp.solution import directivity_summary

        target = Path(path).resolve()
        angles = [0.0] if angles_deg is None else angles_deg

        if target.suffix.lower() == ".blab":
            from tempfile import TemporaryDirectory

            from blab.project.package import read_package

            with TemporaryDirectory(prefix="boundary-lab-directivity-") as temporary:
                _, _, session = read_package(target, with_results=True, asset_parent=temporary)
                dataset = (session or {}).get("live_dataset")
                result = directivity_summary(dataset, frequencies_hz, angles, channels)
        else:
            from blab.solve_results.catalog import catalog_dataset

            run = ResultRun(target)
            dataset, _, _ = catalog_dataset(run, "horizontal-isobar", _frequencies(run, None))
            result = directivity_summary(dataset, frequencies_hz, angles, channels)

        return _result_output({"path": str(target), **result}, output_path)

    def results_plane(
        self,
        run_path: str,
        frequency_hz: float,
        plane_id: str | None = None,
        plane: Json | None = None,
        excitation: str | None = None,
        response: str | None = None,
        uncorrected: bool = False,
        backend: Literal["beat_cpu", "beat_cuda", "beat_rocm", "beat_metal"] = "beat_cpu",
        julia_executable: str = "julia",
        pressure_only: bool = False,
        format: Literal["json", "svg"] = "json",
        output_path: str | None = None,
        session_id: str | None = None,
    ) -> Json:
        """Sample a saved or inline observation plane, returning fields, units and validity masks."""

        if (plane_id is None) == (plane is None):
            raise ValueError("Supply exactly one of plane_id and plane.")

        if excitation and response:
            raise ValueError("Choose excitation or response.")

        run = self._result_run(run_path, session_id)
        payload = plane_result(
            run,
            frequency_hz,
            plane_id=plane_id,
            plane=plane,
            excitation=excitation,
            response=response,
            uncorrected=uncorrected,
            backend=backend,
            julia_executable=self._julia(julia_executable),
            pressure_only=pressure_only,
            output_format=format,
        )
        return _result_output(payload, output_path)

    def results_balloon(
        self,
        run_path: str,
        mode: Literal["radar", "isobar", "beam-shape", "export"],
        frequency_hz: float | None = None,
        azimuth_deg: float = 0.0,
        high_resolution: bool = False,
        output_path: str | None = None,
        session_id: str | None = None,
    ) -> Json:
        """Read a balloon slice or beam-shape analysis, or write the native four-file balloon bundle."""
        from blab.balloon import BalloonPrepConfig, prepare_balloon_data
        from blab.balloon_analysis import _balloon_isobar_slice, _balloon_radar_slice, _wavefront_shape_summary
        from blab.exporting import export_balloon_data
        from blab.solve_results.catalog import catalog_dataset

        run = self._result_run(run_path, session_id)
        if mode == "radar" and frequency_hz is None:
            raise ValueError("Radar requires a committed frequency in Hz.")

        frequencies = _frequencies(run, [frequency_hz] if frequency_hz is not None else None)
        dataset, prefs, _ = catalog_dataset(run, "balloon", sorted(frequencies))
        raw = dataset.as_balloon_raw_bundle()
        prepared = prepare_balloon_data(raw, BalloonPrepConfig(prefs.spl_min_db, prefs.spl_max_db))
        if mode == "export":
            if not output_path or Path(output_path).exists():
                raise ValueError("Choose a new directory for the balloon bundle.")

            result = export_balloon_data(prepared, output_path)
            return {
                "artifacts": [str(path.resolve()) for path in result.files],
                "frequency_count": result.frequency_count,
                "point_count": result.point_count,
            }

        if mode == "radar":
            angles, spl = _balloon_radar_slice(prepared, 0, azimuth_deg)
            data = {"frequency_hz": frequency_hz, "angles_deg": json_values(angles), "spl_db": json_values(spl)}
        elif mode == "isobar":
            freq, angles, spl = _balloon_isobar_slice(
                prepared,
                azimuth_deg,
                clip_min_db=prefs.spl_min_db,
                angle_samples=1000 if high_resolution else 180,
                freq_samples=500 if high_resolution else 90,
                octave_smoothing=prefs.polar_smoothing,
            )
            data = {"frequencies_hz": json_values(freq), "angles_deg": json_values(angles), "spl_db": json_values(spl)}
        else:
            data = {
                name: json_values(array)
                for name, array in _wavefront_shape_summary(prepared, raw_balloon_data=raw).items()
            }
        return _result_output(data | {"mode": mode, "azimuth_deg": azimuth_deg}, output_path)

    def results_export(
        self,
        run_path: str,
        kind: Literal["polar", "on-axis"],
        output_directory: str,
        selected_traces: list[str] | None = None,
        planes: list[Literal["H", "V"]] | None = None,
        session_id: str | None = None,
    ) -> Json:
        """Write the desktop polar or on-axis text format to a new directory."""
        from blab.exporting import export_on_axis_text_files, export_polar_text_files
        from blab.solve_results.catalog import catalog_dataset

        run = self._result_run(run_path, session_id)
        output = Path(output_directory).resolve()
        if output.exists():
            raise FileExistsError(output)

        selected = None if selected_traces is None else frozenset(selected_traces)
        if kind == "polar":
            dataset, prefs, _ = catalog_dataset(run, "horizontal-isobar", sorted(run.completed))
            files = export_polar_text_files(
                dataset,
                output,
                planes=tuple(planes or ("H", "V")),
                selected_channels=selected,
                reference_angles_deg={
                    "H": prefs.horizontal_normalization_angle,
                    "V": prefs.vertical_normalization_angle,
                },
            )
        else:
            dataset, _, _ = catalog_dataset(run, "on-axis-frequency-response", sorted(run.completed))
            files = export_on_axis_text_files(
                dataset,
                output,
                include_sum=True,
                force_directory=True,
                selected_trace=None if selected is None else selected.__contains__,
            )
        return {"artifacts": [str(path) for path in files]}

    def generator_list(self, rescan: bool = False) -> Json:
        """List bundled and installed generator plugins with availability and default structured sources."""
        from blab.mcp.geometry import providers

        return providers(rescan, enable_bundled=self.desktop is None)

    def generator_describe_source(self, provider_id: str, source: Json) -> Json:
        """Validate a provider's source and compute any geometric preview it exposes."""
        from blab.generators.registry import create_generator

        self.generator_list()
        provider = create_generator(provider_id)
        describe = getattr(provider, "describe_source", None)
        if describe is None:
            raise ValueError("This provider offers source validation as part of generation.")
        return describe(source)

    def design_add(
        self,
        session_id: str,
        expected_revision: str,
        name: str,
        provider_id: str = "ath",
        source: Json | None = None,
        ath_path: str | None = None,
        discard_results: StrictBool = False,
    ) -> Json:
        """Add a generator design using a provider default, an inline source, or an Ath configuration file."""
        from blab.mcp.geometry import new_design
        from blab.project.model import generator_document_to_payload

        self.generator_list()
        _, payload = self._snapshot(session_id, expected_revision)
        designs = payload["generator_documents"]
        if not name.strip() or any(item["name"] == name for item in designs):
            raise ValueError("Choose a nonempty, unique design name.")

        document = new_design(provider_id, name, source, ath_path)
        return self.project_update(
            session_id,
            expected_revision,
            {
                "generator_documents": [*designs, generator_document_to_payload(document)],
                "active_generator_document_id": document.id,
            },
            discard_results,
        )

    def design_export_ath(self, session_id: str, document_id: str, path: str) -> Json:
        """Export the editable source of an Ath design to a new file."""
        from blab.generators.ath import ath_source_text
        from blab.project.model import generator_documents_from_payload

        payload = self.project_inspect(session_id)["project"]
        documents = generator_documents_from_payload(payload["generator_documents"])
        document = next((item for item in documents if item.id == document_id), None)
        if document is None or document.provider_id != "ath":
            raise ValueError("Select an Ath design.")

        target = Path(path).resolve()
        with target.open("x", encoding="utf-8") as stream:
            stream.write(ath_source_text(document))
        return {"artifact": str(target)}

    def generator_start(
        self,
        session_id: str,
        expected_revision: str,
        document_id: str,
        ath_executable: str | None = None,
        wine_executable: str | None = None,
        wine_prefix: str | None = None,
        discard_results: StrictBool = False,
    ) -> Json:
        """Generate a design and commit its geometry only if the original project revision still matches."""
        from blab.mcp.geometry import generate

        self.generator_list()
        _, payload = self._snapshot(session_id, expected_revision)
        if session_id == "desktop" and any(
            item["id"] == document_id and item["provider_id"] == "ath" for item in payload["generator_documents"]
        ):
            import sys

            if sys.platform == "darwin":
                settings = self._desktop("ath_setup")
                ath_executable = ath_executable or settings["ath_executable"]
                wine_executable = wine_executable or settings["wine_executable"]
                wine_prefix = wine_prefix or settings["wine_prefix"]

        options = {
            name: value
            for name, value in {
                "ath_exe": ath_executable,
                "wine_exe": wine_executable,
                "wine_prefix": wine_prefix,
            }.items()
            if value is not None
        }
        if options and not any(
            doc["id"] == document_id and doc["provider_id"] == "ath" for doc in payload["generator_documents"]
        ):
            raise ValueError("Ath executable options require an Ath design.")

        def work(job):
            changes, output = generate(payload, document_id, options, job)
            job.report({"artifact_directory": str(output)})
            if job.cancelled.is_set():
                raise InterruptedError("Generation cancelled.")

            project = self.project_update(session_id, expected_revision, changes, discard_results)
            return {"session_id": session_id, "revision": project["revision"], "artifact_directory": str(output)}

        return self.jobs.start("generate", work)

    def mesh_inspect(self, session_id: str) -> Json:
        """Inspect active project mesh groups, quality, regions, and pressure unknown counts."""
        from blab.mcp.geometry import inventory_report

        return inventory_report(self.project_inspect(session_id)["project"])

    def mesh_edit(
        self,
        session_id: str,
        expected_revision: str,
        name: str,
        source_file: str | None = None,
        new_name: str | None = None,
        scale_to_m: float | None = None,
        translation_mm: list[float] | None = None,
        enabled: bool | None = None,
        remove: bool = False,
        reload: bool = False,
        discard_results: StrictBool = False,
    ) -> Json:
        """Import, replace, reload, transform, or remove a Gmsh mesh with stable physical resource IDs."""
        from blab.mcp.geometry import edit_imported_mesh

        path, payload = self._snapshot(session_id, expected_revision)
        changes = edit_imported_mesh(
            payload,
            name,
            source_file=str(path.parent / source_file) if source_file else None,
            new_name=new_name,
            scale_to_m=scale_to_m,
            translation_mm=translation_mm,
            enabled=enabled,
            remove=remove,
            reload=reload,
        )
        return self.project_update(session_id, expected_revision, changes, discard_results)

    def mesh_repair(
        self,
        session_id: str,
        expected_revision: str,
        discard_results: StrictBool = False,
    ) -> Json:
        """Apply Boundary Lab's near-coincident surface vertex repair without modifying source meshes."""
        from shutil import rmtree
        from uuid import uuid4

        from blab.mcp.projects import physical_project
        from blab.mesh_quality import inspect_near_coincident_vertices
        from blab.physical_model import physical_system_to_dict
        from blab.project.editing import ProjectEditRejected
        from blab.ui.mesh_assembly import MeshAssemblyService

        _, payload = self._snapshot(session_id, expected_revision)
        project = physical_project(payload)

        if project.physical_system is None:
            raise ValueError("Configure a physical system first.")

        issues = inspect_near_coincident_vertices(project.physical_system)

        if not issues:
            return {"revision": expected_revision, "repaired_meshes": []}

        # Keep the current snapshot's meshes intact if the commit is rejected.
        output = working_runs_root() / "imported_meshes" / f"repair-{uuid4().hex}"
        service = MeshAssemblyService(output)
        try:
            repaired, meshes = service.repair_near_coincident_meshes(
                project.physical_system,
                project.imported_meshes,
                issues,
                symmetry=project.symmetry,
                reuse_imported_cache=False,
            )
            changes = {
                "physical_system": physical_system_to_dict(repaired),
                "imported_meshes": [asdict(item) for item in meshes],
            }
        except BaseException:
            rmtree(output, ignore_errors=True)
            raise

        try:
            result = self.project_update(session_id, expected_revision, changes, discard_results)
        except ProjectEditRejected:
            rmtree(output, ignore_errors=True)
            raise

        return {"revision": result["revision"], "repaired_meshes": [issue.mesh_name for issue in issues]}

    def motion_axis(
        self,
        session_id: str,
        component_id: str,
    ) -> Json:
        """Infer an automatic translation axis from the component's physical moving surfaces."""
        from blab.component_symmetry import infer_component_symmetry, infer_projected_diaphragm_area
        from blab.mcp.projects import physical_project
        from blab.physical_model import ComponentKind
        from blab.system_editing import infer_component_motion_axis

        project = physical_project(self.project_inspect(session_id)["project"])
        if project.physical_system is None:
            raise ValueError("Configure a physical system first.")

        system = project.physical_system
        component = next((component for component in system.components if component.id == component_id), None)
        if component is None:
            raise ValueError("Unknown component.")
        boundaries = tuple(boundary for boundary in system.boundaries if boundary.id in component.boundary_ids)
        resources = {mesh.id: mesh for mesh in system.meshes}
        symmetry = infer_component_symmetry(boundaries, resources, project.symmetry)
        prescribed = component.kind == ComponentKind.IDEAL_VELOCITY_SOURCE
        axes = (
            tuple(project.symmetry) if prescribed and project.symmetry != "off" else symmetry.fractional_symmetry_axes
        )
        inference = infer_component_motion_axis(boundaries, resources, fractional_symmetry_axes=axes)
        area = infer_projected_diaphragm_area(
            boundaries,
            resources,
            component.parameters.get("motion_axis", inference.axis),
            symmetry.surface_completion_factor,
        )
        return {"inference": asdict(inference), "symmetry": asdict(symmetry), "area": asdict(area)}

    def interfaces_rebuild(
        self,
        session_id: str,
        expected_revision: str,
        output_directory: str | None = None,
        discard_results: StrictBool = False,
        identify: bool = False,
    ) -> Json:
        """Validate and rebuild configured FEM-BEM interfaces using authoritative FEM facets."""
        from dataclasses import replace

        from blab.exterior_preparation import prepare_exterior_system
        from blab.mcp.geometry import inventory
        from blab.physical_model import physical_system_to_dict
        from blab.system_editing import rebuild_configured_interfaces

        _, payload = self._snapshot(session_id, expected_revision)
        system, meshes = inventory(payload)
        if system is None:
            raise ValueError("Configure a physical system first.")

        tolerance = (payload.get("project_preferences") or {}).get("stitch_tolerance_mm", 2.0)
        output = output_directory or working_runs_root() / "interfaces"
        if identify:
            identified = prepare_exterior_system(
                system,
                stitch_tolerance_mm=tolerance,
                symmetry_mode=payload["symmetry"],
                output_root=output,
                identify_interfaces=True,
            )
            if not identified.interfaces:
                raise ValueError("Mark matching bounded and unbounded interface surfaces first.")

            system = replace(system, interfaces=identified.interfaces)

        rebuilt = rebuild_configured_interfaces(
            system,
            meshes,
            changed_mesh_names={item.name for item in meshes},
            interface_output_root=output,
            symmetry_mode=payload["symmetry"],
            stitch_exterior_meshes=payload["stitch_exterior_meshes"],
            stitch_tolerance_mm=tolerance,
        )
        state = self.project_update(
            session_id,
            expected_revision,
            {
                "physical_system": physical_system_to_dict(rebuilt.system),
            },
            discard_results,
        )
        return {
            "revision": state["revision"],
            "rebuilt_interface_ids": list(rebuilt.rebuilt_interface_ids),
            "quality_warning_interface_ids": list(rebuilt.quality_warning_interface_ids),
            "mesh_file_overrides_by_name": rebuilt.mesh_file_overrides_by_name,
        }

    def speaker_preflight(
        self,
        session_id: str,
        expected_revision: str,
        rom_rank: int = 32,
        precision: Literal["float32", "float64"] = "float32",
    ) -> Json:
        """Estimate Level 3 storage and per-frequency working memory."""
        from blab.speaker_preflight import estimate_level_three_package

        path, payload = self._snapshot(session_id, expected_revision)
        project = headless_project_from_payload(path, payload)
        spacing = min(max(project.preferences.balloon_angle_precision_deg, 0.5), 15.0)
        return estimate_level_three_package(
            project.physical_system,
            symmetry=project.symmetry,
            frequency_count=project.preferences.freq_count,
            complex_bytes=8 if precision == "float32" else 16,
            rom_rank=rom_rank,
            sphere_point_count=max(round(41253.0 / spacing**2), 1),
        ).to_dict()

    def speaker_export_start(
        self,
        session_id: str,
        expected_revision: str,
        output_path: str,
        name: str | None = None,
        fidelity: Literal["pattern", "fixed", "coupled"] = "pattern",
        viewport_model: str | None = None,
        viewport_model_scale: float = 1.0,
        backend: str = "beat_auto",
        julia_executable: str = "julia",
        julia_threads: str | None = None,
        pattern_max_solves: int = 512,
    ) -> Json:
        """Start a cancellable speaker package export for a project revision."""
        from blab.speaker_workflow import SpeakerExportOptions, export_speaker_from_project

        path, payload = self._snapshot(session_id, expected_revision)
        output = Path(output_path).resolve()

        if output.suffix.lower() != ".blabsp" or output.exists():
            raise ValueError("Select a new .blabsp output path.")

        options = SpeakerExportOptions(
            output=output,
            name=name,
            fidelity=fidelity,
            viewport_model=Path(viewport_model) if viewport_model else None,
            viewport_model_scale=viewport_model_scale,
            backend=backend,
            julia_executable=self._julia(julia_executable),
            julia_threads=julia_threads,
            pattern_max_solves=pattern_max_solves,
        )

        def work(job):
            project = headless_project_from_payload(path, payload)
            spec = headless_solve_spec_from_payload({"schema_version": 1})
            return export_speaker_from_project(
                project,
                spec,
                options,
                event_callback=job.report,
                stop_requested=job.cancelled.is_set,
            )

        return self.jobs.start("speaker_export", work)

    def ath_test(
        self,
        ath_executable: str | None = None,
        wine_executable: str | None = None,
    ) -> Json:
        """Test a macOS Ath and Wine configuration by generating the standard small test geometry."""
        import subprocess
        import sys
        from tempfile import TemporaryDirectory

        from blab.ath_setup import TEST_CONFIG, ath_batch_diagnostics, validate_paths, wine_prefix

        if sys.platform != "darwin":
            raise ValueError("Ath/Wine setup is available on macOS.")

        if ath_executable is None or wine_executable is None:
            configured = self._desktop("ath_setup")
            ath_executable = ath_executable or configured["ath_executable"]
            wine_executable = wine_executable or configured["wine_executable"]

        ath, wine = validate_paths(ath_executable, wine_executable)
        prefix = wine_prefix()
        prefix.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ | {"WINEPREFIX": str(prefix)}
        with TemporaryDirectory(prefix="boundary-ath-check-") as root:
            config = Path(root) / "check.cfg"
            config.write_text(TEST_CONFIG, encoding="utf-8")
            version = subprocess.run(
                [str(wine), "--version"],
                env=env,
                cwd=root,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=180,
            )
            if version.returncode:
                raise ValueError(f"Wine configuration failed: {version.stderr[-2000:]}")

            result = subprocess.run(
                [str(wine), str(ath), str(config), "-b"],
                env=env,
                cwd=root,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=180,
            )

            if result.returncode or not any(marker in result.stdout for marker in ("Point(", "Point (")):
                detail = ath_batch_diagnostics(result.stderr[-2000:])
                raise ValueError(f"Ath did not produce recognizable geometry: {detail}")

        return {"passed": True, "wine_version": version.stdout.strip()}

    def driver_read(self, path: str) -> Json:
        """Read and validate a driver parameter text file."""
        from blab.driver_text import parse_driver_text

        return asdict(parse_driver_text(Path(path).read_text(encoding="utf-8-sig")))

    def driver_write(self, path: str, driver: Json) -> Json:
        """Write a driver parameter text file using the field names from driver_read."""
        from blab.driver_text import DriverText, format_driver_text, parse_driver_text

        text = format_driver_text(DriverText(**driver))
        parse_driver_text(text)
        with Path(path).open("x", encoding="utf-8") as stream:
            stream.write(text)
        return {"artifact": str(Path(path).resolve())}

    def desktop_inspect(self) -> Json:
        """Read live operation, project, preview and plot availability."""
        return self._desktop("inspect")

    def desktop_action(self, action: str, arguments: DesktopActionArguments | None = None) -> Json:
        """Apply a live desktop action. Use desktop_inspect to discover supported actions."""

        if action.startswith("_"):
            raise ValueError("Unknown desktop action.")
        if arguments is None:
            return self._desktop(action)

        payload = DesktopActionArguments.model_validate(arguments).model_dump(exclude_unset=True)
        return self._desktop(action, payload)
