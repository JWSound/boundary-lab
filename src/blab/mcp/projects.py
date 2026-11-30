"""Revision-checked project sessions shared across MCP transports."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, RLock
from uuid import uuid4

from blab.observation_planes import observation_planes_from_payload
from blab.physical_model import physical_system_from_dict
from blab.project.editing import ProjectEditRejected, edit_invalidates_results, edit_payload, revision
from blab.project.io import (
    build_project_payload,
    normalize_project_path,
    read_project_file,
    write_project_file,
)
from blab.project.model import (
    ProjectPreferencesState,
    generator_document_to_payload,
    generator_documents_from_payload,
    new_project_document,
)


@dataclass
class Project:
    payload: dict
    base: Path
    path: Path | None = None
    saved_revision: str | None = None
    package_results: dict | None = None
    result_run: Path | None = None


class Projects:
    def __init__(self):
        self._projects: dict[str, Project] = {}
        self.lock = RLock()
        self._file_lock = Lock()

    def _get(self, session_id: str) -> Project:
        try:
            return self._projects[session_id]
        except KeyError:
            raise ProjectEditRejected("Unknown headless project session.") from None

    def new(self, directory: str | None):
        project = new_project_document()
        payload = build_project_payload(
            generator_documents=[generator_document_to_payload(item) for item in project.generator_documents],
            active_generator_document_id=project.active_generator_document_id,
            imported_meshes=[],
            source_config_by_name={},
            project_preferences=ProjectPreferencesState().to_payload(),
        )
        return self._add(Project(payload, Path(directory or Path.cwd()).resolve()))

    def open(self, path: str):
        target = Path(path).resolve()
        results = None
        if target.suffix.lower() == ".blab":
            from blab.project.package import read_package

            with self._file_lock:
                payload, _, results = read_package(target, with_results=True)
        else:
            payload = read_project_file(target)
        return self._add(Project(payload, target.parent, target, revision(payload), results))

    def _add(self, project: Project):
        session_id = uuid4().hex
        with self.lock:
            self._projects[session_id] = project
            return self.inspect(session_id)

    def inspect(self, session_id: str):
        with self.lock:
            project = self._get(session_id)
            current = revision(project.payload)
            return {
                "session_id": session_id,
                "revision": current,
                "path": str(project.path) if project.path else None,
                "modified": current != project.saved_revision,
                "has_packaged_results": project.package_results is not None,
                "result_run": str(project.result_run) if project.result_run else None,
                "project": deepcopy(project.payload),
            }

    def update(self, session_id: str, expected_revision: str, changes: dict, discard_results=False):
        with self.lock:
            project = self._get(session_id)

            if revision(project.payload) != expected_revision:
                raise ProjectEditRejected("Project revision changed. Read the session before retrying.")

            candidate = edit_payload(project.payload, changes, project.base)
            # Presentation-only edits and drive changes keep the stored acoustic basis.
            changed = {key for key in changes if project.payload.get(key) != candidate.get(key)}

            if edit_invalidates_results(project.payload, candidate, changed) and (
                project.package_results is not None or project.result_run is not None
            ):
                if not discard_results:
                    raise ProjectEditRejected(
                        "This change invalidates project results. Set discard_results=true to proceed."
                    )

                project.package_results = None
                project.result_run = None

            project.payload = candidate
            return self.inspect(session_id)

    def save(self, session_id: str, expected_revision: str, path: str | None, include_results: bool, overwrite: bool):
        with self.lock:
            project = self._get(session_id)
            if revision(project.payload) != expected_revision:
                raise ValueError("Project revision changed. Read the session before retrying.")

            if path is None and project.path is None:
                raise ValueError("An output path is required for an untitled project.")

            target = normalize_project_path(Path(path).resolve()) if path else project.path
            if target.exists() and not overwrite:
                raise FileExistsError(f"Project already exists: {target}. Set overwrite=true to replace it.")

            if target.suffix.lower() == ".blab":
                from types import SimpleNamespace

                from blab.project.package import write_package

                session = None
                if include_results and project.result_run is not None:
                    from blab.mcp.solution import packaged_session
                    from blab.solve_results.artifact import ResultRun

                    session = packaged_session(ResultRun(project.result_run))
                elif include_results and project.package_results:
                    session = SimpleNamespace(**project.package_results)

                write_package(target, project.payload, include_results=include_results, session=session)
            else:
                write_project_file(target, project.payload)
            project.path = target
            project.base = target.parent
            project.saved_revision = expected_revision
            return self.inspect(session_id)

    def solver_snapshot(self, session_id: str, expected_revision: str):
        with self.lock:
            project = self._get(session_id)
            if revision(project.payload) != expected_revision:
                raise ValueError("Project revision changed. Read the session before retrying.")

            return project.path or project.base / "untitled.blab.json", deepcopy(project.payload)

    def record_run(self, session_id, expected_revision, path):
        with self.lock:
            project = self._projects.get(session_id)
            if project is not None and revision(project.payload) == expected_revision:
                project.result_run = Path(path).resolve()
                project.package_results = None

    def solved_system(self, session_id):
        with self.lock:
            project = self._get(session_id)
            return (project.package_results or {}).get("solved_system")

    def close(self, session_id: str, expected_revision: str, discard: bool):
        with self.lock:
            state = self.inspect(session_id)
            if state["revision"] != expected_revision:
                raise ValueError("Project revision changed. Read the session before retrying.")

            if state["modified"] and not discard:
                raise ValueError("The project has unsaved changes. Save it or set discard=true.")

            del self._projects[session_id]
        return {"session_id": session_id, "closed": True}


def physical_project(payload):
    """Decode the editable data needed by the Qt-free generator application."""
    from blab.project.model import ImportedMeshState, ProjectDocument

    meshes = [
        ImportedMeshState(
            name=mesh["name"],
            source_file=mesh["source_file"],
            cleaned_file=mesh.get("cleaned_file"),
            scale_factor=mesh.get("scale_factor", 0.001),
            translation_mm=tuple(mesh.get("translation_mm", (0, 0, 0))),
            enabled=mesh.get("enabled", True),
        )
        for mesh in payload.get("imported_meshes", [])
    ]
    system = payload.get("physical_system")
    return ProjectDocument(
        generator_documents=generator_documents_from_payload(payload.get("generator_documents")),
        active_generator_document_id=payload.get("active_generator_document_id"),
        imported_meshes=tuple(meshes),
        stitch_imported_meshes=payload["stitch_exterior_meshes"],
        symmetry=payload["symmetry"],
        source_config_by_name=payload.get("source_config_by_name", {}),
        channel_config_by_name=payload.get("channel_config_by_name", {}),
        max_spl_limits_by_channel=payload.get("max_spl_limits_by_channel", {}),
        project_preferences=ProjectPreferencesState.from_payload(payload.get("project_preferences")),
        physical_system=physical_system_from_dict(system) if system else None,
        component_channel_by_id=payload.get("component_channel_by_id", {}),
        observation_planes=observation_planes_from_payload(payload.get("observation_planes")),
    )
