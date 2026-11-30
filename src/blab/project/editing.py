"""Revision and validation rules for programmatic project edits."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

from blab.observation_planes import observation_planes_from_payload
from blab.physical_model import physical_system_from_dict
from blab.project.io import migrate_project_payload, resolve_project_paths
from blab.project.model import ProjectPreferencesState, generator_documents_from_payload

EDITABLE_FIELDS = {
    "generator_documents",
    "active_generator_document_id",
    "imported_meshes",
    "stitch_exterior_meshes",
    "symmetry",
    "channel_config_by_name",
    "max_spl_limits_by_channel",
    "component_channel_by_id",
    "observation_planes",
    "project_preferences",
    "physical_system",
}


class ProjectEditRejected(ValueError):
    """An edit failed a precondition before any project state was changed."""


def revision(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


def edit_payload(payload: dict, changes: dict, base: Path) -> dict:
    if unknown := changes.keys() - EDITABLE_FIELDS:
        raise ValueError(f"Unknown editable project fields: {', '.join(sorted(unknown))}.")

    if changes.get("symmetry", "off") not in ("off", "x", "xy"):
        raise ValueError("Symmetry must be off, x, or xy.")

    for field in ("generator_documents", "imported_meshes", "observation_planes"):
        if field in changes and (
            not isinstance(changes[field], list) or not all(isinstance(item, dict) for item in changes[field])
        ):
            raise ValueError(f"{field} must be an array of objects.")

    for field in ("channel_config_by_name", "component_channel_by_id", "max_spl_limits_by_channel"):
        if field in changes and not isinstance(changes[field], dict):
            raise ValueError(f"{field} must be an object.")

    candidate = deepcopy(payload) | deepcopy(changes)

    if isinstance(changes.get("project_preferences"), dict):
        candidate["project_preferences"] = (payload.get("project_preferences") or {}) | changes["project_preferences"]

    # Use the project readers' validation before replacing the editable snapshot.
    candidate = resolve_project_paths(migrate_project_payload(candidate), base)

    if candidate.get("physical_system") is not None:
        physical_system_from_dict(candidate["physical_system"])

    ProjectPreferencesState.from_payload(candidate.get("project_preferences"))

    if "observation_planes" in changes:
        planes = observation_planes_from_payload(changes["observation_planes"])

        if len(planes) != len(changes["observation_planes"]):
            raise ValueError("Invalid or duplicate observation plane.")

    if "generator_documents" in changes:
        documents = generator_documents_from_payload(changes["generator_documents"])
        ids = {document.id for document in documents}

        if len(ids) != len(changes["generator_documents"]):
            raise ValueError("Invalid or duplicate generator design.")

        if candidate.get("active_generator_document_id") not in ids:
            candidate["active_generator_document_id"] = documents[0].id if documents else None

    revision(candidate)
    return candidate


_PRESENTATION_FIELDS = {
    "active_generator_document_id",
    "channel_config_by_name",
    "max_spl_limits_by_channel",
    "observation_planes",
    "project_preferences",
}
_SAMPLING_FIELDS = {
    "freq_min_hz",
    "freq_max_hz",
    "freq_count",
    "polar_angle_step_deg",
    "polar_observation_distance_m",
    "spherical_sampling_enabled",
    "balloon_angle_precision_deg",
    "stitch_tolerance_mm",
}


def edit_invalidates_results(previous: dict, candidate: dict, changed: set[str]) -> bool:
    if changed - _PRESENTATION_FIELDS:
        return True

    if "project_preferences" not in changed:
        return False

    original = previous.get("project_preferences") or {}
    updated = candidate.get("project_preferences") or {}
    return any(original.get(key) != updated.get(key) for key in _SAMPLING_FIELDS)
