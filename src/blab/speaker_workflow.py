"""Prepare, solve and export a speaker package from a project snapshot."""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from blab.headless import (
    HEADLESS_BACKEND_AUTO,
    HeadlessProject,
    HeadlessSolveSpec,
    prepare_headless_solve,
    resolve_headless_backend,
)
from blab.speaker_package import (
    SpeakerPackageConfig,
    SpeakerPackageCoupledRepresentation,
    SpeakerPackageFidelity,
    export_speaker_package,
    prepare_speaker_package_solve,
    solve_speaker_package_system,
)
from blab.speaker_symmetry import expand_speaker_system_for_export, preferred_full_meshes_from_project_payload


@dataclass(frozen=True)
class SpeakerExportOptions:
    output: Path
    name: str | None = None
    fidelity: str = "pattern"
    viewport_model: Path | None = None
    viewport_model_scale: float = 1.0
    backend: str = HEADLESS_BACKEND_AUTO
    julia_executable: str = "julia"
    julia_threads: str | int | None = None
    pattern_max_solves: int = 512
    speaker_rom_rank: int = 128
    speaker_rom_training_count: int = 32
    speaker_rom_validation_count: int = 24


def export_speaker_from_project(
    project: HeadlessProject,
    spec: HeadlessSolveSpec,
    options: SpeakerExportOptions,
    *,
    event_callback: Callable[[dict[str, Any]], None] | None = None,
    stop_requested: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    if options.viewport_model is not None:
        from blab.viewport_model import viewport_model_members

        _, visual = viewport_model_members(options.viewport_model, options.viewport_model_scale)

        if event_callback is not None:
            for warning in visual["warnings"]:
                event_callback({"event": "viewport_warning", "message": f"Viewport model: {warning}"})

    sphere_angle_deg = min(max(float(project.preferences.balloon_angle_precision_deg), 0.5), 15.0)
    sphere_point_count = max(int(round(41253.0 / sphere_angle_deg**2)), 1)
    fidelity = SpeakerPackageFidelity.parse(options.fidelity)
    coupled_representation = SpeakerPackageCoupledRepresentation.CONTINUOUS_ROM
    backend_id = resolve_headless_backend(options.backend, julia_executable=options.julia_executable)
    temporary: tempfile.TemporaryDirectory[str] | None = None
    try:
        if fidelity >= SpeakerPackageFidelity.COUPLED and project.symmetry != "off":
            temporary = tempfile.TemporaryDirectory(prefix="blab-speaker-full-")
            expanded = expand_speaker_system_for_export(
                project.physical_system,
                symmetry=project.symmetry,
                output_dir=temporary.name,
                preferred_full_mesh_by_name=preferred_full_meshes_from_project_payload(project.payload),
            )
            channel_by_component = {
                component_id: project.component_channel_by_id.get(source_id, "main")
                for component_id, source_id in expanded.component_source_ids.items()
            }
            project = replace(
                project,
                physical_system=expanded.system,
                symmetry="off",
                component_channel_by_id=channel_by_component,
            )
        prepared = prepare_headless_solve(project, spec, backend_id=backend_id)
        prepared = prepare_speaker_package_solve(
            prepared,
            fidelity=fidelity,
            coupled_representation=coupled_representation,
            sphere_point_count=sphere_point_count,
            sphere_radius_m=project.preferences.polar_observation_distance_m,
            training_band_hz=(project.preferences.freq_min_hz, project.preferences.freq_max_hz),
            speaker_rom_rank=options.speaker_rom_rank,
            speaker_rom_training_count=options.speaker_rom_training_count,
            speaker_rom_validation_count=options.speaker_rom_validation_count,
        )

        solve_options = dict(
            event_callback=event_callback,
            julia_executable=options.julia_executable,
            julia_threads=options.julia_threads,
        )

        if stop_requested is not None:
            solve_options["stop_requested"] = stop_requested

        solved = solve_speaker_package_system(prepared, max_solves=options.pattern_max_solves, **solve_options)
        result = export_speaker_package(
            solved,
            SpeakerPackageConfig(
                output_path=options.output,
                name=options.name or project.physical_system.name,
                fidelity=fidelity,
                coupled_representation=coupled_representation,
                viewport_model_path=options.viewport_model,
                viewport_model_scale_to_m=options.viewport_model_scale,
            ),
        )
    finally:
        if temporary is not None:
            temporary.cleanup()
    return {
        "event": "package_completed",
        "output": str(result.path),
        "fidelity": result.fidelity.cli_name,
        "frequency_count": result.frequency_count,
        "excitation_count": result.excitation_count,
    }
