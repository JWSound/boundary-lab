"""Wire-format helpers for Boundary Lab solve jobs."""

from __future__ import annotations

import base64
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import numpy as np

from blab.config import (
    DEFAULT_CHANNEL_VOLTAGE_V,
    ChannelConfig,
    CrossoverConfig,
    MeshConfig,
    RadiatorConfig,
    SimulationConfig,
    parse_peq,
)
from blab.phasor import LEGACY_PHASOR_CONVENTION, SOLVER_PHASOR_CONVENTION, convert_phasor
from blab.solvers.base import FrequencyResult, FrequencySolveTimings, SolverDiagnostics

PROTOCOL_VERSION = 2


def mesh_asset_references(config: SimulationConfig) -> list[str]:
    if any(mesh.mesh_data is not None for mesh in config.meshes):
        raise ValueError(
            "In-memory meshes require the local physical-system solver; remote asset transport is not supported."
        )
    paths: list[str] = []
    if config.mesh_file:
        paths.append(config.mesh_file)
    paths.extend(mesh.file for mesh in config.meshes)
    unique_paths = []
    seen = set()
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        unique_paths.append(path)
    return unique_paths


def build_mesh_assets(config: SimulationConfig) -> list[dict[str, Any]]:
    assets = []
    for index, mesh_path_text in enumerate(mesh_asset_references(config)):
        mesh_path = Path(mesh_path_text)
        data = mesh_path.read_bytes()
        assets.append(
            {
                "id": f"mesh_{index}",
                "kind": "mesh",
                "original_path": mesh_path_text,
                "filename": mesh_path.name or f"mesh_{index}.msh",
                "content_base64": base64.b64encode(data).decode("ascii"),
            }
        )
    return assets


def crossover_to_dict(crossover: CrossoverConfig) -> dict[str, Any]:
    return {
        "type": crossover.type,
        "filter": crossover.filter,
        "order": int(crossover.order),
        "frequency_hz": None if crossover.frequency_hz is None else float(crossover.frequency_hz),
    }


def crossover_from_dict(raw: dict[str, Any] | None) -> CrossoverConfig:
    raw = raw or {}
    return CrossoverConfig(
        type=str(raw.get("type", "none")),
        filter=str(raw.get("filter", "butterworth")),
        order=int(raw.get("order", 1)),
        frequency_hz=None if raw.get("frequency_hz") is None else float(raw["frequency_hz"]),
    )


def mesh_to_dict(mesh: MeshConfig) -> dict[str, Any]:
    if mesh.mesh_data is not None:
        raise ValueError(
            "Legacy simulation transport does not support in-memory meshes; use the physical-system solver."
        )
    return {
        "name": mesh.name,
        "file": mesh.file,
        "scale_factor": mesh.scale_factor,
        "translation_m": [float(value) for value in mesh.translation_m],
    }


def mesh_from_dict(raw: dict[str, Any]) -> MeshConfig:
    translation = raw.get("translation_m", (0.0, 0.0, 0.0))
    if len(translation) != 3:
        raise ValueError("Mesh translation_m must contain three values.")
    return MeshConfig(
        name=str(raw["name"]),
        file=str(raw["file"]),
        scale_factor=None if raw.get("scale_factor") is None else float(raw["scale_factor"]),
        translation_m=tuple(float(value) for value in translation),
    )


def radiator_to_dict(radiator: RadiatorConfig) -> dict[str, Any]:
    return {
        "name": radiator.name,
        "tag": int(radiator.tag),
        "mesh": radiator.mesh,
        "drive_group": radiator.drive_group,
        "drive_group_name": radiator.drive_group_name,
        "channel": radiator.channel,
        "velocity_offset_db": float(radiator.velocity_offset_db),
        "level_db": float(radiator.level_db),
        "polarity": int(radiator.polarity),
        "delay_ms": float(radiator.delay_ms),
        "hpf": crossover_to_dict(radiator.hpf),
        "lpf": crossover_to_dict(radiator.lpf),
    }


def radiator_from_dict(raw: dict[str, Any]) -> RadiatorConfig:
    return RadiatorConfig(
        name=str(raw["name"]),
        tag=int(raw["tag"]),
        mesh=None if raw.get("mesh") is None else str(raw["mesh"]),
        drive_group=None if raw.get("drive_group") is None else str(raw["drive_group"]),
        drive_group_name=(None if raw.get("drive_group_name") is None else str(raw["drive_group_name"])),
        channel=str(raw.get("channel", "main")),
        velocity_offset_db=float(raw.get("velocity_offset_db", 0.0)),
        level_db=float(raw.get("level_db", 0.0)),
        polarity=int(raw.get("polarity", 1)),
        delay_ms=float(raw.get("delay_ms", 0.0)),
        hpf=crossover_from_dict(raw.get("hpf")),
        lpf=crossover_from_dict(raw.get("lpf")),
    )


def channel_to_dict(channel: ChannelConfig) -> dict[str, Any]:
    return {
        "name": channel.name,
        "voltage_v": float(channel.voltage_v),
        "level_db": float(channel.level_db),
        "polarity": int(channel.polarity),
        "delay_ms": float(channel.delay_ms),
        "hpf": crossover_to_dict(channel.hpf),
        "lpf": crossover_to_dict(channel.lpf),
        "peq": [asdict(band) for band in channel.peq],
    }


def channel_from_dict(raw: dict[str, Any]) -> ChannelConfig:
    return ChannelConfig(
        name=str(raw["name"]),
        voltage_v=float(raw.get("voltage_v", DEFAULT_CHANNEL_VOLTAGE_V)),
        peq=parse_peq(raw.get("peq", [])),
        level_db=float(raw.get("level_db", 0.0)),
        polarity=int(raw.get("polarity", 1)),
        delay_ms=float(raw.get("delay_ms", 0.0)),
        hpf=crossover_from_dict(raw.get("hpf")),
        lpf=crossover_from_dict(raw.get("lpf")),
    )


def simulation_config_to_dict(config: SimulationConfig) -> dict[str, Any]:
    payload = {
        field.name: getattr(config, field.name)
        for field in fields(SimulationConfig)
        if field.name not in {"meshes", "radiators", "channels"}
    }
    payload["meshes"] = [mesh_to_dict(mesh) for mesh in config.meshes]
    payload["radiators"] = [radiator_to_dict(radiator) for radiator in config.radiators]
    payload["channels"] = [channel_to_dict(channel) for channel in config.channels]
    return payload


def simulation_config_from_dict(raw: dict[str, Any]) -> SimulationConfig:
    values = {
        field.name: raw[field.name]
        for field in fields(SimulationConfig)
        if field.name in raw and field.name not in {"meshes", "radiators", "channels"}
    }
    values["meshes"] = tuple(mesh_from_dict(mesh) for mesh in raw.get("meshes", ()))
    values["radiators"] = tuple(radiator_from_dict(radiator) for radiator in raw.get("radiators", ()))
    values["channels"] = tuple(channel_from_dict(channel) for channel in raw.get("channels", ()))
    return SimulationConfig(**values)


def ndarray_to_wire(array: np.ndarray | None) -> list | None:
    if array is None:
        return None
    return np.asarray(array, dtype=np.float32).tolist()


def ndarray_from_wire(raw: Any) -> np.ndarray | None:
    if raw is None:
        return None
    return np.asarray(raw, dtype=np.float32)


def complex_ndarray_to_wire(array: np.ndarray | None) -> dict[str, list] | None:
    if array is None:
        return None
    values = np.asarray(array, dtype=np.complex64)
    return {
        "real": values.real.astype(np.float32, copy=False).tolist(),
        "imag": values.imag.astype(np.float32, copy=False).tolist(),
    }


def complex_ndarray_from_wire(raw: Any) -> np.ndarray | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        return np.asarray(raw, dtype=np.complex64)
    real = np.asarray(raw.get("real"), dtype=np.float32)
    imag = np.asarray(raw.get("imag"), dtype=np.float32)
    return (real + 1j * imag).astype(np.complex64, copy=False)


def frequency_result_to_dict(result: FrequencyResult) -> dict[str, Any]:
    return {
        "freq_hz": float(result.freq_hz),
        "phasor_convention": SOLVER_PHASOR_CONVENTION,
        "horizontal_spl_norm_db": ndarray_to_wire(result.horizontal_spl_norm_db),
        "vertical_spl_norm_db": ndarray_to_wire(result.vertical_spl_norm_db),
        "impedance": ndarray_to_wire(result.impedance),
        "horizontal_spl_db": ndarray_to_wire(result.horizontal_spl_db),
        "vertical_spl_db": ndarray_to_wire(result.vertical_spl_db),
        "sphere_spl_norm_db": ndarray_to_wire(result.sphere_spl_norm_db),
        "channel_names": None if result.channel_names is None else [str(name) for name in result.channel_names],
        "horizontal_pressure": complex_ndarray_to_wire(result.horizontal_pressure),
        "vertical_pressure": complex_ndarray_to_wire(result.vertical_pressure),
        "sphere_pressure": complex_ndarray_to_wire(result.sphere_pressure),
        "timings": frequency_solve_timings_to_dict(result.timings),
        "diagnostics": solver_diagnostics_to_dict(result.diagnostics),
    }


def frequency_solve_timings_to_dict(timings: FrequencySolveTimings | None) -> dict[str, float]:
    timings = timings or FrequencySolveTimings()
    return {
        "assembly_s": float(timings.assembly_s),
        "solve_s": float(timings.solve_s),
        "field_s": float(timings.field_s),
    }


def frequency_solve_timings_from_dict(raw: dict[str, Any] | None) -> FrequencySolveTimings:
    raw = raw or {}
    return FrequencySolveTimings(
        assembly_s=float(raw.get("assembly_s", 0.0)),
        solve_s=float(raw.get("solve_s", 0.0)),
        field_s=float(raw.get("field_s", 0.0)),
    )


def solver_diagnostics_to_dict(diagnostics: SolverDiagnostics | None) -> dict[str, Any] | None:
    if diagnostics is None:
        return None
    return {
        "convergence_info": diagnostics.convergence_info,
        "message": diagnostics.message,
        "backend": diagnostics.backend,
        "symmetry": diagnostics.symmetry,
        "regular_assembly_mode": diagnostics.regular_assembly_mode,
    }


def solver_diagnostics_from_dict(raw: dict[str, Any] | None) -> SolverDiagnostics | None:
    if raw is None:
        return None
    convergence_info = raw.get("convergence_info")
    return SolverDiagnostics(
        convergence_info=None if convergence_info is None else int(convergence_info),
        message=None if raw.get("message") is None else str(raw["message"]),
        backend=None if raw.get("backend") is None else str(raw["backend"]),
        symmetry=None if raw.get("symmetry") is None else str(raw["symmetry"]),
        regular_assembly_mode=(None if raw.get("regular_assembly_mode") is None else str(raw["regular_assembly_mode"])),
    )


def frequency_result_from_dict(raw: dict[str, Any]) -> FrequencyResult:
    source = raw.get(
        "phasor_convention", (raw.get("diagnostics") or {}).get("phasor_convention", LEGACY_PHASOR_CONVENTION)
    )
    convert_phasor(0j, source)

    def pressure(name):
        values = complex_ndarray_from_wire(raw.get(name))
        return None if values is None else convert_phasor(values, source)

    # Legacy impedance pairs were already serialized in standard audio convention.
    return FrequencyResult(
        freq_hz=float(raw["freq_hz"]),
        horizontal_spl_norm_db=ndarray_from_wire(raw["horizontal_spl_norm_db"]),
        vertical_spl_norm_db=ndarray_from_wire(raw["vertical_spl_norm_db"]),
        impedance=ndarray_from_wire(raw["impedance"]),
        horizontal_spl_db=ndarray_from_wire(raw.get("horizontal_spl_db")),
        vertical_spl_db=ndarray_from_wire(raw.get("vertical_spl_db")),
        sphere_spl_norm_db=ndarray_from_wire(raw.get("sphere_spl_norm_db")),
        channel_names=(None if raw.get("channel_names") is None else np.asarray(raw.get("channel_names"))),
        horizontal_pressure=pressure("horizontal_pressure"),
        vertical_pressure=pressure("vertical_pressure"),
        sphere_pressure=pressure("sphere_pressure"),
        timings=frequency_solve_timings_from_dict(raw.get("timings")),
        diagnostics=solver_diagnostics_from_dict(raw.get("diagnostics")),
    )


def solve_request_to_config_and_frequencies(raw: dict[str, Any]) -> tuple[SimulationConfig, np.ndarray]:
    if int(raw.get("schema_version", PROTOCOL_VERSION)) not in (1, PROTOCOL_VERSION):
        raise ValueError(f"Unsupported solve request schema_version {raw.get('schema_version')}.")
    if "config" not in raw:
        raise ValueError("Solve request must include config.")
    if "frequencies_hz" not in raw:
        raise ValueError("Solve request must include frequencies_hz.")
    return (
        simulation_config_from_dict(raw["config"]),
        np.asarray(raw["frequencies_hz"], dtype=np.float32),
    )


def solve_request_to_job_inputs(raw: dict[str, Any]) -> tuple[SimulationConfig, np.ndarray, list[dict[str, Any]]]:
    config, frequencies = solve_request_to_config_and_frequencies(raw)
    assets = raw.get("assets", [])
    if assets is None:
        assets = []
    if not isinstance(assets, list):
        raise ValueError("Solve request assets must be a list.")
    return config, frequencies, assets


def solve_request_from_config_and_frequencies(
    config: SimulationConfig,
    frequencies_hz: np.ndarray,
    *,
    include_assets: bool = False,
) -> dict[str, Any]:
    payload = {
        "schema_version": PROTOCOL_VERSION,
        "config": simulation_config_to_dict(config),
        "phasor_convention": SOLVER_PHASOR_CONVENTION,
        "frequencies_hz": ndarray_to_wire(np.asarray(frequencies_hz, dtype=np.float32)),
    }
    if include_assets:
        payload["assets"] = build_mesh_assets(config)
    return payload
