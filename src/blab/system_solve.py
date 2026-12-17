"""Qt-free construction and normalization of physical-system solve requests."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from blab.acoustic_impedance import normalization_records
from blab.config import normalize_symmetry
from blab.exterior_preparation import prepare_exterior_system
from blab.live import build_log_frequencies, order_frequencies_for_live_plotting
from blab.observation_planes import ObservationPlane, ObservationPlaneType
from blab.physical_compiler import PhysicalSystemCompiler
from blab.physical_model import (
    BoundaryKind,
    ComponentKind,
    PhysicalSolveKind,
    PhysicalSystem,
    infer_physical_solve_kind,
)
from blab.solve_results import (
    BEM_BOUNDARY_DOMAIN_ID,
    BEM_BOUNDARY_NEUMANN_ID,
    BEM_BOUNDARY_PRESSURE_ID,
    DIAPHRAGM_VELOCITY_ID,
    FEM_NODAL_PRESSURE_ID,
    FEM_VOLUME_DOMAIN_ID,
    HORIZONTAL_POLAR_DOMAIN_ID,
    HORIZONTAL_POLAR_PRESSURE_ID,
    INTERFACE_DOMAIN_ID,
    INTERFACE_VELOCITY_ID,
    RADIATION_IMPEDANCE_ID,
    RADIATOR_DOMAIN_ID,
    SPHERE_DOMAIN_ID,
    SPHERE_PRESSURE_ID,
    TRANSDUCER_DOMAIN_ID,
    VERTICAL_POLAR_DOMAIN_ID,
    VERTICAL_POLAR_PRESSURE_ID,
    VOICE_COIL_CURRENT_ID,
    ResultDomain,
    bem_boundary_result_domain,
    fem_volume_result_domain,
)
from blab.solve_results.model import INTERFACE_RADIATION_ID, RADIATION_SOURCE_DOMAIN_ID
from blab.solvers.coupled_backend import validate_solve_plan
from blab.solvers.registry import (
    backend_condenses_fem_interior,
    normalize_backend_id,
    supports_physical_system_solves,
)
from blab.source_motion import prescribed_source_parameters
from blab.system_contract import OutputRequest, QuantityResult, SystemFrequencyResult, SystemSolveRequest


@dataclass(frozen=True)
class PreparedSystemSolve:
    """Prepared physical-system solve plus the metadata used by result consumers."""

    request: SystemSolveRequest
    backend_id: str
    solve_kind: PhysicalSolveKind
    polar_angle_deg: np.ndarray
    excitation_channel_names: np.ndarray
    excitation_component_names: np.ndarray
    horizontal_count: int
    vertical_count: int
    sphere_metadata: dict[str, np.ndarray] | None = None
    result_domains: tuple[ResultDomain, ...] = ()
    remote_options: dict[str, str] | None = field(default=None, repr=False)
    cuda_worker_reuse: bool = False
    pattern_band_hz: tuple[float, float] | None = None
    package_boundary_solve: bool = False


def prepare_system_solve(
    system: PhysicalSystem,
    *,
    freq_min_hz: float,
    freq_max_hz: float,
    freq_count: int,
    observation_distance_m: float,
    polar_angle_step_deg: float,
    spherical_sampling_enabled: bool = False,
    spherical_sampling_points: int = 0,
    component_channel_by_id: dict[str, str] | None = None,
    backend_id: str = "beat_cpu",
    symmetry_mode: str = "off",
    observation_planes: tuple[ObservationPlane, ...] = (),
    remote_options: dict[str, str] | None = None,
    stitch_exterior_meshes: bool = False,
    stitch_tolerance_mm: float = 2.0,
    progress: Callable[[str], None] | None = None,
    cuda_worker_reuse: bool = False,
) -> PreparedSystemSolve:
    """Compile an editable physical system and request application observation fields."""

    report = progress or (lambda _message: None)
    symmetry = normalize_symmetry(symmetry_mode)
    if backend_id == "beat_remote":
        observation_planes = ()
    if any(boundary.kind == BoundaryKind.UNUSED for boundary in system.boundaries):
        raise ValueError("The coupled solver does not yet support unused surface groups.")
    if stitch_exterior_meshes:
        report("Preparing exterior interfaces...")
        system = prepare_exterior_system(
            system,
            stitch_tolerance_mm=stitch_tolerance_mm,
            symmetry_mode=symmetry,
        )
    report("Compiling physical system...")
    compiled = PhysicalSystemCompiler().compile(system, symmetry_mode=symmetry)
    report("Preparing result domains...")
    impedance_normalization = normalization_records(compiled.metadata)
    solve_kind = infer_physical_solve_kind(system)
    has_exterior = solve_kind != PhysicalSolveKind.INTERIOR_FEM
    frequencies = build_log_frequencies(
        float(min(freq_min_hz, freq_max_hz)),
        float(max(freq_min_hz, freq_max_hz)),
        int(freq_count),
    )
    ordered = order_frequencies_for_live_plotting(frequencies)
    if has_exterior:
        angles, horizontal, vertical = _polar_observation_points(
            distance_m=float(observation_distance_m),
            step_deg=float(polar_angle_step_deg),
        )
        point_blocks = [horizontal, vertical]
        observation_domains = [
            {
                "id": HORIZONTAL_POLAR_DOMAIN_ID,
                "quantity_id": HORIZONTAL_POLAR_PRESSURE_ID,
                "offset": 0,
                "count": len(horizontal),
            },
            {
                "id": VERTICAL_POLAR_DOMAIN_ID,
                "quantity_id": VERTICAL_POLAR_PRESSURE_ID,
                "offset": len(horizontal),
                "count": len(vertical),
            },
        ]
        result_domains = [
            ResultDomain(
                id=HORIZONTAL_POLAR_DOMAIN_ID,
                kind="polar_observation",
                dimensions=("observation",),
                coordinates={"points_m": horizontal, "angle_deg": angles},
                metadata={"plane": "horizontal"},
            ),
            ResultDomain(
                id=VERTICAL_POLAR_DOMAIN_ID,
                kind="polar_observation",
                dimensions=("observation",),
                coordinates={"points_m": vertical, "angle_deg": angles},
                metadata={"plane": "vertical"},
            ),
        ]
    else:
        angles = np.empty(0, dtype=np.float32)
        horizontal = np.empty((0, 3), dtype=float)
        vertical = np.empty((0, 3), dtype=float)
        point_blocks = []
        observation_domains = []
        result_domains = []
    if solve_kind == PhysicalSolveKind.EXTERIOR_BEM:
        result_domains.append(exterior_radiator_domain(compiled, [p.id for p in compiled.excitation_ports]))
    sphere_metadata = None
    if spherical_sampling_enabled and has_exterior:
        sphere, sphere_metadata = _fibonacci_sphere_points(
            max(int(spherical_sampling_points), 1),
            float(observation_distance_m),
        )
        sphere_offset = sum(len(block) for block in point_blocks)
        point_blocks.append(sphere)
        observation_domains.append(
            {
                "id": SPHERE_DOMAIN_ID,
                "quantity_id": SPHERE_PRESSURE_ID,
                "offset": sphere_offset,
                "count": len(sphere),
            }
        )
        result_domains.append(
            ResultDomain(
                id=SPHERE_DOMAIN_ID,
                kind="spherical_observation",
                dimensions=("observation",),
                coordinates={"points_m": sphere, **sphere_metadata},
            )
        )
    points = np.vstack(point_blocks) if point_blocks else np.empty((0, 3), dtype=float)

    components = {component.id: component for component in compiled.components}
    port_ids = tuple(port.id for port in compiled.excitation_ports)
    if not port_ids:
        raise ValueError("Add at least one source component before solving.")
    channel_names = []
    component_names = []
    channel_by_component = component_channel_by_id or {}
    for port in compiled.excitation_ports:
        component = components[port.component_id]
        channel_names.append(str(channel_by_component.get(component.id, "main")))
        component_names.append(component.name)

    normalized_backend_id = normalize_backend_id(backend_id)
    if not supports_physical_system_solves(normalized_backend_id):
        raise ValueError("Physical-system solves require BEAT Engine.")
    outputs = []
    if has_exterior:
        outputs.append(
            OutputRequest(
                id="ui:exterior-pressure",
                quantity="exterior_pressure",
                options={
                    "points_m": points.tolist(),
                    "observation_domains": observation_domains,
                },
            )
        )
    if solve_kind == PhysicalSolveKind.EXTERIOR_BEM:
        matrix = any(c.kind == ComponentKind.ELECTRODYNAMIC_TRANSDUCER for c in compiled.components)
        outputs.append(
            OutputRequest(
                id=RADIATION_IMPEDANCE_ID,
                quantity="radiation_impedance_matrix" if matrix else "radiation_impedance",
                target_ids=() if matrix else (RADIATOR_DOMAIN_ID,),
            )
        )
    retain_interior_field = solve_kind == PhysicalSolveKind.INTERIOR_FEM or any(
        plane.plane_type in {ObservationPlaneType.INTERIOR, ObservationPlaneType.COMBINED}
        for plane in observation_planes
    )
    retain_exterior_field = any(
        plane.plane_type in {ObservationPlaneType.EXTERIOR, ObservationPlaneType.COMBINED}
        for plane in observation_planes
    )
    if solve_kind == PhysicalSolveKind.EXTERIOR_BEM and retain_interior_field:
        raise ValueError("Exterior-only systems support Exterior observation planes only.")
    if solve_kind == PhysicalSolveKind.INTERIOR_FEM and retain_exterior_field:
        raise ValueError("Interior-only systems support Interior observation planes only.")
    if retain_exterior_field:
        outputs.extend(
            (
                OutputRequest(
                    id=BEM_BOUNDARY_PRESSURE_ID,
                    quantity="bem_boundary_pressure",
                    target_ids=(BEM_BOUNDARY_DOMAIN_ID,),
                ),
                OutputRequest(
                    id=BEM_BOUNDARY_NEUMANN_ID,
                    quantity="bem_boundary_neumann",
                    target_ids=(BEM_BOUNDARY_DOMAIN_ID,),
                ),
            )
        )
        result_domains.append(bem_boundary_result_domain(compiled, symmetry=symmetry))
    if retain_interior_field:
        outputs.append(
            OutputRequest(
                id=FEM_NODAL_PRESSURE_ID,
                quantity="fem_nodal_pressure",
                target_ids=(FEM_VOLUME_DOMAIN_ID,),
            )
        )
        result_domains.append(fem_volume_result_domain(compiled, symmetry=symmetry))
    transducers = [
        component for component in compiled.components if component.kind == ComponentKind.ELECTRODYNAMIC_TRANSDUCER
    ]
    if transducers:
        result_domains.append(
            ResultDomain(
                id=TRANSDUCER_DOMAIN_ID,
                kind="component_collection",
                dimensions=("transducer",),
                coordinates={
                    "component_id": np.asarray([component.id for component in transducers]),
                    "name": np.asarray([component.name for component in transducers]),
                }
                | _impedance_area_coordinates(transducers, impedance_normalization),
            )
        )
        outputs.extend(
            [
                OutputRequest(
                    id=DIAPHRAGM_VELOCITY_ID,
                    quantity="diaphragm_velocity",
                    target_ids=(TRANSDUCER_DOMAIN_ID,),
                ),
                OutputRequest(
                    id=VOICE_COIL_CURRENT_ID,
                    quantity="voice_coil_current",
                    target_ids=(TRANSDUCER_DOMAIN_ID,),
                ),
            ]
        )

    is_coupled = solve_kind == PhysicalSolveKind.COUPLED_BEM_FEM
    if is_coupled and compiled.interfaces:
        result_domains.append(
            ResultDomain(
                id=INTERFACE_DOMAIN_ID,
                kind="interface_collection",
                dimensions=("interface",),
                coordinates={
                    "interface_id": np.asarray([item.id for item in compiled.interfaces]),
                    "name": np.asarray([item.name for item in compiled.interfaces]),
                },
            )
        )
        outputs.append(
            OutputRequest(
                id=INTERFACE_VELOCITY_ID,
                quantity="interface_average_normal_velocity",
                target_ids=(INTERFACE_DOMAIN_ID,),
            )
        )
    if is_coupled and compiled.interfaces:
        exterior_ids = {region.id for region in compiled.regions if region.kind.value == "unbounded_air"}
        has_other = any(
            boundary.region_id in exterior_ids and boundary.kind == BoundaryKind.MOVING
            for boundary in compiled.boundaries
        )
        source_ids = [item.id for item in compiled.interfaces]
        source_names = [item.name for item in compiled.interfaces]
        if has_other:
            source_ids.append("radiation:other-exterior")
            source_names.append("Other exterior sources")
        source_ids.append("radiation:total")
        source_names.append("Combined")
        radiation_point = [[0.0, 0.0, float(observation_distance_m)]]
        result_domains.append(
            ResultDomain(
                id=RADIATION_SOURCE_DOMAIN_ID,
                kind="radiation_source_collection",
                dimensions=("radiation_source",),
                coordinates={"source_id": np.asarray(source_ids), "name": np.asarray(source_names)},
                metadata={"points_m": radiation_point},
            )
        )
        outputs.append(
            OutputRequest(
                id=INTERFACE_RADIATION_ID,
                quantity="interface_radiated_pressure",
                target_ids=(RADIATION_SOURCE_DOMAIN_ID,),
                options={"points_m": radiation_point},
            )
        )
    has_fem = solve_kind != PhysicalSolveKind.EXTERIOR_BEM
    request = SystemSolveRequest(
        compiled_system=compiled,
        frequencies_hz=tuple(float(value) for value in ordered),
        excitation_port_ids=port_ids,
        outputs=tuple(outputs),
        solver_options={
            "quadrature_order": 2 if has_fem else 4,
            "singular_order": 2 if has_fem else 4,
            "validation_diagnostics": False,
            "cache_frequency_invariant": True,
            "static_condensation": is_coupled and backend_condenses_fem_interior(normalized_backend_id),
            "symmetry": symmetry,
        },
    )
    validate_solve_plan(request)
    return PreparedSystemSolve(
        cuda_worker_reuse=cuda_worker_reuse,
        remote_options=remote_options,
        request=request,
        backend_id=normalized_backend_id,
        solve_kind=solve_kind,
        polar_angle_deg=angles,
        excitation_channel_names=np.asarray(channel_names),
        excitation_component_names=np.asarray(component_names),
        horizontal_count=len(horizontal),
        vertical_count=len(vertical),
        sphere_metadata=sphere_metadata,
        result_domains=tuple(result_domains),
    )


def exterior_radiator_domain(compiled, port_ids) -> ResultDomain:
    """BEAT solves every driver but only requested ideal motion columns."""
    driven = {port.component_id for port in compiled.excitation_ports if port.id in port_ids}
    components = [c for c in compiled.components if c.kind == ComponentKind.ELECTRODYNAMIC_TRANSDUCER or c.id in driven]
    return ResultDomain(
        id=RADIATOR_DOMAIN_ID,
        kind="component_collection",
        dimensions=("radiator",),
        coordinates={
            "component_id": np.asarray([c.id for c in components]),
            "name": np.asarray([c.name for c in components]),
        }
        | _impedance_area_coordinates(components, normalization_records(compiled.metadata)),
    )


def _impedance_area_coordinates(components, records) -> dict[str, np.ndarray]:
    if not components or any(component.id not in records for component in components):
        return {}
    selected = [records[component.id] for component in components]
    return {
        "effective_area_m2": np.asarray([record.effective_area_m2 for record in selected], dtype=np.float64),
        "positive_side_area_m2": np.asarray([record.positive_side_area_m2 for record in selected], dtype=np.float64),
        "negative_side_area_m2": np.asarray([record.negative_side_area_m2 for record in selected], dtype=np.float64),
        "relative_side_mismatch": np.asarray(
            [np.nan if record.relative_side_mismatch is None else record.relative_side_mismatch for record in selected],
            dtype=np.float64,
        ),
    }


def prepare_coupled_ui_solve(*args, **kwargs) -> PreparedSystemSolve:
    """Compatibility name for callers that predate exterior system solves."""

    return prepare_system_solve(*args, **kwargs)


def supports_exterior_system_protocol(
    system: PhysicalSystem,
    *,
    backend_id: str,
    stitch_exterior_meshes: bool,
) -> bool:
    """Return whether an exterior project can use the local system worker."""

    if not supports_physical_system_solves(backend_id):
        return False
    try:
        if infer_physical_solve_kind(system) != PhysicalSolveKind.EXTERIOR_BEM:
            return False
    except ValueError:
        return False
    if any(boundary.kind not in {BoundaryKind.RIGID, BoundaryKind.MOVING} for boundary in system.boundaries):
        return False
    if any(boundary.parameters for boundary in system.boundaries):
        return False
    if any(region.loss_model for region in system.regions):
        return False
    for component in system.components:
        if component.kind == ComponentKind.ELECTRODYNAMIC_TRANSDUCER:
            continue
        if component.kind != ComponentKind.IDEAL_VELOCITY_SOURCE:
            return False
        try:
            prescribed_source_parameters(component.parameters)
        except ValueError:
            return False
    return True


def canonicalize_observation_result(
    prepared: PreparedSystemSolve,
    result: SystemFrequencyResult,
) -> SystemFrequencyResult:
    """Convert BEAT pressure blocks and radiation matrices to application quantities."""

    # The legacy exterior output skips voltage-driven radiators. For a LEM
    # solve extract self loads from the unit-motion matrix, independent of
    # the subset of voltage ports driven and of any lumped rear chamber.
    for item in result.quantities:
        if item.id != RADIATION_IMPEDANCE_ID or item.quantity != "radiation_impedance_matrix":
            continue
        domain = next(d for d in prepared.result_domains if d.id == RADIATOR_DOMAIN_ID)
        ids = domain.coordinates["component_id"].tolist()
        matrix = np.asarray(item.values)
        if (
            item.axes != ("receiver_component", "source_component")
            or matrix.shape != (len(ids), len(ids))
            or list(item.metadata.get("component_ids", ())) != ids
        ):
            raise ValueError("Exterior radiation matrix does not match compiled component order.")
        diagonal = replace(
            item,
            quantity="radiation_impedance",
            target_id=RADIATOR_DOMAIN_ID,
            axes=("radiator",),
            values=matrix.diagonal().copy(),
            metadata={"component_ids": ids, "source_quantity": item.quantity},
        )
        result = replace(result, quantities=tuple(diagonal if q is item else q for q in result.quantities))
    combined = next((item for item in result.quantities if item.id == "ui:exterior-pressure"), None)
    if combined is None:
        return result
    pressure = np.asarray(combined.values)
    if pressure.ndim != 2:
        raise ValueError("Exterior pressure must have shape (excitation, observation).")
    output = next(item for item in prepared.request.outputs if item.id == "ui:exterior-pressure")
    domains = output.options.get("observation_domains", ())
    quantities = [item for item in result.quantities if item.id != combined.id]
    for domain in domains:
        offset = int(domain["offset"])
        count = int(domain["count"])
        quantities.append(
            QuantityResult(
                id=str(domain["quantity_id"]),
                quantity=combined.quantity,
                unit=combined.unit,
                values=pressure[:, offset : offset + count],
                target_id=str(domain["id"]),
                axes=combined.axes,
                metadata={"source_output_id": combined.id},
            )
        )
    return replace(result, quantities=tuple(quantities))


def _polar_observation_points(
    *,
    distance_m: float,
    step_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if distance_m <= 0.0:
        raise ValueError("Polar observation distance must be greater than zero.")
    if step_deg <= 0.0:
        raise ValueError("Polar angle step must be greater than zero.")
    angles = np.arange(-180.0, 180.0 + 0.5 * step_deg, step_deg, dtype=np.float32)
    angles = np.clip(angles, -180.0, 180.0)
    radians = np.deg2rad(angles.astype(float))
    horizontal = distance_m * np.column_stack([np.sin(radians), np.zeros_like(radians), np.cos(radians)])
    vertical = distance_m * np.column_stack([np.zeros_like(radians), np.sin(radians), np.cos(radians)])
    return angles, horizontal, vertical


def _fibonacci_sphere_points(
    count: int,
    distance_m: float,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    indices = np.arange(count, dtype=float)
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    z = 1.0 - 2.0 * (indices + 0.5) / count
    radius_xy = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = golden_angle * indices
    x = radius_xy * np.cos(phi)
    y = radius_xy * np.sin(phi)
    points = distance_m * np.column_stack([x, y, z])
    return points, {
        "r_distance_m": np.full(count, distance_m, dtype=np.float32),
        "theta_polar_rad": np.arccos(np.clip(z, -1.0, 1.0)).astype(np.float32),
        "phi_azimuth_rad": np.arctan2(y, x).astype(np.float32),
    }


__all__ = [
    "PreparedSystemSolve",
    "canonicalize_observation_result",
    "prepare_coupled_ui_solve",
    "prepare_system_solve",
    "supports_exterior_system_protocol",
    "exterior_radiator_domain",
]
