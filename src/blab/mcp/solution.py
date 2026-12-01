"""MCP queries for canonical results held by desktop and project packages."""

from __future__ import annotations

import numpy as np

from blab.solve_results.queries import json_values


def solution_summary(solution):
    if solution is None:
        raise ValueError("The project does not contain canonical solved results.")

    return {
        "run_id": solution.run_id,
        "state": solution.status,
        "frequencies_hz": json_values(solution.frequencies_hz),
        "completion_mask": json_values(solution.completion_mask),
        "excitation_ids": list(solution.excitation_ids),
        "phasor_convention": solution.provenance.phasor_convention,
        "quantities": {
            key: {
                "quantity": item.quantity,
                "unit": item.unit,
                "axes": list(item.dimensions),
                "domain_id": item.domain_id,
                "shape": list(item.values.shape),
                "available_frequency_mask": json_values(item.available_frequency_mask),
            }
            for key, item in solution.quantities.items()
        },
        "domains": {
            key: {
                "kind": item.kind,
                "axes": list(item.dimensions),
                "coordinates": list(item.coordinates),
                "topology": list(item.topology),
            }
            for key, item in solution.domains.items()
        },
    }


def solution_quantity(solution, quantity, frequency_hz, domain_id, field):
    if solution is None:
        raise ValueError("The project does not contain canonical solved results.")

    if domain_id is not None:
        if quantity or field is None:
            raise ValueError("Choose a quantity or a domain field.")

        domain = solution.domains[domain_id]
        values = (domain.coordinates | domain.topology)[field]
        return {"domain_id": domain_id, "field": field, "values": json_values(values)}

    if not quantity or frequency_hz is None:
        raise ValueError("Supply a quantity ID and an exact frequency.")

    item = solution.quantity(quantity)
    indices = np.flatnonzero(solution.frequencies_hz == frequency_hz)
    if not len(indices) or not item.available_frequency_mask[indices[0]]:
        raise ValueError("No committed sample of this quantity at the requested frequency.")

    return {
        "quantity_id": quantity,
        "frequency_hz": frequency_hz,
        "axes": list(item.dimensions[1:]),
        "unit": item.unit,
        "domain_id": item.domain_id,
        "values": json_values(item.values[indices[0]]),
    }


def directivity_summary(dataset, frequencies_hz, angles_deg, channels):
    from blab.channel_synthesis import complex_reference_pressure
    from blab.phasor import SOLVER_PHASOR_CONVENTION
    from blab.polar_channels import finite_pressure_spl

    if dataset is None or not dataset.results or (basis := dataset.polar_channel_basis()) is None:
        raise ValueError("Directivity requires saved polar observations with channel-basis pressure.")

    selected = frozenset(basis.names if channels is None else channels)

    if not selected or not selected.issubset(basis.names):
        raise ValueError(f"Select one or more channels from {list(basis.names)}.")

    requested = list(basis.freq_hz) if frequencies_hz is None else frequencies_hz
    angles = basis.angle_deg

    if not np.all(np.isfinite(requested)) or any(hz <= 0 for hz in requested):
        raise ValueError("Requested frequencies must be positive and finite.")

    if not np.all(np.isfinite(angles_deg)) or any(not -180 <= angle <= 180 for angle in angles_deg):
        raise ValueError("Requested angles must be between −180 and 180 degrees.")

    horizontal, vertical = basis.sum(selected)

    if len(angles) < 2 or horizontal.shape[1] != len(angles) or vertical.shape[1] != len(angles):
        raise ValueError("Directivity requires both horizontal and vertical polar observations.")

    def plane(values):
        axis = complex_reference_pressure(values, angles, 0)
        on_axis_db = float(finite_pressure_spl(axis))
        relative = finite_pressure_spl(values) - on_axis_db

        def crossing(positive):
            side = angles > 0 if positive else angles < 0
            distances = np.abs(angles[side])
            levels = relative[side]

            if not positive:
                distances, levels = distances[::-1], levels[::-1]

            below = np.flatnonzero(levels <= -6)

            if not below.size:
                return None

            i = below[0]
            inside = (0.0, 0.0) if i == 0 else (distances[i - 1], levels[i - 1])
            return float(np.interp(-6, (levels[i], inside[1]), (distances[i], inside[0])))

        left, right = crossing(False), crossing(True)
        pressures = np.array([complex_reference_pressure(values, angles, angle) for angle in angles_deg])
        levels = finite_pressure_spl(pressures)
        return {
            "on_axis_db_spl": on_axis_db,
            "beamwidth_deg": None if left is None or right is None else left + right,
            "pressure_pa": json_values(pressures),
            "spl_db": json_values(levels),
            "relative_db": json_values(levels - on_axis_db),
        }

    samples = []
    for hz in requested:
        i = int(np.argmin(np.abs(basis.freq_hz - hz)))
        samples.append(
            {
                "requested_hz": float(hz),
                "frequency_hz": float(basis.freq_hz[i]),
                "horizontal": plane(horizontal[i]),
                "vertical": plane(vertical[i]),
            }
        )
    return {
        "channels": sorted(selected),
        "angles_deg": angles_deg,
        "beamwidth_threshold_db": -6,
        "observation_distance_m": dataset.polar_observation_distance_m,
        "phasor_convention": SOLVER_PHASOR_CONVENTION,
        "samples": samples,
    }


def packaged_session(run):
    """Materialize the portable part of an artifact for the project archive."""
    from dataclasses import replace
    from types import SimpleNamespace

    from blab.phasor import SOLVER_PHASOR_CONVENTION
    from blab.project.result_io import SESSION_FIELDS
    from blab.solve_results.catalog import catalog_dataset
    from blab.solve_results.model import (
        HORIZONTAL_POLAR_DOMAIN_ID,
        SPHERE_DOMAIN_ID,
        VERTICAL_POLAR_DOMAIN_ID,
        ResultDomain,
        SolvedSystemBuilder,
        SolveProvenance,
    )
    from blab.system_contract import compiled_system_from_dict

    manifest = run.manifest
    domains = []
    for key, domain in run.domains.items():
        domains.append(
            ResultDomain(
                id=key,
                kind=domain["kind"],
                dimensions=tuple(domain["dimensions"]),
                coordinates={field: run.domain_array(key, field, "coordinates") for field in domain["coordinates"]},
                topology={field: run.domain_array(key, field, "topology") for field in domain["topology"]},
                metadata=domain["metadata"],
            )
        )
    builder = SolvedSystemBuilder(
        frequencies_hz=manifest["frequencies_hz"],
        excitation_ids=manifest["excitation_port_ids"],
        provenance=SolveProvenance(
            backend_id=manifest["backend_id"],
            solve_kind=manifest["solve_kind"],
            solver_options=manifest["solver_options"],
            started_at_utc=manifest["started_at_utc"],
        ),
        domains=domains,
        compiled_system=compiled_system_from_dict(run.system),
    )
    for frequency in run.completed:
        meta = run.metadata(frequency)
        result = run.frequency_result(frequency, [item["id"] for item in meta["quantities"]])
        order = [result.excitation_port_ids.index(port) for port in builder.excitation_ids]
        quantities = tuple(
            replace(item, values=np.take(item.values, order, axis=item.axes.index("excitation")))
            if "excitation" in item.axes
            else item
            for item in result.quantities
        )
        builder.add(
            replace(
                result,
                quantities=quantities,
                excitation_port_ids=builder.excitation_ids,
                diagnostics=result.diagnostics | {"phasor_convention": SOLVER_PHASOR_CONVENTION},
            )
        )

    solved = builder.finalize(status=manifest["status"])
    live = None
    if HORIZONTAL_POLAR_DOMAIN_ID in run.domains and set(run.channel_by_port) == set(solved.excitation_ids):
        mode = "horizontal-isobar" if VERTICAL_POLAR_DOMAIN_ID in run.domains else "on-axis-frequency-response"
        live, _, _ = catalog_dataset(run, mode, sorted(run.completed), spherical=SPHERE_DOMAIN_ID in run.domains)
    values = dict.fromkeys(SESSION_FIELDS)
    values.update(
        solved_system=solved,
        live_dataset=live,
        use_final_isobar_resolution=solved.complete,
        voltage_channel_names=live.voltage_channel_names if live is not None else frozenset(),
        acoustic_impedance_density_kg_per_m3=1.21,
        acoustic_impedance_sound_speed_m_per_s=343.0,
    )
    return SimpleNamespace(**values)
