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
