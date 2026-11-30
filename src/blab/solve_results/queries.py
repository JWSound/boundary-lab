"""Query and render committed results for the CLI and MCP."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from blab.observation_planes import ObservationPlane
from blab.phasor import SOLVER_PHASOR_CONVENTION, convert_phasor
from blab.solve_results.artifact import ResultRun
from blab.solve_results.catalog import CATALOG_METRICS, catalog_report
from blab.solve_results.derived import peak_excursion_mm, phase_deg, pressure_spl_db
from blab.solve_results.model import DIAPHRAGM_VELOCITY_ID
from blab.solve_results.plane_query import sample_plane
from blab.solve_results.reports import maximum_spl, normalized_impedance


def json_values(array: Any) -> Any:
    values = np.asarray(array)

    if np.iscomplexobj(values):
        return {"real": json_values(values.real), "imag": json_values(values.imag)}

    if np.issubdtype(values.dtype, np.floating):
        return np.where(np.isfinite(values), values, None).tolist()
    return values.tolist()


def query_sample(
    run: ResultRun,
    hz: float,
    quantity: str,
    *,
    indices: Iterable[tuple[str, int | str]] = (),
    excitation: str | None = None,
    response: str | None = None,
    uncorrected: bool = False,
    view: str = "raw",
) -> dict[str, Any]:
    """Read one committed frequency with optional selectors and representation."""
    q, axes, values, meta = run.sample(
        hz,
        quantity,
        excitation=excitation,
        response=response,
        uncorrected=uncorrected,
    )
    axes = list(axes)
    for axis_name, raw_index in indices:
        if axis_name not in axes:
            raise ValueError(f"Unknown or already selected axis {axis_name!r}.")
        axis = axes.index(axis_name)
        index = int(raw_index)

        if not 0 <= index < values.shape[axis]:
            raise ValueError(f"Index {index} outside axis {axis_name!r}.")
        values = np.take(values, index, axis=axis)
        axes.pop(axis)
    unit = q["unit"]

    if view == "spl":
        if unit != "Pa":
            raise ValueError("SPL requires pressure in Pa.")
        values, unit = pressure_spl_db(values), "dB re 20 uPa"
    elif view == "peak-excursion":
        if q["quantity"] != "diaphragm_velocity" or unit != "m/s":
            raise ValueError("Peak excursion requires RMS diaphragm velocity.")
        values, unit = peak_excursion_mm(values, meta["freq_hz"]), "mm"
    elif view == "phase":
        if response is None:
            values = convert_phasor(values, run.manifest["phasor_convention"])
        values, unit = phase_deg(values), "deg"
    elif view == "magnitude":
        values = np.abs(values)
    return {
        "frequency_hz": meta["freq_hz"],
        "excitation_port_ids": meta["excitation_port_ids"],
        "axes": axes,
        "target_id": q["target_id"],
        "metadata": q["metadata"],
        "unit": unit,
        "values": json_values(values),
    }


def plane_result(
    run: ResultRun,
    frequency: float,
    *,
    plane_id: str | None = None,
    plane: object = None,
    excitation: str | None = None,
    response: str | None = None,
    uncorrected: bool = False,
    backend: str = "beat_cpu",
    julia_executable: str = "julia",
    pressure_only: bool = False,
    output_format: str = "json",
) -> dict[str, Any] | str:
    """Evaluate an inline or saved observation plane."""

    if plane_id is None:
        raw = plane
    else:
        raw = next((item for item in run.project.get("observation_planes", []) if item["id"] == plane_id), None)

    definition = ObservationPlane.from_payload(raw)

    if definition is None:
        raise ValueError("Missing or invalid observation plane definition.")
    response = None if excitation else response or definition.response_id

    if uncorrected and not response:
        raise ValueError("--uncorrected requires a synthesized response.")

    if (
        pressure_only
        and definition.plane_type.value != "interior"
        and definition.display.value in {"flow_arrows", "particle_velocity"}
        and output_format == "svg"
    ):
        raise ValueError("Velocity and flow figures require exterior gradients. Omit --pressure-only.")
    arrays = sample_plane(
        run,
        definition,
        frequency,
        excitation,
        response,
        uncorrected,
        backend=backend,
        julia=julia_executable,
        pressure_only=pressure_only,
    )

    if output_format == "svg":
        from blab.solve_results.figures import plane_figure, svg

        return svg(plane_figure(definition, arrays, run.completed[frequency]["freq_hz"]))
    return {
        "run": str(run.root),
        "status": run.manifest["status"],
        "plane": definition.to_payload(),
        "shape_yx": definition.sample_shape[::-1],
        "frequency_hz": run.completed[frequency]["freq_hz"],
        "response": response,
        "excitation": excitation,
        "uncorrected": uncorrected,
        "phasor_convention": SOLVER_PHASOR_CONVENTION,
        "exterior_backend": backend if definition.plane_type.value != "interior" else None,
        "exterior_pressure_only": pressure_only,
        "fields": {name: json_values(values) for name, values in arrays.items()},
    }


def report_result(
    run: ResultRun,
    metric: str,
    frequencies: list[float],
    *,
    spherical: bool = False,
    response: str | None = None,
    uncorrected: bool = False,
    output_format: str = "json",
) -> dict[str, Any] | str | bytes:
    """Calculate a desktop metric from saved results and optionally render it."""
    payload = {"run": str(run.root), "status": run.manifest["status"], "samples": [], "metric": metric}

    if spherical and metric != "spinorama":
        raise ValueError("--spherical applies to the spinorama report.")

    if metric == "electrical-impedance" and uncorrected:
        raise ValueError("Electrical impedance is a raw voltage-basis quantity. Omit --uncorrected.")

    if metric in CATALOG_METRICS:
        if response:
            raise ValueError("These desktop reports use saved channels and expose their named traces.")
        data = catalog_report(run, metric, frequencies, uncorrected=uncorrected, spherical=spherical)

        if output_format in {"svg", "png"}:
            from blab.solve_results.figures import catalog_figure

            return _report_image(catalog_figure(metric, data), output_format)
        for quantity in data["quantities"].values():
            quantity["values"] = json_values(quantity["values"])
        return {
            "run": str(run.root),
            "status": run.manifest["status"],
            "metric": metric,
            "uncorrected": uncorrected,
            "requested_frequencies_hz": frequencies,
            **data,
        }

    if metric != "peak-excursion" and (response or uncorrected):
        raise ValueError("Drive selection and correction apply to peak-excursion reports.")
    for hz in frequencies:
        if metric == "peak-excursion":
            q, _, velocity, meta = run.sample(
                hz, DIAPHRAGM_VELOCITY_ID, response=response or "system", uncorrected=uncorrected
            )
            ids = q["metadata"].get("component_ids") or run.domain_array(q["target_id"], "component_id").tolist()
            values = peak_excursion_mm(velocity, meta["freq_hz"])
            info = {
                "component_ids": ids,
                "unit": "mm",
                "response": response or "system",
                "uncorrected": uncorrected,
            }
        elif metric == "maximum-spl":
            info, values = maximum_spl(run, hz)
        else:
            info, values = normalized_impedance(run, hz)
        payload["samples"].append(info | {"frequency_hz": run.completed[hz]["freq_hz"], "values": json_values(values)})

    if output_format in {"svg", "png"}:
        from blab.solve_results.figures import metric_figure

        return _report_image(metric_figure(metric, payload["samples"]), output_format)
    return payload


def _report_image(figure, format):
    from io import BytesIO

    from blab.solve_results.figures import svg

    if format == "svg":
        return svg(figure)

    image = BytesIO()
    figure.savefig(image, format="png")
    return image.getvalue()
