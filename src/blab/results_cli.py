"""Read, synthesize, and extract quantities from an existing headless run."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from blab.phasor import SOLVER_PHASOR_CONVENTION
from blab.solve_results.artifact import ResultRun
from blab.solve_results.catalog import CATALOG_METRICS
from blab.solve_results.queries import json_values, plane_result, query_sample, report_result


def _write_csv(payload):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["frequency_hz", "quantity", "response", "unit", "indices", "excitation_port_id", "real", "imag"])
    for sample in payload["samples"]:
        data = sample["values"]
        real = np.asarray(data["real"] if isinstance(data, dict) else data)
        imag = np.asarray(data["imag"]) if isinstance(data, dict) else None
        for index in np.ndindex(real.shape):
            indices = dict(zip(sample["axes"], index, strict=True))
            excitation_index = indices.get("excitation", dict(payload["indices"]).get("excitation"))
            excitation_id = payload["excitation"]
            if excitation_index is not None:
                excitation_id = sample["excitation_port_ids"][int(excitation_index)]
            writer.writerow(
                [
                    sample["frequency_hz"],
                    payload["quantity"],
                    payload["response"],
                    sample["unit"],
                    json.dumps(dict(payload["indices"]) | indices),
                    excitation_id,
                    real[index],
                    imag[index] if imag is not None else None,
                ]
            )


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="List committed samples, quantities and domains")
    domain = commands.add_parser("domain", help="Read a coordinate or topology array by name")
    query = commands.add_parser("query", help="Extract a quantity by its artifact ID")
    report = commands.add_parser("report", help="Calculate a desktop metric from the saved result")
    plane = commands.add_parser("plane", help="Extract an interior, exterior, or combined observation plane")
    definition = plane.add_mutually_exclusive_group(required=True)
    definition.add_argument("--plane-file", type=Path, help="Plane JSON in saved-project format")
    definition.add_argument("--plane-id", help="Use a plane from the project snapshot")
    plane.add_argument(
        "--backend",
        choices=("beat_cpu", "beat_cuda", "beat_rocm", "beat_metal"),
        default="beat_cpu",
        help="Local BEAT backend for exterior field evaluation",
    )
    plane.add_argument("--julia-executable", default="julia")
    plane.add_argument("--pressure-only", action="store_true", help="Skip exterior gradients and velocity")
    plane.add_argument("--frequency", required=True, type=float)
    for command in (inspect, query, domain, report, plane):
        command.add_argument("run", type=Path)
        command.add_argument("--json", action="store_true", help="JSON output (default)")
    domain.add_argument("domain_id")
    domain.add_argument("field")
    domain.add_argument("--group", choices=("coordinates", "topology"))
    for command in (plane, report):
        command.add_argument("--format", choices=("json", "svg"), default="json")
    for command in (query, report):
        command.add_argument("--frequency", type=float, action="append", help="Requested frequency in Hz (repeatable)")
    query.add_argument("--format", choices=("json", "csv"), default="json")
    query.add_argument("quantity")
    for command in (query, plane):
        selection = command.add_mutually_exclusive_group()
        selection.add_argument("--excitation", help="Select one raw excitation port ID")
        selection.add_argument("--response", help="Synthesize system or channel:NAME using saved drive settings")
        command.add_argument(
            "--uncorrected", action="store_true", help="Explicitly disable saved flat-target correction"
        )
    query.add_argument("--index", nargs=2, metavar=("AXIS", "INDEX"), action="append", default=[])
    query.add_argument("--view", choices=("raw", "magnitude", "phase", "spl", "peak-excursion"), default="raw")
    report.add_argument("metric", choices=("normalized-impedance", "maximum-spl", "peak-excursion", *CATALOG_METRICS))
    inspect.add_argument(
        "--diagnostics", type=float, metavar="HZ", help="Include solver diagnostics for one committed sample"
    )
    report.add_argument(
        "--spherical", action="store_true", help="Use retained sphere samples for spinorama sound power"
    )
    report.add_argument("--response", help="Peak excursion drive (default: system)")
    report.add_argument(
        "--uncorrected", action="store_true", help="Omit saved flat-target correction for drive-dependent reports"
    )
    args = parser.parse_args(argv)
    try:
        run = ResultRun(args.run)
        if args.command == "inspect":
            payload = run.inspect() | {
                "channel_by_port": run.channel_by_port,
                "saved_planes": run.project["observation_planes"],
            }
            if args.diagnostics is not None:
                payload["diagnostics"] = {
                    "frequency_hz": args.diagnostics,
                    "values": run.metadata(args.diagnostics)["diagnostics"],
                }
        elif args.command == "plane":
            plane_payload = json.loads(args.plane_file.read_text(encoding="utf-8-sig")) if args.plane_file else None
            payload = plane_result(
                run,
                args.frequency,
                plane_id=args.plane_id,
                plane=plane_payload,
                excitation=args.excitation,
                response=args.response,
                uncorrected=args.uncorrected,
                backend=args.backend,
                julia_executable=args.julia_executable,
                pressure_only=args.pressure_only,
                output_format=args.format,
            )
        elif args.command == "domain":
            payload = {
                "domain": args.domain_id,
                "field": args.field,
                "values": json_values(run.domain_array(args.domain_id, args.field, args.group)),
            }
        else:
            frequencies = args.frequency or list(run.completed)
            if not frequencies:
                raise ValueError("Run has no committed frequencies.")
            payload = {"run": str(run.root), "status": run.manifest["status"], "samples": []}
            if args.command == "query":
                if args.uncorrected and not args.response:
                    raise ValueError("--uncorrected requires --response.")
                payload.update(
                    quantity=args.quantity,
                    view=args.view,
                    response=args.response,
                    excitation=args.excitation,
                    indices=args.index,
                    uncorrected=args.uncorrected,
                    phasor_convention=SOLVER_PHASOR_CONVENTION if args.response else run.manifest["phasor_convention"],
                )
                payload["samples"] = [
                    query_sample(
                        run,
                        hz,
                        args.quantity,
                        indices=args.index,
                        excitation=args.excitation,
                        response=args.response,
                        uncorrected=args.uncorrected,
                        view=args.view,
                    )
                    for hz in frequencies
                ]
                if args.format == "csv":
                    _write_csv(payload)
                    return
            else:
                payload = report_result(
                    run,
                    args.metric,
                    frequencies,
                    spherical=args.spherical,
                    response=args.response,
                    uncorrected=args.uncorrected,
                    output_format=args.format,
                )
        print(payload if isinstance(payload, str) else json.dumps(payload, allow_nan=False))
    except (ValueError, RuntimeError, OSError, KeyError, IndexError, TypeError) as exc:
        print(json.dumps({"error_type": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        raise SystemExit(1) from exc
