"""Result sessions kept by Snapshot entries: capture, copy and Compact reduction."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from blab.live import LiveSolveDataset
from blab.project.result_io import SESSION_FIELDS
from blab.solve_results.model import (
    BEM_BOUNDARY_NEUMANN_ID,
    BEM_BOUNDARY_PRESSURE_ID,
    FEM_NODAL_PRESSURE_ID,
    SolvedSystem,
)

PRESSURE_FIELD_IDS = frozenset({FEM_NODAL_PRESSURE_ID, BEM_BOUNDARY_PRESSURE_ID, BEM_BOUNDARY_NEUMANN_ID})


def session_results(session: Any) -> dict[str, Any]:
    """The ``SESSION_FIELDS`` of a session object or mapping, with its own live dataset."""

    get = session.get if isinstance(session, Mapping) else lambda name: getattr(session, name, None)
    return copy_results({name: get(name) for name in SESSION_FIELDS})


def copy_results(results: Mapping[str, Any]) -> dict[str, Any]:
    """A copy safe to re-synthesize independently.

    Only the live dataset is mutated after a solve (``set_channel_synthesis``, ``add``); every other value
    is immutable and shared.
    """

    copied = dict(results)
    live = copied.get("live_dataset")
    if isinstance(live, LiveSolveDataset):
        copied["live_dataset"] = dataclasses.replace(live, results=dict(live.results))
    return copied


def compact_results(results: Mapping[str, Any]) -> dict[str, Any]:
    """Drop the pressure fields (FEM nodal, BEM boundary pressure and normal derivative).

    Domains referenced only by dropped fields go too: they hold field-mesh coordinates and nothing else
    reads them. Every dataset the plots need is kept per excitation.
    """

    compacted = copy_results(results)
    solved = compacted.get("solved_system")
    if isinstance(solved, SolvedSystem):
        quantities = {key: value for key, value in solved.quantities.items() if key not in PRESSURE_FIELD_IDS}
        dropped = {value.domain_id for key, value in solved.quantities.items() if key in PRESSURE_FIELD_IDS}
        used = {value.domain_id for value in quantities.values()}
        domains = {key: value for key, value in solved.domains.items() if key not in dropped - used}
        compacted["solved_system"] = dataclasses.replace(solved, quantities=quantities, domains=domains)
    return compacted


def store_compiled_meshes(results: Mapping[str, Any], store: Any) -> dict[str, Any]:
    """Point the compiled-system mesh files at store copies; later solves overwrite the originals."""

    stored = dict(results)
    solved = stored.get("solved_system")
    compiled = getattr(solved, "compiled_system", None)
    if compiled is None:
        return stored
    meshes = tuple(
        dataclasses.replace(mesh, file=str(store.path(store.add_file(mesh.file))))
        if mesh.file and Path(mesh.file).is_file()
        else mesh
        for mesh in compiled.meshes
    )
    stored["solved_system"] = dataclasses.replace(solved, compiled_system=dataclasses.replace(compiled, meshes=meshes))
    return stored
