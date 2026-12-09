"""Drive a MainWindow through a solve without a solver backend (shared by the Snapshots tests)."""

from __future__ import annotations

from collections.abc import Mapping
from time import monotonic
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QEventLoop, QTimer

from blab.live import LiveSolveDataset
from blab.physical_model import PhysicalSolveKind
from blab.solve_results import SolvedSystemBuilder, SolveProvenance
from blab.solve_results.live_projection import LiveResultProjector
from blab.solve_results.model import HORIZONTAL_POLAR_PRESSURE_ID, VERTICAL_POLAR_PRESSURE_ID
from blab.system_contract import QuantityResult, SystemFrequencyResult
from blab.ui.application_state import OperationPhase, SolveCompletion

FREQUENCIES_HZ = (100.0, 200.0)


def fake_solve(
    window,
    *,
    scale: float = 1.0,
    phase: OperationPhase = OperationPhase.COMPLETED,
    solved=None,
    off_axis: complex = 0.5 - 0.5j,
    channels: Mapping[str, complex] | None = None,
):
    """Start a solve, stream one canonical result per frequency (pressure times ``scale``) and finish it.

    ``off_axis`` is the pressure at 90 degrees relative to 1 + 1j on axis; it shapes the Isobar plots.
    ``channels`` gives each channel (one excitation each) its own ``off_axis``; by default "main" has it.
    The live dataset takes the project's flat-target switch, as a real solve's does.
    """

    off_axis_by_channel = {"main": off_axis} if channels is None else dict(channels)
    names = tuple(off_axis_by_channel)
    excitation_ids = tuple(f"port:{index}" for index in range(len(names)))

    workflow = window.solve_workflow
    workflow._begin_run("Solving")
    prepared = SimpleNamespace(
        solve_kind=PhysicalSolveKind.EXTERIOR_BEM,
        excitation_channel_names=np.asarray(names),
        excitation_component_names=np.asarray([f"C{index}" for index in range(len(names))]),
        polar_angle_deg=np.asarray([0.0, 90.0]),
    )
    session = window.solve_session
    session.result_builder = SolvedSystemBuilder(
        frequencies_hz=FREQUENCIES_HZ,
        excitation_ids=excitation_ids,
        provenance=SolveProvenance("beat_cpu", "exterior_bem"),
    )
    session.live_dataset = LiveSolveDataset(
        prepared.polar_angle_deg,
        flat_target_normalization_enabled=window.preferences.normalized_channel_correction,
    )
    session.live_projector = LiveResultProjector(prepared)
    frequencies = FREQUENCIES_HZ if solved is None else FREQUENCIES_HZ[:solved]
    for freq_hz in frequencies:
        pressure = np.asarray([[1 + 1j, value] for value in off_axis_by_channel.values()], dtype=np.complex64) * scale
        session.add_result(
            SystemFrequencyResult(
                freq_hz=freq_hz,
                excitation_port_ids=excitation_ids,
                quantities=tuple(
                    QuantityResult(quantity_id, "exterior_pressure", "Pa", pressure, axes=("excitation", "observation"))
                    for quantity_id in (HORIZONTAL_POLAR_PRESSURE_ID, VERTICAL_POLAR_PRESSURE_ID)
                ),
            )
        )
    workflow._on_solve_finished(SolveCompletion(phase, len(frequencies), len(FREQUENCIES_HZ), elapsed_s=1.0))


def drop_previous_snapshot(window) -> None:
    """Delete the Previous snapshot a second solve leaves, for tests about other list behaviour."""

    for entry in window.snapshots.snapshots.entries_in_list_order():
        if entry.previous:
            window.snapshots.delete(entry.id)


def wait_until(predicate, *, timeout_s: float) -> None:
    """Process events until ``predicate()`` holds, asserting it does within ``timeout_s``.

    Polls with a QEventLoop rather than ``QTest.qWait``: PySide6's qWait keeps the GIL while it sleeps, so a
    background job only runs between polls and a 4 ms package read takes about a second, or past the
    timeout on a loaded machine.
    """

    deadline = monotonic() + timeout_s
    while not predicate() and monotonic() < deadline:
        loop = QEventLoop()
        QTimer.singleShot(10, loop.quit)
        loop.exec()
    assert predicate()


def open_project(window, path, *, timeout_s: float = 5.0) -> None:
    """Open a project the way the File menu does and wait until its background read has been applied."""

    window.project_workflow.open_recent_project(path)
    wait_until(lambda: not window.preparations.active, timeout_s=timeout_s)
