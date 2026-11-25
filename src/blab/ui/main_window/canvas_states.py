"""Projection -> canvas plot state: the arguments each canvas draws, shared by Main, Overlays and the hold.

Each ``*_state`` function returns the positional ``update_plot`` arguments of one canvas for a projection,
or ``None`` when the projection has no data for it. The Spinorama plot depends on the window's spherical
toggle and is built by the presenter.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from blab.ui.plots import IsobarCanvas
from blab.ui.result_projection import IsobarProjection, VisualizationProjection

CanvasState = tuple[Any, ...]


def selected_isobar_channels(canvas: IsobarCanvas, isobar: IsobarProjection | None) -> IsobarProjection | None:
    """``isobar`` summed over the channels ticked in ``canvas``'s Traces menu (as is without a channel basis)."""
    basis = None if isobar is None else isobar.channel_basis
    if basis is None:
        return isobar
    return isobar.select_channels(frozenset(name for name in basis.names if canvas.is_series_visible(name)))


def impedance_state(projection: VisualizationProjection) -> CanvasState | None:
    impedance = projection.impedance
    if impedance is None:
        return None
    return impedance.freq_hz, impedance.radiator_names, impedance.real, impedance.imaginary


def electrical_impedance_state(projection: VisualizationProjection) -> CanvasState | None:
    impedance = projection.electrical_impedance
    if impedance is None:
        return None
    return impedance.freq_hz, impedance.channel_names, impedance.magnitude_ohm, impedance.phase_deg


def on_axis_state(projection: VisualizationProjection) -> CanvasState | None:
    response = projection.response
    if response is None:
        return None
    return (
        response.freq_hz,
        response.angle_deg,
        response.horizontal_spl_db,
        response.channel_on_axis_names,
        response.channel_on_axis_spl_db,
        response.on_axis_phase_deg,
        response.channel_on_axis_phase_deg,
    )


def group_delay_state(projection: VisualizationProjection) -> CanvasState | None:
    group_delay = projection.group_delay
    if group_delay is None:
        return None
    return group_delay.freq_hz, group_delay.trace_names, group_delay.group_delay_ms


def excursion_state(projection: VisualizationProjection) -> CanvasState | None:
    excursion = projection.excursion
    if excursion is None:
        return None
    return excursion.freq_hz, excursion.transducer_names, excursion.excursion_mm


def max_spl_state(projection: VisualizationProjection) -> CanvasState | None:
    maximum = projection.max_spl
    if maximum is None:
        return None
    return maximum.freq_hz, maximum.channel_names, maximum.spl_db


def _frequency_trace_state(attribute: str) -> Callable[[VisualizationProjection], CanvasState | None]:
    def state(projection: VisualizationProjection) -> CanvasState | None:
        traces = getattr(projection, attribute)
        return None if traces is None else (traces.freq_hz, traces.trace_names, traces.values)

    return state


real_input_power_state = _frequency_trace_state("real_input_power")
interface_velocity_state = _frequency_trace_state("interface_velocity")
interface_radiation_state = _frequency_trace_state("interface_radiation")

#: The state function of every curve plot except the Spinorama, by plot id.
CURVE_PLOT_STATES: dict[str, Callable[[VisualizationProjection], CanvasState | None]] = {
    "acoustic_impedance": impedance_state,
    "electrical_impedance": electrical_impedance_state,
    "on_axis_frequency_response": on_axis_state,
    "group_delay": group_delay_state,
    "transducer_excursion": excursion_state,
    "max_spl": max_spl_state,
    "real_input_power": real_input_power_state,
    "interface_velocity": interface_velocity_state,
    "interface_radiation": interface_radiation_state,
}


def isobar_state(isobar: IsobarProjection, attribute: str, *, shading: str, contour_step_db: float) -> CanvasState:
    """An Isobar plot's state; ``attribute`` is ``"horizontal_db"`` or ``"vertical_db"``."""
    return (
        isobar.freq_hz,
        isobar.angle_deg,
        getattr(isobar, attribute),
        isobar.clip_min_db,
        isobar.clip_max_db,
        shading,
        contour_step_db,
    )


def draw_isobar_state(canvas: IsobarCanvas, state: CanvasState) -> None:
    freqs_hz, angles_deg, values_db, clip_min_db, clip_max_db, shading, contour_step_db = state
    canvas.update_plot(
        freqs_hz, angles_deg, values_db, clip_min_db, clip_max_db, shading=shading, contour_step_db=contour_step_db
    )
