"""Overlays on the curve plots: project each ticked Overlay entry and hand it to every curve canvas.

Each Overlay is projected from its own copy of the entry's live dataset with the entry's own channel
settings (never Main's), with the presentation preferences Main uses. Projections are cached per entry
and replaced when the entry's content or the presentation changes. The Isobar plots are not curve
plots and take no Overlays: each one shows a single entry, Main or an Overlay, chosen in its own
dropdown, and a right-click hold shows Overlay 1's; an Overlay's Isobar plot is always drawn at
final resolution.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Slot

from blab.snapshots import SnapshotEntry
from blab.snapshots.results import copy_results
from blab.ui.main_window.canvas_states import selected_isobar_channels
from blab.ui.plot_overlays import HOLD_TOOLTIP, PlotOverlay
from blab.ui.plots import (
    FINAL_ISOBAR_ANGLE_SAMPLES,
    FINAL_ISOBAR_FREQ_SAMPLES,
    FINAL_ISOBAR_SHADING,
    IsobarCanvas,
)
from blab.ui.result_projection import VisualizationProjection
from blab.ui.settings import live_plot_angle_samples, live_plot_freq_samples

#: Plots that are not curve plots (they choose an entry instead, ticket 07).
NON_CURVE_PLOTS = frozenset({"horizontal_isobar", "vertical_isobar"})

#: Selector key of the Main row in an Isobar plot's entry dropdown (Main's id changes on a Main switch).
MAIN_ISOBAR_ENTRY = "main"


class OverlayPresenterMixin:
    """Mixed into :class:`~blab.ui.main_window.window.MainWindow` beside ``PlotPresenterMixin``."""

    _overlay_cache: dict[str, tuple[Any, Any, dict[str, Any]]]
    _isobar_projection_cache: dict[str, tuple[Any, Any, VisualizationProjection | None]]

    @Slot()
    def refresh_overlays(self) -> None:
        """Give every curve canvas the current Overlays (in list order, with their line types)."""
        controller = getattr(self, "snapshots", None)
        overlay_entries = () if controller is None else controller.snapshots.overlay_line_types()
        previous = getattr(self, "_overlay_cache", {})
        cache: dict[str, tuple[Any, Any, dict[str, Any]]] = {}
        by_plot: dict[str, list[PlotOverlay]] = {}
        for entry, line_type in overlay_entries:
            cached = self._overlay_plot_states(entry, previous.get(entry.id))
            cache[entry.id] = cached
            for plot_id, state in cached[2].items():
                by_plot.setdefault(plot_id, []).append(PlotOverlay(entry.name, line_type, state))
        self._overlay_cache = cache
        for plot_entry in self.plot_entries:
            if plot_entry.plot_id not in NON_CURVE_PLOTS:
                plot_entry.widget.set_overlays(by_plot.get(plot_entry.plot_id, ()))
        self.refresh_isobar_entries()

    def refresh_isobar_entries(self) -> None:
        """List Main and the Overlays in both Isobar dropdowns; redraw a plot whose entry left the list.

        Without results (no Main and no running solve) the list is empty and the dropdowns hide.
        """
        controller = getattr(self, "snapshots", None)
        overlays = () if controller is None else controller.snapshots.overlays_in_list_order()
        has_results = controller is not None and (controller.solve_running or controller.snapshots.main is not None)
        entries = [(MAIN_ISOBAR_ENTRY, self._main_isobar_entry_name())] if has_results else []
        entries.extend((entry.id, entry.name) for entry in overlays)
        listed = {entry.id for entry in overlays}
        cache = getattr(self, "_isobar_projection_cache", {})
        self._isobar_projection_cache = {entry_id: value for entry_id, value in cache.items() if entry_id in listed}
        for plot_id in NON_CURVE_PLOTS:
            canvas = self._isobar_plot_for_id(plot_id)
            canvas.setToolTip(HOLD_TOOLTIP if overlays else "")
            before = canvas.selected_entry_id
            canvas.set_entries(entries)
            if before is not None and canvas.selected_entry_id != before:
                self.redraw_isobar(plot_id)

    def _main_isobar_entry_name(self) -> str:
        controller = getattr(self, "snapshots", None)
        if controller is not None and controller.solve_running:
            return "Running solve"
        main = None if controller is None else controller.displayed_entry
        return "Main" if main is None else main.name

    @Slot(str)
    def redraw_isobar(self, plot_id: str) -> None:
        """Redraw one Isobar plot with the entry chosen in its dropdown (on screen only)."""
        plot_entry = next((item for item in self.plot_entries if item.plot_id == plot_id), None)
        dock = self.plot_docks.get(plot_id)
        if plot_entry is None or dock is None or dock.isHidden():
            return
        if self._plot_entry_is_actively_visible(plot_entry):
            canvas = plot_entry.widget
            if self.shown_isobar_entry(canvas) is not None:
                self._draw_isobar(canvas, None, self._isobar_attribute(plot_id))
            else:
                self._redraw_main_isobar(plot_entry)
        self.refresh_contour_controls()

    def _redraw_main_isobar(self, plot_entry) -> None:
        final = self.solve_session.use_final_isobar_resolution
        dataset = self.prepared_live_dataset(
            angle_samples=FINAL_ISOBAR_ANGLE_SAMPLES if final else None,
            freq_samples=FINAL_ISOBAR_FREQ_SAMPLES if final else None,
        )
        if dataset is None:
            plot_entry.widget._draw_empty()
        else:
            plot_entry.update(dataset)

    @staticmethod
    def _isobar_attribute(plot_id: str) -> str:
        return "horizontal_db" if plot_id == "horizontal_isobar" else "vertical_db"

    def shown_isobar_entry(self, canvas: IsobarCanvas) -> SnapshotEntry | None:
        """The Overlay an Isobar plot shows, or ``None`` while it shows Main."""
        entry_id = canvas.selected_entry_id
        controller = getattr(self, "snapshots", None)
        if controller is None or entry_id in (None, MAIN_ISOBAR_ENTRY):
            return None
        if not controller.snapshots.is_overlay(entry_id):
            return None
        return controller.snapshots.entry(entry_id)

    def _isobar_dataset(
        self, canvas: IsobarCanvas, main_dataset: VisualizationProjection | None
    ) -> tuple[VisualizationProjection | None, bool]:
        """The projection an Isobar plot draws, and whether it is an Overlay's (always final resolution)."""
        entry = self.shown_isobar_entry(canvas)
        if entry is None:
            return main_dataset, False
        return self._overlay_isobar_projection(entry), True

    def _overlay_isobar_projection(self, entry: SnapshotEntry) -> VisualizationProjection | None:
        """An Overlay's final-resolution projection for the Isobar plots, cached per entry."""
        options = self._projection_options(FINAL_ISOBAR_ANGLE_SAMPLES, FINAL_ISOBAR_FREQ_SAMPLES)
        cache = getattr(self, "_isobar_projection_cache", {})
        cached = cache.get(entry.id)
        if cached is None or cached[0] is not entry.content or cached[1] != options:
            cached = (entry.content, options, self._project_entry(entry, options))
            cache[entry.id] = cached
            self._isobar_projection_cache = cache
        return cached[2]

    def _isobar_hold_target(self, plot_id: str) -> tuple[str, Any] | None:
        """Overlay 1's Isobar plot state for a right-click hold, with the plot's own channel selection."""
        controller = getattr(self, "snapshots", None)
        overlays = () if controller is None else controller.snapshots.overlays_in_list_order()
        if not overlays:
            return None
        entry = overlays[0]
        projection = self._overlay_isobar_projection(entry)
        canvas = self._isobar_plot_for_id(plot_id)
        isobar = None if projection is None else selected_isobar_channels(canvas, projection.isobar)
        if isobar is None:
            return None
        state = (
            isobar.freq_hz,
            isobar.angle_deg,
            getattr(isobar, self._isobar_attribute(plot_id)),
            isobar.clip_min_db,
            isobar.clip_max_db,
            FINAL_ISOBAR_SHADING,
            self.preferences.isobar_contour_step_db,
        )
        return entry.name, state

    def project_entry(
        self, entry: SnapshotEntry, *, angle_samples: int | None = None, freq_samples: int | None = None
    ) -> VisualizationProjection | None:
        """An entry's results projected with its own channel settings (live plot resolution by default)."""
        options = self._projection_options(
            live_plot_angle_samples(self.preferences.live_plot_quality) if angle_samples is None else angle_samples,
            live_plot_freq_samples(self.preferences.live_plot_quality) if freq_samples is None else freq_samples,
        )
        return self._project_entry(entry, options)

    def _overlay_projection_key(self) -> tuple[Any, ...]:
        options = self._projection_options(
            live_plot_angle_samples(self.preferences.live_plot_quality),
            live_plot_freq_samples(self.preferences.live_plot_quality),
        )
        limits = self._requested_max_spl_limits()
        limits_key = None if limits is None else tuple(sorted((name, repr(limit)) for name, limit in limits.items()))
        return options, limits_key, self.spherical_spin_action.isChecked()

    def _overlay_plot_states(self, entry: SnapshotEntry, cached) -> tuple[Any, Any, dict[str, Any]]:
        key = self._overlay_projection_key()
        if cached is not None and cached[0] is entry.content and cached[1] == key:
            return cached
        projection = self._project_entry(entry, key[0])
        states = {} if projection is None else self._overlay_states_by_plot(projection)
        return entry.content, key, states

    def _project_entry(self, entry: SnapshotEntry, options) -> VisualizationProjection | None:
        results = copy_results(entry.content.results)
        dataset = results.get("live_dataset")
        if dataset is None or dataset.solved_count == 0:
            return None
        return self.result_projection_service.prepare(
            dataset,
            tuple(entry.content.channel_configs),
            options,
            transducer_motion=results.get("transducer_motion"),
            electrical_impedance=results.get("electrical_impedance"),
            interface_velocity=results.get("interface_velocity"),
            interface_radiation=results.get("interface_radiation"),
            acoustic_load_impedance=results.get("acoustic_load_impedance"),
            max_spl_limits=self._requested_max_spl_limits(),
            voltage_channel_names=results.get("voltage_channel_names") or frozenset(),
        )

    def _overlay_states_by_plot(self, projection: VisualizationProjection) -> dict[str, Any]:
        """Each curve plot's ``update_plot`` arguments (Spinorama: its curves) for one projection."""
        states: dict[str, Any] = {}
        if (impedance := projection.impedance) is not None:
            states["acoustic_impedance"] = (
                impedance.freq_hz,
                impedance.radiator_names,
                impedance.real,
                impedance.imaginary,
            )
        if (electrical := projection.electrical_impedance) is not None:
            states["electrical_impedance"] = (
                electrical.freq_hz,
                electrical.channel_names,
                electrical.magnitude_ohm,
                electrical.phase_deg,
            )
        if (response := projection.response) is not None:
            states["on_axis_frequency_response"] = (
                response.freq_hz,
                response.angle_deg,
                response.horizontal_spl_db,
                response.channel_on_axis_names,
                response.channel_on_axis_spl_db,
                response.on_axis_phase_deg,
                response.channel_on_axis_phase_deg,
            )
            states["spinorama"] = self._spinorama_curves_for_projection(projection)
        if (group_delay := projection.group_delay) is not None:
            states["group_delay"] = (group_delay.freq_hz, group_delay.trace_names, group_delay.group_delay_ms)
        if (excursion := projection.excursion) is not None:
            states["transducer_excursion"] = (excursion.freq_hz, excursion.transducer_names, excursion.excursion_mm)
        if (maximum := projection.max_spl) is not None:
            states["max_spl"] = (maximum.freq_hz, maximum.channel_names, maximum.spl_db)
        for plot_id in ("real_input_power", "interface_velocity", "interface_radiation"):
            if (traces := getattr(projection, plot_id)) is not None:
                states[plot_id] = (traces.freq_hz, traces.trace_names, traces.values)
        return states
