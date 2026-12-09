"""Overlays on the curve plots: project each ticked Overlay entry and hand it to every curve canvas.

Each Overlay is projected from its own copy of the entry's live dataset with the entry's own channel
settings (never Main's), with the presentation preferences Main uses. Projections are cached per entry
and replaced when the entry's content or the presentation changes. The Isobar plots are not curve
plots and take no Overlays: each one shows a single entry, Main or an Overlay, chosen in its own
dropdown, and a right-click hold shows Overlay 1's; an Overlay's Isobar plot is always drawn at
final resolution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import Slot

from blab.snapshots import SnapshotContent, SnapshotEntry, SnapshotList
from blab.snapshots.results import copy_results
from blab.ui.main_window.canvas_states import (
    CURVE_PLOT_STATES,
    CanvasState,
    isobar_state,
    selected_isobar_channels,
)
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


@dataclass(frozen=True)
class _CachedProjection:
    """What was computed for an entry's ``content`` under ``key`` (the projection options and toggles)."""

    content: SnapshotContent
    key: Any
    value: Any

    def fits(self, content: SnapshotContent, key: Any) -> bool:
        return self.content is content and self.key == key


class OverlayPresenterMixin:
    """Mixed into :class:`~blab.ui.main_window.window.MainWindow` beside ``PlotPresenterMixin``.

    The caches are only ever replaced, never changed in place, so the empty class defaults stay empty.
    """

    #: Per Overlay id: its curve-plot states by plot id.
    _overlay_cache: dict[str, _CachedProjection] = {}
    #: Per Overlay id: its final-resolution projection for the Isobar plots.
    _isobar_projection_cache: dict[str, _CachedProjection] = {}

    @property
    def _snapshot_list(self) -> SnapshotList:
        return self.snapshots.snapshots

    @Slot()
    def refresh_overlays(self) -> None:
        """Give every curve canvas the current Overlays (in list order, with their line types)."""
        cache: dict[str, _CachedProjection] = {}
        by_plot: dict[str, list[PlotOverlay]] = {}
        for entry, line_type in self._snapshot_list.overlay_line_types():
            cached = self._overlay_plot_states(entry, self._overlay_cache.get(entry.id))
            cache[entry.id] = cached
            for plot_id, state in cached.value.items():
                by_plot.setdefault(plot_id, []).append(PlotOverlay(entry.name, line_type, state))
        self._overlay_cache = cache
        for plot_entry in self.plot_entries:
            if plot_entry.plot_id not in NON_CURVE_PLOTS:
                plot_entry.widget.set_overlays(by_plot.get(plot_entry.plot_id, ()))
        self.refresh_isobar_entries()

    def redraw_entry(self, entry: SnapshotEntry) -> None:
        """Redraw everything that shows ``entry``: Main's views, or its Overlay curves and the Isobar plots showing it."""
        if entry is self.snapshots.displayed_entry:
            self._display_main()
            return
        if not self._snapshot_list.is_overlay(entry.id):
            return
        self.refresh_overlays()
        for plot_id in NON_CURVE_PLOTS:
            if self.shown_isobar_entry(self._isobar_plot_for_id(plot_id)) is entry:
                self.redraw_isobar(plot_id)

    def refresh_isobar_entries(self) -> None:
        """List Main and the Overlays in both Isobar dropdowns; redraw a plot whose entry left the list.

        Without results (no Main and no running solve) the list is empty and the dropdowns hide.
        """
        overlays = self._snapshot_list.overlays_in_list_order()
        has_results = self.snapshots.solve_running or self._snapshot_list.main is not None
        entries = [(MAIN_ISOBAR_ENTRY, self._main_isobar_entry_name())] if has_results else []
        entries.extend((entry.id, entry.name) for entry in overlays)
        listed = {entry.id for entry in overlays}
        self._isobar_projection_cache = {
            entry_id: value for entry_id, value in self._isobar_projection_cache.items() if entry_id in listed
        }
        for plot_id in NON_CURVE_PLOTS:
            canvas = self._isobar_plot_for_id(plot_id)
            canvas.setToolTip(HOLD_TOOLTIP if overlays else "")
            before = canvas.selected_entry_id
            canvas.set_entries(entries)
            if before is not None and canvas.selected_entry_id != before:
                self.redraw_isobar(plot_id)

    def _main_isobar_entry_name(self) -> str:
        if self.snapshots.solve_running:
            return "Running solve"
        main = self.snapshots.displayed_entry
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
            plot_entry.widget.show_empty()
        else:
            plot_entry.update(dataset)

    @staticmethod
    def _isobar_attribute(plot_id: str) -> str:
        return "horizontal_db" if plot_id == "horizontal_isobar" else "vertical_db"

    def shown_isobar_entry(self, canvas: IsobarCanvas) -> SnapshotEntry | None:
        """The Overlay an Isobar plot shows, or ``None`` while it shows Main."""
        entry_id = canvas.selected_entry_id
        if entry_id in (None, MAIN_ISOBAR_ENTRY) or not self._snapshot_list.is_overlay(entry_id):
            return None
        return self._snapshot_list.entry(entry_id)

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
        content = self.entry_content(entry)
        cached = self._isobar_projection_cache.get(entry.id)
        if cached is None or not cached.fits(content, options):
            cached = _CachedProjection(content, options, self._project_entry(entry, options))
            self._isobar_projection_cache = {**self._isobar_projection_cache, entry.id: cached}
        return cached.value

    def _isobar_hold_target(self, plot_id: str) -> tuple[str, CanvasState] | None:
        """Overlay 1's Isobar plot state for a right-click hold, with the plot's own channel selection."""
        overlays = self._snapshot_list.overlays_in_list_order()
        if not overlays:
            return None
        entry = overlays[0]
        projection = self._overlay_isobar_projection(entry)
        canvas = self._isobar_plot_for_id(plot_id)
        isobar = None if projection is None else selected_isobar_channels(canvas, projection.isobar)
        if isobar is None:
            return None
        state = isobar_state(
            isobar,
            self._isobar_attribute(plot_id),
            shading=FINAL_ISOBAR_SHADING,
            contour_step_db=self.preferences.isobar_contour_step_db,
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

    def _overlay_plot_states(self, entry: SnapshotEntry, cached: _CachedProjection | None) -> _CachedProjection:
        key = self._overlay_projection_key()
        content = self.entry_content(entry)
        if cached is not None and cached.fits(content, key):
            return cached
        projection = self._project_entry(entry, key[0])
        states = {} if projection is None else self._overlay_states_by_plot(projection)
        return _CachedProjection(content, key, states)

    def _project_entry(self, entry: SnapshotEntry, options) -> VisualizationProjection | None:
        """An entry's projection with its own settings (an open dialog's preview of them, see ``entry_content``)."""
        content = self.entry_content(entry)
        results = copy_results(content.results)
        dataset = results.get("live_dataset")
        if dataset is None or dataset.solved_count == 0:
            return None
        return self.result_projection_service.prepare(
            dataset,
            tuple(content.channel_configs),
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
        for plot_id, state_of in CURVE_PLOT_STATES.items():
            if (state := state_of(projection)) is not None:
                states[plot_id] = state
        if projection.response is not None:
            states["spinorama"] = self._spinorama_curves_for_projection(projection)
        return states
