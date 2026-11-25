"""Overlays on the curve plots: project each ticked Overlay entry and hand it to every curve canvas.

Each Overlay is projected from its own copy of the entry's live dataset with the entry's own channel
settings (never Main's), with the presentation preferences Main uses. Projections are cached per entry
and replaced when the entry's content or the presentation changes. The Isobar plots are not curve
plots and take no Overlays.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Slot

from blab.snapshots import SnapshotEntry
from blab.snapshots.results import copy_results
from blab.ui.plot_overlays import PlotOverlay
from blab.ui.result_projection import VisualizationProjection
from blab.ui.settings import live_plot_angle_samples, live_plot_freq_samples

#: Plots that are not curve plots (they choose an entry instead, ticket 07).
NON_CURVE_PLOTS = frozenset({"horizontal_isobar", "vertical_isobar"})


class OverlayPresenterMixin:
    """Mixed into :class:`~blab.ui.main_window.window.MainWindow` beside ``PlotPresenterMixin``."""

    _overlay_cache: dict[str, tuple[Any, Any, dict[str, Any]]]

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
