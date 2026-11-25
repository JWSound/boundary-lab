"""Main drives the result views: plots, observation planes and the channel editor show the Main entry."""

from __future__ import annotations

from PySide6.QtCore import Slot

from blab.config import ChannelConfig
from blab.snapshots.results import copy_results
from blab.ui.observation_plane_results import ObservationFieldResults, observation_field_results_from_solved_system

#: What a Measurement has no data for, named per plot ("Measurement '<name>' has no <what> data").
MEASUREMENT_MISSING_DATA = {
    "acoustic_impedance": "acoustic impedance",
    "electrical_impedance": "electrical impedance",
    "transducer_excursion": "excursion",
    "max_spl": "maximum SPL",
    "real_input_power": "input power",
    "interface_velocity": "interface velocity",
    "interface_radiation": "interface radiation",
}


class MainDisplayMixin:
    """Load the Main entry's results into the solve session the result views read, and its settings.

    While a solve runs the views show the running solve; afterwards they show Main again (a finished
    solve is Latest and Main). Mixed into :class:`~blab.ui.main_window.window.MainWindow`.
    """

    @Slot()
    def _display_main(self) -> None:
        """Redraw every result view from Main (nothing while a solve is running)."""
        if self.snapshots.solve_running:
            return
        self.discard_channel_config_dialog()
        self.clear_plots()
        entry = self.snapshots.displayed_entry
        if entry is None:
            return
        session = self._solve_session()
        for key, value in copy_results(entry.content.results).items():
            setattr(session, key, value)
        self.set_plot_exports_available(True)
        self.restored_project_results()
        self.refresh_contour_controls()

    def displayed_channel_configs(self) -> tuple[ChannelConfig, ...]:
        """Channel settings of what the views show: Main's own, otherwise (a solve runs) the project's.

        Latest's own settings follow the project's through the channel editor, but Restore inputs changes only
        the project, so Latest keeps showing the settings stored with it.
        """
        entry = self.snapshots.displayed_entry
        if entry is None:
            return self.channel_configs()
        return tuple(entry.content.channel_configs)

    def displayed_component_channel_by_id(self) -> dict[str, str]:
        """Component-to-channel map of what the views show: Main's solve inputs, otherwise the project's."""
        entry = self.snapshots.displayed_entry
        inputs = None if entry is None else entry.content.inputs
        if inputs is not None and isinstance(inputs.payload.get("component_channel_by_id"), dict):
            return dict(inputs.payload["component_channel_by_id"])
        return self.project.component_channel_by_id

    def displayed_measurement(self):
        """The Measurement the views show as Main, or None (a solve's results, or a solve runs)."""
        entry = self.snapshots.displayed_entry
        return entry if entry is not None and entry.is_measurement else None

    def missing_main_data_message(self, plot_id: str) -> str | None:
        """Why a plot shows no Main data: Main is a Measurement, which has none for that plot."""
        measurement = self.displayed_measurement()
        what = MEASUREMENT_MISSING_DATA.get(plot_id)
        if measurement is None or what is None:
            return None
        return f"Measurement '{measurement.name}' has no {what} data"

    def observation_plane_message(self) -> str | None:
        """Why the observation planes stay empty: Main is a Compact snapshot or a Measurement, without field data."""
        entry = self.snapshots.displayed_entry
        if entry is None:
            return None
        if entry.is_measurement:
            return f"Main '{entry.name}' is a Measurement without field data; observation planes need a Full snapshot."
        if not entry.content.compact:
            return None
        return f"Main '{entry.name}' is a Compact snapshot without field data; observation planes need a Full snapshot."

    def displayed_field_results(self) -> ObservationFieldResults | None:
        """Observation-plane field results of what the views show, synthesized with its channel settings."""
        if self.observation_plane_message() is not None:
            return None
        return observation_field_results_from_solved_system(
            self.solved_system,
            component_channel_by_id=self.displayed_component_channel_by_id(),
            channel_configs=self.displayed_channel_configs(),
            flat_target_enabled=self.preferences.normalized_channel_correction,
            flat_target_reference_angle_deg=self.preferences.horizontal_normalization_angle,
        )
