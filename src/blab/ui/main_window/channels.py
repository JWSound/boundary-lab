"""Source and channel configuration, including the channel config dialog."""

from __future__ import annotations

from PySide6.QtCore import Slot

from blab.config import ChannelConfig, RadiatorConfig
from blab.generators.base import GeneratedGeometry
from blab.generators.resources import generated_mesh_names as document_mesh_names
from blab.physical_model import ComponentKind, ExcitationPortKind
from blab.ui.dialogs import (
    ChannelConfigDialog,
)
from blab.ui.source_channel_config import (
    apply_saved_imported_source_config,
    apply_saved_source_config_to_result,
    channel_config_payload,
    channel_configs_from_payload,
    channels_for_solver_radiators,
)


class ChannelsMixin:
    """Source and channel configuration, including the channel config dialog.

    Mixed into :class:`~blab.ui.main_window.window.MainWindow`.
    """

    def source_config_by_name(self) -> dict[str, dict]:
        return self.project.source_config_by_name

    def channel_config_by_name(self) -> dict[str, dict]:
        return self.project.channel_config_by_name

    def _save_channel_config(self, channels: tuple[ChannelConfig, ...]) -> None:
        self.project.channel_config_by_name = channel_config_payload(channels)
        # The project's channel settings are Latest's: the next solve and Latest stay in step.
        latest = self.snapshots.snapshots.latest
        if latest is not None:
            self.snapshots.set_channel_configs(latest.id, channels)

    def channel_configs(self) -> tuple[ChannelConfig, ...]:
        return channel_configs_from_payload(self.project.channel_config_by_name)

    def solver_channel_configs(
        self,
        radiators: tuple[RadiatorConfig, ...],
    ) -> tuple[ChannelConfig, ...]:
        return channels_for_solver_radiators(self.channel_configs(), radiators)

    def _channel_configs_for_current_radiators(self) -> tuple[ChannelConfig, ...]:
        return self.solver_channel_configs(self.all_radiators())

    def prescribed_velocity_channel_names(self) -> frozenset[str]:
        system = self.project.physical_system
        if system is None:
            return frozenset(radiator.channel for radiator in self.all_radiators())
        channel_by_component = self.project.component_channel_by_id
        return frozenset(
            str(channel_by_component.get(port.component_id, "main"))
            for port in system.excitation_ports
            if port.kind == ExcitationPortKind.NORMAL_VELOCITY
        )

    def max_spl_channel_names(self) -> tuple[str, ...]:
        """Voltage-only channels containing electrodynamic components."""

        system = self.project.physical_system
        if system is None:
            return ()
        electrodynamic_component_ids = {
            component.id for component in system.components if component.kind == ComponentKind.ELECTRODYNAMIC_TRANSDUCER
        }
        channel_by_component = self.project.component_channel_by_id
        kinds_by_channel: dict[str, set[ExcitationPortKind]] = {}
        has_transducer_by_channel: dict[str, bool] = {}
        discovered_order: list[str] = []
        for port in system.excitation_ports:
            channel_name = str(channel_by_component.get(port.component_id, "main"))
            if channel_name not in kinds_by_channel:
                discovered_order.append(channel_name)
            kinds_by_channel.setdefault(channel_name, set()).add(port.kind)
            has_transducer_by_channel[channel_name] = (
                has_transducer_by_channel.get(channel_name, False) or port.component_id in electrodynamic_component_ids
            )
        configured_order = [channel.name for channel in self.channel_configs()]
        ordered_names = tuple(dict.fromkeys((*configured_order, *discovered_order)))
        return tuple(
            name
            for name in ordered_names
            if kinds_by_channel.get(name) == {ExcitationPortKind.VOLTAGE} and has_transducer_by_channel.get(name, False)
        )

    def discard_channel_config_dialog(self) -> None:
        dialog = self.channel_config_dialog
        self.channel_config_dialog = None
        if dialog is not None:
            dialog.deleteLater()

    def apply_saved_source_config_to_result(
        self,
        result: GeneratedGeometry | None,
        mesh_name: str,
    ) -> GeneratedGeometry | None:
        return apply_saved_source_config_to_result(result, mesh_name, self.source_config_by_name())

    def apply_saved_imported_source_config(self, surface_tags: dict[str, tuple[str, int]]) -> None:
        generated_mesh_names = {name for document in self.generator_documents for name in document_mesh_names(document)}
        self.imported_radiators = apply_saved_imported_source_config(
            surface_tags=surface_tags,
            generated_mesh_names=generated_mesh_names,
            existing_radiators=self.imported_radiators,
            config_by_name=self.source_config_by_name(),
        )

    @Slot()
    def open_channel_config(self) -> None:
        if self.channel_config_dialog is not None:
            self.channel_config_dialog.show()
            self.channel_config_dialog.raise_()
            self.channel_config_dialog.activateWindow()
            return

        measurement = self.displayed_measurement()
        if measurement is None:
            normalized = self.preferences.normalized_channel_correction
            voltage_disabled_reason = None
        else:
            normalized = measurement.content.measurement.flat_target.enabled
            voltage_disabled_reason = "Voltage plays no role in a Measurement."
        dialog = ChannelConfigDialog(
            self._channel_editor_channels(),
            self,
            normalized_channel_correction=normalized,
            prescribed_velocity_channel_names=self.prescribed_velocity_channel_names(),
            voltage_disabled_reason=voltage_disabled_reason,
        )
        self.channel_config_dialog = dialog
        dialog.channelsApplied.connect(self._apply_channel_config)
        dialog.destroyed.connect(lambda *_args: setattr(self, "channel_config_dialog", None))
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    @Slot(object, bool)
    def _apply_channel_config(self, channels: tuple[ChannelConfig, ...], normalize: bool) -> None:
        channels = tuple(channels)
        snapshot = self._channel_editor_snapshot()
        if snapshot is not None:
            self._apply_snapshot_channel_config(snapshot, channels, normalize)
            return
        # Latest's settings and the project's differ after Restore inputs; Apply writes both.
        latest = self.snapshots.snapshots.latest
        channel_config_changed = channels != self.channel_configs() or (
            latest is not None and channels != tuple(latest.content.channel_configs)
        )
        valid_names = {channel.name for channel in channels}
        fallback = channels[0].name
        radiator_assignments_changed = any(radiator.channel not in valid_names for radiator in self.all_radiators())
        can_resynthesize = (
            not radiator_assignments_changed
            and self.live_dataset is not None
            and self.live_dataset.supports_channel_resynthesis
        )
        normalization_changed = normalize != self.preferences.normalized_channel_correction
        if not (channel_config_changed or normalization_changed or radiator_assignments_changed):
            self.show_status("Channel config unchanged")
            return
        if not can_resynthesize and not self._confirm_clear_solved_data():
            return

        if normalization_changed:
            self._update_project_preferences(normalized_channel_correction=normalize)
        if channel_config_changed:
            self._save_channel_config(channels)
        if radiator_assignments_changed:
            self._geometry_store().reassign_channels(valid_names, fallback)
        if can_resynthesize:
            self.live_dataset.set_channel_synthesis(
                channels,
                flat_target_enabled=normalize,
                flat_target_reference_angle_deg=self.preferences.horizontal_normalization_angle,
            )
            self._refresh_channel_responses()
            self.show_status(f"Channel config updated: {len(channels)} channels; plots resynthesized")
        else:
            self.solve_results_invalidated.emit("channel_config_changed")
            self.show_status(f"Channel config updated: {len(channels)} channels")

    def _channel_editor_channels(self) -> tuple[ChannelConfig, ...]:
        """What the editor opens with: the Main entry's own channel settings, the project's without Main."""
        main = self.snapshots.displayed_entry
        if main is None:
            return self._channel_configs_for_current_radiators()
        if main.is_latest:
            # Plus defaults for the radiators' channels: Apply also writes them to the project.
            return channels_for_solver_radiators(tuple(main.content.channel_configs), self.all_radiators())
        return self._snapshot_channels(main)

    def _channel_editor_snapshot(self):
        """The Snapshot whose channel settings the editor edits (Main), or None for the project's (= Latest's)."""
        entry = self.snapshots.displayed_entry
        return None if entry is None or entry.is_latest else entry

    def _snapshot_channels(self, entry) -> tuple[ChannelConfig, ...]:
        """A Snapshot's channel settings plus default settings for any other channel its results have."""
        channels = list(entry.content.channel_configs)
        names = {channel.name for channel in channels}
        live = entry.content.results.get("live_dataset")
        for result in () if live is None else live.ordered_results():
            for name in () if result.channel_names is None else (str(value) for value in result.channel_names):
                if name not in names:
                    channels.append(ChannelConfig(name=name))
                    names.add(name)
        return tuple(channels)

    def _apply_snapshot_channel_config(self, entry, channels: tuple[ChannelConfig, ...], normalize: bool) -> None:
        """Change only the Main Snapshot's channel settings and re-synthesize its curves; inputs stay untouched."""
        if entry.is_measurement:
            self._apply_measurement_channel_config(entry, channels, normalize)
            return
        channel_config_changed = channels != tuple(entry.content.channel_configs)
        normalization_changed = normalize != self.preferences.normalized_channel_correction
        if not (channel_config_changed or normalization_changed):
            self.show_status("Channel config unchanged")
            return
        if normalization_changed:
            self._update_project_preferences(normalized_channel_correction=normalize)
        if channel_config_changed:
            self.snapshots.set_channel_configs(entry.id, channels)
        live = self.live_dataset
        if live is not None and live.supports_channel_resynthesis:
            live.set_channel_synthesis(
                channels,
                flat_target_enabled=normalize,
                flat_target_reference_angle_deg=self.preferences.horizontal_normalization_angle,
            )
            self._refresh_channel_responses()
            self.show_status(f"Channel config of '{entry.name}' updated: {len(channels)} channels; plots resynthesized")
        else:
            self.show_status(f"Channel config of '{entry.name}' updated: {len(channels)} channels")

    def _apply_measurement_channel_config(self, entry, channels: tuple[ChannelConfig, ...], normalize: bool) -> None:
        """Change the Main Measurement's channel settings and its own flat-target switch; preferences stay."""
        channel_config_changed = channels != tuple(entry.content.channel_configs)
        normalization_changed = normalize != entry.content.measurement.flat_target.enabled
        if not (channel_config_changed or normalization_changed):
            self.show_status("Channel config unchanged")
            return
        if normalization_changed:
            self.snapshots.set_measurement_flat_target(entry.id, normalize)
        if channel_config_changed:
            self.snapshots.set_channel_configs(entry.id, channels)
        live = self.live_dataset
        if live is not None:
            live.flat_target_normalization_enabled = bool(normalize)
            live.set_channel_synthesis(channels)
            self._refresh_channel_responses()
        self.show_status(f"Channel config of '{entry.name}' updated: {len(channels)} channels; plots resynthesized")

    def _refresh_channel_responses(self) -> None:
        self.refresh_plots()
        self.set_balloon_plot_available(self.live_dataset is not None and self.live_dataset.has_balloon_data)
        balloon_window = self.balloon_window
        if balloon_window is not None and balloon_window.isVisible():
            refresh_balloon = getattr(balloon_window, "refresh_from_latest_results", None)
            if callable(refresh_balloon):
                refresh_balloon()
        observation_planes = getattr(self, "observation_plane_controller", None)
        if observation_planes is not None:
            observation_planes.sync_view()
