"""Source and channel configuration, including the channel config dialog."""

from __future__ import annotations

from dataclasses import dataclass, replace

from PySide6.QtCore import Slot

from blab.config import ChannelConfig, RadiatorConfig
from blab.generators.base import GeneratedGeometry
from blab.generators.resources import generated_mesh_names as document_mesh_names
from blab.measurements.synthesis import synthesize_channels
from blab.physical_model import ComponentKind, ExcitationPortKind
from blab.snapshots import SnapshotContent, SnapshotEntry
from blab.snapshots.measurement import source_channel_configs, with_flat_target_enabled
from blab.ui.dialogs import ChannelConfigDialog, ChannelDialogMode
from blab.ui.source_channel_config import (
    apply_saved_imported_source_config,
    apply_saved_source_config_to_result,
    channel_config_payload,
    channel_configs_from_payload,
    channels_for_solver_radiators,
)

#: Note in an entry's channel settings dialog.
ENTRY_CHANNEL_SETTINGS_NOTE = "Edits this entry only; inputs stay unchanged"
#: Tooltip of the disabled flat-target switch in a Snapshot's dialog.
SNAPSHOT_FLAT_TARGET_TOOLTIP = "Flat-target normalization is a project setting; change it with the Channels button"
#: Title of the dialog the Channels button opens.
PROJECT_CHANNEL_SETTINGS_TITLE = "Channel settings \u2013 Project"


@dataclass(frozen=True)
class _ChannelPreview:
    """An entry dialog's unapplied settings: shown for ``entry_id`` while its stored content is ``base_content``."""

    entry_id: str
    base_content: SnapshotContent
    content: SnapshotContent


def _measurement_flat_target_changed(entry: SnapshotEntry, normalize: bool) -> bool:
    """Whether the dialog's flat-target switch differs from a Measurement's own (a solve has none of its own)."""
    return entry.is_measurement and normalize != entry.content.measurement.flat_target.enabled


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

    #: The entry id the open channel settings dialog edits; None for the project's (the Channels button).
    _channel_config_target: str | None = None
    #: The name of that entry when last seen (for the message when it is deleted).
    _channel_config_target_name: str = ""
    #: An entry dialog's unapplied settings.
    _channel_preview: _ChannelPreview | None = None

    def discard_channel_config_dialog(self) -> None:
        dialog = self.channel_config_dialog
        self.channel_config_dialog = None
        target, self._channel_config_target = self._channel_config_target, None
        if target is not None:
            self._drop_channel_preview(target)
        if dialog is not None:
            dialog.deleteLater()

    @Slot()
    def discard_entry_channel_config_dialog(self) -> None:
        """Close an entry's dialog silently (the whole list is replaced); the project's stays."""
        if self._channel_config_target is not None:
            self.discard_channel_config_dialog()

    @Slot()
    def close_channel_config_dialog_of_hidden_entry(self) -> None:
        """Close an entry's dialog once the entry is deleted or neither Main nor an Overlay any more."""
        target = self._channel_config_target
        if target is None or self.channel_config_dialog is None:
            return
        snapshots = self.snapshots.snapshots
        try:
            entry = snapshots.entry(target)
        except KeyError:
            reason = "it was deleted"
            name = self._channel_config_target_name
        else:
            if snapshots.can_edit_channel_settings(entry.id):
                self._channel_config_target_name = entry.name
                return
            reason = "it is no longer Main or an Overlay"
            name = entry.name
        self.discard_channel_config_dialog()
        self.show_status(f"Closed the channel settings of '{name}': {reason}")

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
        """The Channels button: edit the project's channel settings (and Latest's), whatever is Main."""
        if self._raise_channel_config_dialog(None):
            return
        dialog = ChannelConfigDialog(
            self._channel_configs_for_current_radiators(),
            self,
            normalized_channel_correction=self.preferences.normalized_channel_correction,
            prescribed_velocity_channel_names=self.prescribed_velocity_channel_names(),
            mode=ChannelDialogMode(title=PROJECT_CHANNEL_SETTINGS_TITLE),
        )
        dialog.channelsApplied.connect(self._apply_channel_config)
        self._show_channel_config_dialog(dialog, None)

    @Slot(str)
    def open_entry_channel_config(self, entry_id: str) -> None:
        """The context menu's "Edit channel settings…": the entry's own settings (Latest's are the project's)."""
        entry = self.snapshots.snapshots.entry(entry_id)
        if entry.is_latest:
            self.open_channel_config()
            return
        if not self.snapshots.snapshots.can_edit_channel_settings(entry.id):
            return
        if self._raise_channel_config_dialog(entry.id):
            return
        mode = ChannelDialogMode(
            title=f"Channel settings \u2013 '{entry.name}'",
            note=ENTRY_CHANNEL_SETTINGS_NOTE,
            fixed_channels=True,
        )
        if entry.is_measurement:
            normalized = entry.content.measurement.flat_target.enabled
            mode = replace(mode, voltage_disabled_reason="Voltage plays no role in a Measurement.")
        else:
            normalized = self.preferences.normalized_channel_correction
            mode = replace(mode, normalization_disabled_reason=SNAPSHOT_FLAT_TARGET_TOOLTIP)
        channels = source_channel_configs(entry)
        # The solve's own voltage-driven channels; the others have a prescribed velocity (unknown: all editable).
        voltage_names = entry.content.results.get("voltage_channel_names") or frozenset()
        velocity_names = frozenset(
            channel.name for channel in channels if voltage_names and channel.name not in voltage_names
        )
        dialog = ChannelConfigDialog(
            channels,
            self,
            normalized_channel_correction=normalized,
            prescribed_velocity_channel_names=velocity_names,
            mode=mode,
        )
        dialog.channelsEdited.connect(
            lambda channels, normalize, entry_id=entry.id: self._preview_entry_channel_config(
                entry_id, channels, normalize
            )
        )
        dialog.channelsApplied.connect(
            lambda channels, normalize, entry_id=entry.id: self._apply_entry_channel_config(
                entry_id, channels, normalize
            )
        )
        dialog.finished.connect(lambda _result, entry_id=entry.id: self._drop_channel_preview(entry_id))
        self._show_channel_config_dialog(dialog, entry.id)
        self._channel_config_target_name = entry.name

    def entry_content(self, entry):
        """What the views draw for ``entry``: its content, or the preview of its open channel settings dialog."""
        preview = self._channel_preview
        if preview is not None and preview.entry_id == entry.id and preview.base_content is entry.content:
            return preview.content
        return entry.content

    def _preview_entry_channel_config(self, entry_id: str, channels, normalize: bool) -> None:
        """Redraw the entry's curves with the dialog's settings at once; nothing is stored."""
        entry = self.snapshots.snapshots.entry(entry_id)
        content = entry.content.with_channel_configs(tuple(channels))
        if _measurement_flat_target_changed(entry, normalize):
            content = with_flat_target_enabled(content, normalize)
        self._channel_preview = _ChannelPreview(entry_id, entry.content, content)
        self.redraw_entry(entry)

    def _drop_channel_preview(self, entry_id: str) -> None:
        """Close: show the entry's stored settings again."""
        preview = self._channel_preview
        if preview is None or preview.entry_id != entry_id:
            return
        self._channel_preview = None
        try:
            entry = self.snapshots.snapshots.entry(entry_id)
        except KeyError:
            return
        self.redraw_entry(entry)

    def _apply_entry_channel_config(self, entry_id: str, channels, normalize: bool) -> None:
        """Apply in an entry's dialog: store its own settings (a Measurement's flat-target switch too)."""
        entry = self.snapshots.snapshots.entry(entry_id)
        channels = tuple(channels)
        channel_config_changed = channels != tuple(entry.content.channel_configs)
        normalization_changed = _measurement_flat_target_changed(entry, normalize)
        if not (channel_config_changed or normalization_changed):
            self.show_status("Channel settings unchanged")
            return
        if normalization_changed:
            self.snapshots.set_measurement_flat_target(entry.id, normalize)
        if channel_config_changed:
            self.snapshots.set_channel_configs(entry.id, channels)
        if self._channel_preview is not None and self._channel_preview.entry_id == entry.id:
            self._channel_preview = None
        self.redraw_entry(entry)
        self.show_status(f"Channel settings of '{entry.name}' updated: {len(channels)} channels")

    def _raise_channel_config_dialog(self, entry_id: str | None) -> bool:
        """Bring the open dialog forward when it edits ``entry_id`` (None: the project); else close it."""
        dialog = self.channel_config_dialog
        if dialog is None:
            return False
        if self._channel_config_target == entry_id:
            dialog.show()
            dialog.raise_()
            dialog.activateWindow()
            return True
        self.discard_channel_config_dialog()
        return False

    def _show_channel_config_dialog(self, dialog: ChannelConfigDialog, entry_id: str | None) -> None:
        self.channel_config_dialog = dialog
        self._channel_config_target = entry_id
        dialog.destroyed.connect(lambda *_args, dialog=dialog: self._forget_channel_config_dialog(dialog))
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def _forget_channel_config_dialog(self, dialog) -> None:
        if self.channel_config_dialog is dialog:
            self.channel_config_dialog = None
            self._channel_config_target = None

    @Slot(object, bool)
    def _apply_channel_config(self, channels: tuple[ChannelConfig, ...], normalize: bool) -> None:
        """Apply in the project dialog: the project's and Latest's settings; other entries keep theirs."""
        channels = tuple(channels)
        # Latest's settings and the project's differ after Restore inputs; Apply writes both.
        latest = self.snapshots.snapshots.latest
        channel_config_changed = channels != self.channel_configs() or (
            latest is not None and channels != tuple(latest.content.channel_configs)
        )
        valid_names = {channel.name for channel in channels}
        fallback = channels[0].name
        radiator_assignments_changed = any(radiator.channel not in valid_names for radiator in self.all_radiators())
        displayed = self.snapshots.displayed_entry
        # The views show the project's results (Latest, or a running solve) or another entry's.
        shows_project = displayed is None or displayed.is_latest
        project_dataset = (
            self.live_dataset
            if shows_project
            else (None if latest is None else latest.content.results.get("live_dataset"))
        )
        can_resynthesize = (
            not radiator_assignments_changed
            and project_dataset is not None
            and project_dataset.supports_channel_resynthesis
        )
        normalization_changed = normalize != self.preferences.normalized_channel_correction
        if not (channel_config_changed or normalization_changed or radiator_assignments_changed):
            self.show_status("Channel settings unchanged")
            return
        if not can_resynthesize and not self._confirm_clear_solved_data():
            return

        if normalization_changed:
            self._update_project_preferences(normalized_channel_correction=normalize)
        if channel_config_changed:
            self._save_channel_config(channels)
        if radiator_assignments_changed:
            self._geometry_store().reassign_channels(valid_names, fallback)
        if not can_resynthesize:
            self.solve_results_invalidated.emit("channel_config_changed")
            self.show_status(f"Channel settings updated: {len(channels)} channels")
            return
        # Every solve entry (Main, the Overlays, Latest) is synthesized with the project's flat-target switch
        # when projected, so a redraw picks up a change of it; a Measurement keeps its own. Main's dataset is
        # synthesized at once too, for what reads it directly (balloon, exports).
        if self.live_dataset is not None:
            synthesize_channels(
                self.live_dataset,
                self.displayed_channel_configs(),
                reference_angle_deg=self.preferences.horizontal_normalization_angle,
                flat_target_enabled=normalize,
            )
        self._refresh_channel_responses()
        self.show_status(f"Channel settings updated: {len(channels)} channels; plots resynthesized")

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
