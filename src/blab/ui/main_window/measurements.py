"""Main-window side of Measurements: open the "Add Measurement Data…" pop-up and add what it creates."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Slot
from PySide6.QtWidgets import QWidget

from blab.measurements.resampling import MeasurementSetError
from blab.snapshots import SnapshotContent, SnapshotEntry
from blab.snapshots.measurement import (
    MeasurementFileInput,
    create_measurement,
    edit_measurement,
    measurement_file_bytes,
    source_flat_target,
)
from blab.ui.measurement_dialog import MEASUREMENT_FILE_FILTER, MeasurementDialog, MeasurementSelection


class MeasurementsMixin:
    """Creates Measurements from the pop-up; the list rules and synthesis live in :mod:`blab.snapshots`."""

    measurement_dialog: MeasurementDialog | None = None

    @Slot()
    def open_measurement_dialog(self) -> None:
        dialog = self.measurement_dialog
        if dialog is None or dialog.edited_entry_id is not None:
            entries = self.snapshots.snapshots.entries_in_list_order()
            if not entries:
                return
            default = self.snapshots.displayed_entry or self.snapshots.snapshots.latest or entries[0]
            dialog = self._show_measurement_dialog(
                MeasurementDialog(
                    entries,
                    pick_files=self._pick_measurement_files,
                    read_file=self._read_measurement_file,
                    submit=self._create_measurement,
                    source_id=default.id,
                    parent=self,
                )
            )
        self._raise_measurement_dialog(dialog)

    @Slot(str)
    def edit_measurement(self, entry_id: str) -> None:
        """Reopen the pop-up prefilled with the Measurement's source, channels, settings and files."""
        dialog = self.measurement_dialog
        if dialog is None or dialog.edited_entry_id != entry_id:
            entry = self.snapshots.snapshots.entry(entry_id)
            measurement = entry.content.measurement
            sources = [other for other in self.snapshots.snapshots.entries_in_list_order() if other is not entry]
            source = next((other for other in sources if other.name == measurement.source_name), None)
            initial = MeasurementSelection(
                entry.id if source is None else source.id,
                tuple(channel.name for channel in measurement.channels),
                {channel.name: channel.applied for channel in measurement.channels},
                {channel.name: channel.files for channel in measurement.channels},
            )
            dialog = self._show_measurement_dialog(
                MeasurementDialog(
                    sources,
                    pick_files=self._pick_measurement_files,
                    read_file=self._read_measurement_file,
                    submit=lambda selection: self._apply_measurement_edit(entry_id, initial.source_id, selection),
                    initial=initial,
                    confirm_source_change=self._confirm_measurement_source_change,
                    edited=entry,
                    source_gone=source is None,
                    title=f"Edit '{entry.name}'",
                    submit_text="Apply",
                    parent=self,
                )
            )
            dialog.edited_entry_id = entry_id
        self._raise_measurement_dialog(dialog)

    def _show_measurement_dialog(self, dialog: MeasurementDialog) -> MeasurementDialog:
        self.discard_measurement_dialog()
        self.measurement_dialog = dialog
        dialog.destroyed.connect(lambda *_args: self._forget_measurement_dialog(dialog))
        return dialog

    def _forget_measurement_dialog(self, dialog: MeasurementDialog) -> None:
        if self.measurement_dialog is dialog:
            self.measurement_dialog = None

    @staticmethod
    def _raise_measurement_dialog(dialog: MeasurementDialog) -> None:
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()

    def discard_measurement_dialog(self) -> None:
        dialog, self.measurement_dialog = self.measurement_dialog, None
        if dialog is not None:
            dialog.deleteLater()

    def _pick_measurement_files(self, parent: QWidget) -> list[Path]:
        return self.file_dialogs.open_files(parent, "Add Measurement Files", MEASUREMENT_FILE_FILTER)

    def _read_measurement_file(self, item: MeasurementFileInput) -> bytes:
        return measurement_file_bytes(item, self.snapshots.store)

    def _measurement_source(self, selection: MeasurementSelection) -> SnapshotEntry:
        try:
            return self.snapshots.snapshots.entry(selection.source_id)
        except KeyError:
            raise MeasurementSetError("The source entry no longer exists; choose another source.") from None

    def _create_measurement(self, selection: MeasurementSelection) -> None:
        source = self._measurement_source(selection)
        entry = self.snapshots.add_measurement(self._measurement_from_source(source, selection))
        self.show_status(f"Added '{entry.name}' from '{source.name}'")

    def _measurement_from_source(self, source: SnapshotEntry, selection: MeasurementSelection) -> SnapshotContent:
        enabled, reference_angle = source_flat_target(
            source, reference_angle_deg=self.preferences.horizontal_normalization_angle
        )
        return create_measurement(
            source,
            selection.channels,
            selection.files,
            self.snapshots.store,
            applied=selection.applied,
            flat_target_enabled=enabled,
            flat_target_reference_angle_deg=reference_angle,
        )

    def _apply_measurement_edit(self, entry_id: str, source_id: str, selection: MeasurementSelection) -> None:
        """Replace the Measurement's content; ``source_id`` is its source's id when Edit… opened.

        ``source_id`` is the Measurement's own id when its source was gone; the dialog then offers the
        Measurement itself in its place.
        """
        try:
            entry = self.snapshots.snapshots.entry(entry_id)
        except KeyError:
            raise MeasurementSetError("This Measurement no longer exists.") from None
        if selection.source_id == source_id:
            content = edit_measurement(
                entry,
                None
                if source_id == entry_id or not self._has_entry(source_id)
                else self.snapshots.snapshots.entry(source_id),
                selection.channels,
                selection.files,
                self.snapshots.store,
                applied=selection.applied,
            )
        else:
            content = self._measurement_from_source(self._measurement_source(selection), selection)
        self.snapshots.replace_measurement(entry_id, content)
        self.show_status(f"Updated '{entry.name}'")

    def _confirm_measurement_source_change(self, source: SnapshotEntry) -> bool:
        return self.confirm(
            "Change Measurement Source",
            f"Copy the channel settings from '{source.name}' again?\n\n"
            "Channels with the same name keep their files; files of channels that "
            f"'{source.name}' doesn't have are dropped.",
        )

    def _has_entry(self, entry_id: str) -> bool:
        try:
            self.snapshots.snapshots.entry(entry_id)
        except KeyError:
            return False
        return True
