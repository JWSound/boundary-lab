"""Main-window side of Measurements: open the "Add Measurement Data…" pop-up and add what it creates."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Slot
from PySide6.QtWidgets import QWidget

from blab.measurements.resampling import MeasurementSetError
from blab.snapshots import SnapshotEntry
from blab.snapshots.measurement import (
    MeasurementFileInput,
    create_measurement,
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
        if dialog is None:
            entries = self.snapshots.snapshots.entries_in_list_order()
            if not entries:
                return
            default = self.snapshots.displayed_entry or self.snapshots.snapshots.latest or entries[0]
            dialog = MeasurementDialog(
                entries,
                pick_files=self._pick_measurement_files,
                read_file=self._read_measurement_file,
                submit=self._create_measurement,
                source_id=default.id,
                parent=self,
            )
            self.measurement_dialog = dialog
            dialog.destroyed.connect(lambda *_args: setattr(self, "measurement_dialog", None))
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
        enabled, reference_angle = source_flat_target(
            source, reference_angle_deg=self.preferences.horizontal_normalization_angle
        )
        content = create_measurement(
            source,
            selection.channels,
            selection.files,
            self.snapshots.store,
            applied=selection.applied,
            flat_target_enabled=enabled,
            flat_target_reference_angle_deg=reference_angle,
        )
        entry = self.snapshots.add_measurement(content)
        self.show_status(f"Added '{entry.name}' from '{source.name}'")
