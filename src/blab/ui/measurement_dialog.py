"""The "Add Measurement Data…" pop-up: source entry, channel and setting selection, files and preview.

The dialog only collects a :class:`MeasurementSelection` and previews the files; ``submit`` (the main
window) turns it into a Measurement. Edit… reopens it with an ``initial`` selection.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from blab.config import ChannelConfig
from blab.measurements.files import MeasurementFile, Plane, RejectedFile, parse_measurement_files
from blab.measurements.model import ChannelSetting
from blab.measurements.resampling import MeasurementSetError, preview_channel
from blab.snapshots import SnapshotEntry
from blab.snapshots.measurement import MeasurementFileInput, measurement_file_name, source_channel_configs

MEASUREMENT_FILE_FILTER = "Measurements (*.frd *.txt);;All files (*)"
NO_USABLE_FILES = "No selected channel has a usable measurement file."
CHANNEL_LEFT_OUT = "No usable files – channel left out"
SOURCE_GONE_TOOLTIP = "Source '{name}' no longer exists"
CHANNEL_GONE_TOOLTIP = "Source '{name}' no longer has channel '{channel}'"
REJECTED_COLOR = QColor("red")
SETTING_LABELS = {
    ChannelSetting.HPF: "HPF",
    ChannelSetting.LPF: "LPF",
    ChannelSetting.TRIM: "Trim",
    ChannelSetting.DELAY: "Delay",
    ChannelSetting.POLARITY: "Polarity",
}


@dataclass(frozen=True)
class MeasurementSelection:
    """What the pop-up collects: the source entry, the selected channels and per channel settings and files.

    ``applied`` and ``files`` are keyed by channel name and may hold channels that are not selected. ``files``
    holds only the files the pop-up found usable.
    """

    source_id: str
    channels: tuple[str, ...]
    applied: Mapping[str, frozenset[ChannelSetting]] = field(default_factory=dict)
    files: Mapping[str, tuple[MeasurementFileInput, ...]] = field(default_factory=dict)


class MeasurementChannelRow(QGroupBox):
    """One source channel: the group's check selects it; settings, files and the preview of its files."""

    def __init__(self, channel: ChannelConfig, read_file: Callable[[MeasurementFileInput], bytes], parent=None):
        super().__init__(channel.name, parent)
        self.name = channel.name
        self._read_file = read_file
        self._files: list[MeasurementFileInput] = []
        #: One parse result per file in ``files``, in the same order (files can share a name).
        self._results: tuple[MeasurementFile | RejectedFile, ...] = ()
        self.setCheckable(True)
        self.setChecked(True)
        self.setToolTip("Untick to leave this channel out of the Measurement, including Sum")

        self.setting_boxes: dict[ChannelSetting, QCheckBox] = {}
        settings = QHBoxLayout()
        settings.addWidget(QLabel("Apply:", self))
        for setting, label in SETTING_LABELS.items():
            box = QCheckBox(label, self)
            box.setChecked(True)
            box.setToolTip(f"Untick when the measurement already contains the {label}; it is stored neutral")
            self.setting_boxes[setting] = box
            settings.addWidget(box)
        settings.addStretch(1)

        self.add_files_button = QPushButton("Add files…", self)
        self.remove_files_button = QPushButton("Remove", self)
        self.remove_files_button.setToolTip("Remove the selected files")
        self.remove_files_button.clicked.connect(self._remove_selected_files)
        buttons = QHBoxLayout()
        buttons.addWidget(self.add_files_button)
        buttons.addWidget(self.remove_files_button)
        buttons.addStretch(1)

        self.file_list = QListWidget(self)
        self.file_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.file_list.setMaximumHeight(120)
        self.preview_label = QLabel(self)
        self.preview_label.setWordWrap(True)
        self.status_label = QLabel(self)
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: red;")

        layout = QVBoxLayout(self)
        layout.addLayout(settings)
        layout.addLayout(buttons)
        layout.addWidget(self.file_list)
        layout.addWidget(self.preview_label)
        layout.addWidget(self.status_label)
        self.toggled.connect(lambda _checked: self._update_preview())
        self._update_preview()

    @property
    def selected(self) -> bool:
        return self.isChecked()

    @property
    def files(self) -> tuple[MeasurementFileInput, ...]:
        return tuple(self._files)

    @property
    def usable(self) -> tuple[MeasurementFile, ...]:
        return tuple(result for result in self._results if isinstance(result, MeasurementFile))

    @property
    def rejected(self) -> tuple[RejectedFile, ...]:
        return tuple(result for result in self._results if isinstance(result, RejectedFile))

    @property
    def usable_files(self) -> tuple[MeasurementFileInput, ...]:
        """The files that gave a usable measurement; rejected and unreadable ones are never read again."""
        return tuple(
            item for item, result in zip(self._files, self._results, strict=True) if isinstance(result, MeasurementFile)
        )

    def applied(self) -> frozenset[ChannelSetting]:
        return frozenset(setting for setting, box in self.setting_boxes.items() if box.isChecked())

    def set_applied(self, applied: frozenset[ChannelSetting]) -> None:
        for setting, box in self.setting_boxes.items():
            box.setChecked(setting in applied)

    def add_files(self, files: Sequence[MeasurementFileInput]) -> None:
        known = set(self._files)
        for item in files:
            if item not in known:
                self._files.append(item)
                known.add(item)
        self._reparse()

    def _remove_selected_files(self) -> None:
        rows = sorted((self.file_list.row(item) for item in self.file_list.selectedItems()), reverse=True)
        for row in rows:
            del self._files[row]
        self._reparse()

    def _reparse(self) -> None:
        readable: list[tuple[int, str, bytes]] = []
        results: list[MeasurementFile | RejectedFile | None] = [None] * len(self._files)
        for index, item in enumerate(self._files):
            name = measurement_file_name(item)
            try:
                readable.append((index, name, self._read_file(item)))
            except OSError as error:
                results[index] = RejectedFile(name, f"can't be read ({error.strerror or error})")
        parsed = parse_measurement_files((name, data) for _index, name, data in readable)
        for (index, _name, _data), result in zip(readable, parsed, strict=True):
            results[index] = result
        self._results = tuple(results)
        self._update_preview()

    def _update_preview(self) -> None:
        self.file_list.clear()
        for item, result in zip(self._files, self._results, strict=True):
            name = measurement_file_name(item)
            row = QListWidgetItem(name)
            if isinstance(result, RejectedFile):
                row.setText(f"{name} – {result.reason}")
                row.setForeground(QBrush(REJECTED_COLOR))
                row.setToolTip(f"Not used: {result.reason}")
            self.file_list.addItem(row)
        self.remove_files_button.setEnabled(bool(self._files))
        if not self.usable:
            self.preview_label.setText("No files" if not self._files else "")
            self.status_label.setText(CHANNEL_LEFT_OUT if self.selected and self._files else "")
            return
        preview = preview_channel(self.name, self.usable)
        lines = [f"{plane.value.capitalize()}: {_angles_text(preview.angles_deg[plane])}" for plane in Plane]
        lines.extend(str(note) for note in preview.notes)
        self.preview_label.setText("\n".join(lines))
        self.status_label.setText(preview.problem or "")


class MeasurementDialog(QDialog):
    """Pick a source entry, its channels and settings, and files per channel; ``submit`` creates the result.

    ``submit`` raises :class:`MeasurementSetError` (shown in the dialog, which stays open) when the files
    can't form a Measurement; otherwise the dialog closes. Edit… passes ``initial`` and the ``edited``
    Measurement. While its own source is chosen, a channel of the Measurement that the source no longer has
    keeps a row with the Measurement's own settings. When the source no longer exists (``source_gone``), the
    Measurement itself is offered as "<source> (deleted)" with only its own channels. Either way a setting
    the Measurement doesn't apply has no value to copy, so it can't be ticked.
    """

    def __init__(
        self,
        sources: Sequence[SnapshotEntry],
        *,
        pick_files: Callable[[QWidget], Sequence[MeasurementFileInput]],
        read_file: Callable[[MeasurementFileInput], bytes],
        submit: Callable[[MeasurementSelection], None],
        source_id: str | None = None,
        initial: MeasurementSelection | None = None,
        confirm_source_change: Callable[[SnapshotEntry], bool] | None = None,
        edited: SnapshotEntry | None = None,
        source_gone: bool = False,
        title: str = "Add Measurement Data",
        submit_text: str = "Create",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(640, 640)
        self._sources = {entry.id: entry for entry in sources}
        self._edited = edited
        self._pick_files = pick_files
        self._read_file = read_file
        self._submit = submit
        self._confirm_source_change = confirm_source_change
        self._rows: list[MeasurementChannelRow] = []
        #: The Measurement this pop-up edits (Edit…), or None when it creates one.
        self.edited_entry_id: str | None = None

        self.source_combo = QComboBox(self)
        self.source_combo.setToolTip("The entry whose channels and channel settings the Measurement uses")
        for entry in sources:
            self.source_combo.addItem(entry.name, entry.id)
        if edited is not None and source_gone:
            self._sources[edited.id] = edited
            self.source_combo.insertItem(0, f"{edited.content.measurement.source_name} (deleted)", edited.id)
        start_id = initial.source_id if initial is not None else source_id
        #: The edited Measurement's own source (the Measurement itself when that is gone).
        self._own_source_id = start_id if edited is not None else None
        index = self.source_combo.findData(start_id)
        self.source_combo.setCurrentIndex(max(index, 0))

        self._channels_widget = QWidget()
        self._channels_layout = QVBoxLayout(self._channels_widget)
        self._channels_layout.addStretch(1)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._channels_widget)

        self.error_label = QLabel(self)
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: red;")
        self.error_label.hide()

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel, self)
        self.create_button = buttons.addButton(submit_text, QDialogButtonBox.ButtonRole.AcceptRole)
        self.create_button.setDefault(True)
        self.create_button.clicked.connect(self.create)
        buttons.rejected.connect(self.reject)

        form = QFormLayout()
        form.addRow("Source:", self.source_combo)
        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(scroll, 1)
        layout.addWidget(self.error_label)
        layout.addWidget(buttons)

        self._build_rows()
        if initial is not None:
            self._apply(initial)
        self._source_index = self.source_combo.currentIndex()
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)

    # -- queries ------------------------------------------------------------------

    @property
    def source(self) -> SnapshotEntry | None:
        return self._sources.get(self.source_combo.currentData())

    def channel_names(self) -> tuple[str, ...]:
        return tuple(row.name for row in self._rows)

    def channel_row(self, name: str) -> MeasurementChannelRow:
        return next(row for row in self._rows if row.name == name)

    def selection(self) -> MeasurementSelection:
        """The current choice; ``channels`` holds the selected channels that have a usable file."""
        return MeasurementSelection(
            str(self.source_combo.currentData()),
            tuple(row.name for row in self._rows if row.selected and row.usable),
            {row.name: row.applied() for row in self._rows},
            {row.name: row.usable_files for row in self._rows},
        )

    # -- actions --------------------------------------------------------------------

    def create(self) -> bool:
        """Hand the selection to ``submit`` and close; False (and the reason shown) when it is refused."""
        selection = self.selection()
        try:
            if not selection.channels:
                raise MeasurementSetError(NO_USABLE_FILES)
            self._submit(selection)
        except MeasurementSetError as error:
            self.error_label.setText(str(error))
            self.error_label.show()
            return False
        self.error_label.hide()
        self.accept()
        return True

    def _build_rows(self) -> None:
        """One row per channel of the source; a channel of the same name keeps its selection and files.

        While Edit… shows the Measurement's own source, the Measurement's channels the source lacks follow.
        """
        previous = {row.name: row for row in self._rows}
        for row in self._rows:
            self._channels_layout.removeWidget(row)
            row.deleteLater()
        self._rows = []
        source = self.source
        configs = list(() if source is None else source_channel_configs(source))
        from_source = {channel.name for channel in configs}
        own_source = self._edited is not None and self.source_combo.currentData() == self._own_source_id
        if own_source:
            configs.extend(
                channel for channel in self._edited.content.channel_configs if channel.name not in from_source
            )
        for channel in configs:
            row = MeasurementChannelRow(channel, self._read_file, self._channels_widget)
            row.add_files_button.clicked.connect(lambda _checked=False, row=row: self._add_files(row))
            old = previous.get(channel.name)
            if old is not None:
                row.setChecked(old.selected)
                row.set_applied(old.applied())
                row.add_files(old.files)
            self._channels_layout.insertWidget(len(self._rows), row)
            self._rows.append(row)
        if own_source:
            self._lock_settings_without_values(gone=source is self._edited, from_source=from_source)

    def _lock_settings_without_values(self, *, gone: bool, from_source: set[str]) -> None:
        """A setting the Measurement stores neutral has no value to apply again without its source channel."""
        stored = self._edited.content.measurement
        for row in self._rows:
            if gone:
                tooltip = SOURCE_GONE_TOOLTIP.format(name=stored.source_name)
            elif row.name not in from_source:
                tooltip = CHANNEL_GONE_TOOLTIP.format(name=stored.source_name, channel=row.name)
            else:
                continue
            channel = stored.channel(row.name)
            applied = frozenset() if channel is None else channel.applied
            for setting, box in row.setting_boxes.items():
                if setting not in applied:
                    box.setChecked(False)
                    box.setEnabled(False)
                    box.setToolTip(tooltip)

    def _on_source_changed(self, index: int) -> None:
        """Rebuild the channels for the new source, once ``confirm_source_change`` (if any) agrees."""
        source = self.source
        if self._confirm_source_change is not None and source is not None and not self._confirm_source_change(source):
            self.source_combo.blockSignals(True)
            self.source_combo.setCurrentIndex(self._source_index)
            self.source_combo.blockSignals(False)
            return
        self._source_index = index
        self._build_rows()

    def _apply(self, selection: MeasurementSelection) -> None:
        for row in self._rows:
            row.setChecked(row.name in selection.channels)
            if row.name in selection.applied:
                row.set_applied(frozenset(selection.applied[row.name]))
            row.add_files(tuple(selection.files.get(row.name, ())))

    def _add_files(self, row: MeasurementChannelRow) -> None:
        files = self._pick_files(self)
        if files:
            row.add_files(tuple(Path(item) if isinstance(item, str) else item for item in files))


def _angles_text(angles: Sequence[float]) -> str:
    if not angles:
        return "none"
    count = f"({len(angles)} angle{'s' if len(angles) != 1 else ''})"
    if len(angles) == 1:
        return f"{_angle(angles[0])}° {count}"
    return f"{_angle(min(angles))}° … {_angle(max(angles))}° {count}"


def _angle(angle: float) -> str:
    return f"−{-angle:g}" if angle < 0 else f"{angle:g}"
