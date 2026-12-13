"""Per-channel parametric equalizer and live bank response."""

import numpy as np
from matplotlib.backend_bases import MouseButton
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from blab.channel_synthesis import peq_response
from blab.config import MAX_PEQ_BANDS, PEQ_RANGES, PEQBandConfig
from blab.plot_style import (
    AUDIO_AXIS_TICKS,
    GRID_LINE_ALPHA,
    MINOR_GRID_LINE_ALPHA,
    apply_audio_frequency_axis,
    apply_compact_plot_text,
)


class PEQButton(QPushButton):
    def __init__(self, name_item: QTableWidgetItem, bands: tuple[PEQBandConfig, ...]):
        super().__init__()
        self.name_item = name_item
        self.bands = bands
        self.setToolTip("Edit parametric EQ")
        self._update_label()
        self.clicked.connect(self._edit)

    def _update_label(self):
        count = sum(b.enabled for b in self.bands)
        self.setText(f"PEQ ({count})" if count else "PEQ")

    def _edit(self):
        dialog = PEQDialog(self.name_item.text().strip(), self.bands, self.window())
        if dialog.exec() == QDialog.Accepted:
            self.bands = dialog.bands()
            self._update_label()
        dialog.deleteLater()


class PEQDialog(QDialog):
    def __init__(self, name: str, bands: tuple[PEQBandConfig, ...], parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Parametric EQ — {name}")
        self.resize(740, 510)
        layout = QVBoxLayout(self)
        self.canvas = FigureCanvasQTAgg(Figure(figsize=(7, 3), layout="constrained"))
        self.canvas.setMinimumHeight(180)
        self.axes = self.canvas.figure.subplots()
        apply_audio_frequency_axis(self.axes)
        self.axes.set_xlabel("Frequency (Hz)")
        self.axes.set_ylabel("Gain (dB)")
        self.axes.grid(which="major", color="#808080", alpha=GRID_LINE_ALPHA)
        self.axes.grid(which="minor", color="#808080", alpha=MINOR_GRID_LINE_ALPHA)
        self.axes.axhline(0, color="#808080", linewidth=1)
        (self.curve,) = self.axes.plot([], [], linewidth=1.6)
        color = self.curve.get_color()
        (self.individual,) = self.axes.plot([], [], "--", color=color, alpha=0.6, linewidth=1)
        (self.points,) = self.axes.plot([], [], "o", color=color, ms=7, mec="white", zorder=4, clip_on=False)
        (self.highlight,) = self.axes.plot([], [], "o", color=color, ms=10, mec="black", zorder=5, clip_on=False)
        # Unclipped markers must not change the axes margins when hover toggles.
        self.points.set_in_layout(False)
        self.highlight.set_in_layout(False)
        self.selected = self.hovered = self.drag = None
        self.focused_column = None
        self.positions = {}
        self.canvas.setToolTip(
            "Drag a dot to adjust frequency and gain. Scroll over it to adjust Q.\n"
            "Hold Shift for fine control. Click again to cycle overlapping bands."
        )
        self.canvas.mpl_connect("button_press_event", self._press)
        self.canvas.mpl_connect("motion_notify_event", self._motion)
        self.canvas.mpl_connect("button_release_event", self._release)
        self.canvas.mpl_connect("scroll_event", self._scroll)
        self.canvas.mpl_connect("figure_leave_event", self._leave)
        apply_compact_plot_text(self.axes)
        layout.addWidget(self.canvas, 1)

        self.table = QTableWidget(4, 0)
        self.table.setSelectionMode(QTableWidget.NoSelection)
        self.table.setVerticalHeaderLabels(["Enabled", "Frequency (Hz)", "Q", "Gain (dB)"])
        self.table.horizontalHeader().setMinimumSectionSize(114)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setFixedHeight(
            4 * max(32, self.fontMetrics().height() + 14)
            + self.table.horizontalHeader().sizeHint().height()
            + self.table.horizontalScrollBar().sizeHint().height()
            + 6
        )
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        layout.addWidget(self.table)
        controls = QHBoxLayout()
        layout.addLayout(controls)
        self.add_button = QPushButton("Add Band")
        self.remove_button = QPushButton("Remove Last")
        reset = QPushButton("Reset")
        for button, action in ((self.add_button, self._add), (self.remove_button, self._remove), (reset, self._reset)):
            button.setAutoDefault(False)
            button.clicked.connect(action)
            controls.addWidget(button)
        controls.addStretch()
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        controls.addWidget(buttons)
        self.timer = QTimer(self, interval=35, singleShot=True)
        self.timer.timeout.connect(self._preview)
        for band in bands or (PEQBandConfig(),) * 5:
            self._append(band)
        self._preview()

    def _append(self, band):
        col = self.table.columnCount()
        self.table.insertColumn(col)
        self.table.setHorizontalHeaderItem(col, QTableWidgetItem(f"Band {col + 1}"))
        cell = QWidget()
        box = QHBoxLayout(cell)
        box.setContentsMargins(0, 0, 0, 0)
        check = QCheckBox()
        check.setChecked(band.enabled)
        check.setAccessibleName(f"Enable band {col + 1}")
        box.addWidget(check, alignment=Qt.AlignCenter)
        self.table.setCellWidget(0, col, cell)
        check.toggled.connect(self._schedule)
        for row, (key, step, decimals) in enumerate((("frequency_hz", 1, 2), ("q", 0.05, 3), ("gain_db", 0.1, 2)), 1):
            spin = QDoubleSpinBox()
            spin.setDecimals(decimals)
            spin.setRange(*PEQ_RANGES[key])
            spin.setSingleStep(step)
            spin.setValue(getattr(band, key))
            spin.setAccessibleName(f"Band {col + 1} {self.table.verticalHeaderItem(row).text()}")
            spin.valueChanged.connect(self._schedule)
            self.table.setCellWidget(row, col, spin)
        self.add_button.setEnabled(col + 1 < MAX_PEQ_BANDS)
        self.remove_button.setEnabled(True)

    def _add(self):
        self._append(PEQBandConfig(enabled=True))
        self.table.scrollTo(self.table.model().index(0, self.table.columnCount() - 1))
        self._preview()

    def _remove(self):
        self.table.removeColumn(self.table.columnCount() - 1)
        self.remove_button.setEnabled(self.table.columnCount() > 0)
        self.add_button.setEnabled(True)
        self._preview()

    def _reset(self):
        count = self.table.columnCount()
        self.table.setColumnCount(0)
        for _ in range(count):
            self._append(PEQBandConfig())
        self._preview()

    def bands(self) -> tuple[PEQBandConfig, ...]:
        return tuple(
            PEQBandConfig(
                frequency_hz=self.table.cellWidget(1, col).value(),
                q=self.table.cellWidget(2, col).value(),
                gain_db=self.table.cellWidget(3, col).value(),
                enabled=self.table.cellWidget(0, col).findChild(QCheckBox).isChecked(),
            )
            for col in range(self.table.columnCount())
        )

    def _schedule(self):
        self.timer.start()

    def _hits(self, event):
        distances = []
        for col, point in self.positions.items():
            x, y = self.axes.transData.transform(point)
            distance = np.hypot(event.x - x, event.y - y)
            if distance <= 10 * self.canvas.device_pixel_ratio:
                distances.append((distance, col))
        distances.sort()
        return [col for distance, col in distances if distance <= distances[0][0] + 2]

    def _focus_band(self):
        col = self.hovered if self.hovered is not None else self.selected
        if col is None:
            self.highlight.set_data([], [])
        else:
            frequency, gain = self.positions[col]
            self.highlight.set_data([frequency], [gain])
        if col != self.focused_column:
            for index in range(self.table.columnCount()):
                item = self.table.horizontalHeaderItem(index)
                font = item.font()
                font.setBold(index == col)
                item.setFont(font)
            if col is not None:
                self.table.scrollTo(self.table.model().index(0, col))
            self.focused_column = col
        self.canvas.setCursor(Qt.SizeAllCursor if self.hovered is not None else Qt.ArrowCursor)
        self.canvas.draw_idle()

    def _press(self, event):
        if event.button != MouseButton.LEFT:
            return
        if self.timer.isActive():
            self._preview()
        hits = self._hits(event)
        if hits:
            index = hits.index(self.selected) + 1 if self.selected in hits else 0
            self.selected = self.hovered = hits[index % len(hits)]
            self.drag = (event.x, event.y)
            self.canvas.figure.set_layout_engine("none")
        else:
            self.selected = self.hovered = None
        self._preview()

    @staticmethod
    def _fine(event):
        return "shift" in (event.key or "") or "shift" in getattr(event, "modifiers", ())

    def _motion(self, event):
        if self.drag is None:
            hits = self._hits(event)
            col = self.selected if self.selected in hits else next(iter(hits), None)
            if col != self.hovered:
                self.hovered = col
                self._focus_band()
            return
        # Relative screen movement keeps the grab offset and allows Shift mid-drag.
        delta = np.array([event.x, event.y]) - self.drag
        self.drag = (event.x, event.y)
        transform = self.axes.transData
        origin = transform.transform(self.positions[self.selected])
        frequency, gain = transform.inverted().transform(origin + delta * (0.1 if self._fine(event) else 1))
        self.table.cellWidget(1, self.selected).setValue(frequency)
        self.table.cellWidget(3, self.selected).setValue(gain)
        self._preview()

    def _release(self, event):
        if event.button == MouseButton.LEFT and self.drag is not None:
            self.drag = None
            self.canvas.figure.set_layout_engine("constrained")
            self._preview()
            self._motion(event)

    def _leave(self, event):
        if self.drag is None:
            self.hovered = None
            self._focus_band()

    def _scroll(self, event):
        if self.drag is not None or not event.step:
            return
        if self.timer.isActive():
            self._preview()
        hits = self._hits(event)
        if not hits:
            return
        self.selected = self.hovered = self.selected if self.selected in hits else hits[0]
        spin = self.table.cellWidget(2, self.selected)
        ratio = 1.01 if self._fine(event) else 1.1
        # Qt reports touchpad pixel deltas in place of discrete wheel steps.
        step = event.step
        if event.guiEvent is not None and not event.guiEvent.pixelDelta().isNull():
            step /= 40
        change = spin.value() * (ratio ** np.clip(step, -10, 10) - 1)
        spin.setValue(spin.value() + np.copysign(max(abs(change), 0.001), step))
        self._preview()

    def _preview(self):
        self.timer.stop()
        bands = self.bands()
        self.positions = {i: (b.frequency_hz, b.gain_db) for i, b in enumerate(bands) if b.enabled}
        if self.selected not in self.positions:
            if self.drag is not None:
                self.canvas.figure.set_layout_engine("constrained")
            self.selected = self.drag = None
        if self.hovered not in self.positions:
            self.hovered = None
        centers = [p[0] for p in self.positions.values()]
        gains = [p[1] for p in self.positions.values()]
        self.points.set_data(centers, gains)
        low = min([20, *centers])
        high = max([20000, *centers])
        if self.drag is not None:
            low, high = self.axes.get_xlim()
        # Include exact centers so narrow peaks survive the logarithmic sampling.
        frequencies = np.unique(np.r_[np.geomspace(low, high, 8192), centers])
        gain = 20 * np.log10(np.abs(peq_response(bands, frequencies)))
        self.curve.set_data(frequencies, gain)
        if self.selected is not None:
            single = peq_response((bands[self.selected],), frequencies)
            self.individual.set_data(frequencies, 20 * np.log10(np.abs(single)))
        else:
            self.individual.set_data([], [])
        if self.drag is None:
            ticks = [1, 2, 5, 10, *AUDIO_AXIS_TICKS, 50000, 100000]
            self.axes.set_xticks(ticks, [f"{x // 1000}k" if x >= 1000 else str(x) for x in ticks])
            self.axes.set_xlim(low, high)
            peak = max([np.max(np.abs(gain)), *map(abs, gains)])
            limit = max(6, 3 * np.ceil(peak / 3 + 0.1))
            self.axes.set_ylim(-limit, limit)
        self._focus_band()
