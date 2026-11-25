"""An Isobar plot shows one chosen entry (Main or an Overlay) and keeps labelled captured contours."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication, QFrame, QVBoxLayout

from blab.ui.plots import FINAL_ISOBAR_SHADING, IsobarCanvas

_APP = QApplication.instance() or QApplication([])

ENTRIES = (("main", "Latest"), ("a", "Wide"), ("b", "Narrow"))


def _wheel(widget, steps: int) -> None:
    """Turn the wheel over ``widget``: positive steps scroll down (towards later entries)."""
    for _ in range(abs(steps)):
        delta = -120 if steps > 0 else 120
        event = QWheelEvent(
            QPointF(5, 5),
            QPointF(widget.mapToGlobal(QPoint(5, 5))),
            QPoint(0, 0),
            QPoint(0, delta),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(widget, event)


def _draw(canvas: IsobarCanvas, offset_db: float = 0.0) -> None:
    freqs = np.geomspace(100.0, 10000.0, 8)
    angles = np.linspace(-180.0, 180.0, 9)
    values = -np.abs(angles)[:, None] / 10.0 + np.log10(freqs)[None, :] + offset_db
    canvas.update_plot(freqs, angles, values, -30.0, 6.0, shading=FINAL_ISOBAR_SHADING, contour_step_db=3.0)


def _texts(canvas: IsobarCanvas) -> list[str]:
    """The texts drawn on the plot (drawing applies a pending clear, as showing the plot would)."""
    canvas.draw()
    return [text.get_text() for text in canvas.axes.texts if text.get_visible()]


def test_entry_selector_lists_main_and_overlays_and_keeps_the_choice_while_it_is_listed() -> None:
    canvas = IsobarCanvas("Horizontal Isobar")
    selected = []
    canvas.entry_selected.connect(lambda: selected.append(canvas.selected_entry_id))

    canvas.set_entries(ENTRIES)
    assert [canvas.entry_selector.itemText(i) for i in range(canvas.entry_selector.count())] == [
        "Latest",
        "Wide",
        "Narrow",
    ]
    assert canvas.selected_entry_id == "main"

    canvas.entry_selector.setCurrentIndex(2)
    assert canvas.selected_entry_id == "b"
    assert selected == ["b"]

    canvas.set_entries((("main", "Latest"), ("c", "New"), ("b", "Narrower")))
    assert canvas.selected_entry_id == "b"
    canvas.set_entries((("main", "Latest"),))
    assert canvas.selected_entry_id == "main"
    assert selected == ["b"], "list updates are not user selections"


def test_title_names_the_overlay_shown() -> None:
    canvas = IsobarCanvas("Horizontal Isobar")
    titles = []
    canvas.displayed_title_changed.connect(titles.append)
    canvas.set_entries(ENTRIES)
    assert canvas.display_title == "Horizontal Isobar"

    canvas.entry_selector.setCurrentIndex(1)
    assert canvas.display_title == "Horizontal Isobar – Wide"
    assert canvas.axes.get_title() == "Horizontal Isobar – Wide"
    assert titles[-1] == "Horizontal Isobar – Wide"

    _draw(canvas)
    assert canvas.axes.get_title() == "Horizontal Isobar – Wide"
    canvas.set_entries((("main", "Latest"), ("a", "Wider")))
    assert canvas.display_title == "Horizontal Isobar – Wider"
    canvas.entry_selector.setCurrentIndex(0)
    assert canvas.display_title == "Horizontal Isobar"
    assert titles[-1] == "Horizontal Isobar"


def test_wheel_anywhere_over_the_panel_steps_through_entries_without_wrapping() -> None:
    canvas = IsobarCanvas("Horizontal Isobar")
    panel = QFrame()
    QVBoxLayout(panel).addWidget(canvas)
    canvas.install_entry_wheel(panel)
    canvas.set_entries(ENTRIES)
    selected = []
    canvas.entry_selected.connect(lambda: selected.append(canvas.selected_entry_id))

    _wheel(canvas, 1)
    assert canvas.selected_entry_id == "a"
    _wheel(panel, 1)
    assert canvas.selected_entry_id == "b"
    _wheel(canvas.entry_selector, 1)
    assert canvas.selected_entry_id == "b", "stops at the last entry"
    _wheel(canvas.entry_selector, -1)
    assert canvas.selected_entry_id == "a"
    _wheel(canvas, -3)
    assert canvas.selected_entry_id == "main", "stops at the first entry"
    assert selected == ["a", "b", "a", "main"]


def test_captured_contours_carry_their_entry_and_survive_switching() -> None:
    canvas = IsobarCanvas("Horizontal Isobar")
    canvas.set_entries(ENTRIES)
    canvas.entry_selector.setCurrentIndex(1)
    _draw(canvas)

    assert canvas.capture_contours()
    assert "Contours: Wide" in _texts(canvas)
    captured = canvas._contour_artist

    canvas.entry_selector.setCurrentIndex(0)
    _draw(canvas, offset_db=2.0)
    assert canvas.has_captured_contours
    assert "Contours: Wide" in _texts(canvas)
    assert canvas._contour_artist is not None
    assert captured is not None

    canvas.clear_for_solve()
    assert "Contours: Wide" in _texts(canvas)

    canvas.clear_contours()
    assert not [text for text in _texts(canvas) if text.startswith("Contours:")]


def test_contours_captured_without_entries_have_no_label() -> None:
    canvas = IsobarCanvas("Horizontal Isobar")
    _draw(canvas)
    assert canvas.capture_contours()
    assert not [text for text in _texts(canvas) if text.startswith("Contours:")]
