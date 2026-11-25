"""Each Isobar plot of the main window shows Main or an Overlay, chosen independently."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication

from blab.ui.plots import FINAL_ISOBAR_ANGLE_SAMPLES, FINAL_ISOBAR_FREQ_SAMPLES
from blab.ui.snapshots_panel import OVERLAY_COLUMN
from fake_solve import drop_previous_snapshot, fake_solve
from plot_mouse import press_right, release_right

ISOBARS = ("horizontal_isobar", "vertical_isobar")


def _snapshot(window, name: str, off_axis: complex):
    """Solve with ``off_axis`` pressure at 90 degrees and keep it as a Snapshot called ``name``."""
    fake_solve(window, off_axis=off_axis)
    window.snapshots_panel.copy_button.click()
    entry = window.snapshots_panel.current_entry()
    window.snapshots.rename(entry.id, name)
    return entry


def _tick_overlay(window, entry, checked: bool = True) -> None:
    state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
    window.snapshots_panel.item_for(entry.id).setCheckState(OVERLAY_COLUMN, state)


def _show_isobars(window, monkeypatch) -> None:
    """Show both Isobar docks and let refreshes treat them as on screen (the test window is never exposed)."""
    for plot_id in ISOBARS:
        window.plot_docks[plot_id].show()
    monkeypatch.setattr(window, "_plot_entry_is_actively_visible", lambda entry: entry.plot_id in ISOBARS)


def _names(canvas) -> list[str]:
    return [canvas.entry_selector.itemText(index) for index in range(canvas.entry_selector.count())]


def _dock_label(window, plot_id: str) -> str:
    return window.plot_docks[plot_id].titleBarWidget().label.text()


def _isobar_db(window, entry, attribute: str) -> np.ndarray:
    projection = window.project_entry(
        entry, angle_samples=FINAL_ISOBAR_ANGLE_SAMPLES, freq_samples=FINAL_ISOBAR_FREQ_SAMPLES
    )
    isobar = projection.isobar
    return np.clip(getattr(isobar, attribute), isobar.clip_min_db, isobar.clip_max_db)


def _wheel_down(widget) -> None:
    event = QWheelEvent(
        QPointF(5, 5),
        QPointF(widget.mapToGlobal(QPoint(5, 5))),
        QPoint(0, 0),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(widget, event)


def test_each_isobar_plot_shows_the_entry_chosen_in_its_dropdown(main_window, monkeypatch) -> None:
    _show_isobars(main_window, monkeypatch)
    wide = _snapshot(main_window, "Wide", 0.3 - 0.3j)
    fake_solve(main_window, off_axis=0.1 - 0.1j)
    drop_previous_snapshot(main_window)
    latest = main_window.snapshots.snapshots.latest
    horizontal, vertical = main_window.horizontal_plot, main_window.vertical_plot
    main_db = _isobar_db(main_window, latest, "horizontal_db")
    wide_db = _isobar_db(main_window, wide, "horizontal_db")
    assert not np.allclose(main_db, wide_db), "the two solves must differ off axis"

    _tick_overlay(main_window, wide)
    assert _names(horizontal) == [latest.name, "Wide"]
    assert _names(vertical) == [latest.name, "Wide"]

    horizontal.entry_selector.setCurrentIndex(1)
    np.testing.assert_allclose(horizontal._mesh_values_db, wide_db, atol=1e-5)
    np.testing.assert_allclose(vertical._mesh_values_db, _isobar_db(main_window, latest, "vertical_db"), atol=1e-5)
    assert _dock_label(main_window, "horizontal_isobar") == "Horizontal Isobar – Wide"
    assert _dock_label(main_window, "vertical_isobar") == "Vertical Isobar"

    main_window.refresh_plots()
    np.testing.assert_allclose(horizontal._mesh_values_db, wide_db, atol=1e-5)

    main_window.snapshots.rename(wide.id, "Wider")
    assert _dock_label(main_window, "horizontal_isobar") == "Horizontal Isobar – Wider"

    _tick_overlay(main_window, wide, False)
    assert _names(horizontal) == [latest.name]
    np.testing.assert_allclose(horizontal._mesh_values_db, main_db, atol=1e-5)
    assert _dock_label(main_window, "horizontal_isobar") == "Horizontal Isobar"


def test_wheel_over_the_isobar_panel_steps_through_the_entries(main_window, monkeypatch) -> None:
    _show_isobars(main_window, monkeypatch)
    wide = _snapshot(main_window, "Wide", 0.3 - 0.3j)
    fake_solve(main_window, off_axis=0.1 - 0.1j)
    drop_previous_snapshot(main_window)
    _tick_overlay(main_window, wide)

    _wheel_down(main_window.plot_docks["vertical_isobar"].widget())
    assert main_window.vertical_plot.selected_entry_name == "Wide"
    np.testing.assert_allclose(
        main_window.vertical_plot._mesh_values_db, _isobar_db(main_window, wide, "vertical_db"), atol=1e-5
    )
    assert main_window.horizontal_plot.selected_entry_name != "Wide"


def test_captured_contours_name_the_entry_and_stay_when_switching(main_window, monkeypatch) -> None:
    _show_isobars(main_window, monkeypatch)
    wide = _snapshot(main_window, "Wide", 0.3 - 0.3j)
    fake_solve(main_window, off_axis=0.1 - 0.1j)
    drop_previous_snapshot(main_window)
    _tick_overlay(main_window, wide)
    horizontal = main_window.horizontal_plot
    horizontal.entry_selector.setCurrentIndex(1)
    main_window.refresh_contour_controls()
    assert main_window.capture_contour_actions["horizontal_isobar"].isEnabled()

    main_window.capture_isobar_contours("horizontal_isobar")
    horizontal.entry_selector.setCurrentIndex(0)

    assert horizontal.has_captured_contours
    horizontal.draw()
    assert "Contours: Wide" in [text.get_text() for text in horizontal.axes.texts]


def test_png_export_title_names_the_overlay_shown(main_window, tmp_path, monkeypatch) -> None:
    _show_isobars(main_window, monkeypatch)
    wide = _snapshot(main_window, "Wide", 0.3 - 0.3j)
    fake_solve(main_window, off_axis=0.1 - 0.1j)
    drop_previous_snapshot(main_window)
    _tick_overlay(main_window, wide)
    main_window.horizontal_plot.entry_selector.setCurrentIndex(1)
    titles = []
    monkeypatch.setattr(main_window.file_dialogs, "save_file", lambda *args: tmp_path / "isobar.png")
    monkeypatch.setattr(
        "blab.ui.main_window.exports.export_plot_png",
        lambda figure, path, dpi: titles.append(figure.axes[0].get_title()) or path,
    )

    main_window.export_plot("horizontal_isobar")

    assert titles == ["Horizontal Isobar – Wide"]
    np.testing.assert_allclose(
        main_window.horizontal_plot._mesh_values_db, _isobar_db(main_window, wide, "horizontal_db"), atol=1e-5
    )


def test_the_dropdown_lists_main_alone_whenever_there_are_results(main_window, monkeypatch) -> None:
    _show_isobars(main_window, monkeypatch)
    horizontal = main_window.horizontal_plot
    assert horizontal.entry_selector.isHidden()

    fake_solve(main_window)

    latest = main_window.snapshots.snapshots.latest
    for canvas in (horizontal, main_window.vertical_plot):
        assert not canvas.entry_selector.isHidden()
        assert _names(canvas) == [latest.name]

    main_window.snapshots.reset()  # what a new project does to the list
    assert horizontal.entry_selector.isHidden()


def test_right_click_hold_on_an_isobar_plot_shows_overlay_1(main_window, monkeypatch) -> None:
    _show_isobars(main_window, monkeypatch)
    wide = _snapshot(main_window, "Wide", 0.3 - 0.3j)
    narrow = _snapshot(main_window, "Narrow", 0.05 - 0.05j)
    fake_solve(main_window, off_axis=0.1 - 0.1j)
    drop_previous_snapshot(main_window)
    _tick_overlay(main_window, wide)
    _tick_overlay(main_window, narrow)
    horizontal = main_window.horizontal_plot
    overlay_1 = main_window.snapshots.snapshots.overlays_in_list_order()[0]
    assert horizontal.toolTip()
    horizontal.entry_selector.setCurrentIndex(2)  # shows Overlay 2
    shown = horizontal._mesh_values_db.copy()
    assert not np.allclose(shown, _isobar_db(main_window, overlay_1, "horizontal_db"))

    press_right(horizontal)
    np.testing.assert_allclose(
        horizontal._mesh_values_db, _isobar_db(main_window, overlay_1, "horizontal_db"), atol=1e-5
    )
    assert _dock_label(main_window, "horizontal_isobar") == f"Horizontal Isobar – {overlay_1.name}"

    release_right(horizontal)
    np.testing.assert_allclose(horizontal._mesh_values_db, shown, atol=1e-5)
    assert _dock_label(main_window, "horizontal_isobar") == f"Horizontal Isobar – {horizontal.selected_entry_name}"
