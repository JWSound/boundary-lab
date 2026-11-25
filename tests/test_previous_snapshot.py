"""A finished solve keeps the old Latest as the Previous snapshot, drawn as Overlay 1 (main window)."""

from __future__ import annotations

from types import SimpleNamespace

from matplotlib.backend_bases import MouseButton
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel

from blab.ui.application_state import OperationPhase
from blab.ui.snapshots_panel import MAIN_COLUMN, OVERLAY_COLUMN
from fake_solve import fake_solve


def _show_on_axis_plot(main_window, monkeypatch) -> None:
    main_window.plot_docks["on_axis_frequency_response"].show()
    monkeypatch.setattr(
        main_window, "_plot_entry_is_actively_visible", lambda entry: entry.plot_id == "on_axis_frequency_response"
    )


def test_second_solve_leaves_a_previous_snapshot_as_overlay_1_and_latest_as_main(main_window, monkeypatch) -> None:
    _show_on_axis_plot(main_window, monkeypatch)
    fake_solve(main_window, scale=1.0)
    first = main_window.snapshots.snapshots.latest

    fake_solve(main_window, scale=2.0)

    snapshots = main_window.snapshots.snapshots
    latest, previous = snapshots.entries_in_list_order()
    assert latest is snapshots.main and latest is not first
    assert previous.name.startswith("Previous – ")
    assert previous.content is first.content
    panel = main_window.snapshots_panel
    assert panel.row_names() == [latest.name, previous.name]
    assert panel.item_for(latest.id).checkState(MAIN_COLUMN) == Qt.CheckState.Checked
    assert panel.item_for(previous.id).checkState(OVERLAY_COLUMN) == Qt.CheckState.Checked
    assert [(overlay.name, overlay.line_type) for overlay in main_window.on_axis_plot.overlays] == [
        (previous.name, "dashed")
    ]


def test_third_solve_replaces_an_untouched_previous_snapshot_and_keeps_a_renamed_one(main_window) -> None:
    fake_solve(main_window, scale=1.0)
    fake_solve(main_window, scale=2.0)
    untouched = main_window.snapshots.snapshots.entries_in_list_order()[1]

    fake_solve(main_window, scale=3.0)
    latest, previous = main_window.snapshots.snapshots.entries_in_list_order()
    assert previous is not untouched

    main_window.snapshots.rename(previous.id, "Keeper")
    fake_solve(main_window, scale=4.0)
    names = [entry.name for entry in main_window.snapshots.snapshots.entries_in_list_order()]
    assert names[1].startswith("Previous – ") and names[2:] == ["Keeper"]


def test_cancelled_or_failed_solve_changes_nothing_in_the_list(main_window) -> None:
    fake_solve(main_window, scale=1.0)
    fake_solve(main_window, scale=2.0)
    snapshots = main_window.snapshots.snapshots
    before = snapshots.entries_in_list_order()
    overlays = snapshots.overlays_in_list_order()

    fake_solve(main_window, scale=3.0, phase=OperationPhase.CANCELLED, solved=1)
    fake_solve(main_window, scale=4.0, phase=OperationPhase.FAILED, solved=1)
    fake_solve(main_window, scale=5.0, solved=1)

    assert snapshots.entries_in_list_order() == before
    assert snapshots.overlays_in_list_order() == overlays
    assert snapshots.main is before[0]


def test_new_previous_snapshot_displaces_the_last_of_four_overlays_in_list_order(main_window) -> None:
    fake_solve(main_window, scale=1.0)
    for name in ("D", "C", "B", "A"):
        main_window.snapshots_panel.copy_button.click()
        main_window.snapshots.rename(main_window.snapshots_panel.current_entry().id, name)
    ticked = main_window.snapshots.snapshots.entries_in_list_order()[1:]
    for entry in ticked:
        main_window.snapshots.set_overlay(entry.id, True)

    fake_solve(main_window, scale=2.0)

    overlays = [entry.name for entry in main_window.snapshots.snapshots.overlays_in_list_order()]
    assert overlays[0].startswith("Previous – ") and overlays[1:] == ["A", "B", "C"]


def test_right_click_hold_shows_overlay_1_and_its_name_in_the_dock_title(main_window, monkeypatch) -> None:
    _show_on_axis_plot(main_window, monkeypatch)
    fake_solve(main_window, scale=1.0)
    fake_solve(main_window, scale=2.0)
    previous = main_window.snapshots.snapshots.entries_in_list_order()[1]
    canvas = main_window.on_axis_plot
    dock = main_window.plot_docks["on_axis_frequency_response"]
    label = dock.titleBarWidget().findChild(QLabel, "dockTitleBarLabel")
    title = label.text()
    event = SimpleNamespace(inaxes=canvas.axes, button=MouseButton.RIGHT, xdata=150.0, ydata=0.0, dblclick=False)

    canvas._on_hold_button_press(event)
    assert label.text() == f"{title} – {previous.name}"
    assert canvas.overlay_curves() == ()

    canvas._on_hold_button_release(event)
    assert label.text() == title
    assert [curve.entry for curve in canvas.overlay_curves()][0] == previous.name
