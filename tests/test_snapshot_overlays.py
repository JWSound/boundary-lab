"""Ticked Overlays reach the curve plots of the main window; exports keep their contracts."""

from __future__ import annotations

from PySide6.QtCore import Qt

from blab.snapshots import DropPosition
from blab.ui.snapshots_panel import OVERLAY_COLUMN
from fake_solve import drop_previous_snapshot, fake_solve

ISOBAR_PLOTS = {"horizontal_isobar", "vertical_isobar"}


def _snapshot(main_window, name: str, scale: float):
    """Solve at ``scale`` and keep it as a Snapshot called ``name``."""
    fake_solve(main_window, scale=scale)
    main_window.snapshots_panel.copy_button.click()
    entry = main_window.snapshots_panel.current_entry()
    main_window.snapshots.rename(entry.id, name)
    return entry


def _tick_overlay(main_window, entry, checked: bool = True) -> None:
    state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
    main_window.snapshots_panel.item_for(entry.id).setCheckState(OVERLAY_COLUMN, state)


def _show_plot(main_window, monkeypatch, plot_id: str = "on_axis_frequency_response") -> None:
    """Show one plot dock and let refreshes treat it as on screen (the test window is never exposed)."""
    main_window.plot_docks[plot_id].show()
    monkeypatch.setattr(main_window, "_plot_entry_is_actively_visible", lambda entry: entry.plot_id == plot_id)


def _overlays(canvas) -> list[tuple[str, str]]:
    return [(overlay.name, overlay.line_type) for overlay in canvas.overlays]


def test_ticked_overlays_are_drawn_on_every_curve_plot_in_list_order(main_window, monkeypatch) -> None:
    _show_plot(main_window, monkeypatch)
    first = _snapshot(main_window, "Narrow", 1.0)
    second = _snapshot(main_window, "Wide", 0.5)
    fake_solve(main_window, scale=2.0)
    drop_previous_snapshot(main_window)

    _tick_overlay(main_window, first)
    _tick_overlay(main_window, second)

    # New Snapshots go directly below Latest: "Wide" is above "Narrow" in the list.
    for entry in main_window.plot_entries:
        if entry.plot_id in ISOBAR_PLOTS:
            assert not hasattr(entry.widget, "overlays")
            continue
        names = [name for name, _line_type in _overlays(entry.widget)]
        assert names in ([], ["Wide", "Narrow"]), entry.plot_id
    on_axis = main_window.on_axis_plot
    assert _overlays(on_axis) == [("Wide", "dashed"), ("Narrow", "dotted")]
    assert {curve.entry for curve in on_axis.overlay_curves()} == {"Wide", "Narrow"}
    assert _overlays(main_window.spinorama_plot) == [("Wide", "dashed"), ("Narrow", "dotted")]

    main_window.snapshots.move_relative(first.id, second.id, DropPosition.BEFORE)
    assert _overlays(on_axis) == [("Narrow", "dashed"), ("Wide", "dotted")]

    main_window.snapshots.rename(first.id, "Narrower")
    assert _overlays(on_axis)[0] == ("Narrower", "dashed")

    _tick_overlay(main_window, second, False)
    assert _overlays(on_axis) == [("Narrower", "dashed")]


def test_overlays_follow_a_main_switch_and_a_new_project(main_window, monkeypatch) -> None:
    _show_plot(main_window, monkeypatch)
    snapshot = _snapshot(main_window, "Kept", 1.0)
    fake_solve(main_window, scale=2.0)
    drop_previous_snapshot(main_window)
    _tick_overlay(main_window, snapshot)
    latest = main_window.snapshots.snapshots.latest

    main_window.snapshots.set_main(snapshot.id)
    assert _overlays(main_window.on_axis_plot) == []
    main_window.snapshots.set_overlay(latest.id, True)
    assert _overlays(main_window.on_axis_plot) == [(latest.name, "dashed")]
    assert main_window.on_axis_plot.overlay_curves()

    monkeypatch.setattr(main_window.project_workflow, "confirm_unsaved_project_changes", lambda *args: True)
    main_window.project_workflow.new_project()
    assert _overlays(main_window.on_axis_plot) == []


def test_png_export_shows_overlays_and_plot_data_export_stays_main_only(main_window, tmp_path, monkeypatch) -> None:
    _show_plot(main_window, monkeypatch)
    snapshot = _snapshot(main_window, "Other", 0.5)
    fake_solve(main_window, scale=2.0)
    drop_previous_snapshot(main_window)
    plot_id = "on_axis_frequency_response"
    targets = iter([tmp_path / "main.png", tmp_path / "overlay.png"])
    monkeypatch.setattr(main_window.file_dialogs, "save_file", lambda *args: next(targets))
    before = main_window._write_plot_data(plot_id, tmp_path / "before.csv")
    main_window.export_plot(plot_id)

    _tick_overlay(main_window, snapshot)
    after = main_window._write_plot_data(plot_id, tmp_path / "after.csv")
    main_window.export_plot(plot_id)

    assert [path.read_bytes() for path in before] == [path.read_bytes() for path in after]
    assert (tmp_path / "main.png").read_bytes() != (tmp_path / "overlay.png").read_bytes()
    curves = main_window.on_axis_plot.overlay_curves()
    assert curves and all(curve.line in curve.line.axes.get_lines() for curve in curves)
    assert {curve.entry for curve in curves} == {"Other"}
