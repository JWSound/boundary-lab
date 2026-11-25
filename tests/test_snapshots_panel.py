"""The Snapshots panel in the main window: Latest, copy, rename, delete, save and reopen."""

from __future__ import annotations

import re
from time import monotonic

import numpy as np
from PySide6.QtCore import QByteArray, Qt
from PySide6.QtTest import QTest

from blab.ui.application_state import OperationPhase
from blab.ui.main_window.constants import DEFAULT_DOCK_STATE_B64
from blab.ui.snapshots_panel import MAIN_COLUMN, NAME_COLUMN, OVERLAY_COLUMN
from fake_solve import fake_solve


def test_snapshots_panel_docks_and_toggles_from_the_view_menu(main_window) -> None:
    dock = main_window.snapshots_dock
    action = main_window.panel_view_actions["snapshots"]
    assert dock.widget() is not None and dock.windowTitle() == "Snapshots"
    assert main_window.workspace.dockWidgetArea(dock) != 0

    action.setChecked(False)
    assert dock.isHidden()
    action.setChecked(True)
    assert not dock.isHidden()
    dock.hide()
    assert not action.isChecked()


def test_reset_layout_and_older_saved_layouts_dock_the_snapshots_panel(main_window) -> None:
    dock = main_window.snapshots_dock
    dock.setFloating(True)
    dock.hide()

    main_window.reset_window_layout()

    assert not dock.isFloating() and not dock.isHidden()
    assert main_window.panel_view_actions["snapshots"].isChecked()

    # A layout saved before the panel existed does not know its dock.
    dock.setFloating(True)
    main_window.settings.setValue("window/dock_state", QByteArray.fromBase64(DEFAULT_DOCK_STATE_B64.encode("ascii")))
    main_window._restore_window_state()
    assert not dock.isFloating() and not dock.isHidden()


def test_a_finished_solve_shows_latest_with_a_copy_button(main_window) -> None:
    panel = main_window.snapshots_panel
    assert panel.row_names() == []
    assert panel.copy_button is None

    fake_solve(main_window)

    (latest,) = main_window.snapshots.snapshots.entries_in_list_order()
    assert re.fullmatch(r"Latest \(\d{4}-\d{2}-\d{2} – \d{2}:\d{2}\)", latest.name)
    assert panel.row_names() == [latest.name]
    assert panel.item_for(latest.id).checkState(MAIN_COLUMN) == Qt.CheckState.Checked
    assert panel.copy_button is not None
    assert latest.content.inputs is not None
    assert latest.content.results["solved_system"].complete


def test_cancelled_and_incomplete_solves_leave_the_list_unchanged(main_window) -> None:
    fake_solve(main_window, scale=1.0)
    (latest,) = main_window.snapshots.snapshots.entries_in_list_order()

    fake_solve(main_window, scale=2.0, phase=OperationPhase.CANCELLED, solved=1)
    fake_solve(main_window, scale=3.0, solved=1)

    assert main_window.snapshots.snapshots.entries_in_list_order() == (latest,)


def test_copy_latest_adds_a_renamable_deletable_snapshot_below_latest(main_window) -> None:
    panel = main_window.snapshots_panel
    snapshots = main_window.snapshots.snapshots
    fake_solve(main_window)
    latest = snapshots.latest

    panel.copy_button.click()
    panel.copy_button.click()

    latest_row, newest, older = snapshots.entries_in_list_order()
    assert latest_row is latest and snapshots.main is latest
    assert re.fullmatch(r"Snapshot – \d{4}-\d{2}-\d{2} \d{2}:\d{2}", newest.name)
    assert panel.row_names() == [latest.name, newest.name, older.name]
    assert panel.current_entry() is newest
    assert newest.content.results["live_dataset"] is not latest.content.results["live_dataset"]

    panel.item_for(newest.id).setText(NAME_COLUMN, "Wide baffle")
    assert snapshots.entry(newest.id).name == "Wide baffle"
    assert panel.row_names()[1] == "Wide baffle"

    panel.tree.setCurrentItem(panel.item_for(older.id))
    assert panel.delete_action.isEnabled()
    panel.delete_action.trigger()
    assert panel.row_names() == [latest.name, "Wide baffle"]


def test_latest_cannot_be_renamed_or_deleted(main_window) -> None:
    panel = main_window.snapshots_panel
    fake_solve(main_window)
    latest = main_window.snapshots.snapshots.latest
    row = panel.item_for(latest.id)

    assert not row.flags() & Qt.ItemFlag.ItemIsEditable
    panel.tree.setCurrentItem(row)
    assert not panel.rename_action.isEnabled()
    assert not panel.delete_action.isEnabled()
    panel.delete_action.trigger()
    row.setText(NAME_COLUMN, "Renamed")

    assert main_window.snapshots.snapshots.entries_in_list_order() == (latest,)
    assert panel.row_names() == [latest.name]


def test_overlay_ticks_follow_the_list_rules(main_window) -> None:
    panel = main_window.snapshots_panel
    fake_solve(main_window)
    for _ in range(5):
        panel.copy_button.click()
    entries = main_window.snapshots.snapshots.entries_in_list_order()

    assert not panel.item_for(entries[0].id).flags() & Qt.ItemFlag.ItemIsUserCheckable
    for entry in entries[1:5]:
        panel.item_for(entry.id).setCheckState(OVERLAY_COLUMN, Qt.CheckState.Checked)

    assert main_window.snapshots.snapshots.overlays_in_list_order() == entries[1:5]
    last = panel.item_for(entries[5].id)
    assert not last.flags() & Qt.ItemFlag.ItemIsUserCheckable
    assert last.toolTip(OVERLAY_COLUMN) == "At most 4 Overlays"


def _save_as(main_window, monkeypatch, path, include_results=True) -> None:
    monkeypatch.setattr(main_window, "choose_project_save", lambda *args: (path, include_results))
    assert main_window.project_workflow.save_project_as()


def _reopen(main_window, path, *, background=False) -> None:
    workflow = main_window.project_workflow
    workflow.new_project()
    assert main_window.snapshots_panel.row_names() == []
    if not background:
        workflow._preparations = None
    workflow.open_recent_project(path)
    deadline = monotonic() + 5
    while main_window.preparations.active and monotonic() < deadline:
        QTest.qWait(10)
    assert main_window.project_session.path == path


def test_solve_copy_rename_save_and_reopen_restores_the_list(main_window, monkeypatch, tmp_path) -> None:
    panel = main_window.snapshots_panel
    workflow = main_window.project_workflow
    path = tmp_path / "design.blab"
    fake_solve(main_window, scale=1.0)
    panel.copy_button.click()
    first = panel.current_entry()
    panel.item_for(first.id).setText(NAME_COLUMN, "Narrow")
    fake_solve(main_window, scale=2.0)
    panel.copy_button.click()
    second = panel.current_entry()
    panel.item_for(second.id).setText(NAME_COLUMN, "Wide")
    names = panel.row_names()
    assert names[1:] == ["Wide", "Narrow"]
    assert workflow.has_unsaved_project_changes()

    _save_as(main_window, monkeypatch, path)
    assert not workflow.has_unsaved_project_changes()
    panel.item_for(second.id).setText(NAME_COLUMN, "Wider")
    assert workflow.has_unsaved_project_changes()
    panel.item_for(second.id).setText(NAME_COLUMN, "Wide")
    assert workflow.save_project()
    _reopen(main_window, path, background=True)

    snapshots = main_window.snapshots.snapshots
    assert panel.row_names() == names
    latest, wide, narrow = snapshots.entries_in_list_order()
    assert latest.is_latest and snapshots.main is latest
    np.testing.assert_allclose(
        np.abs(wide.content.results["live_dataset"].results[100.0].horizontal_pressure),
        2 * np.abs(narrow.content.results["live_dataset"].results[100.0].horizontal_pressure),
    )
    assert main_window.solve_session.solved_system.run_id == latest.content.results["solved_system"].run_id
    assert not workflow.has_unsaved_project_changes()


def test_saving_without_results_keeps_the_snapshots_and_drops_latest(main_window, monkeypatch, tmp_path) -> None:
    panel = main_window.snapshots_panel
    path = tmp_path / "lean.blab"
    fake_solve(main_window)
    panel.copy_button.click()
    panel.item_for(panel.current_entry().id).setText(NAME_COLUMN, "Keeper")

    _save_as(main_window, monkeypatch, path, include_results=False)
    _reopen(main_window, path)

    assert panel.row_names() == ["Keeper"]
    assert main_window.snapshots.snapshots.main.name == "Keeper"
    assert main_window.solve_session.solved_system is None
    assert not main_window.project_workflow.has_unsaved_project_changes()


def test_main_stays_on_latest_in_the_panel(main_window) -> None:
    panel = main_window.snapshots_panel
    fake_solve(main_window)
    panel.copy_button.click()
    copy = panel.current_entry()

    panel.item_for(copy.id).setCheckState(MAIN_COLUMN, Qt.CheckState.Checked)

    assert main_window.snapshots.snapshots.main.is_latest
    assert panel.item_for(copy.id).checkState(MAIN_COLUMN) == Qt.CheckState.Unchecked
