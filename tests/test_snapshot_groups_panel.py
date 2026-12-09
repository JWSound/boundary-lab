"""Snapshot groups and drag reordering in the Snapshots panel."""

from __future__ import annotations

from PySide6.QtCore import QMimeData, QPointF, Qt
from PySide6.QtGui import QDropEvent

from blab.ui.snapshots_panel import MAIN_COLUMN, NAME_COLUMN, OVERLAY_COLUMN
from fake_solve import fake_solve


def _solve_and_copy(main_window, count):
    fake_solve(main_window)
    for _ in range(count):
        main_window.snapshots_panel.copy_button.click()
    return main_window.snapshots.snapshots.entries_in_list_order()


def _drop(panel, dragged_id, target_id, where):
    """Drop the row of ``dragged_id`` in the upper quarter, middle or lower quarter of the target row."""
    tree = panel.tree
    tree.setCurrentItem(panel.item_for(dragged_id))
    rect = tree.visualItemRect(panel.item_for(target_id))
    y = {"above": rect.top() + 1, "on": rect.center().y(), "below": rect.bottom() - 1}[where]
    mime = QMimeData()
    event = QDropEvent(
        QPointF(rect.center().x(), y),
        Qt.DropAction.MoveAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    tree.dropEvent(event)
    return event


def test_new_group_holds_the_current_snapshot_and_has_no_main_overlay_or_delete(main_window) -> None:
    panel = main_window.snapshots_panel
    latest, newer, older = _solve_and_copy(main_window, 2)

    panel.tree.setCurrentItem(panel.item_for(older.id))
    panel.new_group_action.trigger()

    snapshots = main_window.snapshots.snapshots
    group = snapshots.group_of(older.id)
    assert group is not None and group.name == "Group"
    row = panel.item_for(group.id)
    assert panel.row_names() == [latest.name, newer.name, "Group", older.name]
    assert row.data(MAIN_COLUMN, Qt.ItemDataRole.CheckStateRole) is None
    assert row.data(OVERLAY_COLUMN, Qt.ItemDataRole.CheckStateRole) is None

    panel.tree.setCurrentItem(row)
    assert panel.rename_action.isEnabled()
    assert not panel.delete_action.isEnabled()
    assert panel.ungroup_action.isEnabled()
    assert panel.delete_action not in panel.context_menu_actions(row)
    panel.delete_action.trigger()
    assert snapshots.group_of(older.id) is group

    row.setText(NAME_COLUMN, "Horns")
    assert group.name == "Horns"
    assert panel.item_for(group.id).text(NAME_COLUMN) == "Horns"


def test_latest_cannot_start_a_group(main_window) -> None:
    panel = main_window.snapshots_panel
    latest, snapshot = _solve_and_copy(main_window, 1)

    panel.tree.setCurrentItem(panel.item_for(latest.id))
    panel.new_group_action.trigger()

    snapshots = main_window.snapshots.snapshots
    (group,) = [item for item in snapshots.items() if item not in (latest, snapshot)]
    assert snapshots.items() == (latest, group, snapshot)
    assert group.members == ()


def test_folding_a_group_is_kept_and_its_overlays_stay(main_window) -> None:
    panel = main_window.snapshots_panel
    latest, snapshot = _solve_and_copy(main_window, 1)
    snapshots = main_window.snapshots.snapshots
    group = main_window.snapshots.create_group("G", [snapshot.id])
    snapshots.set_overlay(snapshot.id, True)

    panel.item_for(group.id).setExpanded(False)

    assert group.folded
    assert snapshots.overlays_in_list_order() == (snapshot,)
    panel.item_for(group.id).setExpanded(True)
    assert not group.folded


def test_ungroup_keeps_the_snapshots_in_place(main_window) -> None:
    panel = main_window.snapshots_panel
    latest, newer, older = _solve_and_copy(main_window, 2)
    group = main_window.snapshots.create_group("G", [newer.id, older.id])

    panel.tree.setCurrentItem(panel.item_for(group.id))
    panel.ungroup_action.trigger()

    assert main_window.snapshots.snapshots.items() == (latest, newer, older)
    assert panel.row_names() == [latest.name, newer.name, older.name]


def test_dragging_reorders_and_moves_into_groups(main_window) -> None:
    panel = main_window.snapshots_panel
    latest, s2, s1, s0 = _solve_and_copy(main_window, 3)
    snapshots = main_window.snapshots.snapshots
    group = main_window.snapshots.create_group("G", [s1.id])

    _drop(panel, s0.id, s2.id, "above")
    assert snapshots.items() == (latest, s0, s2, group)
    _drop(panel, s2.id, group.id, "on")
    assert group.members == (s1, s2)
    _drop(panel, s0.id, s1.id, "below")
    assert group.members == (s1, s0, s2)
    assert panel.row_names() == [latest.name, "G", s1.name, s0.name, s2.name]
    _drop(panel, group.id, latest.id, "above")
    assert snapshots.items() == (latest, group)


def test_refused_drops_leave_the_list_alone(main_window) -> None:
    panel = main_window.snapshots_panel
    latest, s1, s0 = _solve_and_copy(main_window, 2)
    snapshots = main_window.snapshots.snapshots
    first = main_window.snapshots.create_group("A", [s1.id])
    second = main_window.snapshots.create_group("B", [s0.id])
    revision = main_window.snapshots.revision

    nested = _drop(panel, first.id, second.id, "on").isAccepted()
    moved_latest = _drop(panel, latest.id, s0.id, "below").isAccepted()

    assert not nested and not moved_latest
    assert snapshots.items() == (latest, first, second)
    assert panel.row_names() == [latest.name, "A", s1.name, "B", s0.name]
    assert main_window.snapshots.revision == revision
    assert not panel.item_for(latest.id).flags() & Qt.ItemFlag.ItemIsDragEnabled
    assert not panel.item_for(s0.id).flags() & Qt.ItemFlag.ItemIsDropEnabled


def test_dropping_on_the_middle_of_a_snapshot_places_it_beside_that_snapshot(main_window) -> None:
    panel = main_window.snapshots_panel
    latest, s2, s1, s0 = _solve_and_copy(main_window, 3)

    _drop(panel, s0.id, s2.id, "on")

    assert main_window.snapshots.snapshots.items() == (latest, s2, s0, s1)


def test_overlay_line_types_follow_a_drag(main_window) -> None:
    panel = main_window.snapshots_panel
    latest, s1, s0 = _solve_and_copy(main_window, 2)
    snapshots = main_window.snapshots.snapshots
    for entry in (s1, s0):
        snapshots.set_overlay(entry.id, True)
    assert snapshots.overlay_line_types() == ((s1, "dashed"), (s0, "dotted"))

    _drop(panel, s0.id, s1.id, "above")

    assert snapshots.overlay_line_types() == ((s0, "dashed"), (s1, "dotted"))


def test_order_groups_and_folding_survive_save_and_reopen(main_window, monkeypatch, tmp_path) -> None:
    from test_snapshots_panel import _reopen, _save_as

    panel = main_window.snapshots_panel
    workflow = main_window.project_workflow
    path = tmp_path / "grouped.blab"
    latest, s2, s1, s0 = _solve_and_copy(main_window, 3)
    _save_as(main_window, monkeypatch, path)

    group = main_window.snapshots.create_group("Horns", [s2.id])
    assert workflow.has_unsaved_project_changes()
    _drop(panel, s0.id, group.id, "on")
    _drop(panel, s1.id, group.id, "above")
    panel.item_for(group.id).setExpanded(False)
    names = panel.row_names()
    assert names == [latest.name, s1.name, "Horns", s2.name, s0.name]
    assert workflow.save_project()
    _reopen(main_window, path)

    snapshots = main_window.snapshots.snapshots
    assert panel.row_names() == names
    (reopened,) = [item for item in snapshots.items() if item.id == group.id]
    assert reopened.folded and [entry.id for entry in reopened.members] == [s2.id, s0.id]
    assert not panel.item_for(group.id).isExpanded()
    assert not workflow.has_unsaved_project_changes()
