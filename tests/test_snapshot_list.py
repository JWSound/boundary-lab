"""Snapshot list rules (Qt-free core)."""

from datetime import datetime

import pytest

from blab.config import ChannelConfig
from blab.snapshots import OVERLAY_LINE_TYPES, DropPosition, SnapshotContent, SnapshotList, SnapshotRuleError

WHEN = datetime(2026, 11, 25, 14, 30)


def content():
    return SnapshotContent(inputs=None, channel_configs=(), results={}, compact=False)


def test_new_list_is_empty_without_main():
    snapshots = SnapshotList()
    assert snapshots.entries_in_list_order() == ()
    assert snapshots.main is None


def test_first_entry_becomes_main():
    snapshots = SnapshotList()
    latest = snapshots.set_latest(content(), created_at=WHEN)
    assert snapshots.main is latest
    assert latest.is_latest
    assert latest.name == "Latest (2026-11-25 – 14:30)"


def test_new_snapshots_go_directly_below_latest():
    snapshots = SnapshotList()
    latest = snapshots.set_latest(content())
    first = snapshots.add_snapshot(content(), created_at=WHEN)
    second = snapshots.add_snapshot(content(), name="B")
    assert snapshots.entries_in_list_order() == (latest, second, first)
    assert first.name == "Snapshot – 2026-11-25 14:30"
    assert not first.is_latest


def test_new_latest_replaces_old_latest_at_the_top_and_becomes_main():
    snapshots = SnapshotList()
    snapshots.set_latest(content())
    kept = snapshots.add_snapshot(content(), name="kept")
    snapshots.set_main(kept.id)
    latest = snapshots.set_latest(content())
    assert snapshots.entries_in_list_order() == (latest, kept)
    assert snapshots.main is latest


def _list_with_snapshots(count):
    snapshots = SnapshotList()
    snapshots.set_latest(content())
    for index in range(count):
        snapshots.add_snapshot(content(), name=f"S{index}")
    return snapshots, snapshots.entries_in_list_order()


def test_making_an_overlay_main_drops_its_overlay_tick():
    snapshots, (latest, snapshot) = _list_with_snapshots(1)
    snapshots.set_overlay(snapshot.id, True)
    assert snapshots.is_overlay(snapshot.id)
    snapshots.set_main(snapshot.id)
    assert snapshots.main is snapshot
    assert not snapshots.is_overlay(snapshot.id)
    assert snapshots.overlays_in_list_order() == ()


def test_main_cannot_be_an_overlay():
    snapshots, (latest, _) = _list_with_snapshots(1)
    with pytest.raises(SnapshotRuleError):
        snapshots.set_overlay(latest.id, True)


def test_at_most_four_overlays():
    snapshots, entries = _list_with_snapshots(5)
    for entry in entries[1:5]:
        snapshots.set_overlay(entry.id, True)
    assert not snapshots.can_add_overlay()
    with pytest.raises(SnapshotRuleError, match="At most 4 Overlays"):
        snapshots.set_overlay(entries[5].id, True)
    snapshots.set_overlay(entries[1].id, False)
    assert snapshots.can_add_overlay()
    snapshots.set_overlay(entries[5].id, True)
    assert len(snapshots.overlays_in_list_order()) == 4


def test_overlays_follow_list_order_not_tick_order():
    snapshots, (latest, s2, s1, s0) = _list_with_snapshots(3)
    snapshots.set_main(s1.id)
    snapshots.set_overlay(s0.id, True)
    snapshots.set_overlay(latest.id, True)
    snapshots.set_overlay(s2.id, True)
    assert snapshots.overlays_in_list_order() == (latest, s2, s0)


def test_snapshots_can_be_renamed_but_latest_cannot():
    snapshots, (latest, snapshot) = _list_with_snapshots(1)
    snapshots.rename(snapshot.id, "Wide baffle")
    assert snapshot.name == "Wide baffle"
    with pytest.raises(SnapshotRuleError):
        snapshots.rename(latest.id, "Mine")


def test_latest_and_main_cannot_be_deleted():
    snapshots, (latest, s1, s0) = _list_with_snapshots(2)
    snapshots.set_main(s0.id)
    with pytest.raises(SnapshotRuleError):
        snapshots.delete(latest.id)
    with pytest.raises(SnapshotRuleError):
        snapshots.delete(s0.id)
    snapshots.set_overlay(s1.id, True)
    snapshots.delete(s1.id)
    assert snapshots.entries_in_list_order() == (latest, s0)
    assert snapshots.overlays_in_list_order() == ()


def test_replaced_latest_leaves_no_overlay_behind():
    snapshots, (latest, *others) = _list_with_snapshots(4)
    snapshots.set_main(others[0].id)
    for entry in (latest, *others[1:]):
        snapshots.set_overlay(entry.id, True)
    snapshots.set_latest(content())
    assert snapshots.overlays_in_list_order() == tuple(others[1:])
    assert snapshots.can_add_overlay()


def test_group_takes_its_first_member_place_and_overlays_count_unfolded():
    snapshots, (latest, s2, s1, s0) = _list_with_snapshots(3)
    group = snapshots.create_group("Baffles", [s0.id, s1.id])
    assert snapshots.items() == (latest, s2, group)
    assert group.members == (s1, s0)
    assert snapshots.group_of(s0.id) is group
    snapshots.set_overlay(s0.id, True)
    snapshots.set_overlay(s2.id, True)
    snapshots.set_group_folded(group.id, True)
    assert group.folded
    assert snapshots.entries_in_list_order() == (latest, s2, s1, s0)
    assert snapshots.overlays_in_list_order() == (s2, s0)


def test_latest_cannot_be_grouped_and_groups_do_not_nest():
    snapshots, (latest, snapshot) = _list_with_snapshots(1)
    with pytest.raises(SnapshotRuleError):
        snapshots.create_group("G", [latest.id])
    group = snapshots.create_group("G", [snapshot.id])
    with pytest.raises(SnapshotRuleError):
        snapshots.move(group.id, 1, group_id=group.id)


def test_ungroup_keeps_contents_in_place():
    snapshots, (latest, s2, s1, s0) = _list_with_snapshots(3)
    group = snapshots.create_group("G", [s2.id, s1.id])
    snapshots.rename_group(group.id, "Horns")
    assert group.name == "Horns"
    snapshots.ungroup(group.id)
    assert snapshots.items() == (latest, s2, s1, s0)
    assert snapshots.group_of(s1.id) is None


def test_empty_group_goes_directly_below_latest():
    snapshots, (latest, snapshot) = _list_with_snapshots(1)
    group = snapshots.create_group("Empty")
    assert snapshots.items() == (latest, group, snapshot)


def test_move_reorders_and_moves_into_and_out_of_groups():
    snapshots, (latest, s2, s1, s0) = _list_with_snapshots(3)
    group = snapshots.create_group("G", [s1.id])
    snapshots.move(s0.id, 0, group_id=group.id)
    assert group.members == (s0, s1)
    snapshots.move(s1.id, 1)
    assert snapshots.items() == (latest, s1, s2, group)
    snapshots.move(group.id, 1)
    assert snapshots.entries_in_list_order() == (latest, s0, s1, s2)


def test_nothing_moves_above_latest():
    snapshots, (latest, s1, s0) = _list_with_snapshots(2)
    snapshots.move(s0.id, 0)
    assert snapshots.items() == (latest, s0, s1)
    with pytest.raises(SnapshotRuleError):
        snapshots.move(latest.id, 2)


def test_previous_snapshot_is_kept_once_renamed_grouped_or_made_main():
    for touch in ("rename", "group", "main"):
        snapshots = SnapshotList()
        snapshots.set_latest(content())
        previous = snapshots.add_snapshot(content(), previous=True)
        assert previous.previous
        if touch == "rename":
            snapshots.rename(previous.id, "Keep")
        elif touch == "group":
            snapshots.create_group("G", [previous.id])
        else:
            snapshots.set_main(previous.id)
        assert not previous.previous, touch


def test_previous_snapshot_is_kept_once_its_channel_settings_change():
    snapshots = SnapshotList()
    snapshots.set_latest(content())
    previous = snapshots.add_snapshot(content(), previous=True)

    assert not snapshots.set_channel_configs(previous.id, ())
    assert previous.previous  # Unchanged settings don't touch it.

    assert snapshots.set_channel_configs(previous.id, (ChannelConfig("main", level_db=-3.0),))

    assert not previous.previous
    assert previous.content.channel_configs == (ChannelConfig("main", level_db=-3.0),)


def test_channel_settings_are_editable_on_latest_main_and_overlays_only():
    snapshots = SnapshotList()
    latest = snapshots.set_latest(content())
    snapshot = snapshots.add_snapshot(content())
    other = snapshots.add_snapshot(content())
    snapshots.set_main(other.id)

    assert snapshots.can_edit_channel_settings(latest.id)  # Latest's are the project's.
    assert snapshots.can_edit_channel_settings(other.id)
    assert not snapshots.can_edit_channel_settings(snapshot.id)

    snapshots.set_overlay(snapshot.id, True)
    assert snapshots.can_edit_channel_settings(snapshot.id)


def test_dropping_before_or_after_an_entry_places_it_there_inside_or_outside_groups():
    snapshots, (latest, s3, s2, s1, s0) = _list_with_snapshots(4)
    group = snapshots.create_group("G", [s1.id, s0.id])

    snapshots.move_relative(s3.id, s0.id, DropPosition.AFTER)
    assert group.members == (s1, s0, s3)
    snapshots.move_relative(s3.id, s1.id, DropPosition.BEFORE)
    assert group.members == (s3, s1, s0)
    snapshots.move_relative(s0.id, s2.id, DropPosition.BEFORE)
    assert snapshots.items() == (latest, s0, s2, group)
    snapshots.move_relative(s2.id, None, DropPosition.AFTER)
    assert snapshots.items() == (latest, s0, group, s2)


def test_dropping_onto_a_group_appends_to_it_and_never_onto_a_snapshot():
    snapshots, (latest, s2, s1, s0) = _list_with_snapshots(3)
    group = snapshots.create_group("G", [s0.id])

    snapshots.move_relative(s2.id, group.id, DropPosition.INTO)
    assert group.members == (s0, s2)
    assert s2.id in {entry.id for entry in group.members}
    with pytest.raises(SnapshotRuleError):
        snapshots.move_relative(s1.id, s0.id, DropPosition.INTO)


def test_dropping_a_group_beside_a_member_places_it_beside_that_group_and_never_above_latest():
    snapshots, (latest, s3, s2, s1, s0) = _list_with_snapshots(4)
    first = snapshots.create_group("A", [s3.id])
    second = snapshots.create_group("B", [s0.id])

    snapshots.move_relative(second.id, s3.id, DropPosition.BEFORE)
    assert snapshots.items() == (latest, second, first, s2, s1)
    snapshots.move_relative(first.id, latest.id, DropPosition.BEFORE)
    assert snapshots.items() == (latest, first, second, s2, s1)
    with pytest.raises(SnapshotRuleError):
        snapshots.move_relative(first.id, second.id, DropPosition.INTO)
    with pytest.raises(SnapshotRuleError):
        snapshots.move_relative(latest.id, s2.id, DropPosition.AFTER)
    with pytest.raises(SnapshotRuleError):
        snapshots.move_relative(s2.id, s2.id, DropPosition.AFTER)


def test_overlay_line_types_follow_the_unfolded_list_order_after_reordering():
    snapshots, (latest, s3, s2, s1, s0) = _list_with_snapshots(4)
    group = snapshots.create_group("G", [s1.id, s0.id])
    snapshots.set_group_folded(group.id, True)
    for entry in (s3, s1, s0):
        snapshots.set_overlay(entry.id, True)
    assert snapshots.overlay_line_types() == ((s3, "dashed"), (s1, "dotted"), (s0, "dash-dot"))

    snapshots.move_relative(s3.id, s0.id, DropPosition.AFTER)
    snapshots.set_overlay(s2.id, True)
    assert snapshots.overlay_line_types() == ((s2, "dashed"), (s1, "dotted"), (s0, "dash-dot"), (s3, "long-dash"))
    assert OVERLAY_LINE_TYPES == ("dashed", "dotted", "dash-dot", "long-dash")


def test_new_snapshots_are_full_by_default_and_compact_when_chosen():
    snapshots = SnapshotList()
    assert not snapshots.compact_new_snapshots
    full = snapshots.add_snapshot(content())

    snapshots.compact_new_snapshots = True
    compact = snapshots.add_snapshot(content())
    previous = snapshots.add_snapshot(content(), previous=True)

    assert not full.content.compact
    assert compact.content.compact and previous.content.compact


def test_latest_stays_full_in_the_list_until_it_is_saved():
    snapshots = SnapshotList()
    snapshots.compact_new_snapshots = True
    latest = snapshots.set_latest(content())

    assert not latest.content.compact
    assert snapshots.saved_content(latest).compact
    assert not latest.content.compact


def test_the_new_snapshots_choice_round_trips_and_survives_dropping_latest():
    snapshots = SnapshotList()
    snapshots.compact_new_snapshots = True
    snapshots.set_latest(content())

    restored = SnapshotList.from_json(snapshots.to_json(lambda entry: entry.content), lambda raw: raw)

    assert restored.compact_new_snapshots
    assert restored.without_latest().compact_new_snapshots
    assert not SnapshotList.from_json({"items": []}, lambda raw: raw).compact_new_snapshots


# Previous snapshot (a finished solve)

LATER = datetime(2026, 11, 25, 15, 45)


def test_finished_solve_turns_old_latest_into_previous_overlay_1_below_new_latest():
    snapshots = SnapshotList()
    old = snapshots.set_latest(content(), created_at=WHEN)
    kept = snapshots.add_snapshot(content(), name="kept")
    old_content = old.content

    latest = snapshots.finish_solve(content(), created_at=LATER)

    first, previous, rest = snapshots.entries_in_list_order()
    assert (first, rest) == (latest, kept)
    assert snapshots.main is latest
    assert previous.name == "Previous – 2026-11-25 14:30"
    assert previous.previous and not previous.is_latest
    assert previous.content is old_content
    assert snapshots.overlays_in_list_order() == (previous,)


def test_next_solve_replaces_an_untouched_previous_snapshot():
    snapshots = SnapshotList()
    snapshots.set_latest(content(), created_at=WHEN)
    snapshots.finish_solve(content(), created_at=LATER)
    latest = snapshots.finish_solve(content())

    first, previous = snapshots.entries_in_list_order()
    assert first is latest
    assert previous.name == "Previous – 2026-11-25 15:45"
    assert snapshots.overlays_in_list_order() == (previous,)


def test_next_solve_keeps_a_renamed_grouped_or_main_previous_snapshot():
    snapshots = SnapshotList()
    snapshots.set_latest(content())
    renamed = snapshots.finish_solve(content()) and snapshots.entries_in_list_order()[1]
    snapshots.rename(renamed.id, "good one")
    grouped = snapshots.finish_solve(content()) and snapshots.entries_in_list_order()[1]
    group = snapshots.create_group("G", [grouped.id])
    made_main = snapshots.finish_solve(content()) and snapshots.entries_in_list_order()[1]
    snapshots.set_main(made_main.id)

    latest = snapshots.finish_solve(content())

    entries = snapshots.entries_in_list_order()
    assert entries[0] is latest
    assert entries[1].previous
    assert {renamed, grouped, made_main} <= set(entries)
    assert group.members == (grouped,)


def test_new_previous_snapshot_displaces_the_last_of_four_overlays_in_list_order():
    snapshots, (_latest, *ticked) = _list_with_snapshots(4)
    for entry in reversed(ticked):
        snapshots.set_overlay(entry.id, True)

    snapshots.finish_solve(content())

    previous = snapshots.entries_in_list_order()[1]
    assert snapshots.overlays_in_list_order() == (previous, *ticked[:3])
    assert not snapshots.is_overlay(ticked[3].id)


def test_first_solve_makes_no_previous_snapshot():
    snapshots = SnapshotList()
    latest = snapshots.finish_solve(content())
    assert snapshots.entries_in_list_order() == (latest,)
    assert snapshots.overlays_in_list_order() == ()


def measurement():
    from blab.measurements.model import FlatTarget, MeasurementRecord

    return SnapshotContent(None, (), {}, measurement=MeasurementRecord("Latest", FlatTarget(True, 0.0), ()))


def test_a_measurement_goes_directly_below_latest_and_leaves_main_and_overlays_alone():
    snapshots, (latest, snapshot) = _list_with_snapshots(1)
    snapshots.set_overlay(snapshot.id, True)

    added = snapshots.add_measurement(measurement(), created_at=WHEN)

    assert snapshots.entries_in_list_order() == (latest, added, snapshot)
    assert added.name == "Measurement – 2026-11-25 14:30" and added.is_measurement and not added.previous
    assert snapshots.main is latest and snapshots.overlays_in_list_order() == (snapshot,)


def test_a_measurement_ignores_compact_new_snapshots_and_cant_be_compacted():
    snapshots = SnapshotList()
    snapshots.set_latest(content())
    snapshots.compact_new_snapshots = True

    added = snapshots.add_measurement(measurement())

    assert not added.content.compact and added.content.compacted() is added.content


def test_a_measurement_is_never_the_previous_snapshot():
    snapshots = SnapshotList()
    snapshots.set_latest(content())
    added = snapshots.add_measurement(measurement())
    snapshots.set_main(added.id)

    snapshots.finish_solve(content())

    previous = [entry for entry in snapshots.entries_in_list_order() if entry.previous]
    assert added in snapshots.entries_in_list_order() and not added.previous
    assert len(previous) == 1 and not previous[0].is_measurement


def test_a_measurement_overlay_follows_the_overlay_rules_when_a_solve_finishes():
    snapshots, entries = _list_with_snapshots(3)
    added = snapshots.add_measurement(measurement())
    for entry in (*entries[1:], added):
        snapshots.set_overlay(entry.id, True)
    last = snapshots.overlays_in_list_order()[-1]

    snapshots.finish_solve(content())

    assert snapshots.is_overlay(added.id) != (last is added)
    assert not snapshots.is_overlay(last.id)


def test_only_measurements_hold_measurement_content():
    snapshots = SnapshotList()
    with pytest.raises(ValueError):
        snapshots.add_measurement(content())
    snapshots.add_measurement(measurement())
    raw = snapshots.to_json(lambda entry: entry.content)
    raw["items"][0]["kind"] = "snapshot"
    with pytest.raises(ValueError, match="measurement content"):
        SnapshotList.from_json(raw, lambda value: value)
