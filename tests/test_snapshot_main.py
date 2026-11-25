"""Main selects what the plots, the observation planes and the channel editor work on."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import Qt

from blab.config import ChannelConfig
from blab.ui.application_state import OperationPhase
from blab.ui.snapshots_panel import MAIN_COLUMN, OVERLAY_COLUMN
from fake_solve import fake_solve

SIX_DB = 20 * np.log10(2.0)


def _on_axis_db(main_window) -> np.ndarray:
    projection = main_window.prepared_live_dataset(angle_samples=8, freq_samples=8)
    return np.asarray(projection.response.channel_on_axis_spl_db)


def _snapshot_then_newer_latest(main_window):
    """A Snapshot of a solve at scale 1, then Latest from a solve at scale 2 (Main)."""
    panel = main_window.snapshots_panel
    fake_solve(main_window, scale=1.0)
    panel.copy_button.click()
    snapshot = panel.current_entry()
    fake_solve(main_window, scale=2.0)
    # Absolute levels: without the flat-target correction every solve would read the same on axis.
    for entry in main_window.snapshots.snapshots.entries_in_list_order():
        entry.content.results["live_dataset"].flat_target_normalization_enabled = False
    main_window.live_dataset.flat_target_normalization_enabled = False
    return snapshot, main_window.snapshots.snapshots.latest


def _tick_main(main_window, entry) -> None:
    main_window.snapshots_panel.item_for(entry.id).setCheckState(MAIN_COLUMN, Qt.CheckState.Checked)


def test_ticking_main_redraws_the_plots_from_that_entry(main_window, monkeypatch) -> None:
    snapshot, latest = _snapshot_then_newer_latest(main_window)
    latest_db = _on_axis_db(main_window)
    redraws = []
    monkeypatch.setattr(main_window, "refresh_plots", lambda **kwargs: redraws.append(kwargs))

    _tick_main(main_window, snapshot)

    assert main_window.snapshots.snapshots.main is snapshot
    assert redraws
    np.testing.assert_allclose(latest_db - _on_axis_db(main_window), SIX_DB, atol=1e-3)

    _tick_main(main_window, latest)
    np.testing.assert_allclose(_on_axis_db(main_window), latest_db, atol=1e-3)


def test_main_tick_is_exclusive_cannot_be_unticked_and_works_beside_four_overlays(main_window) -> None:
    panel = main_window.snapshots_panel
    snapshots = main_window.snapshots.snapshots
    fake_solve(main_window)
    for _ in range(5):
        panel.copy_button.click()
    latest, *copies = snapshots.entries_in_list_order()
    for entry in copies[:4]:
        panel.item_for(entry.id).setCheckState(OVERLAY_COLUMN, Qt.CheckState.Checked)
    capped = panel.item_for(copies[4].id)
    capped.setCheckState(OVERLAY_COLUMN, Qt.CheckState.Checked)
    assert capped.checkState(OVERLAY_COLUMN) == Qt.CheckState.Unchecked
    assert capped.toolTip(OVERLAY_COLUMN) == "At most 4 Overlays"

    # Every row but Main's can be clicked to become Main, also beside four Overlays; Main's can't be unticked.
    assert capped.flags() & Qt.ItemFlag.ItemIsUserCheckable
    assert not panel.item_for(latest.id).flags() & Qt.ItemFlag.ItemIsUserCheckable
    _tick_main(main_window, copies[4])
    assert snapshots.main is copies[4]
    _tick_main(main_window, copies[0])
    assert snapshots.main is copies[0] and not snapshots.is_overlay(copies[0].id)
    ticked = [entry for entry in snapshots.entries_in_list_order() if _main_ticked(panel, entry)]
    assert ticked == [copies[0]]

    panel.item_for(copies[0].id).setCheckState(MAIN_COLUMN, Qt.CheckState.Unchecked)
    assert snapshots.main is copies[0] and _main_ticked(panel, copies[0])


def _main_ticked(panel, entry) -> bool:
    return panel.item_for(entry.id).checkState(MAIN_COLUMN) == Qt.CheckState.Checked


def test_a_finished_solve_makes_latest_main_and_an_unfinished_one_returns_to_main(main_window) -> None:
    snapshot, _latest = _snapshot_then_newer_latest(main_window)
    _tick_main(main_window, snapshot)
    snapshot_db = _on_axis_db(main_window)

    fake_solve(main_window, scale=4.0, phase=OperationPhase.CANCELLED, solved=1)
    assert main_window.snapshots.snapshots.main is snapshot
    np.testing.assert_allclose(_on_axis_db(main_window), snapshot_db, atol=1e-3)
    assert _main_ticked(main_window.snapshots_panel, snapshot)

    fake_solve(main_window, scale=4.0)
    latest = main_window.snapshots.snapshots.latest
    assert main_window.snapshots.snapshots.main is latest
    assert _main_ticked(main_window.snapshots_panel, latest)
    assert main_window.solved_system.run_id == latest.content.results["solved_system"].run_id


def test_the_channel_editor_edits_only_the_main_snapshot(main_window) -> None:
    main_window._update_project_preferences(normalized_channel_correction=False)
    snapshot, latest = _snapshot_then_newer_latest(main_window)
    project_channels = dict(main_window.project.channel_config_by_name)
    latest_channels = latest.content.channel_configs
    _tick_main(main_window, snapshot)
    before_db = _on_axis_db(main_window)

    main_window.open_channel_config()
    dialog = main_window.channel_config_dialog
    assert [item.text() for item in dialog.name_items] == ["main"]
    dialog.channelsApplied.emit((ChannelConfig(name="main", level_db=-6.0),), False)

    assert snapshot.content.channel_configs == (ChannelConfig(name="main", level_db=-6.0),)
    assert main_window.project.channel_config_by_name == project_channels
    assert latest.content.channel_configs == latest_channels
    np.testing.assert_allclose(before_db - _on_axis_db(main_window), 6.0, atol=1e-3)

    # Switching Main closes the editor and shows Latest with its own, unchanged settings.
    _tick_main(main_window, latest)
    assert main_window.channel_config_dialog is None
    np.testing.assert_allclose(_on_axis_db(main_window) - before_db, SIX_DB, atol=1e-3)
    _tick_main(main_window, snapshot)
    np.testing.assert_allclose(before_db - _on_axis_db(main_window), 6.0, atol=1e-3)


def test_the_channel_editor_on_latest_edits_the_project_and_latest_alike(main_window) -> None:
    main_window._update_project_preferences(normalized_channel_correction=False)
    snapshot, latest = _snapshot_then_newer_latest(main_window)
    snapshot_channels = snapshot.content.channel_configs
    edited = (ChannelConfig(name="main", level_db=-6.0),)

    main_window.open_channel_config()
    main_window.channel_config_dialog.channelsApplied.emit(edited, False)

    assert main_window.channel_configs() == edited
    assert latest.content.channel_configs == edited
    assert snapshot.content.channel_configs == snapshot_channels


def test_main_stays_on_the_plots_when_the_inputs_change(main_window) -> None:
    snapshot, _latest = _snapshot_then_newer_latest(main_window)
    _tick_main(main_window, snapshot)
    snapshot_db = _on_axis_db(main_window)

    main_window.solve_results_invalidated.emit("geometry_generation_started")

    np.testing.assert_allclose(_on_axis_db(main_window), snapshot_db, atol=1e-3)


def test_an_opened_project_shows_its_main(main_window, monkeypatch, tmp_path) -> None:
    path = tmp_path / "main.blab"
    snapshot, _latest = _snapshot_then_newer_latest(main_window)
    _tick_main(main_window, snapshot)
    monkeypatch.setattr(main_window, "choose_project_save", lambda *args: (path, True))
    assert main_window.project_workflow.save_project_as()
    workflow = main_window.project_workflow
    workflow.new_project()
    workflow._preparations = None

    workflow.open_recent_project(path)

    main = main_window.snapshots.snapshots.main
    assert main.name == snapshot.name and not main.is_latest
    assert main_window.solved_system.run_id == main.content.results["solved_system"].run_id
    assert not workflow.has_unsaved_project_changes()


def test_observation_planes_show_a_full_main_and_explain_a_compact_one(main_window, monkeypatch) -> None:
    import blab.ui.main_window.main_display as main_display

    calls = []

    def field_results(solved, **options):
        calls.append((solved, options))
        return None if solved is None else SimpleNamespace(run_id=solved.run_id, response_options=())

    monkeypatch.setattr(main_display, "observation_field_results_from_solved_system", field_results)
    snapshot, latest = _snapshot_then_newer_latest(main_window)
    snapshots = main_window.snapshots.snapshots
    snapshots.replace_content(snapshot.id, snapshot.content.with_channel_configs((ChannelConfig("main", level_db=-3),)))
    preview = main_window.preview

    _tick_main(main_window, snapshot)
    run_id = snapshot.content.results["solved_system"].run_id
    assert preview.observation_plane_results.run_id == run_id
    assert preview.observation_plane_message is None
    assert calls[-1][1]["channel_configs"] == (ChannelConfig("main", level_db=-3),)

    snapshots.replace_content(snapshot.id, snapshot.content.compacted())
    _tick_main(main_window, latest)
    _tick_main(main_window, snapshot)
    assert preview.observation_plane_results is None
    assert preview.observation_plane_message == (
        f"Main '{snapshot.name}' is a Compact snapshot without field data; observation planes need a Full snapshot."
    )

    _tick_main(main_window, latest)
    assert preview.observation_plane_message is None
    assert preview.observation_plane_results.run_id == latest.content.results["solved_system"].run_id


def test_reducing_main_to_compact_empties_the_observation_planes(main_window) -> None:
    snapshot, _latest = _snapshot_then_newer_latest(main_window)
    _tick_main(main_window, snapshot)
    assert main_window.preview.observation_plane_message is None

    main_window.snapshots.reduce_to_compact(snapshot.id)

    assert main_window.preview.observation_plane_message.startswith(f"Main '{snapshot.name}' is a Compact snapshot")
    assert main_window.solved_system.quantities.keys() == snapshot.content.results["solved_system"].quantities.keys()
