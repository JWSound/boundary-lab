"""Restore inputs from Latest or a Snapshot back into the open project (spec stories 42, 43)."""

from __future__ import annotations

from pathlib import Path
from time import monotonic

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

import blab.ui.main_window.project_workflow as project_workflow_module
from blab.ui.snapshots_panel import MAIN_COLUMN
from fake_solve import fake_solve

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def settled_preparations(main_window):
    """Let the mesh preview preparation the imported meshes start finish before the window closes.

    Closing the window while that job runs can deadlock the run in PreparationController.close.
    """
    yield
    deadline = monotonic() + 30
    while main_window.preparations.active and monotonic() < deadline:
        QTest.qWait(10)
    assert not main_window.preparations.active


@pytest.fixture
def restore_root(tmp_path, monkeypatch):
    monkeypatch.setattr(project_workflow_module, "working_runs_root", lambda: tmp_path / "runs")
    return tmp_path / "runs"


@pytest.fixture
def cabinet(tmp_path) -> Path:
    path = tmp_path / "cabinet.msh"
    path.write_bytes((FIXTURES / "exterior.msh").read_bytes())
    return path


def _use_imported_mesh(window, path: Path, *, level_db: float = 0.0) -> None:
    workflow = window.project_workflow
    payload = workflow.project_payload()
    payload["imported_meshes"] = [
        {
            "name": "cabinet",
            "source_file": str(path),
            "cleaned_file": None,
            "scale_factor": 1.0,
            "translation_mm": [0, 0, 0],
            "enabled": True,
        }
    ]
    payload["channel_config_by_name"] = {"main": {"level_db": level_db}}
    workflow._apply_project_payload(payload)


def _project_mesh(window) -> Path:
    (mesh,) = window.project_workflow.project_payload()["imported_meshes"]
    return Path(mesh["source_file"])


def _restore(window, monkeypatch, entry, *, confirm: bool = True) -> list[str]:
    questions = []

    def answer(title, message):
        questions.append(title)
        return confirm

    monkeypatch.setattr(window, "confirm", answer)
    panel = window.snapshots_panel
    row = panel.item_for(entry.id)
    panel.tree.setCurrentItem(row)
    assert panel.restore_action in panel.context_menu_actions(row)
    assert panel.restore_action.isEnabled()
    panel.restore_action.trigger()
    return questions


def test_restoring_an_old_snapshot_brings_back_its_geometry_after_regeneration(
    main_window, monkeypatch, restore_root, cabinet
) -> None:
    original = cabinet.read_bytes()
    _use_imported_mesh(main_window, cabinet, level_db=-3.0)
    fake_solve(main_window, scale=1.0)
    snapshot = main_window.snapshots.copy_latest()

    cabinet.write_bytes((FIXTURES / "exterior_conforming.msh").read_bytes())  # regenerated at the same path
    _use_imported_mesh(main_window, cabinet, level_db=0.0)
    fake_solve(main_window, scale=2.0)
    snapshots = main_window.snapshots.snapshots
    latest, main = snapshots.latest, snapshots.main
    run_id = main_window.solve_session.solved_system.run_id

    assert _restore(main_window, monkeypatch, snapshot) == ["Restore inputs"]

    restored = _project_mesh(main_window)
    assert restored.read_bytes() == original
    assert restored.is_relative_to(restore_root)
    assert main_window.project_workflow.project_payload()["channel_config_by_name"]["main"]["level_db"] == -3.0
    assert snapshots.latest is latest and snapshots.main is main
    assert main_window.solve_session.solved_system.run_id == run_id
    assert main_window.solve_session.has_solved_data()

    # The restored file is the project's own copy: regenerating it leaves the Snapshot unchanged.
    restored.write_bytes(b"regenerated after restore")
    _restore(main_window, monkeypatch, snapshot)
    assert _project_mesh(main_window).read_bytes() == original


def test_restoring_latest_brings_back_the_inputs_of_its_solve_start(
    main_window, monkeypatch, restore_root, cabinet
) -> None:
    original = cabinet.read_bytes()
    _use_imported_mesh(main_window, cabinet)
    fake_solve(main_window)
    cabinet.write_bytes((FIXTURES / "exterior_conforming.msh").read_bytes())
    _use_imported_mesh(main_window, cabinet, level_db=6.0)

    _restore(main_window, monkeypatch, main_window.snapshots.snapshots.latest)

    assert _project_mesh(main_window).read_bytes() == original
    assert main_window.project_workflow.project_payload()["channel_config_by_name"]["main"]["level_db"] == 0.0


def test_cancelling_the_confirmation_changes_nothing(main_window, monkeypatch, restore_root, cabinet) -> None:
    _use_imported_mesh(main_window, cabinet)
    fake_solve(main_window)
    snapshot = main_window.snapshots.copy_latest()
    cabinet.write_bytes((FIXTURES / "exterior_conforming.msh").read_bytes())
    _use_imported_mesh(main_window, cabinet, level_db=6.0)
    before = main_window.project_workflow.canonical_project_payload()

    assert _restore(main_window, monkeypatch, snapshot, confirm=False) == ["Restore inputs"]

    assert main_window.project_workflow.canonical_project_payload() == before
    assert not restore_root.exists()


def _on_axis_db(window) -> np.ndarray:
    projection = window.prepared_live_dataset(angle_samples=8, freq_samples=8)
    return np.asarray(projection.response.channel_on_axis_spl_db)


def _tick_main(window, entry) -> None:
    window.snapshots_panel.item_for(entry.id).setCheckState(MAIN_COLUMN, Qt.CheckState.Checked)


def test_restoring_while_a_snapshot_is_main_leaves_main_and_latest_displays_unchanged(
    main_window, monkeypatch, restore_root, cabinet
) -> None:
    """Spec story 43: restore changes only the project; Latest keeps its own stored channel settings."""
    main_window._update_project_preferences(normalized_channel_correction=False)
    _use_imported_mesh(main_window, cabinet, level_db=-6.0)
    fake_solve(main_window, scale=1.0)
    snapshot = main_window.snapshots.copy_latest()
    _use_imported_mesh(main_window, cabinet, level_db=0.0)
    fake_solve(main_window, scale=1.0)
    snapshots = main_window.snapshots.snapshots
    latest = snapshots.latest
    for entry in snapshots.entries_in_list_order():
        entry.content.results["live_dataset"].flat_target_normalization_enabled = False
    main_window.live_dataset.flat_target_normalization_enabled = False
    latest_channels = latest.content.channel_configs
    snapshot_channels = snapshot.content.channel_configs
    latest_db = _on_axis_db(main_window)

    _tick_main(main_window, snapshot)
    main_db = _on_axis_db(main_window)
    np.testing.assert_allclose(latest_db - main_db, 6.0, atol=1e-3)
    main_channels = main_window.displayed_channel_configs()

    _restore(main_window, monkeypatch, snapshot)

    assert main_window.project_workflow.project_payload()["channel_config_by_name"]["main"]["level_db"] == -6.0
    assert snapshots.main is snapshot and snapshots.latest is latest
    assert main_window.displayed_channel_configs() == main_channels
    np.testing.assert_allclose(_on_axis_db(main_window), main_db, atol=1e-3)
    assert snapshot.content.channel_configs == snapshot_channels
    assert latest.content.channel_configs == latest_channels

    # Latest still shows its own channel settings, not the restored project's.
    _tick_main(main_window, latest)
    assert main_window.displayed_channel_configs() == latest_channels
    np.testing.assert_allclose(_on_axis_db(main_window), latest_db, atol=1e-3)


def test_after_restoring_a_snapshot_the_channels_button_applies_the_project_settings_to_latest(
    main_window, monkeypatch, restore_root, cabinet
) -> None:
    """Spec story 44: the Channels button edits the project's settings and Latest's, which differ after a restore."""
    main_window._update_project_preferences(normalized_channel_correction=False)
    _use_imported_mesh(main_window, cabinet, level_db=-6.0)
    fake_solve(main_window)
    snapshot = main_window.snapshots.copy_latest()
    _use_imported_mesh(main_window, cabinet, level_db=0.0)
    fake_solve(main_window)
    snapshots = main_window.snapshots.snapshots
    latest = snapshots.latest
    for entry in snapshots.entries_in_list_order():
        entry.content.results["live_dataset"].flat_target_normalization_enabled = False
    main_window.live_dataset.flat_target_normalization_enabled = False
    latest_channels = latest.content.channel_configs
    _restore(main_window, monkeypatch, snapshot)
    assert snapshots.main is latest
    assert main_window.channel_configs() != latest_channels
    before_db = _on_axis_db(main_window)

    main_window.open_channel_config()
    dialog = main_window.channel_config_dialog
    restored_channels = main_window.channel_configs()
    assert dialog.channels() == restored_channels

    dialog.apply()

    assert latest.content.channel_configs == restored_channels
    assert main_window.channel_configs() == restored_channels
    np.testing.assert_allclose(before_db - _on_axis_db(main_window), 6.0, atol=1e-3)
