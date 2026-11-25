"""Add Measurement Data…: the Snapshots panel button, its pop-up and the Measurement it creates."""

from __future__ import annotations

import re
from pathlib import Path

from blab.snapshots import EntryKind
from fake_solve import fake_solve

NO_ENTRIES_TOOLTIP = "Solve first or open a project with results"


def test_the_add_measurement_button_needs_an_entry_in_the_panel(main_window) -> None:
    button = main_window.snapshots_panel.add_measurement_button
    assert button.text() == "Add Measurement Data…"
    assert not button.isEnabled()
    assert button.toolTip() == NO_ENTRIES_TOOLTIP

    fake_solve(main_window)

    assert button.isEnabled()
    assert button.toolTip() != NO_ENTRIES_TOOLTIP


def _write_frd(directory: Path, name: str, level_db: float = 90.0) -> Path:
    path = directory / name
    path.write_text("* measured\n" + "".join(f"{freq:g} {level_db:g} 0\n" for freq in (50, 100, 200, 400)))
    return path


def _measurement_files(directory: Path) -> list[Path]:
    return [
        _write_frd(directory, "main hor 0.frd"),
        _write_frd(directory, "main hor 30.frd", 87.0),
        _write_frd(directory, "main ver 0.frd"),
        _write_frd(directory, "junk.frd"),
    ]


def _open_dialog(main_window, monkeypatch, files):
    monkeypatch.setattr(main_window.file_dialogs, "open_files", lambda *_args, **_kwargs: list(files))
    main_window.snapshots_panel.add_measurement_button.click()
    return main_window.measurement_dialog


def test_create_lists_a_measurement_below_latest_and_keeps_main_and_overlays(main_window, monkeypatch, tmp_path):
    fake_solve(main_window)
    snapshots = main_window.snapshots.snapshots
    latest = snapshots.latest
    revision = main_window.snapshots.revision

    dialog = _open_dialog(main_window, monkeypatch, _measurement_files(tmp_path))
    assert dialog.source_combo.currentText() == latest.name
    dialog.channel_row("main").add_files_button.click()
    dialog.create_button.click()

    assert main_window.measurement_dialog is None or not main_window.measurement_dialog.isVisible()
    names = main_window.snapshots_panel.row_names()
    assert names[0] == latest.name
    assert re.fullmatch(r"Measurement – \d{4}-\d{2}-\d{2} \d{2}:\d{2}", names[1])
    measurement = snapshots.entries_in_list_order()[1]
    assert measurement.kind is EntryKind.MEASUREMENT
    assert measurement.content.measurement.source_name == latest.name
    assert [ref.name for ref in measurement.content.measurement.channel("main").files] == [
        "main hor 0.frd",
        "main hor 30.frd",
        "main ver 0.frd",
    ]
    assert snapshots.main is latest
    assert snapshots.overlays_in_list_order() == ()
    assert main_window.snapshots.revision > revision
