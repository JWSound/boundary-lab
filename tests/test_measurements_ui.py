"""Add Measurement Data…: the Snapshots panel button, its pop-up and the Measurement it creates."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor

from blab.config import ChannelConfig, CrossoverConfig
from blab.measurements.model import ChannelSetting
from blab.snapshots import EntryKind
from blab.ui.snapshots_panel import MAIN_COLUMN, NAME_COLUMN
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


def test_deselected_channels_and_settings_reach_the_measurement(main_window, monkeypatch, tmp_path) -> None:
    fake_solve(main_window)
    snapshots = main_window.snapshots.snapshots
    crossover = CrossoverConfig("highpass", "linkwitz_riley", 4, 80.0)
    main = ChannelConfig("main", level_db=-3.0, polarity=-1, delay_ms=0.5, hpf=crossover, lpf=crossover)
    main_window.snapshots.set_channel_configs(snapshots.latest.id, (main, ChannelConfig("tweeter")))

    dialog = _open_dialog(main_window, monkeypatch, _measurement_files(tmp_path))
    assert dialog.channel_names() == ("main", "tweeter")
    row = dialog.channel_row("main")
    row.add_files_button.click()
    row.setting_boxes[ChannelSetting.HPF].setChecked(False)
    row.setting_boxes[ChannelSetting.POLARITY].setChecked(False)
    tweeter = dialog.channel_row("tweeter")
    monkeypatch.setattr(
        main_window.file_dialogs, "open_files", lambda *_a, **_k: [_write_frd(tmp_path, "tw hor 0.frd")]
    )
    tweeter.add_files_button.click()
    tweeter.setChecked(False)
    dialog.create_button.click()

    content = snapshots.entries_in_list_order()[1].content
    assert content.channel_configs == (ChannelConfig("main", level_db=-3.0, polarity=1, delay_ms=0.5, lpf=crossover),)
    (channel,) = content.measurement.channels
    assert channel.name == "main"
    assert channel.applied == {ChannelSetting.LPF, ChannelSetting.TRIM, ChannelSetting.DELAY}


def test_the_preview_lists_angles_per_plane_red_files_and_notes(main_window, monkeypatch, tmp_path) -> None:
    fake_solve(main_window)
    dialog = _open_dialog(main_window, monkeypatch, _measurement_files(tmp_path))
    row = dialog.channel_row("main")
    row.add_files_button.click()

    files = [row.file_list.item(index) for index in range(row.file_list.count())]
    assert [item.text().split(" – ")[0] for item in files] == [
        "main hor 0.frd",
        "main hor 30.frd",
        "main ver 0.frd",
        "junk.frd",
    ]
    red = [item for item in files if item.foreground().color() == QColor("red")]
    assert [item.text() for item in red] == ["junk.frd – no plane token (hor, ver, h or v) in the file name"]
    preview = row.preview_label.text()
    assert "Horizontal: 0°, +30°" in preview.splitlines()
    assert "Vertical: 0°" in preview.splitlines()
    assert "horizontal mirrored from 0…+30°" in preview


def _same_name_in_two_folders(tmp_path: Path) -> list[Path]:
    """A broken "main hor 0.frd" in one folder, then a usable one of the same name in another."""
    broken, usable = tmp_path / "broken", tmp_path / "usable"
    broken.mkdir()
    usable.mkdir()
    (broken / "main hor 0.frd").write_text("not a measurement\n")
    return [broken / "main hor 0.frd", _write_frd(usable, "main hor 0.frd")]


def test_of_two_files_with_one_name_only_the_rejected_one_is_red(main_window, monkeypatch, tmp_path) -> None:
    fake_solve(main_window)
    dialog = _open_dialog(main_window, monkeypatch, _same_name_in_two_folders(tmp_path))
    row = dialog.channel_row("main")
    row.add_files_button.click()

    first, second = row.file_list.item(0), row.file_list.item(1)
    assert first.foreground().color() == QColor("red") and " – " in first.text()
    assert second.foreground().color() != QColor("red") and second.text() == "main hor 0.frd"

    dialog.create_button.click()

    measurement = main_window.snapshots.snapshots.entries_in_list_order()[1]
    (ref,) = measurement.content.measurement.channel("main").files
    stored = main_window.snapshots.store.object_path(ref.sha256).read_bytes()
    assert stored == (tmp_path / "usable" / "main hor 0.frd").read_bytes()


def test_an_unreadable_file_is_red_and_left_out_at_create(main_window, monkeypatch, tmp_path) -> None:
    fake_solve(main_window)
    missing = tmp_path / "gone" / "main hor 30.frd"
    dialog = _open_dialog(main_window, monkeypatch, [_write_frd(tmp_path, "main hor 0.frd"), missing])
    row = dialog.channel_row("main")
    row.add_files_button.click()
    assert row.file_list.item(1).text().startswith("main hor 30.frd – can't be read")

    dialog.create_button.click()

    measurement = main_window.snapshots.snapshots.entries_in_list_order()[1]
    assert [ref.name for ref in measurement.content.measurement.channel("main").files] == ["main hor 0.frd"]


def test_a_file_that_can_no_longer_be_read_at_create_is_reported_in_the_pop_up(main_window, monkeypatch, tmp_path):
    fake_solve(main_window)
    entries = main_window.snapshots.snapshots.entries_in_list_order()
    vanishing = _write_frd(tmp_path, "main hor 0.frd")
    dialog = _open_dialog(main_window, monkeypatch, [vanishing])
    dialog.channel_row("main").add_files_button.click()
    vanishing.unlink()

    assert not dialog.create()

    assert dialog.error_label.text().startswith("main hor 0.frd can't be read")
    assert main_window.snapshots.snapshots.entries_in_list_order() == entries
    assert main_window.measurement_dialog is dialog and dialog.isVisible()


def test_the_preview_lists_every_angle_found_per_plane(main_window, monkeypatch, tmp_path) -> None:
    fake_solve(main_window)
    files = [_write_frd(tmp_path, f"main hor {angle}.frd") for angle in (-90, 30, -60, 0, -30, 7.5)]
    dialog = _open_dialog(main_window, monkeypatch, files)
    row = dialog.channel_row("main")
    row.add_files_button.click()

    lines = row.preview_label.text().splitlines()
    assert lines[:2] == ["Horizontal: −90°, −60°, −30°, 0°, +7.5°, +30°", "Vertical: none"]


def test_create_is_refused_without_usable_data(main_window, monkeypatch, tmp_path) -> None:
    fake_solve(main_window)
    entries = main_window.snapshots.snapshots.entries_in_list_order()
    dialog = _open_dialog(main_window, monkeypatch, [_write_frd(tmp_path, "junk.frd")])
    row = dialog.channel_row("main")

    dialog.create_button.click()
    assert dialog.error_label.text() == "No selected channel has a usable measurement file."

    row.add_files_button.click()
    assert row.status_label.text() == "No usable files – channel left out"
    dialog.create_button.click()
    assert dialog.error_label.text() == "No selected channel has a usable measurement file."

    monkeypatch.setattr(
        main_window.file_dialogs, "open_files", lambda *_a, **_k: [_write_frd(tmp_path, "main hor 30.frd")]
    )
    row.add_files_button.click()
    dialog.create_button.click()
    assert "0°" in dialog.error_label.text()

    assert main_window.snapshots.snapshots.entries_in_list_order() == entries
    assert main_window.measurement_dialog is dialog and dialog.isVisible()


def test_a_measurement_row_has_an_icon_its_source_tooltip_and_no_solve_actions(main_window, monkeypatch, tmp_path):
    fake_solve(main_window)
    latest = main_window.snapshots.snapshots.latest
    dialog = _open_dialog(main_window, monkeypatch, [_write_frd(tmp_path, "main hor 0.frd")])
    dialog.channel_row("main").add_files_button.click()
    dialog.create_button.click()

    panel = main_window.snapshots_panel
    measurement = main_window.snapshots.snapshots.entries_in_list_order()[1]
    row = panel.item_for(measurement.id)
    assert not row.icon(NAME_COLUMN).isNull()
    assert panel.item_for(latest.id).icon(NAME_COLUMN).isNull()
    assert (
        row.toolTip(NAME_COLUMN) == f"Channel settings from '{latest.name}'\nmain: vertical substituted by horizontal"
    )

    panel.tree.setCurrentItem(row)
    actions = panel.context_menu_actions(row)
    assert panel.reduce_action not in actions and panel.restore_action not in actions
    assert not panel.reduce_action.isEnabled()


# -- Edit… ----------------------------------------------------------------------


def _create_measurement(main_window, monkeypatch, files, *, configure=None):
    """Create a Measurement of channel "main" from Latest with ``files``; ``configure(dialog)`` runs first."""
    dialog = _open_dialog(main_window, monkeypatch, files)
    dialog.channel_row("main").add_files_button.click()
    if configure is not None:
        configure(dialog)
    dialog.create_button.click()
    return main_window.snapshots.snapshots.entries_in_list_order()[1]


def _open_edit(main_window, entry):
    panel = main_window.snapshots_panel
    row = panel.item_for(entry.id)
    panel.tree.setCurrentItem(row)
    assert panel.edit_measurement_action in panel.context_menu_actions(row)
    panel.edit_measurement_action.trigger()
    return main_window.measurement_dialog


def _file_names(row) -> list[str]:
    return [row.file_list.item(index).text().split(" – ")[0] for index in range(row.file_list.count())]


def test_edit_is_offered_only_for_measurements(main_window, monkeypatch, tmp_path) -> None:
    fake_solve(main_window)
    latest = main_window.snapshots.snapshots.latest
    measurement = _create_measurement(main_window, monkeypatch, [_write_frd(tmp_path, "main hor 0.frd")])
    panel = main_window.snapshots_panel

    latest_row = panel.item_for(latest.id)
    panel.tree.setCurrentItem(latest_row)
    assert panel.edit_measurement_action.text() == "Edit…"
    assert panel.edit_measurement_action not in panel.context_menu_actions(latest_row)
    assert not panel.edit_measurement_action.isEnabled()

    panel.tree.setCurrentItem(panel.item_for(measurement.id))
    assert panel.edit_measurement_action.isEnabled()


def test_edit_opens_the_pop_up_with_the_stored_selection_files_and_preview(main_window, monkeypatch, tmp_path):
    fake_solve(main_window)
    latest = main_window.snapshots.snapshots.latest
    main_window.snapshots.set_channel_configs(latest.id, (ChannelConfig("main"), ChannelConfig("tweeter")))

    def untick_polarity(dialog) -> None:
        dialog.channel_row("main").setting_boxes[ChannelSetting.POLARITY].setChecked(False)
        dialog.channel_row("tweeter").setChecked(False)

    measurement = _create_measurement(
        main_window, monkeypatch, _measurement_files(tmp_path)[:3], configure=untick_polarity
    )

    dialog = _open_edit(main_window, measurement)

    assert dialog.windowTitle() == f"Edit '{measurement.name}'"
    assert dialog.create_button.text() == "Apply"
    assert dialog.source_combo.currentText() == latest.name
    assert measurement.name not in [dialog.source_combo.itemText(i) for i in range(dialog.source_combo.count())]
    row = dialog.channel_row("main")
    assert row.selected and not dialog.channel_row("tweeter").selected
    assert row.applied() == frozenset(ChannelSetting) - {ChannelSetting.POLARITY}
    assert _file_names(row) == ["main hor 0.frd", "main hor 30.frd", "main ver 0.frd"]
    assert "Horizontal: 0°, +30°" in row.preview_label.text().splitlines()


def _on_axis_db(main_window) -> np.ndarray:
    projection = main_window.prepared_live_dataset(angle_samples=8, freq_samples=8)
    return np.asarray(projection.response.channel_on_axis_spl_db)


def test_editing_the_files_of_main_redraws_the_plots_from_the_new_files(main_window, monkeypatch, tmp_path):
    fake_solve(main_window)
    measurement = _create_measurement(
        main_window, monkeypatch, [_write_frd(tmp_path, "main hor 0.frd"), _write_frd(tmp_path, "main ver 0.frd")]
    )
    panel = main_window.snapshots_panel
    panel.item_for(measurement.id).setCheckState(MAIN_COLUMN, Qt.CheckState.Checked)
    before = _on_axis_db(main_window)
    revision = main_window.snapshots.revision

    dialog = _open_edit(main_window, measurement)
    row = dialog.channel_row("main")
    row.file_list.item(0).setSelected(True)
    row.remove_files_button.click()
    quieter = tmp_path / "quieter"
    quieter.mkdir()
    monkeypatch.setattr(
        main_window.file_dialogs, "open_files", lambda *_a, **_k: [_write_frd(quieter, "main hor 0.frd", 80.0)]
    )
    row.add_files_button.click()
    dialog.create_button.click()

    edited = main_window.snapshots.snapshots.entry(measurement.id)
    assert main_window.snapshots.snapshots.main is edited
    assert panel.row_names()[1] == measurement.name
    assert [ref.name for ref in edited.content.measurement.channel("main").files] == [
        "main ver 0.frd",
        "main hor 0.frd",
    ]
    assert main_window.snapshots.revision > revision
    np.testing.assert_allclose(_on_axis_db(main_window), before - 10.0, atol=1e-6)


def test_changing_the_source_asks_first_then_recopies_settings_and_keeps_same_named_files(
    main_window, monkeypatch, tmp_path
) -> None:
    fake_solve(main_window)
    snapshots = main_window.snapshots.snapshots
    main_window.snapshots_panel.copy_button.click()
    other = main_window.snapshots_panel.current_entry()
    latest = snapshots.latest
    main_window.snapshots.set_channel_configs(latest.id, (ChannelConfig("main", level_db=-3.0), ChannelConfig("tw")))
    main_window.snapshots.set_channel_configs(other.id, (ChannelConfig("main", level_db=-6.0), ChannelConfig("bass")))
    measurement = _create_measurement(main_window, monkeypatch, _measurement_files(tmp_path)[:3])
    content = measurement.content
    questions = []

    def answer(reply):
        monkeypatch.setattr(main_window, "confirm", lambda title, message: questions.append(message) or reply)

    dialog = _open_edit(main_window, measurement)
    answer(False)
    dialog.source_combo.setCurrentIndex(dialog.source_combo.findData(other.id))
    assert len(questions) == 1 and other.name in questions[0]
    assert dialog.source_combo.currentData() == latest.id
    assert dialog.channel_names() == ("main", "tw")

    answer(True)
    dialog.source_combo.setCurrentIndex(dialog.source_combo.findData(other.id))
    assert dialog.channel_names() == ("main", "bass")
    assert _file_names(dialog.channel_row("main")) == ["main hor 0.frd", "main hor 30.frd", "main ver 0.frd"]
    assert measurement.content is content
    dialog.create_button.click()

    edited = snapshots.entry(measurement.id).content
    assert edited.channel_configs == (ChannelConfig("main", level_db=-6.0),)
    assert edited.measurement.source_name == other.name
    assert [ref.name for ref in edited.measurement.channel("main").files] == [
        "main hor 0.frd",
        "main hor 30.frd",
        "main ver 0.frd",
    ]
    tooltip = main_window.snapshots_panel.item_for(measurement.id).toolTip(NAME_COLUMN)
    assert tooltip.startswith(f"Channel settings from '{other.name}'")


HPF = CrossoverConfig("highpass", "linkwitz_riley", 4, 80.0)


def _measurement_without_hpf(main_window, monkeypatch, tmp_path, source_id=None):
    def untick_hpf(dialog) -> None:
        if source_id is not None:
            dialog.source_combo.setCurrentIndex(dialog.source_combo.findData(source_id))
            dialog.channel_row("main").add_files_button.click()
        dialog.channel_row("main").setting_boxes[ChannelSetting.HPF].setChecked(False)

    files = _measurement_files(tmp_path)[:3]
    measurement = _create_measurement(main_window, monkeypatch, files, configure=untick_hpf)
    assert measurement.content.channel_configs == (ChannelConfig("main", level_db=-3.0),)
    return measurement


def test_a_setting_applied_again_is_copied_from_the_source(main_window, monkeypatch, tmp_path) -> None:
    fake_solve(main_window)
    latest = main_window.snapshots.snapshots.latest
    main_window.snapshots.set_channel_configs(latest.id, (ChannelConfig("main", level_db=-3.0, hpf=HPF),))
    measurement = _measurement_without_hpf(main_window, monkeypatch, tmp_path)
    # A channel-editor edit on the Measurement survives Edit… for a setting that stays applied.
    main_window.snapshots.set_channel_configs(measurement.id, (ChannelConfig("main", level_db=-1.0),))

    dialog = _open_edit(main_window, measurement)
    dialog.channel_row("main").setting_boxes[ChannelSetting.HPF].setChecked(True)
    dialog.create_button.click()

    edited = main_window.snapshots.snapshots.entry(measurement.id).content
    assert edited.channel_configs == (ChannelConfig("main", level_db=-1.0, hpf=HPF),)
    assert edited.measurement.channel("main").applied == frozenset(ChannelSetting)


def test_without_its_source_a_deselected_setting_stays_neutral(main_window, monkeypatch, tmp_path) -> None:
    fake_solve(main_window)
    main_window.snapshots_panel.copy_button.click()
    source = main_window.snapshots_panel.current_entry()
    main_window.snapshots.set_channel_configs(source.id, (ChannelConfig("main", level_db=-3.0, hpf=HPF),))
    measurement = _measurement_without_hpf(main_window, monkeypatch, tmp_path, source_id=source.id)
    main_window.snapshots.delete(source.id)

    dialog = _open_edit(main_window, measurement)
    assert dialog.source_combo.currentText() == f"{source.name} (deleted)"
    row = dialog.channel_row("main")
    hpf = row.setting_boxes[ChannelSetting.HPF]
    assert not hpf.isEnabled() and not hpf.isChecked()
    assert hpf.toolTip() == f"Source '{source.name}' no longer exists"
    assert row.setting_boxes[ChannelSetting.TRIM].isEnabled()
    row.file_list.item(1).setSelected(True)
    row.remove_files_button.click()
    dialog.create_button.click()

    edited = main_window.snapshots.snapshots.entry(measurement.id).content
    assert edited.channel_configs == (ChannelConfig("main", level_db=-3.0),)
    assert edited.measurement.source_name == source.name
    assert [ref.name for ref in edited.measurement.channel("main").files] == ["main hor 0.frd", "main ver 0.frd"]


def test_a_new_project_closes_the_open_pop_up(main_window, monkeypatch, tmp_path) -> None:
    fake_solve(main_window)
    measurement = _create_measurement(main_window, monkeypatch, [_write_frd(tmp_path, "main hor 0.frd")])
    _open_edit(main_window, measurement)
    monkeypatch.setattr(main_window.project_workflow, "confirm_unsaved_project_changes", lambda *_a: True)

    main_window.new_project()

    assert main_window.measurement_dialog is None


def test_edit_keeps_a_channel_the_source_no_longer_has_with_its_own_settings(main_window, monkeypatch, tmp_path):
    fake_solve(main_window)
    latest = main_window.snapshots.snapshots.latest
    main_window.snapshots.set_channel_configs(latest.id, (ChannelConfig("main"), ChannelConfig("tw", level_db=-2.0)))

    def add_tweeter_without_trim(dialog) -> None:
        tweeter = dialog.channel_row("tw")
        monkeypatch.setattr(
            main_window.file_dialogs, "open_files", lambda *_a, **_k: [_write_frd(tmp_path, "tw hor 0.frd")]
        )
        tweeter.add_files_button.click()
        tweeter.setting_boxes[ChannelSetting.TRIM].setChecked(False)

    measurement = _create_measurement(
        main_window, monkeypatch, [_write_frd(tmp_path, "main hor 0.frd")], configure=add_tweeter_without_trim
    )
    main_window.snapshots.set_channel_configs(
        measurement.id, (ChannelConfig("main"), ChannelConfig("tw", delay_ms=1.0))
    )
    main_window.snapshots.set_channel_configs(latest.id, (ChannelConfig("main"),))

    dialog = _open_edit(main_window, measurement)

    assert dialog.channel_names() == ("main", "tw")
    row = dialog.channel_row("tw")
    assert row.selected and _file_names(row) == ["tw hor 0.frd"]
    trim = row.setting_boxes[ChannelSetting.TRIM]
    assert not trim.isEnabled() and not trim.isChecked()
    assert trim.toolTip() == f"Source '{latest.name}' no longer has channel 'tw'"
    assert row.setting_boxes[ChannelSetting.DELAY].isEnabled()
    dialog.create_button.click()

    edited = main_window.snapshots.snapshots.entry(measurement.id).content
    assert edited.channel_configs == (ChannelConfig("main"), ChannelConfig("tw", delay_ms=1.0))
    assert [ref.name for ref in edited.measurement.channel("tw").files] == ["tw hor 0.frd"]


def test_a_setting_changed_in_the_channel_editor_becomes_applied_and_survives_edit(
    main_window, monkeypatch, tmp_path
) -> None:
    fake_solve(main_window)
    latest = main_window.snapshots.snapshots.latest
    main_window.snapshots.set_channel_configs(latest.id, (ChannelConfig("main", level_db=-3.0),))
    measurement = _measurement_without_hpf(main_window, monkeypatch, tmp_path)
    edited_hpf = CrossoverConfig("highpass", "butterworth", 2, 120.0)

    main_window.snapshots.set_channel_configs(measurement.id, (ChannelConfig("main", level_db=-3.0, hpf=edited_hpf),))

    stored = main_window.snapshots.snapshots.entry(measurement.id).content
    assert stored.measurement.channel("main").applied == frozenset(ChannelSetting)
    dialog = _open_edit(main_window, measurement)
    assert dialog.channel_row("main").setting_boxes[ChannelSetting.HPF].isChecked()
    dialog.create_button.click()

    edited = main_window.snapshots.snapshots.entry(measurement.id).content
    assert edited.channel_configs == (ChannelConfig("main", level_db=-3.0, hpf=edited_hpf),)
