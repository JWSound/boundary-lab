"""Channel settings of an entry: edited from its context menu while it is Main or an Overlay (spec stories 44-51)."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from blab.config import ChannelConfig
from blab.ui.snapshots_panel import MAIN_COLUMN, OVERLAY_COLUMN
from fake_solve import drop_previous_snapshot, fake_solve
from test_measurement_plots import _measurement

DISABLED_TOOLTIP = "Make it Main or an Overlay to edit its channel settings"
ON_AXIS = "on_axis_frequency_response"
SIX_DB = 20.0 * np.log10(2.0)
HORIZONTAL_ISOBAR = "horizontal_isobar"
#: Two channels that differ off axis, so a trim of one changes the (on-axis normalized) Isobar plots.
TWO_CHANNELS = {"lf": 0.9 + 0.0j, "hf": 0.1 + 0.0j}


def _snapshot_and_latest(main_window, **solve):
    """A Snapshot (neither Main nor Overlay) of a solve, and Latest of a second solve (Main)."""
    fake_solve(main_window, scale=1.0, **solve)
    snapshot = main_window.snapshots.copy_latest()
    fake_solve(main_window, scale=2.0, **solve)
    drop_previous_snapshot(main_window)
    return snapshot, main_window.snapshots.snapshots.latest


def _tick(main_window, entry, column) -> None:
    main_window.snapshots_panel.item_for(entry.id).setCheckState(column, Qt.CheckState.Checked)


def _show_plots(main_window, *plot_ids) -> None:
    """Put the plots on screen in their own floating panels, so each is drawn as it would be for a user."""
    main_window.resize(1600, 1000)
    main_window.show()
    for plot_id in plot_ids:
        dock = main_window.plot_docks[plot_id]
        dock.show()
        dock.setFloating(True)
        dock.resize(640, 420)
    QApplication.processEvents()


def _edit_action(main_window, entry):
    """The context menu's "Edit channel settings…" for ``entry``'s row (the row made current, as a right-click does)."""
    panel = main_window.snapshots_panel
    row = panel.item_for(entry.id)
    panel.tree.setCurrentItem(row)
    action = panel.edit_channel_settings_action
    assert action in panel.context_menu_actions(row)
    assert action.text() == "Edit channel settings…"
    return action


def _open_entry_dialog(main_window, entry):
    action = _edit_action(main_window, entry)
    assert action.isEnabled()
    action.trigger()
    return main_window.channel_config_dialog


def _main_curve_db(main_window, label: str) -> np.ndarray:
    """The drawn on-axis curve ``label`` of Main."""
    canvas = main_window.on_axis_plot
    overlay_lines = {curve.line for curve in canvas.overlay_curves()}
    (line,) = [line for line in canvas.axes.get_lines() if line not in overlay_lines and line.get_label() == label]
    return np.asarray(line.get_ydata(), dtype=float)


def _overlay_curve_db(main_window, entry, label: str) -> np.ndarray:
    """The drawn on-axis curve ``label`` of the Overlay ``entry``."""
    (curve,) = [
        curve
        for curve in main_window.on_axis_plot.overlay_curves()
        if curve.entry == entry.name and curve.key == label and not curve.phase
    ]
    return np.asarray(curve.values, dtype=float)


def _isobar_image(main_window) -> np.ndarray:
    """The values the horizontal Isobar plot shows."""
    axes = main_window.horizontal_plot.axes
    (shown,) = [*axes.images, *axes.collections][:1]
    return np.asarray(shown.get_array(), dtype=float).copy()


def test_edit_channel_settings_is_enabled_only_on_latest_main_and_overlays(main_window, tmp_path) -> None:
    snapshot, latest = _snapshot_and_latest(main_window)
    measurement = _measurement(main_window, tmp_path)

    for entry in (snapshot, measurement):
        action = _edit_action(main_window, entry)
        assert not action.isEnabled()
        assert action.toolTip() == DISABLED_TOOLTIP

    _tick(main_window, snapshot, OVERLAY_COLUMN)
    _tick(main_window, measurement, MAIN_COLUMN)
    for entry in (snapshot, measurement):
        action = _edit_action(main_window, entry)
        assert action.isEnabled()
        assert action.toolTip() == "Edit channel settings"  # No tooltip of its own: Qt shows the text.

    # On Latest it opens the project dialog, as the Channels button does, and says so.
    action = _edit_action(main_window, latest)
    assert action.toolTip() == "Edits the project's channel settings, as the Channels button does"
    action.trigger()
    assert main_window.channel_config_dialog.windowTitle() == "Channel settings – Project"


def test_an_entrys_dialog_names_it_and_keeps_its_channel_list_fixed(main_window, tmp_path) -> None:
    snapshot, _latest = _snapshot_and_latest(main_window)
    _tick(main_window, snapshot, OVERLAY_COLUMN)

    dialog = _open_entry_dialog(main_window, snapshot)

    assert dialog.windowTitle() == f"Channel settings – '{snapshot.name}'"
    assert dialog.note_label.text() == "Edits this entry only; inputs stay unchanged"
    assert not dialog.add_button.isEnabled() and not dialog.remove_button.isEnabled()
    assert not dialog.name_items[0].flags() & Qt.ItemFlag.ItemIsEditable
    assert dialog.voltage_widgets[0].isEnabled()
    assert not dialog.normalization_check.isEnabled()
    assert dialog.normalization_check.toolTip() == (
        "Flat-target normalization is a project setting; change it with the Channels button"
    )

    measurement = _measurement(main_window, tmp_path, flat_target=True)
    _tick(main_window, measurement, OVERLAY_COLUMN)
    dialog = _open_entry_dialog(main_window, measurement)

    assert dialog.windowTitle() == f"Channel settings – '{measurement.name}'"
    assert not dialog.add_button.isEnabled()
    assert not dialog.voltage_widgets[0].isEnabled()
    assert dialog.normalization_check.isEnabled() and dialog.normalization_check.isChecked()


def test_an_overlays_dialog_previews_live_close_restores_and_apply_stores(main_window) -> None:
    _show_plots(main_window, ON_AXIS, HORIZONTAL_ISOBAR)
    snapshot, _latest = _snapshot_and_latest(main_window, channels=TWO_CHANNELS)
    stored = snapshot.content.channel_configs
    _tick(main_window, snapshot, OVERLAY_COLUMN)
    main_window.horizontal_plot.entry_selector.setCurrentIndex(1)  # The Isobar plot shows the Overlay.
    before_curve = _overlay_curve_db(main_window, snapshot, "hf")
    before_isobar = _isobar_image(main_window)

    dialog = _open_entry_dialog(main_window, snapshot)
    hf = [item.text() for item in dialog.name_items].index("hf")
    dialog.level_widgets[hf].setValue(-6.0)

    np.testing.assert_allclose(before_curve - _overlay_curve_db(main_window, snapshot, "hf"), 6.0, atol=1e-3)
    assert not np.allclose(_isobar_image(main_window), before_isobar, atol=1e-3)
    assert snapshot.content.channel_configs == stored

    dialog.close()
    np.testing.assert_allclose(_overlay_curve_db(main_window, snapshot, "hf"), before_curve, atol=1e-6)
    np.testing.assert_allclose(_isobar_image(main_window), before_isobar, atol=1e-6)
    assert snapshot.content.channel_configs == stored

    dialog = _open_entry_dialog(main_window, snapshot)
    dialog.level_widgets[hf].setValue(-6.0)
    assert dialog.apply()

    assert [channel.level_db for channel in snapshot.content.channel_configs if channel.name == "hf"] == [-6.0]
    assert main_window.channel_config_dialog is dialog and dialog.isVisible()
    assert main_window.status_label.text() == f"Channel settings of '{snapshot.name}' updated: 3 channels"
    applied_isobar = _isobar_image(main_window)
    dialog.close()
    np.testing.assert_allclose(before_curve - _overlay_curve_db(main_window, snapshot, "hf"), 6.0, atol=1e-3)
    np.testing.assert_allclose(_isobar_image(main_window), applied_isobar, atol=1e-6)


def test_the_projects_flat_target_switch_applies_to_every_solve_entry_and_stays(main_window) -> None:
    """Spec story 50: flat-target normalization is a project setting, for Main, the Overlays and Latest."""
    main_window._update_project_preferences(normalized_channel_correction=False)
    _show_plots(main_window, ON_AXIS)
    snapshot, latest = _snapshot_and_latest(main_window)
    _tick(main_window, snapshot, OVERLAY_COLUMN)
    np.testing.assert_allclose(
        _main_curve_db(main_window, "main") - _overlay_curve_db(main_window, snapshot, "main"), SIX_DB, atol=1e-3
    )

    main_window.channel_config_button.click()
    dialog = main_window.channel_config_dialog
    dialog.normalization_check.setChecked(True)
    assert dialog.apply()

    # Flat on axis: the twice as loud Latest and the Overlay draw the same curve.
    flat = _main_curve_db(main_window, "main")
    np.testing.assert_allclose(flat, flat[0], atol=1e-3)
    np.testing.assert_allclose(_overlay_curve_db(main_window, snapshot, "main"), flat, atol=1e-3)

    # Switching Main keeps it: both entries are synthesized with the project's switch, not a stored one.
    _tick(main_window, snapshot, MAIN_COLUMN)
    np.testing.assert_allclose(_main_curve_db(main_window, "main"), flat, atol=1e-3)
    _tick(main_window, latest, MAIN_COLUMN)
    np.testing.assert_allclose(_main_curve_db(main_window, "main"), flat, atol=1e-3)


def test_one_dialog_at_a_time_which_closes_when_its_entry_stops_being_shown(main_window) -> None:
    snapshot, latest = _snapshot_and_latest(main_window)
    other = main_window.snapshots.copy_latest()
    _tick(main_window, snapshot, OVERLAY_COLUMN)
    dialog = _open_entry_dialog(main_window, snapshot)

    # Opening the project dialog closes the entry's; reopening the entry's closes the project's.
    main_window.channel_config_button.click()
    assert main_window.channel_config_dialog is not dialog
    dialog = _open_entry_dialog(main_window, snapshot)
    assert main_window.channel_config_dialog is dialog

    # Switching Main alone leaves it open, also when the entry itself becomes Main.
    _tick(main_window, other, MAIN_COLUMN)
    _tick(main_window, snapshot, MAIN_COLUMN)
    _tick(main_window, latest, MAIN_COLUMN)  # Now it is neither Main nor an Overlay.
    assert main_window.channel_config_dialog is None
    assert main_window.status_label.text() == (
        f"Closed the channel settings of '{snapshot.name}': it is no longer Main or an Overlay"
    )

    _tick(main_window, snapshot, OVERLAY_COLUMN)
    _open_entry_dialog(main_window, snapshot)
    _tick(main_window, other, MAIN_COLUMN)
    assert main_window.channel_config_dialog is not None
    main_window.snapshots.delete(snapshot.id)
    assert main_window.channel_config_dialog is None
    assert main_window.status_label.text() == f"Closed the channel settings of '{snapshot.name}': it was deleted"


def test_mains_dialog_previews_on_the_main_plots_and_apply_keeps_a_previous_snapshot(main_window) -> None:
    _show_plots(main_window, ON_AXIS)
    fake_solve(main_window, scale=1.0)
    fake_solve(main_window, scale=2.0)
    (previous,) = [entry for entry in main_window.snapshots.snapshots.entries_in_list_order() if entry.previous]
    _tick(main_window, previous, MAIN_COLUMN)
    previous.previous = True  # Untouched apart from being looked at: only the channel settings keep it here.
    before_db = _main_curve_db(main_window, "main")

    dialog = _open_entry_dialog(main_window, previous)
    dialog.level_widgets[0].setValue(-6.0)
    np.testing.assert_allclose(before_db - _main_curve_db(main_window, "main"), 6.0, atol=1e-3)
    assert previous.previous

    dialog.apply()  # Unchanged since the preview: Apply stores it.
    assert previous.content.channel_configs[0] == ChannelConfig(name="main", level_db=-6.0)
    assert not previous.previous
    dialog.level_widgets[0].setValue(-6.0)
    assert dialog.apply()
    assert main_window.status_label.text() == "Channel settings unchanged"

    fake_solve(main_window, scale=4.0)
    assert previous in main_window.snapshots.snapshots.entries_in_list_order()
