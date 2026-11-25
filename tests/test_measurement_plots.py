"""A Measurement drives the plots it has data for, as Main and as Overlay, and explains the others."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from PySide6.QtCore import Qt

from blab.channel_synthesis import pressure_to_spl
from blab.config import ChannelConfig
from blab.measurements.model import ChannelSetting
from blab.phasor import solver_to_standard_phasor
from blab.snapshots.measurement import create_measurement
from blab.ui.snapshots_panel import MAIN_COLUMN, OVERLAY_COLUMN
from fake_solve import fake_solve

FREQS = np.round(np.geomspace(200.0, 8000.0, 12), 3)
ANGLES = np.arange(-180.0, 181.0, 30.0)
CURVE_PLOTS = ("on_axis_frequency_response", "spinorama", "group_delay")
ISOBAR_PLOTS = ("horizontal_isobar", "vertical_isobar")
SIX_DB = 20 * np.log10(2.0)

#: The plots a Measurement has no data for, and the message each shows while a Measurement is Main.
NO_DATA = {
    "acoustic_impedance": "acoustic impedance",
    "electrical_impedance": "electrical impedance",
    "transducer_excursion": "excursion",
    "max_spl": "maximum SPL",
    "real_input_power": "input power",
    "interface_velocity": "interface velocity",
    "interface_radiation": "interface radiation",
}


def _frd_files(directory, *, scale: float = 1.0) -> list:
    """One FRD file per plane and angle for channel ``main``: a narrowing beam with a short delay."""
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    f = FREQS[:, np.newaxis]
    theta = np.deg2rad(ANGLES)[np.newaxis, :]
    for plane, token, width in (("horizontal", "hor", 1.0), ("vertical", "ver", 1.4)):
        directivity = 1.0 / (1.0 + (f / (1500.0 * width)) ** 2 * np.sin(theta / 2.0) ** 2)
        pressure = 0.5 * scale * directivity * np.exp(-2j * np.pi * f * 0.0003)
        for column, angle in enumerate(ANGLES):
            values = pressure[:, column]
            phase = np.degrees(np.angle(solver_to_standard_phasor(values)))
            rows = [f"{fq:.6f} {spl:.6f} {p:.6f}" for fq, spl, p in zip(FREQS, pressure_to_spl(values), phase)]
            path = directory / f"main {token} {angle:g}.frd"
            path.write_text("* measured\n" + "\n".join(rows) + "\n")
            paths.append(path)
    return paths


def _measurement(window, tmp_path, name: str = "Garage", *, scale: float = 1.0, flat_target: bool = False):
    """Measure channel ``main`` of Latest and add it to the list (as the pop-up would)."""
    latest = window.snapshots.snapshots.latest
    source = replace(latest, content=latest.content.with_channel_configs((ChannelConfig("main"),)))
    content = create_measurement(
        source,
        ("main",),
        {"main": _frd_files(tmp_path / name, scale=scale)},
        window.snapshots.store,
        applied={"main": frozenset(ChannelSetting)},
        flat_target_enabled=flat_target,
        flat_target_reference_angle_deg=0.0,
    )
    entry = window.snapshots.snapshots.add_measurement(content, name=name)
    window.snapshots.changed.emit()
    return entry


def _tick(window, entry, column) -> None:
    window.snapshots_panel.item_for(entry.id).setCheckState(column, Qt.CheckState.Checked)


def _show_plots(window, monkeypatch, plot_ids) -> None:
    for plot_id in plot_ids:
        window.plot_docks[plot_id].show()
    monkeypatch.setattr(window, "_plot_entry_is_actively_visible", lambda entry: entry.plot_id in plot_ids)


def _canvas(window, plot_id):
    return next(entry.widget for entry in window.plot_entries if entry.plot_id == plot_id)


def test_a_measurement_as_main_draws_on_axis_spinorama_group_delay_and_both_isobars(main_window, monkeypatch, tmp_path):
    _show_plots(main_window, monkeypatch, CURVE_PLOTS + ISOBAR_PLOTS)
    fake_solve(main_window)
    measurement = _measurement(main_window, tmp_path)

    _tick(main_window, measurement, MAIN_COLUMN)

    assert main_window.snapshots.snapshots.main is measurement
    for plot_id in CURVE_PLOTS:
        assert _canvas(main_window, plot_id)._plot_state is not None, plot_id
    projection = main_window.prepared_live_dataset(angle_samples=13, freq_samples=12)
    np.testing.assert_allclose(projection.response.freq_hz[[0, -1]], FREQS[[0, -1]], rtol=1e-3)
    for plot_id in ISOBAR_PLOTS:
        assert _canvas(main_window, plot_id)._mesh_values_db is not None, plot_id


def test_plots_without_measured_data_name_what_the_measurement_lacks(main_window, monkeypatch, tmp_path):
    _show_plots(main_window, monkeypatch, tuple(NO_DATA))
    fake_solve(main_window)
    measurement = _measurement(main_window, tmp_path)

    _tick(main_window, measurement, MAIN_COLUMN)

    for plot_id, what in NO_DATA.items():
        canvas = _canvas(main_window, plot_id)
        assert canvas.empty_message == f"Measurement 'Garage' has no {what} data", plot_id
        canvas.draw()
        assert canvas.empty_message in [text.get_text() for text in canvas.axes.texts], plot_id

    # A solve as Main again has data there and no message.
    _tick(main_window, main_window.snapshots.snapshots.latest, MAIN_COLUMN)
    assert _canvas(main_window, "acoustic_impedance").empty_message is None
    assert _canvas(main_window, "acoustic_impedance")._plot_state is not None


def test_a_measurement_as_overlay_is_drawn_on_the_plots_it_feeds_and_skipped_elsewhere(
    main_window, monkeypatch, tmp_path
):
    plots = CURVE_PLOTS + ("acoustic_impedance",)
    _show_plots(main_window, monkeypatch, plots)
    fake_solve(main_window)
    measurement = _measurement(main_window, tmp_path)

    _tick(main_window, measurement, OVERLAY_COLUMN)

    for plot_id in CURVE_PLOTS:
        assert [overlay.name for overlay in _canvas(main_window, plot_id).overlays] == ["Garage"], plot_id
    impedance = _canvas(main_window, "acoustic_impedance")
    assert impedance.overlays == ()
    assert impedance.empty_message is None


def test_the_isobar_dropdown_lists_a_measurement_and_draws_it(main_window, monkeypatch, tmp_path):
    _show_plots(main_window, monkeypatch, ISOBAR_PLOTS)
    fake_solve(main_window)
    measurement = _measurement(main_window, tmp_path)
    _tick(main_window, measurement, OVERLAY_COLUMN)

    for plot_id in ISOBAR_PLOTS:
        canvas = _canvas(main_window, plot_id)
        names = [canvas.entry_selector.itemText(index) for index in range(canvas.entry_selector.count())]
        assert names[1:] == ["Garage"] and names[0].startswith("Latest"), plot_id
        solve_angles = canvas._mesh_angles_deg.copy()
        canvas.entry_selector.setCurrentIndex(1)
        assert canvas._mesh_values_db is not None
        assert canvas._mesh_angles_deg.max() > solve_angles.max(), plot_id


def test_spherical_spin_notes_that_a_measurement_uses_the_plane_estimate(main_window, monkeypatch, tmp_path):
    _show_plots(main_window, monkeypatch, ("spinorama",))
    fake_solve(main_window)
    measurement = _measurement(main_window, tmp_path)
    spin = main_window.spherical_spin_action
    spin.setEnabled(True)
    spin.setChecked(True)
    spinorama = main_window.spinorama_plot
    assert spinorama.notice is None

    _tick(main_window, measurement, MAIN_COLUMN)

    note = "Spherical Spin: Measurement 'Garage' uses the horizontal/vertical estimate"
    assert spinorama.notice == note
    assert spinorama._plot_state is not None
    spinorama.draw()
    assert note in [text.get_text() for text in spinorama.axes.texts]

    spin.setChecked(False)
    assert spinorama.notice is None
    spin.setChecked(True)
    assert spinorama.notice == note
    _tick(main_window, main_window.snapshots.snapshots.latest, MAIN_COLUMN)
    assert spinorama.notice is None


def test_observation_planes_stay_empty_for_a_measurement_main(main_window, tmp_path):
    fake_solve(main_window)
    measurement = _measurement(main_window, tmp_path)
    preview = main_window.preview

    _tick(main_window, measurement, MAIN_COLUMN)

    assert preview.observation_plane_results is None
    assert preview.observation_plane_message == (
        "Main 'Garage' is a Measurement without field data; observation planes need a Full snapshot."
    )


def test_plot_data_export_leaves_out_acoustic_impedance_for_a_measurement_main(main_window, tmp_path):
    fake_solve(main_window)
    assert main_window.plot_data_is_available("acoustic_impedance")
    measurement = _measurement(main_window, tmp_path)

    _tick(main_window, measurement, MAIN_COLUMN)

    assert not main_window.plot_data_is_available("acoustic_impedance")
    assert main_window.plot_data_is_available("on_axis_frequency_response")


def _on_axis_db(window) -> np.ndarray:
    projection = window.prepared_live_dataset(angle_samples=13, freq_samples=12)
    return np.asarray(projection.response.channel_on_axis_spl_db)


def test_the_channel_editor_edits_a_measurement_main_with_voltage_disabled(main_window, tmp_path):
    main_window._update_project_preferences(normalized_channel_correction=False)
    fake_solve(main_window)
    measurement = _measurement(main_window, tmp_path, flat_target=True)
    _tick(main_window, measurement, MAIN_COLUMN)
    before_db = _on_axis_db(main_window)

    main_window.open_channel_config()
    dialog = main_window.channel_config_dialog
    assert [item.text() for item in dialog.name_items] == ["main"]
    assert dialog.normalization_check.isChecked()  # The Measurement's own flag, not the preference.
    assert not dialog.voltage_widgets[0].isEnabled()
    assert dialog.voltage_widgets[0].toolTip() == "Voltage plays no role in a Measurement."
    dialog._add_channel()
    assert not dialog.voltage_widgets[1].isEnabled()

    dialog.channelsApplied.emit((ChannelConfig(name="main", level_db=-6.0),), True)

    entry = main_window.snapshots.snapshots.main
    assert entry.id == measurement.id
    assert entry.content.channel_configs == (ChannelConfig(name="main", level_db=-6.0),)
    np.testing.assert_allclose(before_db - _on_axis_db(main_window), 6.0, atol=1e-3)
    assert main_window.channel_config_dialog is dialog

    dialog.channelsApplied.emit((ChannelConfig(name="main", level_db=-6.0),), False)

    entry = main_window.snapshots.snapshots.main
    assert not entry.content.measurement.flat_target_enabled
    assert not main_window.live_dataset.flat_target_normalization_enabled
    assert not main_window.preferences.normalized_channel_correction

    # Switching Main away and back shows the Measurement's stored settings.
    _tick(main_window, main_window.snapshots.snapshots.latest, MAIN_COLUMN)
    _tick(main_window, entry, MAIN_COLUMN)
    assert not main_window.live_dataset.flat_target_normalization_enabled
    np.testing.assert_allclose(before_db - _on_axis_db(main_window), 6.0, atol=1e-3)


def test_max_spl_config_is_disabled_while_a_measurement_is_main(main_window, monkeypatch, tmp_path):
    monkeypatch.setattr(main_window, "max_spl_channel_names", lambda: ("main",))
    fake_solve(main_window)
    measurement = _measurement(main_window, tmp_path)
    action = main_window.max_spl_plot.calculate_action
    solve_tooltip = action.toolTip()

    _tick(main_window, measurement, MAIN_COLUMN)

    assert not action.isEnabled()
    assert action.toolTip() == "Measurement 'Garage' has no maximum SPL data; make a solve Main to configure it"
    main_window.set_max_spl_available(True)
    assert not action.isEnabled()

    _tick(main_window, main_window.snapshots.snapshots.latest, MAIN_COLUMN)
    assert action.isEnabled() and action.toolTip() == solve_tooltip
