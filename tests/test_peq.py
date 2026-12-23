import json

import numpy as np
import pytest
from matplotlib.backend_bases import MouseEvent
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QCheckBox, QDialog

from blab.channel_synthesis import channel_drive, peq_response, synthesize_channel_basis_spl
from blab.config import ChannelConfig, PEQBandConfig, parse_peq
from blab.protocol import channel_from_dict, channel_to_dict
from blab.ui.dialogs import ChannelConfigDialog
from blab.ui.peq_dialog import PEQDialog
from blab.ui.source_channel_config import channel_configs, save_channel_config

BOOST = PEQBandConfig(500, 2, 6, True)


def test_complex_bank():
    frequencies = np.geomspace(1, 100000, 500)
    cut = PEQBandConfig(500, 2, -6, True)
    np.testing.assert_allclose(peq_response((BOOST, cut), frequencies), 1)
    np.testing.assert_array_equal(peq_response((PEQBandConfig(gain_db=12),), frequencies), 1)
    assert peq_response((BOOST, BOOST), 500) == pytest.approx(10 ** (12 / 20))
    assert peq_response((BOOST,), 250).imag > 0
    assert peq_response((BOOST,), 1000).imag < 0
    channel = ChannelConfig("a", delay_ms=1, polarity=-1, peq=(BOOST,))
    assert channel_drive(channel, 250) == pytest.approx(1j * peq_response((BOOST,), 250))


def test_normalized_complex_sum():
    basis = np.array([[2], [3j]])

    def response(bands):
        return synthesize_channel_basis_spl(
            freq_hz=250,
            polar_angle_deg=np.array([0]),
            channel_names=np.array(["a", "b"]),
            horizontal_pressure=basis,
            vertical_pressure=basis,
            channel_configs=(ChannelConfig("a", peq=bands), ChannelConfig("b")),
            flat_target_reference_angle_deg=0,
        )["horizontal_spl_db"][0]

    difference = response((BOOST,)) - response(())
    assert difference == pytest.approx(20 * np.log10(abs(peq_response((BOOST,), 250) + 1j) / np.sqrt(2)), abs=1e-4)


@pytest.mark.parametrize(
    "raw",
    [None, {}, [{}] * 33, [{"q": 0}], [{"enabled": 1}], [{"gain_db": np.nan}], [{"frequency_hz": -1}], [{"gain": 4}]],
)
def test_invalid_peq(raw):
    with pytest.raises(ValueError):
        parse_peq(raw)


def test_persistence(tmp_path):
    settings = QSettings(str(tmp_path / "peq.ini"), QSettings.IniFormat)
    channel = ChannelConfig("a", peq=(BOOST, PEQBandConfig(gain_db=-1)))
    save_channel_config(settings, (channel,))
    assert channel_configs(settings) == (channel,)
    assert channel_from_dict(json.loads(json.dumps(channel_to_dict(channel)))) == channel
    assert channel_from_dict({"name": "old"}).peq == ()


def test_editor(qapp):
    dialog = PEQDialog("a", ())
    dialog.show()
    qapp.processEvents()
    assert len(dialog.bands()) == 5
    dialog.table.cellWidget(0, 0).findChild(QCheckBox).click()
    dialog.table.cellWidget(3, 0).setValue(6)
    assert dialog.timer.isActive()
    dialog.timer.timeout.emit()
    assert max(dialog.curve.get_ydata()) == pytest.approx(6)
    for _ in range(4):
        dialog.add_button.click()
    qapp.processEvents()
    assert dialog.table.horizontalScrollBar().maximum() > 0
    assert dialog.table.horizontalScrollBar().value() > 0
    dialog.remove_button.click()
    dialog._reset()
    assert dialog.bands() == (PEQBandConfig(),) * 8
    dialog.close()


def mouse(dialog, name, frequency, gain, **kwargs):
    x, y = dialog.axes.transData.transform((frequency, gain))
    event = MouseEvent(name, dialog.canvas, x, y, **kwargs)
    dialog.canvas.callbacks.process(name, event)


def test_hover_keeps_plot_and_dots_stationary(qapp):
    dialog = PEQDialog("a", (BOOST, PEQBandConfig(20, 1, -3, True)))
    dialog.show()
    qapp.processEvents()
    try:
        bounds = dialog.axes.bbox.bounds
        pixels = dialog.axes.transData.transform(list(dialog.positions.values()))
        for col in (0, 1, 0):
            for point, expected in ((pixels[col], col), (dialog.axes.transData.transform((200, 0)), None)):
                event = MouseEvent("motion_notify_event", dialog.canvas, *point)
                dialog.canvas.callbacks.process(event.name, event)
                qapp.processEvents()
                assert dialog.hovered == expected
                np.testing.assert_allclose(dialog.axes.bbox.bounds, bounds, atol=0.1)
                np.testing.assert_allclose(
                    dialog.axes.transData.transform(list(dialog.positions.values())), pixels, atol=0.1
                )
    finally:
        dialog.close()


def test_drag_and_scroll(qapp):
    dialog = PEQDialog("a", (BOOST, PEQBandConfig()))
    dialog.show()
    qapp.processEvents()
    dialog.canvas.draw()
    assert list(dialog.points.get_xdata()) == [500]
    mouse(dialog, "motion_notify_event", 500, 6)
    assert dialog.table.horizontalHeaderItem(0).font().bold()
    mouse(dialog, "button_press_event", 500, 6, button=1)
    limits = dialog.axes.get_ylim()
    mouse(dialog, "motion_notify_event", 1000, -2, button=1)
    assert dialog.axes.get_ylim() == limits
    band = dialog.bands()[0]
    assert band.frequency_hz == pytest.approx(1000, rel=0.02)
    assert band.gain_db == pytest.approx(-2, abs=0.1)
    assert min(dialog.individual.get_ydata()) == pytest.approx(band.gain_db)
    mouse(dialog, "button_release_event", 1000, -2, button=1)
    assert dialog.drag is None
    mouse(dialog, "scroll_event", *dialog.positions[0], step=1)
    assert dialog.bands()[0].q == 2.2
    mouse(dialog, "scroll_event", *dialog.positions[0], step=-1, key="shift")
    assert 2.1 < dialog.bands()[0].q < 2.2
    mouse(dialog, "button_press_event", *dialog.positions[0], button=1)
    mouse(dialog, "motion_notify_event", 2000, 3, button=1, key="shift")
    assert dialog.bands()[0].frequency_hz == pytest.approx(1072, rel=0.025)
    mouse(dialog, "button_release_event", 2000, 3, button=1)
    dialog.table.cellWidget(0, 0).findChild(QCheckBox).click()
    dialog._preview()
    assert dialog.selected is None and not dialog.positions
    dialog.close()


def test_coincident_band_selection(qapp):
    dialog = PEQDialog("a", (BOOST, BOOST))
    dialog.show()
    qapp.processEvents()
    for index in (0, 1):
        mouse(dialog, "button_press_event", 500, 6, button=1)
        mouse(dialog, "button_release_event", 500, 6, button=1)
        assert dialog.selected == index
    mouse(dialog, "scroll_event", 500, 6, step=1)
    assert dialog.bands()[0] == BOOST
    assert dialog.bands()[1].q == 2.2
    dialog._remove()
    assert dialog.selected is None
    dialog.close()


def test_row_editing(qapp, monkeypatch):
    dialog = ChannelConfigDialog((ChannelConfig("a"), ChannelConfig("b", peq=(BOOST,))))
    dialog.table.selectRow(0)
    dialog._remove_selected_channels()
    dialog.name_items[0].setText("renamed")
    button = dialog.table.cellWidget(0, 9)
    assert button.text() == "PEQ (1)"
    for result in (QDialog.Rejected, QDialog.Accepted):

        def edit(editor, result=result):
            assert "renamed" in editor.windowTitle()
            editor.table.cellWidget(3, 0).setValue(-4)
            return result

        monkeypatch.setattr(PEQDialog, "exec", edit)
        button.click()
        assert dialog.channels()[0].peq[0].gain_db == (6 if result == QDialog.Rejected else -4)
    dialog.close()
