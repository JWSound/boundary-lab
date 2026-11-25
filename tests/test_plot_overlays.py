"""Overlays drawn over Main on the curve plots (canvas level)."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.backend_bases import MouseButton
from matplotlib.colors import to_hex
from matplotlib.legend import Legend
from matplotlib.lines import Line2D

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

from blab.snapshots import OVERLAY_LINE_TYPES
from blab.spinorama import SpinoramaCurves
from blab.ui.electrical_impedance_plot import ElectricalImpedanceCanvas
from blab.ui.excursion_plot import (
    ExcursionCanvas,
    InterfaceRadiationCanvas,
    InterfaceVelocityCanvas,
    RealInputPowerCanvas,
)
from blab.ui.group_delay_plot import GroupDelayCanvas
from blab.ui.max_spl_plot import MaxSplCanvas
from blab.ui.plot_overlays import OVERLAY_ALPHA, OVERLAY_LINESTYLES, OVERLAY_UNMATCHED_COLOR, PlotOverlay
from blab.ui.plots import ImpedanceCanvas, OnAxisResponseCanvas, SpinoramaCanvas

_APP = QApplication.instance() or QApplication([])

FREQS = np.asarray([100.0, 1000.0, 10000.0])


def _on_axis_state(channels: tuple[str, ...], level: float = 80.0, freqs=FREQS):
    angles = np.asarray([-90.0, 0.0, 90.0])
    horizontal = np.full((freqs.size, angles.size), level)
    channel_db = np.asarray([np.full(freqs.size, level - 6.0 - index) for index, _ in enumerate(channels)])
    return (freqs, angles, horizontal, np.asarray(channels), channel_db, None, None)


def _figure_legend_texts(canvas) -> list[str]:
    return [text.get_text() for legend in canvas.figure.findobj(Legend) for text in legend.get_texts()]


def _legend_texts(axes) -> list[str]:
    legend = axes.get_legend()
    return [] if legend is None else [text.get_text() for text in legend.get_texts()]


def test_on_axis_overlays_match_main_colors_and_grey_unmatched_channels() -> None:
    canvas = OnAxisResponseCanvas()
    canvas.update_plot(*_on_axis_state(("LF", "HF")))
    main_colors = {line.get_label(): to_hex(line.get_color()) for line in canvas.axes.get_lines()}

    canvas.set_overlays(
        (
            PlotOverlay("Variant A", "dashed", _on_axis_state(("HF",), 70.0)),
            PlotOverlay("Variant B", "dotted", _on_axis_state(("MID",), 60.0)),
        )
    )

    curves = {(curve.entry, curve.key): curve for curve in canvas.overlay_curves()}
    assert set(curves) == {("Variant A", "Sum"), ("Variant A", "HF"), ("Variant B", "Sum"), ("Variant B", "MID")}
    assert to_hex(curves["Variant A", "Sum"].line.get_color()) == "#000000"
    assert to_hex(curves["Variant A", "HF"].line.get_color()) == main_colors["HF"]
    assert curves["Variant A", "HF"].label == "HF"
    assert to_hex(curves["Variant B", "MID"].line.get_color()) == to_hex(OVERLAY_UNMATCHED_COLOR)
    assert curves["Variant B", "MID"].label == "MID (Variant B)"
    assert curves["Variant A", "HF"].line.get_linestyle() == "--"
    assert curves["Variant B", "MID"].line.get_linestyle() == ":"
    assert all(curve.line.get_alpha() == OVERLAY_ALPHA for curve in curves.values())
    assert OVERLAY_ALPHA == 0.5
    # Legend: Main's curves as today, one sample per Overlay, then unmatched Overlay curves.
    assert _legend_texts(canvas.axes) == ["Sum", "LF", "HF", "Variant A", "Variant B", "MID (Variant B)"]


def test_hiding_a_series_in_the_traces_menu_hides_it_for_main_and_every_overlay() -> None:
    canvas = OnAxisResponseCanvas()
    canvas.update_plot(*_on_axis_state(("LF", "HF")))
    canvas.set_overlays(
        (
            PlotOverlay("A", "dashed", _on_axis_state(("HF",), 70.0)),
            PlotOverlay("B", "dotted", _on_axis_state(("HF",), 60.0)),
        )
    )

    canvas._series_actions["HF"].setChecked(False)

    main_hf = next(line for line in canvas.axes.get_lines() if line.get_label() == "HF" and line.get_alpha() is None)
    assert not main_hf.get_visible()
    hf_curves = [curve for curve in canvas.overlay_curves() if curve.key == "HF"]
    assert len(hf_curves) == 2 and not any(curve.visible for curve in hf_curves)
    assert all(curve.visible for curve in canvas.overlay_curves() if curve.key == "Sum")


def test_overlays_keep_their_own_frequency_range_extend_the_y_range_and_survive_main_updates() -> None:
    canvas = OnAxisResponseCanvas()
    canvas.update_plot(*_on_axis_state(("LF",), 80.0))
    narrow = np.asarray([500.0, 2000.0])
    canvas.set_overlays((PlotOverlay("Loud", "dashed", _on_axis_state(("LF",), 120.0, narrow)),))

    loud_sum = next(curve for curve in canvas.overlay_curves() if curve.key == "Sum")
    np.testing.assert_allclose(loud_sum.line.get_xdata(), narrow)
    assert canvas.axes.get_ylim()[1] >= 120.0
    assert loud_sum.value_at(1000.0) == 120.0
    assert loud_sum.value_at(100.0) is None and loud_sum.value_at(5000.0) is None

    canvas.clear_for_solve()
    canvas.update_plot(*_on_axis_state(("LF",), 81.0))
    assert [curve.entry for curve in canvas.overlay_curves()] == ["Loud", "Loud"]
    assert all(curve.line in canvas.axes.get_lines() for curve in canvas.overlay_curves())

    canvas.set_overlays(())
    assert canvas.overlay_curves() == ()
    assert all(line.get_alpha() is None for line in canvas.axes.get_lines())
    assert _legend_texts(canvas.axes) == ["Sum", "LF"]


def test_on_axis_overlay_phase_follows_the_phase_toggle() -> None:
    canvas = OnAxisResponseCanvas()
    freqs, angles, horizontal, names, channel_db, _phase, _channel_phase = _on_axis_state(("LF",))
    phase = np.asarray([0.0, 10.0, 20.0])
    canvas.update_plot(freqs, angles, horizontal, names, channel_db, phase, np.asarray([phase]))
    overlay_state = (freqs, angles, horizontal - 3.0, names, channel_db, phase + 5.0, np.asarray([phase]))
    canvas.set_overlays((PlotOverlay("A", "dashed", overlay_state),))

    phase_curves = [curve for curve in canvas.overlay_curves() if curve.phase]
    assert {curve.key for curve in phase_curves} == {"Sum", "LF"}
    assert not any(curve.visible for curve in phase_curves)
    canvas.show_phase_action.setChecked(True)
    assert all(curve.visible for curve in phase_curves)
    assert all(curve.line.axes is canvas.phase_axes for curve in phase_curves)


def _rows(names, level, freqs=FREQS):
    return np.asarray([np.full(freqs.size, level + index) for index, _ in enumerate(names)], dtype=float)


def _trace_state(names, level):
    return (FREQS, np.asarray(names), _rows(names, level))


def _spinorama_state(_names, level):
    flat = np.full(FREQS.size, level)
    return SpinoramaCurves(
        freq_hz=FREQS,
        on_axis_db=flat,
        listening_window_db=flat - 1.0,
        early_reflections_db=flat - 2.0,
        sound_power_db=flat - 3.0,
        estimated_in_room_db=flat - 2.5,
        early_reflections_di_db=np.full(FREQS.size, 2.0),
        sound_power_di_db=np.full(FREQS.size, 3.0),
    )


CURVE_CANVASES = {
    "on_axis": (OnAxisResponseCanvas, lambda names, level: _on_axis_state(names, level)),
    "impedance": (
        ImpedanceCanvas,
        lambda names, level: (FREQS, np.asarray(names), _rows(names, 1.0), _rows(names, 0.5)),
    ),
    "spinorama": (SpinoramaCanvas, _spinorama_state),
    "electrical_impedance": (
        ElectricalImpedanceCanvas,
        lambda names, level: (FREQS, np.asarray(names), _rows(names, 6.0), _rows(names, 10.0)),
    ),
    "group_delay": (
        GroupDelayCanvas,
        lambda names, level: (FREQS, np.asarray(("Sum", *names)), _rows(("Sum", *names), 1.0)),
    ),
    "excursion": (ExcursionCanvas, _trace_state),
    "real_input_power": (RealInputPowerCanvas, _trace_state),
    "interface_velocity": (InterfaceVelocityCanvas, _trace_state),
    "interface_radiation": (InterfaceRadiationCanvas, _trace_state),
    "max_spl": (MaxSplCanvas, _trace_state),
}


def _draw_main(canvas, state) -> None:
    if isinstance(canvas, SpinoramaCanvas):
        canvas.update_curves(state)
    else:
        canvas.update_plot(*state)


def _main_lines(canvas) -> list:
    axes = [canvas.axes, *([canvas.secondary_axes] if canvas.secondary_axes is not None else [])]
    return [
        line for ax in axes for line in ax.get_lines() if line.get_alpha() is None and np.asarray(line.get_xdata()).size
    ]


@pytest.mark.parametrize("plot_id", sorted(CURVE_CANVASES))
def test_every_curve_plot_draws_four_overlays_with_line_types_in_order(plot_id) -> None:
    factory, state = CURVE_CANVASES[plot_id]
    canvas = factory()
    _draw_main(canvas, state(("LF", "HF"), 80.0))
    main_colors = {line.get_label(): to_hex(line.get_color()) for line in _main_lines(canvas)}

    names = ("First", "Second", "Third", "Fourth")
    canvas.set_overlays(
        tuple(
            PlotOverlay(name, line_type, state(("HF",), 70.0 - index))
            for index, (name, line_type) in enumerate(zip(names, OVERLAY_LINE_TYPES, strict=True))
        )
    )

    curves = canvas.overlay_curves()
    assert [curve.entry for curve in curves if curve.label == curves[0].label and not curve.phase] == list(names)
    for curve in curves:
        assert curve.line_type == OVERLAY_LINE_TYPES[names.index(curve.entry)]
        assert curve.line.get_alpha() == OVERLAY_ALPHA
        assert (
            curve.line.get_linestyle() == Line2D([], [], linestyle=OVERLAY_LINESTYLES[curve.line_type]).get_linestyle()
        )
        if curve.label in main_colors:
            assert curve.matched and to_hex(curve.line.get_color()) == main_colors[curve.label]
    assert any(curve.matched for curve in curves)
    assert set(names) <= set(_figure_legend_texts(canvas))


@pytest.mark.parametrize("plot_id", sorted(set(CURVE_CANVASES) - {"spinorama"}))
def test_every_curve_plot_greys_and_labels_unmatched_overlay_channels(plot_id) -> None:
    factory, state = CURVE_CANVASES[plot_id]
    canvas = factory()
    _draw_main(canvas, state(("LF",), 80.0))

    canvas.set_overlays((PlotOverlay("Wide", "dashed", state(("TW",), 70.0)),))

    unmatched = [curve for curve in canvas.overlay_curves() if not curve.matched]
    assert unmatched and all(curve.key == "TW" for curve in unmatched)
    assert all(to_hex(curve.line.get_color()) == to_hex(OVERLAY_UNMATCHED_COLOR) for curve in unmatched)
    assert all(curve.label.endswith(" (Wide)") and curve.label.startswith("TW") for curve in unmatched)
    texts = _figure_legend_texts(canvas)
    assert "Wide" in texts and any(text.startswith("TW") and text.endswith("(Wide)") for text in texts)


@pytest.mark.parametrize("plot_id", sorted(set(CURVE_CANVASES) - {"spinorama"}))
def test_every_traces_menu_hides_a_series_for_main_and_every_overlay(plot_id) -> None:
    factory, state = CURVE_CANVASES[plot_id]
    canvas = factory()
    _draw_main(canvas, state(("LF", "HF"), 80.0))
    canvas.set_overlays(
        (PlotOverlay("A", "dashed", state(("HF",), 70.0)), PlotOverlay("B", "dotted", state(("LF", "HF"), 60.0)))
    )

    canvas._series_actions["HF"].setChecked(False)

    hidden = [curve for curve in canvas.overlay_curves() if curve.key == "HF"]
    assert {curve.entry for curve in hidden} == {"A", "B"}
    assert not any(curve.visible for curve in hidden)
    assert any(curve.visible for curve in canvas.overlay_curves() if curve.key == "LF")
    canvas._series_actions["HF"].setChecked(True)
    assert all(curve.visible for curve in hidden if not curve.phase)


def _right_click(canvas, *, press: bool) -> None:
    event = SimpleNamespace(inaxes=canvas.axes, button=MouseButton.RIGHT, xdata=1000.0, ydata=0.0, dblclick=False)
    (canvas._on_hold_button_press if press else canvas._on_hold_button_release)(event)


def _main_ydata(canvas) -> list[np.ndarray]:
    return [np.asarray(line.get_ydata(), dtype=float) for line in _main_lines(canvas)]


@pytest.mark.parametrize("plot_id", sorted(CURVE_CANVASES))
def test_right_click_hold_shows_overlay_1_as_main_and_hides_the_other_overlays(plot_id) -> None:
    factory, state = CURVE_CANVASES[plot_id]
    canvas = factory()
    titles: list[str] = []
    canvas.displayed_title_changed.connect(titles.append)
    _draw_main(canvas, state(("LF", "HF"), 80.0))
    main = _main_ydata(canvas)
    first, second = state(("HF",), 70.0), state(("LF",), 60.0)
    canvas.set_overlays((PlotOverlay("First", "dashed", first), PlotOverlay("Second", "dotted", second)))
    reference = factory()
    _draw_main(reference, first)
    assert "Overlay 1" in canvas.toolTip()

    _right_click(canvas, press=True)

    held = _main_ydata(canvas)
    assert len(held) == len(_main_ydata(reference))
    for actual, expected in zip(held, _main_ydata(reference), strict=True):
        np.testing.assert_allclose(actual, expected)
    assert canvas.overlay_curves() == ()
    assert "Second" not in _figure_legend_texts(canvas)
    assert canvas.axes.get_title() == f"{canvas.title} – First"
    assert titles == [f"{canvas.title} – First"]

    _right_click(canvas, press=False)

    for actual, expected in zip(_main_ydata(canvas), main, strict=True):
        np.testing.assert_allclose(actual, expected)
    assert {curve.entry for curve in canvas.overlay_curves()} == {"First", "Second"}
    assert canvas.axes.get_title() == canvas.title
    assert titles[-1] == canvas.title


def test_hold_keeps_main_updates_for_release_and_does_nothing_without_overlays() -> None:
    canvas = OnAxisResponseCanvas()
    canvas.update_plot(*_on_axis_state(("LF",), 80.0))
    _right_click(canvas, press=True)
    assert canvas.axes.get_title() == canvas.title
    assert canvas.toolTip() == ""

    canvas.set_overlays((PlotOverlay("Old", "dashed", _on_axis_state(("LF",), 70.0)),))
    _right_click(canvas, press=True)
    canvas.update_plot(*_on_axis_state(("LF",), 90.0))
    assert canvas.axes.get_title() == "On-Axis Frequency Response – Old"
    canvas._on_figure_leave(SimpleNamespace())

    assert canvas.axes.get_title() == canvas.title
    sum_line = next(line for line in _main_lines(canvas) if line.get_label() == "Sum")
    assert np.allclose(sum_line.get_ydata(), 90.0)
    assert [curve.entry for curve in canvas.overlay_curves()] == ["Old", "Old"]
