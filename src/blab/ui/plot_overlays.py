"""Overlays: other Snapshot-list entries drawn faded over Main on the curve plots (ADR 0007).

Each Overlay keeps its own line type (from :data:`blab.snapshots.OVERLAY_LINE_TYPES`, by list order)
and its own frequency axis. A curve takes the color of Main's curve with the same label; a curve
Main does not have is grey and labelled ``"<channel> (<entry>)"``. Visibility is keyed by the
Traces-menu label, so hiding a series hides it for Main and every Overlay.

:class:`OverlayDrawingMixin` is mixed into the curve canvases. A canvas states how one of its
plot states splits into curves (``_overlay_series``) and calls ``_redraw_overlays``,
``_apply_overlay_visibility``, ``_legend_with_overlays`` and ``_visible_overlay_values`` from its
own drawing code. :meth:`OverlayDrawingMixin.overlay_curves` is the query a Marker readout uses.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from matplotlib.lines import Line2D

#: Opacity of every Overlay curve.
OVERLAY_ALPHA = 0.5
#: Color of an Overlay curve that has no same-named curve in Main.
OVERLAY_UNMATCHED_COLOR = "#8c8c8c"
#: Matplotlib line styles for the Overlay line types, in Overlay order.
OVERLAY_LINESTYLES: dict[str, Any] = {
    "dashed": "--",
    "dotted": ":",
    "dash-dot": "-.",
    "long-dash": (0, (10, 4)),
}


@dataclass(frozen=True)
class PlotOverlay:
    """One Overlay for one canvas: entry name, line type and the canvas plot state (``update_plot`` args)."""

    name: str
    line_type: str
    state: Any


@dataclass(frozen=True)
class OverlaySeries:
    """One curve of an Overlay state, as the canvas splits it.

    ``key`` is the Traces-menu label that hides it, ``label`` the curve's own label (Main's label for
    the same curve), ``main_line`` Main's curve with that label or ``None``, ``phase`` marks curves
    shown only with the canvas's phase toggle.
    """

    key: str
    label: str
    freq_hz: np.ndarray
    values: np.ndarray
    axes: Any
    linewidth: float
    main_line: Any | None = None
    phase: bool = False
    in_legend: bool = True


@dataclass(frozen=True, eq=False)
class OverlayCurve:
    """A drawn Overlay curve (for legends and a Marker readout)."""

    entry: str
    line_type: str
    key: str
    label: str
    matched: bool
    freq_hz: np.ndarray
    values: np.ndarray
    line: Line2D
    phase: bool = False
    in_legend: bool = True

    @property
    def visible(self) -> bool:
        return bool(self.line.get_visible())

    def value_at(self, freq_hz: float) -> float | None:
        """The curve's value at a frequency, or ``None`` outside its own range (a readout shows "–")."""
        freqs = np.asarray(self.freq_hz, dtype=float)
        values = np.asarray(self.values, dtype=float)
        finite = np.isfinite(freqs) & np.isfinite(values)
        if not np.any(finite):
            return None
        freqs, values = freqs[finite], values[finite]
        order = np.argsort(freqs)
        freqs, values = freqs[order], values[order]
        if freq_hz < freqs[0] or freq_hz > freqs[-1]:
            return None
        return float(np.interp(freq_hz, freqs, values))


def overlay_legend_sample(line_type: str) -> Line2D:
    """The black legend sample line for an Overlay's line type."""
    return Line2D([], [], color="black", linestyle=OVERLAY_LINESTYLES[line_type], linewidth=1.3)


HOLD_TOOLTIP = "Hold the right mouse button over the plot to show Overlay 1 in place of Main."


class OverlayDrawingMixin:
    """Overlay state and artists of a curve canvas (see the module docstring)."""

    _overlays: tuple[PlotOverlay, ...] = ()
    _overlay_sources: tuple[PlotOverlay, ...] = ()
    _overlay_curves: tuple[OverlayCurve, ...] = ()

    @property
    def overlays(self) -> tuple[PlotOverlay, ...]:
        return self._overlays

    def overlay_curves(self) -> tuple[OverlayCurve, ...]:
        """Every drawn Overlay curve, in Overlay then series order; check ``visible`` for hidden ones."""
        return self._overlay_curves

    def set_overlays(self, overlays: Sequence[PlotOverlay]) -> None:
        """Replace the Overlays and redraw; they stay until replaced (also across Main updates)."""
        overlays = tuple(overlays)
        if _same_overlays(overlays, self._overlay_sources):
            return
        self._overlay_sources = overlays
        self._overlays = tuple(
            replace(overlay, state=self._normalized_overlay_state(overlay.state)) for overlay in overlays
        )
        self.setToolTip(HOLD_TOOLTIP if overlays else "")
        if self._hold_active:
            self._end_hold()
            return
        state = self._plot_state
        if state is None:
            if self._empty_plot_pending:
                return
            self._draw_empty()
        else:
            self._apply_plot_state(self._current_plot_state())

    def _hold_target(self) -> tuple[str, Any] | None:
        """Overlay 1 is what a right-click hold shows in place of Main."""
        if not self._overlays:
            return None
        first = self._overlays[0]
        return first.name, first.state

    def _drawn_overlays(self) -> tuple[PlotOverlay, ...]:
        """The Overlays drawn now: none while a hold draws Overlay 1 as Main."""
        return () if self._is_holding() else self._overlays

    # -- hooks for the canvas ---------------------------------------------------

    def _overlay_series(self, state: Any) -> list[OverlaySeries]:
        """Split one plot state into curves, resolving Main's curve of the same label."""
        raise NotImplementedError

    def _normalized_overlay_state(self, state: Any) -> Any:
        """An own copy of a plot state in the canvas's normalized form (``update_plot`` arguments)."""
        return self._normalized_plot_state(*state)

    def _overlay_series_shown(self, curve: OverlayCurve) -> bool:
        """Whether a curve may show besides its series visibility (e.g. phase toggled on)."""
        return True

    # -- helpers the canvas calls -------------------------------------------------

    def _redraw_overlays(self) -> None:
        """Recreate the Overlay artists for the current Overlays and Main's curves."""
        for curve in self._overlay_curves:
            _remove_artist(curve.line)
        curves: list[OverlayCurve] = []
        for overlay in self._drawn_overlays():
            linestyle = OVERLAY_LINESTYLES[overlay.line_type]
            for series in self._overlay_series(overlay.state):
                matched = series.main_line is not None
                if matched:
                    color = series.main_line.get_color()
                    linewidth = series.main_line.get_linewidth()
                    label = series.label
                else:
                    color = OVERLAY_UNMATCHED_COLOR
                    linewidth = series.linewidth
                    label = f"{series.label} ({overlay.name})"
                (line,) = series.axes.plot(
                    series.freq_hz,
                    series.values,
                    color=color,
                    linewidth=linewidth,
                    linestyle=linestyle,
                    alpha=OVERLAY_ALPHA,
                    label=label,
                )
                curves.append(
                    OverlayCurve(
                        entry=overlay.name,
                        line_type=overlay.line_type,
                        key=series.key,
                        label=label,
                        matched=matched,
                        freq_hz=np.asarray(series.freq_hz),
                        values=np.asarray(series.values),
                        line=line,
                        phase=series.phase,
                        in_legend=series.in_legend,
                    )
                )
        self._overlay_curves = tuple(curves)
        self._apply_overlay_visibility()

    def _apply_overlay_visibility(self) -> bool:
        """Show each Overlay curve as its series' visibility says; returns whether a phase curve shows."""
        phase_visible = False
        for curve in self._overlay_curves:
            visible = self.is_series_visible(curve.key) and self._overlay_series_shown(curve)
            curve.line.set_visible(visible)
            phase_visible = phase_visible or (visible and curve.phase)
        return phase_visible

    def _legend_with_overlays(self, lines: Sequence[Any]) -> tuple[list[Any], list[str]]:
        """Main's legend lines plus one black sample per Overlay and the visible unmatched curves."""
        handles = list(lines)
        labels = [line.get_label() for line in lines]
        for overlay in self._drawn_overlays():
            handles.append(overlay_legend_sample(overlay.line_type))
            labels.append(overlay.name)
        for curve in self._overlay_curves:
            if not curve.matched and curve.in_legend and curve.visible and not curve.phase:
                handles.append(curve.line)
                labels.append(curve.label)
        return handles, labels

    def _visible_overlay_values(self, axes: Any) -> list[np.ndarray]:
        """Finite values of the visible Overlay curves on ``axes`` (Overlays extend the autoscale)."""
        rows = []
        for curve in self._overlay_curves:
            if curve.line.axes is not axes or not curve.visible:
                continue
            values = np.asarray(curve.values, dtype=float)
            finite = values[np.isfinite(values)]
            if finite.size:
                rows.append(finite)
        return rows


def _same_overlays(left: tuple[PlotOverlay, ...], right: tuple[PlotOverlay, ...]) -> bool:
    return len(left) == len(right) and all(
        a.name == b.name and a.line_type == b.line_type and a.state is b.state for a, b in zip(left, right, strict=True)
    )


def _remove_artist(artist: Any) -> None:
    try:
        artist.remove()
    except (ValueError, NotImplementedError, AttributeError):
        # Already gone with a cleared axes.
        pass


__all__ = [
    "OVERLAY_ALPHA",
    "OVERLAY_LINESTYLES",
    "OVERLAY_UNMATCHED_COLOR",
    "OverlayCurve",
    "OverlayDrawingMixin",
    "OverlaySeries",
    "PlotOverlay",
    "overlay_legend_sample",
]
