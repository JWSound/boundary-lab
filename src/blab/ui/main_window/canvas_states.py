"""Projection -> canvas plot state: the arguments each canvas draws, shared by Main, Overlays and the hold."""

from __future__ import annotations

from blab.ui.plots import IsobarCanvas
from blab.ui.result_projection import IsobarProjection


def selected_isobar_channels(canvas: IsobarCanvas, isobar: IsobarProjection | None) -> IsobarProjection | None:
    """``isobar`` summed over the channels ticked in ``canvas``'s Traces menu (as is without a channel basis)."""
    basis = None if isobar is None else isobar.channel_basis
    if basis is None:
        return isobar
    return isobar.select_channels(frozenset(name for name in basis.names if canvas.is_series_visible(name)))
