"""Linear interpolation of many rows at one abscissa."""

from __future__ import annotations

import numpy as np


def interp_rows(x: float, xp: np.ndarray, fp: np.ndarray) -> np.ndarray:
    """``np.interp(x, xp, row)`` for every row of ``fp`` at once: the bracketing samples are shared.

    A Measurement has tens of thousands of frequency rows: one ``np.interp`` call per row took seconds per angle.
    The result is bit-identical to the per-row calls.
    """

    xp = np.asarray(xp, dtype=float)
    fp = np.asarray(fp, dtype=float)
    if xp.size < 2 or np.isnan(x):
        return np.asarray([np.interp(x, xp, row) for row in fp], dtype=float)
    if x <= xp[0]:
        return fp[:, 0].copy()
    if x >= xp[-1]:
        return fp[:, -1].copy()
    j = int(np.searchsorted(xp, x, side="right")) - 1
    if xp[j] == x:
        return fp[:, j].copy()
    with np.errstate(invalid="ignore"):
        slope = (fp[:, j + 1] - fp[:, j]) / (xp[j + 1] - xp[j])
        result = slope * (x - xp[j]) + fp[:, j]
    nan_rows = np.flatnonzero(np.isnan(result))
    for row in nan_rows:
        result[row] = np.interp(x, xp, fp[row])
    return result
