"""Export rendered plot figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def export_plot_png(
    figure: Any,
    output_path: str | Path,
    *,
    dpi: int | float,
    overwrite: bool = True,
) -> Path:
    path = Path(output_path)

    if path.suffix == "":
        path = path.with_suffix(".png")

    if overwrite:
        figure.savefig(path, dpi=dpi)
        return path

    stream = path.open("xb")
    try:
        with stream:
            figure.savefig(stream, dpi=dpi, format=path.suffix[1:])
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path
