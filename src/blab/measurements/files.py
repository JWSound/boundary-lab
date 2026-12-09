"""Parse FRD/TXT measurement files and their file names."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePath

import numpy as np


class Plane(StrEnum):
    HORIZONTAL = "horizontal"
    VERTICAL = "vertical"


class MeasurementFileError(ValueError):
    """A measurement file or file name that cannot be used; the message is the reason."""


@dataclass(frozen=True, eq=False)
class MeasurementFile:
    """One usable measurement: a level and phase response at one angle of one plane."""

    name: str
    plane: Plane
    angle_deg: float
    freq_hz: np.ndarray
    spl_db: np.ndarray
    phase_deg: np.ndarray


@dataclass(frozen=True)
class RejectedFile:
    """A file that was not used, with the reason shown to the engineer."""

    name: str
    reason: str


_PLANE_TOKENS = {"hor": Plane.HORIZONTAL, "h": Plane.HORIZONTAL, "ver": Plane.VERTICAL, "v": Plane.VERTICAL}
_TOKEN = re.compile(r"[A-Za-z]+|[+-]?\d+(?:\.\d+)?")


def parse_file_name(name: str) -> tuple[Plane, float]:
    """Return the plane and angle a measurement file name describes."""
    tokens = _TOKEN.findall(PurePath(name).stem)
    planes = {_PLANE_TOKENS[t.lower()] for t in tokens if t.lower() in _PLANE_TOKENS}
    numbers = [t for t in tokens if not t.isalpha()]
    if not planes:
        raise MeasurementFileError("no plane token (hor, ver, h or v) in the file name")
    if len(planes) > 1:
        raise MeasurementFileError("both a horizontal and a vertical token in the file name")
    if not numbers:
        raise MeasurementFileError("no angle number in the file name")
    (plane,) = planes
    return plane, float(numbers[-1]) + 0.0


def parse_measurement_text(text: str, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return frequency (Hz), level (dB) and phase (degrees) rows sorted by frequency.

    Columns are whitespace separated; ``*`` and ``;`` comment lines and blank lines are
    skipped and columns after the phase are ignored.
    """
    fast = _parse_clean_rows(text)
    if fast is not None:
        return fast
    return _parse_rows_checked(text, name)


def _parse_clean_rows(text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Parse a well-formed file in C; None when a row needs :func:`_parse_rows_checked` to say what is wrong.

    REW exports hold ~65k rows, which the checked line-by-line parse takes tens of milliseconds for.
    """
    data_lines = [line for line in text.splitlines() if (stripped := line.lstrip()) and stripped[0] not in "*;"]
    if not data_lines:
        return None
    try:
        rows = np.loadtxt(data_lines, dtype=np.float64, comments=None, usecols=(0, 1, 2), ndmin=2)
    except ValueError:
        return None
    if rows.shape != (len(data_lines), 3) or not np.isfinite(rows).all():
        return None
    order = np.argsort(rows[:, 0], kind="stable")
    freq = rows[order, 0]
    if freq[0] <= 0.0 or (np.diff(freq) == 0.0).any():
        return None
    return freq, rows[order, 1], rows[order, 2]


def _parse_rows_checked(text: str, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows: dict[float, tuple[float, float]] = {}
    for number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped[0] in "*;":
            continue
        where = f"{name} line {number}"
        columns = stripped.split()
        if len(columns) < 3:
            raise MeasurementFileError(f"{where}: expected frequency, dB and phase columns in {stripped!r}")
        try:
            freq, spl, phase = (float(column) for column in columns[:3])
        except ValueError:
            raise MeasurementFileError(
                f"{where}: {stripped!r} is not numeric (use '.' as the decimal separator)"
            ) from None
        if not all(math.isfinite(value) for value in (freq, spl, phase)):
            raise MeasurementFileError(f"{where}: values must be finite")
        if freq <= 0.0:
            raise MeasurementFileError(f"{where}: frequency must be positive")
        if freq in rows:
            raise MeasurementFileError(f"{where}: duplicate frequency {freq:g} Hz")
        rows[freq] = (spl, phase)
    if not rows:
        raise MeasurementFileError(f"{name}: no data rows")
    freqs = np.array(sorted(rows), dtype=np.float64)
    values = np.array([rows[freq] for freq in freqs], dtype=np.float64)
    return freqs, values[:, 0].copy(), values[:, 1].copy()


def parse_measurement_files(sources: Iterable[tuple[str, bytes]]) -> tuple[MeasurementFile | RejectedFile, ...]:
    """Parse named file contents into one result per input, in input order: usable or rejected.

    Of several files with the same plane and angle, the first is used and the later ones are rejected.
    Files with the same name stay apart: match a result to its input by position, never by name.
    """
    results: list[MeasurementFile | RejectedFile] = []
    seen: dict[tuple[Plane, float], str] = {}
    for name, data in sources:
        try:
            plane, angle = parse_file_name(name)
            if (plane, angle) in seen:
                raise MeasurementFileError(
                    f"duplicate angle {angle:g}\u00b0 ({plane}), already in {seen[plane, angle]}"
                )
            freq, spl, phase = parse_measurement_text(_decode(data), name)
        except MeasurementFileError as error:
            results.append(RejectedFile(name, str(error)))
            continue
        seen[plane, angle] = name
        results.append(MeasurementFile(name, plane, angle, freq, spl, phase))
    return tuple(results)


def read_measurement_files(
    sources: Iterable[tuple[str, bytes]],
) -> tuple[tuple[MeasurementFile, ...], tuple[RejectedFile, ...]]:
    """Parse named file contents into usable measurements and rejected files, each in input order.

    See :func:`parse_measurement_files`, which keeps one result per input.
    """
    results = parse_measurement_files(sources)
    usable = tuple(result for result in results if isinstance(result, MeasurementFile))
    rejected = tuple(result for result in results if isinstance(result, RejectedFile))
    return usable, rejected


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")
