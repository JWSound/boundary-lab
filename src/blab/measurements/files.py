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


def read_measurement_files(
    sources: Iterable[tuple[str, bytes]],
) -> tuple[tuple[MeasurementFile, ...], tuple[RejectedFile, ...]]:
    """Parse named file contents into usable measurements and rejected files.

    Files keep their input order. Of several files with the same plane and angle, the
    first is used and the later ones are rejected.
    """
    files: list[MeasurementFile] = []
    rejected: list[RejectedFile] = []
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
            rejected.append(RejectedFile(name, str(error)))
            continue
        seen[plane, angle] = name
        files.append(MeasurementFile(name, plane, angle, freq, spl, phase))
    return tuple(files), tuple(rejected)


def _decode(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")
