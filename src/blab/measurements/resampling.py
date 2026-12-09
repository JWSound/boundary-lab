"""Resample parsed measurement files onto common angle and frequency grids."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from blab.channel_synthesis import REFERENCE_PRESSURE_PA
from blab.measurements.files import MeasurementFile, Plane
from blab.phasor import standard_to_solver_phasor

#: Density of a Measurement's log frequency grid: twice the 1/48-octave resolution 1/24-octave smoothing needs.
POINTS_PER_OCTAVE = 96


class MeasurementSetError(ValueError):
    """The selected files cannot form a Measurement; the message is the reason."""


class NoteKind(StrEnum):
    MIRRORED = "mirrored"
    EXTRAPOLATED = "extrapolated"
    SUBSTITUTED = "substituted"


@dataclass(frozen=True)
class PlaneNote:
    """How a plane was completed; ``str()`` gives the text for the preview and tooltip."""

    kind: NoteKind
    plane: Plane
    range_deg: tuple[float, float] | None = None
    source: Plane | None = None

    def __str__(self) -> str:
        if self.kind is NoteKind.SUBSTITUTED:
            return f"{self.plane} substituted by {self.source}"
        span = _format_range(self.range_deg)
        if self.kind is NoteKind.MIRRORED:
            return f"{self.plane} mirrored from {span}"
        return f"{self.plane} extrapolated beyond {span}"


@dataclass(frozen=True, eq=False)
class ChannelPlanes:
    """One channel's complex pressure (Pa, solver phasors) per plane, shaped (frequency, angle)."""

    name: str
    horizontal: np.ndarray
    vertical: np.ndarray
    notes: tuple[PlaneNote, ...]
    bulk_delay_s: float = 0.0

    @property
    def substitutions(self) -> tuple[PlaneNote, ...]:
        """Notes for planes taken from the other plane, as listed in the entry tooltip."""
        return tuple(note for note in self.notes if note.kind is NoteKind.SUBSTITUTED)


@dataclass(frozen=True, eq=False)
class MeasurementSet:
    """Every usable channel resampled onto one frequency grid and one angle grid for both planes."""

    freq_hz: np.ndarray
    angle_deg: np.ndarray
    channels: tuple[ChannelPlanes, ...]

    @property
    def channel_names(self) -> tuple[str, ...]:
        return tuple(channel.name for channel in self.channels)

    def pressure(self, plane: Plane) -> np.ndarray:
        """Return one plane for every channel, shaped (frequency, channel, angle) like a solve's channel basis."""
        return np.stack([getattr(channel, plane.value) for channel in self.channels], axis=1)


@dataclass(frozen=True, eq=False)
class ChannelPreview:
    """What one channel's files give, before any other channel is considered."""

    name: str
    angles_deg: Mapping[Plane, tuple[float, ...]]
    notes: tuple[PlaneNote, ...]
    problem: str | None


def preview_channel(name: str, files: Sequence[MeasurementFile]) -> ChannelPreview:
    """List the measured angles per plane and how the planes will be completed."""
    channel = _Channel.of(name, tuple(files))
    angles = {plane: tuple(sorted(f.angle_deg for f in files if f.plane is plane)) for plane in Plane}
    return ChannelPreview(name, angles, channel.notes, channel.problem)


def resample_channels(files_by_channel: Mapping[str, Sequence[MeasurementFile]]) -> MeasurementSet:
    """Resample every channel that has files; channels keep the mapping's order.

    Raises :class:`MeasurementSetError` when no channel has a file, an imported plane
    lacks 0°, an angle lies outside ±180°, or the files share no frequency range.
    """
    usable = {name: tuple(files) for name, files in files_by_channel.items() if files}
    if not usable:
        raise MeasurementSetError("No channel has a usable measurement file.")
    channels = [_Channel.of(name, files) for name, files in usable.items()]
    for channel in channels:
        if channel.problem is not None:
            raise MeasurementSetError(channel.problem)
    shared = _shared_range(usable)
    freq_hz = _frequency_grid(channels[0].reference, shared)
    angle_deg = _angle_grid(channels)
    return MeasurementSet(
        freq_hz,
        angle_deg,
        tuple(channel.resample(freq_hz, angle_deg, channel.estimate_bulk_delay_s(shared)) for channel in channels),
    )


@dataclass(frozen=True)
class _FrequencyRange:
    """The frequencies every file covers, both ends included; empty when ``low > high``."""

    low: float
    high: float

    def contains(self, freq_hz: np.ndarray) -> np.ndarray:
        return (freq_hz >= self.low) & (freq_hz <= self.high)

    @property
    def upper_half(self) -> _FrequencyRange:
        """The upper half on a log scale."""
        return _FrequencyRange(math.sqrt(self.low * self.high), self.high)


@dataclass(frozen=True)
class _MeasuredPlane:
    """One plane's files sorted by angle, one-sided sets mirrored."""

    plane: Plane
    files: tuple[MeasurementFile, ...]
    angles_deg: np.ndarray
    notes: tuple[PlaneNote, ...]

    def resample(self, freq_hz: np.ndarray, angle_deg: np.ndarray, bulk_delay_s: float) -> np.ndarray:
        """Interpolate dB and the phase residual after ``bulk_delay_s``; the delay is added back analytically."""
        spl_db = np.stack([np.interp(freq_hz, file.freq_hz, file.spl_db) for file in self.files], axis=1)
        residual_rad = np.stack(
            [np.interp(freq_hz, file.freq_hz, _residual_phase_rad(file, bulk_delay_s)) for file in self.files], axis=1
        )
        phase_rad = residual_rad - _delay_phase_rad(freq_hz, bulk_delay_s)[:, np.newaxis]
        return _interpolate_angles(self.angles_deg, spl_db, phase_rad, angle_deg)


def _delay_phase_rad(freq_hz: np.ndarray, delay_s: float) -> np.ndarray:
    """The phase lag of a pure delay, 2π·f·τ."""
    return 2.0 * math.pi * delay_s * freq_hz


def _residual_phase_rad(file: MeasurementFile, bulk_delay_s: float) -> np.ndarray:
    """The file's phase with ``bulk_delay_s`` removed, unwrapped on its own frequency points."""
    return np.unwrap(np.deg2rad(file.phase_deg) + _delay_phase_rad(file.freq_hz, bulk_delay_s))


_BULK_DELAY_FITS = 8
_BULK_DELAY_SETTLED_S = 1e-9


@dataclass(frozen=True)
class _Channel:
    name: str
    planes: Mapping[Plane, _MeasuredPlane]
    notes: tuple[PlaneNote, ...]
    problem: str | None

    @classmethod
    def of(cls, name: str, files: tuple[MeasurementFile, ...]) -> _Channel:
        planes: dict[Plane, _MeasuredPlane] = {}
        problem = None
        for plane in Plane:
            measured = sorted((file for file in files if file.plane is plane), key=lambda file: file.angle_deg)
            if not measured:
                continue
            outside = [file for file in measured if abs(file.angle_deg) > 180.0]
            if outside:
                problem = problem or (
                    f"Channel '{name}': {outside[0].name} has angle {outside[0].angle_deg:g}°, outside −180…+180°."
                )
            elif any(file.angle_deg == 0.0 for file in measured):
                planes[plane] = _measured_plane(measured, plane)
            else:
                problem = problem or f"Channel '{name}': the {plane} plane has no 0° file."
        notes = [note for measured in planes.values() for note in measured.notes]
        if problem is None and len(planes) == 1:
            ((source, _),) = planes.items()
            missing = Plane.VERTICAL if source is Plane.HORIZONTAL else Plane.HORIZONTAL
            notes.append(PlaneNote(NoteKind.SUBSTITUTED, missing, source=source))
        return cls(name, planes, tuple(notes), problem)

    @property
    def reference(self) -> MeasurementFile:
        """The 0° file of the horizontal plane if present, else of the vertical plane."""
        measured = self.planes.get(Plane.HORIZONTAL, self.planes.get(Plane.VERTICAL))
        return next(file for file in measured.files if file.angle_deg == 0.0)

    def estimate_bulk_delay_s(self, shared: _FrequencyRange) -> float:
        """Estimate the delay common to every file from the reference file's phase.

        The negative slope of the unwrapped phase against angular frequency, fitted by least squares over the
        upper half of ``shared`` on a log scale. Where the source is too sparse to unwrap the raw phase, the fit
        falls short, so it is repeated on the residual phase after the estimate so far until it settles. It only
        has to be close: it is removed and added back.
        """
        file = self.reference
        upper = shared.upper_half.contains(file.freq_hz)
        if np.count_nonzero(upper) < 2:
            upper = shared.contains(file.freq_hz)
        if np.count_nonzero(upper) < 2:
            return 0.0
        omega = 2.0 * math.pi * file.freq_hz[upper]
        delay_s = 0.0
        for _ in range(_BULK_DELAY_FITS):
            slope, _intercept = np.polyfit(omega, _residual_phase_rad(file, delay_s)[upper], 1)
            delay_s -= float(slope)
            if abs(slope) < _BULK_DELAY_SETTLED_S:
                break
        return delay_s

    def resample(self, freq_hz: np.ndarray, angle_deg: np.ndarray, bulk_delay_s: float) -> ChannelPlanes:
        values = {plane: measured.resample(freq_hz, angle_deg, bulk_delay_s) for plane, measured in self.planes.items()}
        horizontal = values.get(Plane.HORIZONTAL, values.get(Plane.VERTICAL))
        vertical = values.get(Plane.VERTICAL, horizontal)
        return ChannelPlanes(self.name, horizontal, vertical, self.notes, bulk_delay_s)


def _measured_plane(measured: list[MeasurementFile], plane: Plane) -> _MeasuredPlane:
    pairs = [(file.angle_deg, file) for file in measured]
    notes: list[PlaneNote] = []
    low, high = pairs[0][0], pairs[-1][0]
    if len(pairs) > 1 and (low >= 0.0 or high <= 0.0):
        notes.append(PlaneNote(NoteKind.MIRRORED, plane, (low, high)))
        pairs = sorted([*pairs, *((-angle, file) for angle, file in pairs if angle != 0.0)], key=lambda pair: pair[0])
    angles = np.array([angle for angle, _ in pairs], dtype=np.float64)
    if angles[0] > -180.0 or angles[-1] < 180.0:
        notes.append(PlaneNote(NoteKind.EXTRAPOLATED, plane, (float(angles[0]), float(angles[-1]))))
    return _MeasuredPlane(plane, tuple(file for _, file in pairs), angles, tuple(notes))


def _shared_range(usable: Mapping[str, tuple[MeasurementFile, ...]]) -> _FrequencyRange:
    """Return the range every file covers (empty when they share none)."""
    files = [file for files in usable.values() for file in files]
    return _FrequencyRange(
        max(float(file.freq_hz[0]) for file in files), min(float(file.freq_hz[-1]) for file in files)
    )


def _frequency_grid(reference: MeasurementFile, shared: _FrequencyRange) -> np.ndarray:
    """Return the reference file's points inside ``shared``, thinned to :data:`POINTS_PER_OCTAVE` where denser.

    Never denser than the source: where the reference's spacing is coarser than the log grid, its own points are
    kept, so a sparse source is never interpolated onto in-between points. Each run of denser spacing is replaced
    by a log grid between the run's ends; a dense run at either end of ``shared`` reaches that end.
    """
    own = reference.freq_hz[shared.contains(reference.freq_hz)].astype(np.float64)
    if own.size == 0:
        raise MeasurementSetError("The measurement files share no common frequency range.")
    log_step = 2.0 ** (1.0 / POINTS_PER_OCTAVE) - 1.0
    denser = np.diff(own) < own[:-1] * log_step * (1.0 - 1e-9)
    pieces: list[np.ndarray] = []
    start = 0
    while start < denser.size:
        stop = start + 1
        while stop < denser.size and denser[stop] == denser[start]:
            stop += 1
        if denser[start]:
            low = shared.low if start == 0 else own[start]
            high = shared.high if stop == denser.size else own[stop]
            run = _log_grid(low, high)
        else:
            run = own[start : stop + 1]
        pieces.append(run[1:] if pieces else run)
        start = stop
    return np.concatenate(pieces) if pieces else own


def _log_grid(low: float, high: float) -> np.ndarray:
    """:data:`POINTS_PER_OCTAVE` from ``low`` to ``high``, both included."""
    count = math.ceil(POINTS_PER_OCTAVE * math.log2(high / low) - 1e-9) + 1
    grid = np.geomspace(low, high, max(count, 2))
    grid[0], grid[-1] = low, high
    return grid


_MAX_GRID_STEP_DEG = 10.0
_MIN_GRID_STEP_DEG = 1.0


def _angle_grid(channels: Iterable[_Channel]) -> np.ndarray:
    """Return -180...+180° inclusive, as fine as the finest measured spacing, holding every measured angle."""
    measured = [plane.angles_deg for channel in channels for plane in channel.planes.values()]
    spacings = [np.diff(angles) for angles in measured if angles.size > 1]
    finest = min((float(np.min(spacing)) for spacing in spacings), default=_MAX_GRID_STEP_DEG)
    step = min(max(finest, _MIN_GRID_STEP_DEG), _MAX_GRID_STEP_DEG)
    regular = np.linspace(-180.0, 180.0, math.ceil(360.0 / step) + 1)
    grid = np.union1d(regular, np.concatenate(measured))
    return grid[np.concatenate(([True], np.diff(grid) > 1e-9))]


def _interpolate_angles(
    angles: np.ndarray, spl_db: np.ndarray, phase_rad: np.ndarray, targets: np.ndarray
) -> np.ndarray:
    """Interpolate dB and the shorter phase arc linearly between neighbours; hold edge values outside."""
    if angles.size == 1:
        lower = upper = np.zeros(targets.shape, dtype=np.intp)
        weight = np.zeros(targets.shape)
    else:
        upper = np.clip(np.searchsorted(angles, targets), 1, angles.size - 1)
        lower = upper - 1
        weight = np.clip((targets - angles[lower]) / (angles[upper] - angles[lower]), 0.0, 1.0)
    db = spl_db[:, lower] + weight * (spl_db[:, upper] - spl_db[:, lower])
    step = _wrap(phase_rad[:, upper] - phase_rad[:, lower])
    phase = phase_rad[:, lower] + weight * step
    return standard_to_solver_phasor(REFERENCE_PRESSURE_PA * 10.0 ** (db / 20.0) * np.exp(1j * phase))


def _wrap(phase_rad: np.ndarray) -> np.ndarray:
    return (phase_rad + math.pi) % (2.0 * math.pi) - math.pi


def format_angle(angle: float) -> str:
    """A signed angle without unit: ``+30``, ``0``, ``−7.5`` (a true minus sign)."""
    if angle > 0.0:
        return f"+{angle:g}"
    if angle < 0.0:
        return f"−{-angle:g}"
    return "0"


def format_angles(angles_deg: Sequence[float]) -> str:
    """Every angle in the given order, e.g. ``−30°, 0°, +30°``; ``none`` without any."""
    return ", ".join(f"{format_angle(angle)}°" for angle in angles_deg) or "none"


def _format_range(range_deg: tuple[float, float] | None) -> str:
    low, high = range_deg or (0.0, 0.0)
    if low == high:
        return f"{format_angle(low)}°"
    return f"{format_angle(low)}…{format_angle(high)}°"
