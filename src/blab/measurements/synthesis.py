"""Turn imported measurement files into a live dataset with one excitation per channel (ADR 0008).

The resampled complex response per channel and plane takes the place of a solve's channel basis, so the
existing channel synthesis applies the channel settings. A :class:`MeasurementDataset` differs from a solve in
three ways: voltage is never applied, there is no distance correction, and its flat-target switch and reference
angle are its own (copied from the source) rather than the project preferences. Flat-target normalization feeds
only the spinorama and Isobar plots; :func:`measurement_projection` gives the datasets for that.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import numpy as np

from blab.config import ChannelConfig
from blab.live import LiveSolveDataset
from blab.measurements.files import Plane, read_measurement_files
from blab.measurements.model import FlatTarget, MeasurementFileRef, MeasurementRecord
from blab.measurements.resampling import MeasurementSet, PlaneNote, resample_channels
from blab.solvers.base import FrequencyResult


@dataclass
class MeasurementDataset(LiveSolveDataset):
    """A live dataset synthesized from measured data; ``channel_notes`` lists how each channel's planes were completed.

    ``channel_bulk_delay_s`` holds each channel's bulk delay (seconds), which group delay removes before unwrapping.

    Its flat-target switch and reference angle are fixed at construction: channel synthesis updates only the
    channel settings (see :meth:`set_channel_synthesis`).
    """

    channel_notes: Mapping[str, tuple[PlaneNote, ...]] = field(default_factory=dict)
    channel_bulk_delay_s: Mapping[str, float] = field(default_factory=dict)

    def bulk_delay_s(self, channel_name: str) -> float:
        return float(self.channel_bulk_delay_s.get(channel_name, 0.0))

    def copied(self, *, flat_target_enabled: bool | None = None) -> MeasurementDataset:
        """An independent copy (own results mapping), optionally with another flat-target switch."""

        enabled = self.flat_target_normalization_enabled if flat_target_enabled is None else bool(flat_target_enabled)
        return dataclasses.replace(self, results=dict(self.results), flat_target_normalization_enabled=enabled)

    def set_channel_synthesis(
        self,
        channels: tuple[ChannelConfig, ...],
        *,
        flat_target_reference_angle_deg: float | None = None,
        flat_target_enabled: bool | None = None,
    ) -> None:
        """Update the channel settings only: the flat target is the Measurement's own.

        The shared solve projection passes a reference angle; a Measurement projection passes its own. A
        flat-target value that differs from the dataset's raises ``ValueError`` instead of being ignored.
        """
        if (
            flat_target_enabled is not None and bool(flat_target_enabled) != self.flat_target_normalization_enabled
        ) or (
            flat_target_reference_angle_deg is not None
            and float(flat_target_reference_angle_deg) != self.flat_target_reference_angle_deg
        ):
            raise ValueError("A Measurement keeps its own flat target; change it on the Measurement itself.")
        self.channel_configs = tuple(channels)


def synthesize_channels(
    dataset: LiveSolveDataset,
    channels: tuple[ChannelConfig, ...],
    *,
    reference_angle_deg: float,
    flat_target_enabled: bool | None = None,
) -> None:
    """Apply ``channels`` to ``dataset``.

    A solve takes ``reference_angle_deg`` and the project's ``flat_target_enabled`` (None: keep its own); a
    Measurement keeps its own flat target and reference angle.
    """

    if isinstance(dataset, MeasurementDataset):
        dataset.set_channel_synthesis(channels)
    else:
        dataset.set_channel_synthesis(
            channels,
            flat_target_reference_angle_deg=reference_angle_deg,
            flat_target_enabled=flat_target_enabled,
        )


def measurement_dataset(
    measured: MeasurementSet,
    channel_configs: tuple[ChannelConfig, ...],
    *,
    flat_target: FlatTarget,
) -> MeasurementDataset:
    """A dataset whose per-frequency results hold each measured channel as one excitation."""

    horizontal = measured.pressure(Plane.HORIZONTAL).astype(np.complex64)
    vertical = measured.pressure(Plane.VERTICAL).astype(np.complex64)
    names = np.asarray(measured.channel_names)
    angles = np.asarray(measured.angle_deg, dtype=np.float64)
    dataset = MeasurementDataset(
        angles,
        radiator_names=np.asarray([], dtype=str),
        channel_configs=tuple(channel_configs),
        flat_target_normalization_enabled=flat_target.enabled,
        flat_target_reference_angle_deg=flat_target.reference_angle_deg,
        polar_observation_distance_m=0.0,
        voltage_channel_names=frozenset(),
        channel_notes={channel.name: channel.notes for channel in measured.channels},
        channel_bulk_delay_s={channel.name: channel.bulk_delay_s for channel in measured.channels},
    )
    zeros = np.zeros(angles.size, dtype=np.float32)
    for index, freq in enumerate(measured.freq_hz):
        dataset.add(
            FrequencyResult(
                float(freq),
                zeros,
                zeros,
                np.zeros((0, 2)),
                channel_names=names,
                horizontal_pressure=horizontal[index],
                vertical_pressure=vertical[index],
            )
        )
    return dataset


def build_measurement_dataset(
    source: MeasurementRecord,
    channel_configs: tuple[ChannelConfig, ...],
    read: Callable[[MeasurementFileRef], bytes],
) -> MeasurementDataset:
    """Parse, resample and synthesize a Measurement's stored files; ``read`` returns a file's bytes."""

    files_by_channel = {
        channel.name: read_measurement_files((ref.name, read(ref)) for ref in channel.files)[0]
        for channel in source.channels
    }
    return measurement_dataset(
        resample_channels(files_by_channel),
        channel_configs,
        flat_target=source.flat_target,
    )


@dataclass(frozen=True)
class MeasurementProjection:
    """What to project for a Measurement, and with which horizontal reference angle.

    ``directivity`` feeds the spinorama and both Isobars with the Measurement's own flat target. ``raw`` feeds
    the on-axis response and group delay and is never flat-target normalized; it is None when the flat target
    is off, because ``directivity`` already is raw then.
    """

    reference_angle_deg: float
    directivity: MeasurementDataset
    raw: MeasurementDataset | None


def measurement_projection(dataset: MeasurementDataset, channels: tuple[ChannelConfig, ...]) -> MeasurementProjection:
    """Apply ``channels`` and give independent datasets for each projection, at the Measurement's own angle."""

    dataset.set_channel_synthesis(channels)
    raw = dataset.copied(flat_target_enabled=False) if dataset.flat_target_normalization_enabled else None
    return MeasurementProjection(dataset.flat_target_reference_angle_deg, dataset.copied(), raw)
