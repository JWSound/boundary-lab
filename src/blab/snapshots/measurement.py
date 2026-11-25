"""Measurement entries: create them from a source entry and files, and rebuild their derived results."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from blab.config import ChannelConfig
from blab.measurements.files import MeasurementFile, parse_measurement_files
from blab.measurements.model import (
    ChannelSetting,
    MeasurementChannel,
    MeasurementFileRef,
    MeasurementRecord,
    neutralized,
    with_settings_from,
)
from blab.measurements.resampling import MeasurementSetError
from blab.measurements.synthesis import MeasurementDataset, build_measurement_dataset
from blab.snapshots.model import SnapshotContent, SnapshotEntry
from blab.snapshots.store import SnapshotStore

#: A file to import (a path) or one a Measurement already keeps in the store (for Edit…).
MeasurementFileInput = str | Path | MeasurementFileRef


def source_flat_target(source: SnapshotEntry, *, reference_angle_deg: float) -> tuple[bool, float]:
    """The flat-target switch and reference angle a new Measurement copies from ``source``.

    A Measurement source passes on its own values. For a solve the switch is its dataset's and the angle is
    the project's horizontal normalization angle (``reference_angle_deg``), which every projection applies.
    """

    if source.content.measurement is not None:
        measured = source.content.measurement
        return measured.flat_target_enabled, measured.flat_target_reference_angle_deg
    dataset = source.content.results.get("live_dataset")
    return bool(getattr(dataset, "flat_target_normalization_enabled", True)), float(reference_angle_deg)


def source_channel_configs(source: SnapshotEntry) -> tuple[ChannelConfig, ...]:
    """An entry's channel settings plus default settings for any other channel its results have."""

    channels = list(source.content.channel_configs)
    names = {channel.name for channel in channels}
    live = source.content.results.get("live_dataset")
    for result in () if live is None else live.ordered_results():
        for name in () if result.channel_names is None else (str(value) for value in result.channel_names):
            if name not in names:
                channels.append(ChannelConfig(name=name))
                names.add(name)
    return tuple(channels)


def measurement_file_name(item: MeasurementFileInput) -> str:
    return item.name if isinstance(item, MeasurementFileRef) else Path(item).name


def measurement_file_bytes(item: MeasurementFileInput, store: SnapshotStore) -> bytes:
    """A file's content: from disk for a path, from ``store`` for a file a Measurement already keeps."""

    if isinstance(item, MeasurementFileRef):
        return store.object_path(item.sha256).read_bytes()
    return Path(item).read_bytes()


def create_measurement(
    source: SnapshotEntry,
    channels: Sequence[str],
    files: Mapping[str, Sequence[MeasurementFileInput]],
    store: SnapshotStore,
    *,
    applied: Mapping[str, Collection[ChannelSetting]],
    flat_target_enabled: bool,
    flat_target_reference_angle_deg: float,
) -> SnapshotContent:
    """Measurement content from ``source``'s settings for the selected ``channels`` and their files.

    Channels keep the source's order (``source_channel_configs``); a channel not selected is left out completely. Each channel's settings
    not in ``applied[name]`` are stored neutral. Usable files are copied unchanged into ``store``; rejected ones
    (see ``read_measurement_files``) are not kept. Raises ``MeasurementSetError`` when a file can't be read or
    the files can't form a Measurement. Add the result with ``SnapshotList.add_measurement``.
    """

    selected = set(channels)
    configs = tuple(
        neutralized(channel, applied.get(channel.name, ()))
        for channel in source_channel_configs(source)
        if channel.name in selected
    )
    return _new_content(
        source.name, configs, files, store, applied, flat_target_enabled, flat_target_reference_angle_deg
    )


def edit_measurement(
    entry: SnapshotEntry,
    source: SnapshotEntry | None,
    channels: Sequence[str],
    files: Mapping[str, Sequence[MeasurementFileInput]],
    store: SnapshotStore,
    *,
    applied: Mapping[str, Collection[ChannelSetting]],
) -> SnapshotContent:
    """``entry``'s Measurement with a new channel and setting selection and new files, from the same source.

    ``source`` is the entry the Measurement was made from (looked up by name), or None when it is gone. A
    setting that stays applied keeps the Measurement's own value (e.g. a channel-editor edit); a setting
    applied again is copied from ``source`` and stays neutral without one. The flat-target values are kept.
    For a different source use :func:`create_measurement`.
    """

    measurement = entry.content.measurement
    if measurement is None:
        raise ValueError("Only a Measurement can be edited.")
    current = {channel.name: channel for channel in entry.content.channel_configs}
    from_source = {} if source is None else {channel.name: channel for channel in source_channel_configs(source)}
    selected = set(channels)
    configs = []
    for name in dict.fromkeys((*from_source, *current)):
        if name not in selected:
            continue
        wanted = frozenset(applied.get(name, ()))
        config = neutralized(current.get(name) or from_source[name], wanted)
        previous = measurement.channel(name)
        if name in from_source and previous is not None:
            config = with_settings_from(config, from_source[name], wanted - previous.applied)
        configs.append(config)
    return _new_content(
        measurement.source_name,
        tuple(configs),
        files,
        store,
        applied,
        measurement.flat_target_enabled,
        measurement.flat_target_reference_angle_deg,
    )


def _new_content(
    source_name: str,
    configs: tuple[ChannelConfig, ...],
    files: Mapping[str, Sequence[MeasurementFileInput]],
    store: SnapshotStore,
    applied: Mapping[str, Collection[ChannelSetting]],
    flat_target_enabled: bool,
    flat_target_reference_angle_deg: float,
) -> SnapshotContent:
    measured_channels = tuple(
        MeasurementChannel(
            channel.name,
            _store_usable_files(files.get(channel.name, ()), store),
            frozenset(applied.get(channel.name, ())),
        )
        for channel in configs
    )
    measurement = MeasurementRecord(
        source_name, bool(flat_target_enabled), float(flat_target_reference_angle_deg), measured_channels
    )
    return measurement_content(measurement, configs, lambda ref: store.object_path(ref.sha256).read_bytes())


def measurement_content(
    measurement: MeasurementRecord,
    channel_configs: Sequence[ChannelConfig],
    read: Callable[[MeasurementFileRef], bytes],
) -> SnapshotContent:
    """A Measurement's content with its results derived from its files; ``read`` returns a file's bytes."""

    dataset = build_measurement_dataset(measurement, tuple(channel_configs), read)
    return SnapshotContent(None, tuple(channel_configs), measurement_results(dataset), measurement=measurement)


def measurement_results(dataset: MeasurementDataset) -> dict[str, Any]:
    """The session fields a Measurement fills; every other field keeps the solve session's default.

    Never pass these to ``result_io.write_session``: a package rebuilds them from the stored files.
    """

    return {"live_dataset": dataset, "voltage_channel_names": frozenset(), "use_final_isobar_resolution": True}


def with_flat_target_enabled(content: SnapshotContent, enabled: bool) -> SnapshotContent:
    """A Measurement's content with its own flat-target switch changed (the channel editor's checkbox)."""

    measurement = content.measurement
    if measurement is None:
        raise ValueError("Only a Measurement has its own flat-target switch.")
    dataset = content.results["live_dataset"]
    rebuilt = dataclasses.replace(
        dataset, results=dict(dataset.results), flat_target_normalization_enabled=bool(enabled)
    )
    return SnapshotContent(
        None,
        content.channel_configs,
        measurement_results(rebuilt),
        measurement=measurement.with_flat_target_enabled(enabled),
    )


def _read(item: MeasurementFileInput, store: SnapshotStore) -> bytes:
    try:
        return measurement_file_bytes(item, store)
    except OSError as error:
        name = measurement_file_name(item)
        raise MeasurementSetError(f"{name} can't be read ({error.strerror or error})") from error


def _store_usable_files(items: Sequence[MeasurementFileInput], store: SnapshotStore) -> tuple[MeasurementFileRef, ...]:
    """Copy the usable ``items`` into ``store``; a result is matched to its input by position, not name."""

    inputs = [item if isinstance(item, MeasurementFileRef) else Path(item) for item in items]
    results = parse_measurement_files((measurement_file_name(item), _read(item, store)) for item in inputs)
    refs = []
    for item, result in zip(inputs, results, strict=True):
        if not isinstance(result, MeasurementFile):
            continue
        if isinstance(item, MeasurementFileRef):
            refs.append(item)
        else:
            stored = store.add_file(item)
            refs.append(MeasurementFileRef(stored.sha256, stored.name))
    return tuple(refs)
