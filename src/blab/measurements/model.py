"""What a Measurement keeps (its record): source name, flat-target settings and per-channel imported files (ADR 0008)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from typing import Any

from blab.config import ChannelConfig, CrossoverConfig


class ChannelSetting(StrEnum):
    """A channel setting the engineer can deselect when the measurement already contains it."""

    HPF = "hpf"
    LPF = "lpf"
    TRIM = "trim"
    DELAY = "delay"
    POLARITY = "polarity"


@dataclass(frozen=True)
class FlatTarget:
    """Flat-target normalization: whether it is on and the horizontal reference angle it normalizes to."""

    enabled: bool
    reference_angle_deg: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "enabled", bool(self.enabled))
        object.__setattr__(self, "reference_angle_deg", float(self.reference_angle_deg))


@dataclass(frozen=True)
class MeasurementFileRef:
    """One imported file kept unchanged in the snapshot store, by content hash and original base name."""

    sha256: str
    name: str


@dataclass(frozen=True)
class MeasurementChannel:
    """A selected channel: its imported files (in import order) and which settings are applied."""

    name: str
    files: tuple[MeasurementFileRef, ...]
    applied: frozenset[ChannelSetting] = frozenset(ChannelSetting)


@dataclass(frozen=True)
class MeasurementRecord:
    """A Measurement's own data: source name, flat-target settings and selected channels in source order.

    The flat-target switch and reference angle are copied from the source at creation; projection uses them
    instead of the project preferences.
    """

    source_name: str
    flat_target: FlatTarget
    channels: tuple[MeasurementChannel, ...]

    @property
    def files(self) -> frozenset[MeasurementFileRef]:
        return frozenset(ref for channel in self.channels for ref in channel.files)

    def channel(self, name: str) -> MeasurementChannel | None:
        return next((channel for channel in self.channels if channel.name == name), None)

    def with_flat_target_enabled(self, enabled: bool) -> MeasurementRecord:
        return replace(self, flat_target=replace(self.flat_target, enabled=enabled))

    def with_channel_edits(self, before: Iterable[ChannelConfig], after: Iterable[ChannelConfig]) -> MeasurementRecord:
        """Mark each setting that changed from ``before`` to ``after`` as applied, so Edit… keeps it."""

        old = {channel.name: channel for channel in before}
        new = {channel.name: channel for channel in after}
        return replace(
            self,
            channels=tuple(
                replace(channel, applied=channel.applied | changed_settings(old[channel.name], new[channel.name]))
                if channel.name in old and channel.name in new
                else channel
                for channel in self.channels
            ),
        )

    def to_json(self) -> dict[str, Any]:
        return {
            "source_name": self.source_name,
            "flat_target_enabled": self.flat_target.enabled,
            "flat_target_reference_angle_deg": self.flat_target.reference_angle_deg,
            "channels": [
                {
                    "name": channel.name,
                    "applied": [setting.value for setting in ChannelSetting if setting in channel.applied],
                    "files": [{"sha256": ref.sha256, "name": ref.name} for ref in channel.files],
                }
                for channel in self.channels
            ],
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any]) -> MeasurementRecord:
        return cls(
            str(raw["source_name"]),
            FlatTarget(bool(raw["flat_target_enabled"]), float(raw["flat_target_reference_angle_deg"])),
            tuple(
                MeasurementChannel(
                    str(channel["name"]),
                    tuple(_file_ref(value) for value in channel.get("files", [])),
                    frozenset(ChannelSetting(value) for value in channel.get("applied", [])),
                )
                for channel in raw.get("channels", [])
            ),
        )


def _file_ref(raw: dict[str, Any]) -> MeasurementFileRef:
    sha256, name = str(raw["sha256"]), str(raw["name"])
    if len(sha256) != 64 or not name or "/" in name or "\\" in name or name in {".", ".."}:
        raise ValueError(f"Invalid measurement file reference {raw!r}.")
    return MeasurementFileRef(sha256, name)


def changed_settings(before: ChannelConfig, after: ChannelConfig) -> frozenset[ChannelSetting]:
    """The settings whose values differ between ``before`` and ``after``; voltage is no setting here."""

    return frozenset(
        setting
        for setting, differs in (
            (ChannelSetting.HPF, before.hpf != after.hpf),
            (ChannelSetting.LPF, before.lpf != after.lpf),
            (ChannelSetting.TRIM, before.level_db != after.level_db),
            (ChannelSetting.DELAY, before.delay_ms != after.delay_ms),
            (ChannelSetting.POLARITY, before.polarity != after.polarity),
        )
        if differs
    )


def neutralized(channel: ChannelConfig, applied: Iterable[ChannelSetting]) -> ChannelConfig:
    """``channel`` with every setting not in ``applied`` neutral (no filter, 0 dB, 0 ms, +); voltage is kept."""

    applied = frozenset(applied)
    return replace(
        channel,
        hpf=replace(channel.hpf) if ChannelSetting.HPF in applied else CrossoverConfig(),
        lpf=replace(channel.lpf) if ChannelSetting.LPF in applied else CrossoverConfig(),
        level_db=channel.level_db if ChannelSetting.TRIM in applied else 0.0,
        delay_ms=channel.delay_ms if ChannelSetting.DELAY in applied else 0.0,
        polarity=channel.polarity if ChannelSetting.POLARITY in applied else 1,
    )


def with_settings_from(
    channel: ChannelConfig, source: ChannelConfig, settings: Iterable[ChannelSetting]
) -> ChannelConfig:
    """``channel`` with the given settings copied from ``source``; every other setting is kept."""

    settings = frozenset(settings)
    changes: dict[str, Any] = {}
    if ChannelSetting.HPF in settings:
        changes["hpf"] = replace(source.hpf)
    if ChannelSetting.LPF in settings:
        changes["lpf"] = replace(source.lpf)
    if ChannelSetting.TRIM in settings:
        changes["level_db"] = source.level_db
    if ChannelSetting.DELAY in settings:
        changes["delay_ms"] = source.delay_ms
    if ChannelSetting.POLARITY in settings:
        changes["polarity"] = source.polarity
    return replace(channel, **changes)


def channel_configs_to_json(channels: Iterable[ChannelConfig]) -> list[dict[str, Any]]:
    """Channel settings in their given order (``channel_configs_from_payload`` would sort them by name)."""

    return [asdict(channel) for channel in channels]


def channel_configs_from_json(raw: Iterable[dict[str, Any]]) -> tuple[ChannelConfig, ...]:
    return tuple(
        ChannelConfig(
            **{key: value for key, value in channel.items() if key not in {"hpf", "lpf"}},
            hpf=CrossoverConfig(**channel.get("hpf", {})),
            lpf=CrossoverConfig(**channel.get("lpf", {})),
        )
        for channel in raw
    )
