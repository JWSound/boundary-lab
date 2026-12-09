"""The Snapshot list: Latest, Snapshots, Snapshot groups, Main and Overlays."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from typing import Any

from blab.config import ChannelConfig
from blab.measurements.model import MeasurementRecord
from blab.snapshots.results import compact_results, copy_results, session_results, store_compiled_meshes
from blab.snapshots.store import SnapshotStore, StoredInputs


class EntryKind(StrEnum):
    """Latest (the most recent solve, always first), a Snapshot (a kept copy) or a Measurement (imported data)."""

    LATEST = "latest"
    SNAPSHOT = "snapshot"
    MEASUREMENT = "measurement"


class DropPosition(StrEnum):
    """Where :meth:`SnapshotList.move_relative` puts a row relative to its target."""

    BEFORE = "before"
    AFTER = "after"
    INTO = "into"


MAX_OVERLAYS = 4
#: Overlay line types, assigned by the Overlays' unfolded list order (first Overlay dashed, ...).
OVERLAY_LINE_TYPES = ("dashed", "dotted", "dash-dot", "long-dash")


class SnapshotRuleError(ValueError):
    """An operation would break a Snapshot list rule."""


@dataclass(frozen=True)
class SnapshotContent:
    """What an entry keeps: stored inputs, its own channel settings and its result session.

    ``results`` maps ``result_io.SESSION_FIELDS`` to values. ``inputs`` is a ``StoredInputs`` or ``None``
    when the inputs are unknown (results saved before Snapshots existed) or the entry is a Measurement.
    A Measurement's ``measurement`` holds what it keeps; its ``results`` are derived from the stored files.
    """

    inputs: StoredInputs | None
    channel_configs: tuple[ChannelConfig, ...]
    results: dict[str, Any]
    compact: bool = False
    measurement: MeasurementRecord | None = None

    @classmethod
    def from_session(
        cls,
        inputs: StoredInputs | None,
        session: Any,
        channel_configs: tuple[ChannelConfig, ...],
        *,
        compact: bool = False,
        store: SnapshotStore | None = None,
    ) -> SnapshotContent:
        """Keep a finished solve session (object or mapping); ``store`` also keeps its compiled meshes."""

        results = session_results(session)
        if store is not None:
            results = store_compiled_meshes(results, store)
        content = cls(inputs, tuple(channel_configs), results)
        return content.compacted() if compact else content

    def copy(self) -> SnapshotContent:
        """An independent copy (own live dataset); stored inputs are immutable and shared."""

        return replace(self, results=copy_results(self.results))

    def compacted(self) -> SnapshotContent:
        """This content without pressure fields. Compact can't become Full again; a Measurement has no choice."""

        return (
            self
            if self.compact or self.measurement is not None
            else replace(self, results=compact_results(self.results), compact=True)
        )

    def with_channel_configs(self, channel_configs: tuple[ChannelConfig, ...]) -> SnapshotContent:
        """These settings (the channel editor); a Measurement then applies every setting the edit changed."""

        channel_configs = tuple(channel_configs)
        measurement = self.measurement
        if measurement is not None:
            measurement = measurement.with_channel_edits(self.channel_configs, channel_configs)
        return replace(self, channel_configs=channel_configs, measurement=measurement)


@dataclass(eq=False)
class SnapshotEntry:
    name: str
    kind: EntryKind
    created_at: datetime
    content: SnapshotContent
    previous: bool = False
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    @property
    def is_latest(self) -> bool:
        return self.kind is EntryKind.LATEST

    @property
    def is_measurement(self) -> bool:
        return self.kind is EntryKind.MEASUREMENT


@dataclass(eq=False)
class SnapshotGroup:
    """A named, foldable folder of Snapshots, one level deep; never Main or an Overlay."""

    name: str
    folded: bool = False
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    _members: list[SnapshotEntry] = field(default_factory=list, repr=False)

    @property
    def members(self) -> tuple[SnapshotEntry, ...]:
        return tuple(self._members)


Item = SnapshotEntry | SnapshotGroup


class SnapshotList:
    """Ordered Snapshot list enforcing the list rules.

    Latest is always first and never in a group; new Snapshots go directly below it. Exactly one entry
    is Main once any exists; Main is never an Overlay and can't be deleted; at most four Overlays.

    ``compact_new_snapshots`` is the project's "New snapshots: Full / Compact" choice (Full by default): it
    compacts every added Snapshot, and Latest when it is saved (Latest stays Full while the project is open).
    """

    def __init__(self) -> None:
        self._items: list[Item] = []
        self._main_id: str | None = None
        self._overlay_ids: set[str] = set()
        self.compact_new_snapshots = False

    # Queries

    @property
    def main(self) -> SnapshotEntry | None:
        return next((entry for entry in self.entries_in_list_order() if entry.id == self._main_id), None)

    @property
    def latest(self) -> SnapshotEntry | None:
        first = self._items[0] if self._items else None
        return first if isinstance(first, SnapshotEntry) and first.is_latest else None

    def items(self) -> tuple[Item, ...]:
        """Top-level rows: entries and groups, Latest first."""

        return tuple(self._items)

    def entries_in_list_order(self) -> tuple[SnapshotEntry, ...]:
        """Every entry in list order, groups counted as unfolded."""

        entries: list[SnapshotEntry] = []
        for item in self._items:
            entries.extend(item.members if isinstance(item, SnapshotGroup) else (item,))
        return tuple(entries)

    def entry(self, entry_id: str) -> SnapshotEntry:
        for entry in self.entries_in_list_order():
            if entry.id == entry_id:
                return entry
        raise KeyError(entry_id)

    def group(self, group_id: str) -> SnapshotGroup:
        for item in self._items:
            if isinstance(item, SnapshotGroup) and item.id == group_id:
                return item
        raise KeyError(group_id)

    def group_of(self, entry_id: str) -> SnapshotGroup | None:
        for item in self._items:
            if isinstance(item, SnapshotGroup) and any(member.id == entry_id for member in item.members):
                return item
        return None

    def is_overlay(self, entry_id: str) -> bool:
        return entry_id in self._overlay_ids

    def can_edit_channel_settings(self, entry_id: str) -> bool:
        """Whether an entry's channel settings can be edited: Latest's (the project's), Main's or an Overlay's."""

        entry = self.entry(entry_id)
        return entry.is_latest or entry.id == self._main_id or self.is_overlay(entry.id)

    def can_add_overlay(self) -> bool:
        return len(self._overlay_ids) < MAX_OVERLAYS

    def overlays_in_list_order(self) -> tuple[SnapshotEntry, ...]:
        """Overlays in list order with groups counted as unfolded; this order assigns line types."""

        return tuple(entry for entry in self.entries_in_list_order() if entry.id in self._overlay_ids)

    def overlay_line_types(self) -> tuple[tuple[SnapshotEntry, str], ...]:
        """Each Overlay with its line type from :data:`OVERLAY_LINE_TYPES`, in unfolded list order."""

        return tuple(zip(self.overlays_in_list_order(), OVERLAY_LINE_TYPES, strict=False))

    # Entries

    def set_latest(self, content: SnapshotContent, *, created_at: datetime | None = None) -> SnapshotEntry:
        """Replace Latest with a new solve; it goes first and becomes Main."""

        created_at = created_at or datetime.now()
        entry = SnapshotEntry(
            f"Latest ({created_at:%Y-%m-%d} – {created_at:%H:%M})", EntryKind.LATEST, created_at, content
        )
        if self.latest is not None:
            self._overlay_ids.discard(self._items.pop(0).id)
        self._items.insert(0, entry)
        self._main_id = entry.id
        return entry

    def finish_solve(self, content: SnapshotContent, *, created_at: datetime | None = None) -> SnapshotEntry:
        """Make a finished solve Latest and Main, keeping the old Latest as the Previous snapshot.

        The Previous snapshot goes directly below Latest and becomes Overlay 1; when four Overlays are
        already ticked, the last one in list order loses its tick. An untouched earlier Previous snapshot
        is replaced; one that was renamed, grouped or made Main stays.
        """

        old = self.latest
        latest = self.set_latest(content, created_at=created_at)
        if old is None:
            return latest
        for entry in self.entries_in_list_order():
            if entry.previous and entry.id != self._main_id:
                self.delete(entry.id)
        name = f"Previous – {old.created_at:%Y-%m-%d %H:%M}"
        previous = self.add_snapshot(old.content, name=name, created_at=old.created_at, previous=True)
        if not self.can_add_overlay():
            self._overlay_ids.discard(self.overlays_in_list_order()[-1].id)
        self.set_overlay(previous.id, True)
        return latest

    def add_snapshot(
        self,
        content: SnapshotContent,
        *,
        name: str | None = None,
        created_at: datetime | None = None,
        previous: bool = False,
    ) -> SnapshotEntry:
        """Add a Snapshot directly below Latest; the first entry of an empty list becomes Main."""

        created_at = created_at or datetime.now()
        if self.compact_new_snapshots:
            content = content.compacted()
        entry = SnapshotEntry(
            name or f"Snapshot – {created_at:%Y-%m-%d %H:%M}",
            EntryKind.SNAPSHOT,
            created_at,
            content,
            previous=previous,
        )
        self._items.insert(self._first_free_index(), entry)
        if self._main_id is None:
            self._main_id = entry.id
        return entry

    def add_measurement(
        self, content: SnapshotContent, *, name: str | None = None, created_at: datetime | None = None
    ) -> SnapshotEntry:
        """Add a Measurement directly below Latest; Main and the Overlays stay (only an empty list gets a Main).

        A Measurement is never compacted and never becomes the Previous snapshot.
        """

        if content.measurement is None:
            raise ValueError("A Measurement needs measurement content.")
        created_at = created_at or datetime.now()
        entry = SnapshotEntry(
            name or f"Measurement – {created_at:%Y-%m-%d %H:%M}", EntryKind.MEASUREMENT, created_at, content
        )
        self._items.insert(self._first_free_index(), entry)
        if self._main_id is None:
            self._main_id = entry.id
        return entry

    def rename(self, entry_id: str, name: str) -> None:
        entry = self.entry(entry_id)
        if entry.is_latest:
            raise SnapshotRuleError("Latest can't be renamed.")
        entry.name = name
        entry.previous = False

    def delete(self, entry_id: str) -> None:
        entry = self.entry(entry_id)
        if entry.is_latest:
            raise SnapshotRuleError("Latest can't be deleted.")
        if entry.id == self._main_id:
            raise SnapshotRuleError("Main can't be deleted.")
        self._detach(entry)
        self._overlay_ids.discard(entry.id)

    def set_main(self, entry_id: str) -> None:
        """Make an entry Main; an Overlay loses its Overlay tick."""

        entry = self.entry(entry_id)
        self._main_id = entry.id
        self._overlay_ids.discard(entry.id)
        entry.previous = False

    def set_overlay(self, entry_id: str, overlay: bool) -> None:
        entry = self.entry(entry_id)
        if not overlay:
            self._overlay_ids.discard(entry.id)
            return
        if entry.id in self._overlay_ids:
            return
        if entry.id == self._main_id:
            raise SnapshotRuleError("Main can't be an Overlay.")
        if not self.can_add_overlay():
            raise SnapshotRuleError(f"At most {MAX_OVERLAYS} Overlays")
        self._overlay_ids.add(entry.id)

    # Groups and order

    def create_group(self, name: str, entry_ids=()) -> SnapshotGroup:
        """Group entries (kept in list order) at the place of the first one, or directly below Latest."""

        wanted = set(entry_ids)
        members = [entry for entry in self.entries_in_list_order() if entry.id in wanted]
        if len(members) != len(wanted):
            raise KeyError(sorted(wanted - {entry.id for entry in members}))
        if any(entry.is_latest for entry in members):
            raise SnapshotRuleError("Latest can't be grouped.")
        group = SnapshotGroup(name)
        index = self._first_free_index()
        if members:
            anchor = self._items.index(self._top_level_item(members[0]))
            index = anchor - sum(1 for item in self._items[:anchor] if item in members)
        for entry in members:
            self._detach(entry)
            entry.previous = False
        self._items.insert(index, group)
        group._members.extend(members)
        return group

    def rename_group(self, group_id: str, name: str) -> None:
        self.group(group_id).name = name

    def set_group_folded(self, group_id: str, folded: bool) -> None:
        self.group(group_id).folded = folded

    def ungroup(self, group_id: str) -> None:
        """Dissolve a group; its Snapshots take its place. Groups are never deleted with their contents."""

        group = self.group(group_id)
        index = self._items.index(group)
        self._items[index : index + 1] = group.members

    def move(self, item_id: str, index: int, *, group_id: str | None = None) -> None:
        """Move an entry or group to ``index`` at the top level or inside ``group_id``.

        ``index`` counts positions after the item has been taken out; nothing goes above Latest.
        """

        item = self._find_item(item_id)
        if isinstance(item, SnapshotEntry) and item.is_latest:
            raise SnapshotRuleError("Latest is always first.")
        target = self.group(group_id) if group_id is not None else None
        if target is not None and isinstance(item, SnapshotGroup):
            raise SnapshotRuleError("Snapshot groups can't be nested.")
        if isinstance(item, SnapshotEntry):
            self._detach(item)
        else:
            self._items.remove(item)
        if target is not None:
            target._members.insert(max(0, index), item)
            item.previous = False
        else:
            self._items.insert(max(self._first_free_index(), index), item)

    def move_relative(self, item_id: str, target_id: str | None, where: DropPosition | str) -> None:
        """Move an entry or group before/after another row, or into a group (at its end).

        A ``None`` target means the end of the list. Next to a group member an entry joins that group and
        a group goes next to the member's group. Nothing goes onto a Snapshot or above Latest.
        """

        try:
            where = DropPosition(where)
        except ValueError:
            raise ValueError(f"Unknown drop position {where!r}.") from None
        item = self._find_item(item_id)
        if target_id == item_id:
            raise SnapshotRuleError("A row can't be dropped on itself.")
        if where is DropPosition.INTO:
            if target_id is None or isinstance(self._find_item(target_id), SnapshotEntry):
                raise SnapshotRuleError("Snapshots can only be dropped into a Snapshot group.")
            self.move(item_id, len(self.group(target_id).members), group_id=target_id)
            return
        if target_id is None:
            self.move(item_id, len(self._items))
            return
        target = self._find_item(target_id)
        group = self.group_of(target_id) if isinstance(target, SnapshotEntry) else None
        if group is not None and isinstance(item, SnapshotGroup):
            target, group = group, None
        offset = 1 if where is DropPosition.AFTER else 0
        if group is not None:
            siblings = [member for member in group.members if member is not item]
            self.move(item_id, siblings.index(target) + offset, group_id=group.id)
        else:
            siblings = [row for row in self._items if row is not item]
            self.move(item_id, siblings.index(target) + offset)

    def replace_content(self, entry_id: str, content: SnapshotContent) -> None:
        """Swap an entry's content, e.g. new channel settings or a Compact reduction."""

        self.entry(entry_id).content = content

    def set_channel_configs(self, entry_id: str, channel_configs: tuple[ChannelConfig, ...]) -> bool:
        """Store an entry's own channel settings; a change keeps a Previous snapshot from being replaced.

        Returns whether anything changed.
        """

        entry = self.entry(entry_id)
        channel_configs = tuple(channel_configs)
        if tuple(entry.content.channel_configs) == channel_configs:
            return False
        entry.content = entry.content.with_channel_configs(channel_configs)
        entry.previous = False
        return True

    def saved_content(self, entry: SnapshotEntry) -> SnapshotContent:
        """What a save writes for ``entry``: Latest is compacted there when new Snapshots are Compact."""

        if entry.is_latest and self.compact_new_snapshots:
            return entry.content.compacted()
        return entry.content

    def without_latest(self) -> SnapshotList:
        """A new list with the same Snapshots and groups but no Latest (e.g. a project saved without results).

        Main falls back to the first remaining entry when Latest was Main. Entries share their content.
        """

        raw = self.to_json(lambda entry: entry.content)
        latest = self.latest
        if latest is not None:
            raw["items"] = raw["items"][1:]
            raw["overlays"] = [entry_id for entry_id in raw["overlays"] if entry_id != latest.id]
            if raw["main"] == latest.id:
                remaining = self.entries_in_list_order()[1:]
                raw["main"] = remaining[0].id if remaining else None
                raw["overlays"] = [entry_id for entry_id in raw["overlays"] if entry_id != raw["main"]]
        return SnapshotList.from_json(raw, lambda content: content)

    # Persistence

    def to_json(self, encode_content: Callable[[SnapshotEntry], Any]) -> dict[str, Any]:
        """JSON structure of the list; ``encode_content`` serialises each entry's content."""

        def entry_json(entry: SnapshotEntry) -> dict[str, Any]:
            return {
                "id": entry.id,
                "name": entry.name,
                "kind": entry.kind.value,
                "created_at": entry.created_at.isoformat(),
                "previous": entry.previous,
                "content": encode_content(entry),
            }

        items = [
            {
                "group": {
                    "id": item.id,
                    "name": item.name,
                    "folded": item.folded,
                    "members": [entry_json(entry) for entry in item.members],
                }
            }
            if isinstance(item, SnapshotGroup)
            else entry_json(item)
            for item in self._items
        ]
        return {
            "items": items,
            "main": self._main_id,
            "overlays": [entry.id for entry in self.overlays_in_list_order()],
            "new_snapshots": "compact" if self.compact_new_snapshots else "full",
        }

    @classmethod
    def from_json(cls, raw: dict[str, Any], decode_content: Callable[[Any], SnapshotContent]) -> SnapshotList:
        def entry_from(value: dict[str, Any]) -> SnapshotEntry:
            try:
                kind = EntryKind(value["kind"])
            except ValueError:
                raise ValueError(f"Unknown Snapshot entry kind {value['kind']!r}.") from None
            return SnapshotEntry(
                str(value["name"]),
                kind,
                datetime.fromisoformat(value["created_at"]),
                decode_content(value["content"]),
                previous=bool(value.get("previous", False)),
                id=str(value["id"]),
            )

        snapshots = cls()
        for value in raw.get("items", []):
            if "group" in value:
                group_raw = value["group"]
                group = SnapshotGroup(str(group_raw["name"]), bool(group_raw.get("folded")), str(group_raw["id"]))
                group._members.extend(entry_from(member) for member in group_raw.get("members", []))
                snapshots._items.append(group)
            else:
                snapshots._items.append(entry_from(value))
        snapshots._main_id = raw.get("main")
        snapshots._overlay_ids = set(raw.get("overlays", []))
        new_snapshots = raw.get("new_snapshots", "full")
        if new_snapshots not in {"full", "compact"}:
            raise ValueError(f"Unknown new-Snapshot choice {new_snapshots!r}.")
        snapshots.compact_new_snapshots = new_snapshots == "compact"
        snapshots._validate()
        return snapshots

    def _validate(self) -> None:
        entries = self.entries_in_list_order()
        ids = [entry.id for entry in entries]
        if len(set(ids)) != len(ids):
            raise ValueError("Snapshot ids must be unique.")
        latest = [entry for entry in entries if entry.is_latest]
        if latest and (len(latest) > 1 or self.latest is not latest[0]):
            raise ValueError("Latest must be the first entry and outside groups.")
        if entries and self._main_id not in ids:
            raise ValueError("A Snapshot list needs one Main entry.")
        if not self._overlay_ids <= set(ids) or self._main_id in self._overlay_ids:
            raise ValueError("Overlays must be listed entries other than Main.")
        if len(self._overlay_ids) > MAX_OVERLAYS:
            raise ValueError(f"At most {MAX_OVERLAYS} Overlays")
        for entry in entries:
            if entry.is_measurement != (entry.content.measurement is not None):
                raise ValueError(f"Entry {entry.name!r}: only Measurements hold measurement content.")

    # Internals

    def _first_free_index(self) -> int:
        return 1 if self.latest is not None else 0

    def _find_item(self, item_id: str) -> Item:
        for item in self._items:
            if item.id == item_id:
                return item
        return self.entry(item_id)

    def _top_level_item(self, entry: SnapshotEntry) -> Item:
        return self.group_of(entry.id) or entry

    def _detach(self, entry: SnapshotEntry) -> None:
        group = self.group_of(entry.id)
        (group._members if group is not None else self._items).remove(entry)
