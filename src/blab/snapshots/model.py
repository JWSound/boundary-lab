"""The Snapshot list: Latest, Snapshots, Snapshot groups, Main and Overlays."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

LATEST = "latest"
SNAPSHOT = "snapshot"
MAX_OVERLAYS = 4


class SnapshotRuleError(ValueError):
    """An operation would break a Snapshot list rule."""


@dataclass
class SnapshotContent:
    inputs: Any
    channel_configs: tuple
    results: dict
    compact: bool = False


@dataclass(eq=False)
class SnapshotEntry:
    name: str
    kind: str
    created_at: datetime
    content: SnapshotContent
    previous: bool = False
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    @property
    def is_latest(self) -> bool:
        return self.kind == LATEST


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
    """

    def __init__(self) -> None:
        self._items: list[Item] = []
        self._main_id: str | None = None
        self._overlay_ids: set[str] = set()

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

    def can_add_overlay(self) -> bool:
        return len(self._overlay_ids) < MAX_OVERLAYS

    def overlays_in_list_order(self) -> tuple[SnapshotEntry, ...]:
        """Overlays in list order with groups counted as unfolded; this order assigns line types."""

        return tuple(entry for entry in self.entries_in_list_order() if entry.id in self._overlay_ids)

    # Entries

    def set_latest(self, content: SnapshotContent, *, created_at: datetime | None = None) -> SnapshotEntry:
        """Replace Latest with a new solve; it goes first and becomes Main."""

        created_at = created_at or datetime.now()
        entry = SnapshotEntry(f"Latest ({created_at:%Y-%m-%d} – {created_at:%H:%M})", LATEST, created_at, content)
        if self.latest is not None:
            self._overlay_ids.discard(self._items.pop(0).id)
        self._items.insert(0, entry)
        self._main_id = entry.id
        return entry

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
        entry = SnapshotEntry(
            name or f"Snapshot – {created_at:%Y-%m-%d %H:%M}", SNAPSHOT, created_at, content, previous=previous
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
