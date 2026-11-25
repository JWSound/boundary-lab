"""The open project's Snapshot list and store, and the solve/list events that change them.

A controller, not a widget: :class:`~blab.ui.snapshots_panel.SnapshotsPanel` renders
:attr:`SnapshotsController.snapshots` and forwards user actions here; the solve and project
workflows call the solve and reset hooks. The list rules themselves live in
:mod:`blab.snapshots` (Qt-free).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, Signal

from blab.channel_synthesis import channel_configs_from_payload
from blab.snapshots import (
    DropPosition,
    SnapshotContent,
    SnapshotEntry,
    SnapshotGroup,
    SnapshotList,
    SnapshotRuleError,
    SnapshotStore,
    StoredInputs,
)
from blab.snapshots.measurement import with_flat_target_enabled


class SnapshotsController(QObject):
    """Owns the Snapshot list and the store holding its input files for one open project."""

    #: Emitted after any change to the list (entries, names, order, Main, Overlays) or its replacement.
    changed = Signal()
    #: Emitted when the plots should be redrawn from Main (Main switched, or a solve left no new Latest).
    main_changed = Signal()
    #: Emitted when ``reset`` replaces the whole list (new or opened project), before ``changed``.
    list_replaced = Signal()

    def __init__(
        self,
        parent: QObject | None,
        *,
        project_payload: Callable[[], dict],
        restore_inputs: Callable[[SnapshotEntry, SnapshotStore], bool] | None = None,
    ) -> None:
        super().__init__(parent)
        self._project_payload = project_payload
        self._restore_inputs = restore_inputs
        self._snapshots = SnapshotList()
        self._store: SnapshotStore | None = None
        self._pending: tuple[StoredInputs, tuple] | None = None
        #: Bumped by user edits to the list (copy, rename, delete, Overlay ticks), not by a new Latest.
        self.revision = 0

    @property
    def snapshots(self) -> SnapshotList:
        return self._snapshots

    @property
    def solve_running(self) -> bool:
        """Whether a solve is running: its live results, not Main, are on the plots meanwhile."""
        return self._pending is not None

    @property
    def displayed_entry(self) -> SnapshotEntry | None:
        """The entry the plots, observation planes and channel editor show: Main, unless a solve runs."""
        return None if self.solve_running else self._snapshots.main

    @property
    def store(self) -> SnapshotStore:
        if self._store is None:
            self._store = SnapshotStore.temporary()
        return self._store

    # -- solve hooks ----------------------------------------------------------

    def capture_solve_inputs(self) -> None:
        """Record the inputs and channel settings of the solve that is starting."""
        payload = self._project_payload()
        self._pending = (
            self.store.capture_inputs(payload),
            tuple(channel_configs_from_payload(payload.get("channel_config_by_name"))),
        )

    def finish_solve(self, session: Any) -> SnapshotEntry | None:
        """Make the finished solve Latest (and Main), with the inputs recorded at its start.

        The old Latest stays as the Previous snapshot, ticked as Overlay 1.
        """
        pending, self._pending = self._pending, None
        if pending is None:
            return None
        inputs, channels = pending
        entry = self._snapshots.finish_solve(SnapshotContent.from_session(inputs, session, channels, store=self.store))
        self.changed.emit()
        return entry

    def discard_solve(self) -> None:
        """Forget the inputs of a solve that was cancelled, failed or did not finish every frequency."""
        self._pending = None

    def show_main(self) -> None:
        """Ask for the plots to be redrawn from Main (e.g. after a solve that left no new Latest)."""
        self.main_changed.emit()

    # -- list edits -------------------------------------------------------------

    def copy_latest(self) -> SnapshotEntry:
        latest = self._snapshots.latest
        if latest is None:
            raise ValueError("There is no Latest to copy.")
        return self._edit(lambda: self._snapshots.add_snapshot(latest.content.copy()))

    def add_measurement(self, content: SnapshotContent) -> SnapshotEntry:
        """Add a Measurement below Latest; Main and the Overlays stay, so the plots are not redrawn."""
        return self._edit(lambda: self._snapshots.add_measurement(content))

    def replace_measurement(self, entry_id: str, content: SnapshotContent) -> None:
        """Edit…: swap a Measurement's content; name, Main, Overlay and group stay, and Main is redrawn."""
        entry = self._snapshots.entry(entry_id)
        if not entry.is_measurement or content.measurement is None:
            raise SnapshotRuleError("Only a Measurement's content can be replaced by a Measurement.")
        self._edit(lambda: self._snapshots.replace_content(entry_id, content))
        if self.displayed_entry is entry:
            self.main_changed.emit()

    def rename(self, entry_id: str, name: str) -> None:
        name = name.strip()
        if not name or name == self._snapshots.entry(entry_id).name:
            return
        self._edit(lambda: self._snapshots.rename(entry_id, name))

    def delete(self, entry_id: str) -> None:
        self._edit(lambda: self._snapshots.delete(entry_id))

    def set_overlay(self, entry_id: str, overlay: bool) -> None:
        if self._snapshots.is_overlay(entry_id) == overlay:
            return
        self._edit(lambda: self._snapshots.set_overlay(entry_id, overlay))

    def set_main(self, entry_id: str) -> None:
        """Make an entry Main; the plots follow unless a solve is running (they then follow its end)."""
        if self._snapshots.main is self._snapshots.entry(entry_id):
            return
        self._edit(lambda: self._snapshots.set_main(entry_id))
        if not self.solve_running:
            self.main_changed.emit()

    def set_channel_configs(self, entry_id: str, channels) -> None:
        """Replace an entry's channel settings (the channel editor on Main)."""
        content = self._snapshots.entry(entry_id).content
        if tuple(content.channel_configs) == tuple(channels):
            return
        self._edit(lambda: self._snapshots.replace_content(entry_id, content.with_channel_configs(tuple(channels))))

    def set_measurement_flat_target(self, entry_id: str, enabled: bool) -> None:
        """Switch a Measurement's own flat-target normalization (the channel editor on a Measurement Main)."""
        content = self._snapshots.entry(entry_id).content
        if content.measurement is None or content.measurement.flat_target.enabled == bool(enabled):
            return
        self._edit(lambda: self._snapshots.replace_content(entry_id, with_flat_target_enabled(content, enabled)))

    # -- groups and order --------------------------------------------------------

    def create_group(self, name: str, entry_ids=()) -> SnapshotGroup:
        return self._edit(lambda: self._snapshots.create_group(name, entry_ids))

    def rename_group(self, group_id: str, name: str) -> None:
        name = name.strip()
        if not name or name == self._snapshots.group(group_id).name:
            return
        self._edit(lambda: self._snapshots.rename_group(group_id, name))

    def set_group_folded(self, group_id: str, folded: bool) -> None:
        if self._snapshots.group(group_id).folded == folded:
            return
        self._edit(lambda: self._snapshots.set_group_folded(group_id, folded))

    def ungroup(self, group_id: str) -> None:
        self._edit(lambda: self._snapshots.ungroup(group_id))

    def move_relative(self, item_id: str, target_id: str | None, where: DropPosition | str) -> None:
        """Drag and drop: move a row before/after another row or into a group (see ``SnapshotList``)."""
        self._edit(lambda: self._snapshots.move_relative(item_id, target_id, where))

    def set_compact_new_snapshots(self, compact: bool) -> None:
        """The project's "New snapshots: Full / Compact" choice; existing entries keep what they are."""
        if self._snapshots.compact_new_snapshots == compact:
            return

        def change() -> None:
            self._snapshots.compact_new_snapshots = compact

        self._edit(change)

    def reduce_to_compact(self, entry_id: str) -> None:
        """Drop a Snapshot's pressure fields for good; Latest is compacted only when saved."""
        entry = self._snapshots.entry(entry_id)
        if entry.is_latest:
            raise SnapshotRuleError("Latest is reduced to Compact only when it is saved.")
        if entry.content.compact:
            return
        self._edit(lambda: self._snapshots.replace_content(entry_id, entry.content.compacted()))
        if self.displayed_entry is entry:
            self.main_changed.emit()

    def can_restore_inputs(self, entry_id: str) -> bool:
        return self._restore_inputs is not None and self._snapshots.entry(entry_id).content.inputs is not None

    def restore_inputs(self, entry_id: str) -> bool:
        """Bring the entry's inputs back into the project; the list itself does not change."""
        if not self.can_restore_inputs(entry_id):
            return False
        return self._restore_inputs(self._snapshots.entry(entry_id), self.store)

    def _edit(self, change: Callable[[], Any]) -> Any:
        result = change()
        self.revision += 1
        self.changed.emit()
        return result

    # -- project lifecycle ------------------------------------------------------

    def reset(self, snapshots: SnapshotList | None = None, store: SnapshotStore | None = None) -> None:
        """Replace the list (empty for a new project) and, when given, the store its inputs live in."""
        if store is not None and store is not self._store:
            if self._store is not None:
                self._store.close()
            self._store = store
        self._snapshots = SnapshotList() if snapshots is None else snapshots
        self._pending = None
        self.revision += 1
        self.list_replaced.emit()
        self.changed.emit()
