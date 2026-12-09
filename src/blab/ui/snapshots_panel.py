"""Snapshots panel: Latest, Snapshots and Snapshot groups with Main and Overlay checkboxes.

The panel only renders a :class:`~blab.ui.main_window.snapshots.SnapshotsController`'s list and
forwards user actions to it; it rebuilds itself whenever the controller emits ``changed``.
"""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, Qt, Signal
from PySide6.QtGui import QAction, QDropEvent, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMenu,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from blab.measurements.resampling import NoteKind
from blab.snapshots import (
    MAX_OVERLAYS,
    DropPosition,
    SnapshotEntry,
    SnapshotGroup,
    SnapshotRuleError,
)

NAME_COLUMN = 0
MAIN_COLUMN = 1
OVERLAY_COLUMN = 2
ACTION_COLUMN = 3
ID_ROLE = Qt.ItemDataRole.UserRole
#: On the Overlay column: whether that row's Overlay box can be ticked (Qt's checkable flag is per row).
OVERLAY_ENABLED_ROLE = Qt.ItemDataRole.UserRole + 1
OVERLAY_LIMIT_TOOLTIP = f"At most {MAX_OVERLAYS} Overlays"
NEW_GROUP_NAME = "Group"
FULL = "Full"
COMPACT = "Compact"
COMPACT_TOOLTIP = "Compact: no pressure fields (observation planes need a Full snapshot)"
ADD_MEASUREMENT_TEXT = "Add Measurement Data…"
ADD_MEASUREMENT_DISABLED_TOOLTIP = "Solve first or open a project with results"
ADD_MEASUREMENT_TOOLTIP = "Import measured polar responses as a Measurement, with an entry's channel settings"


class _OverlayBoxDelegate(QStyledItemDelegate):
    """Draws a row's Overlay box disabled and ignores clicks and keys on it while it can't be ticked."""

    _INPUT_EVENTS = frozenset(
        {
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseButtonRelease,
            QEvent.Type.MouseButtonDblClick,
            QEvent.Type.KeyPress,
        }
    )

    @staticmethod
    def _enabled(index) -> bool:
        return index.data(OVERLAY_ENABLED_ROLE) is not False

    def initStyleOption(self, option, index) -> None:  # noqa: N802 - Qt override
        super().initStyleOption(option, index)
        if not self._enabled(index):
            option.state &= ~QStyle.StateFlag.State_Enabled

    def editorEvent(self, event, model, option, index) -> bool:  # noqa: N802 - Qt override
        if not self._enabled(index) and event.type() in self._INPUT_EVENTS:
            return True
        return super().editorEvent(event, model, option, index)


class _SnapshotsTree(QTreeWidget):
    """Tree whose drops become Snapshot list moves; the panel then re-renders from the list."""

    def __init__(self, on_drop, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._on_drop = on_drop

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802 - Qt override
        dragged = self.currentItem()
        if event.source() not in (None, self) or dragged is None:
            event.ignore()
            return
        target, where = self._drop_place(event.position().toPoint())
        if self._on_drop(dragged, target, where):
            # Copy, not Move: the rows are rebuilt from the list, Qt must not remove the dragged row itself.
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()
        else:
            event.ignore()

    def _drop_place(self, position: QPoint) -> tuple[QTreeWidgetItem | None, DropPosition]:
        target = self.itemAt(position)
        if target is None:
            return None, DropPosition.AFTER
        rect = self.visualItemRect(target)
        margin = max(2, rect.height() // 4)
        if position.y() - rect.top() < margin:
            return target, DropPosition.BEFORE
        if rect.bottom() - position.y() < margin:
            return target, DropPosition.AFTER
        if target.flags() & Qt.ItemFlag.ItemIsDropEnabled:
            return target, DropPosition.INTO
        return target, DropPosition.BEFORE if position.y() < rect.center().y() else DropPosition.AFTER


#: Tooltip of "Edit channel settings…" on Latest, whose settings are the project's.
EDIT_LATEST_CHANNEL_SETTINGS_TOOLTIP = "Edits the project's channel settings, as the Channels button does"
#: Tooltip of "Edit channel settings…" on an entry that is neither Latest, Main nor an Overlay.
EDIT_CHANNEL_SETTINGS_DISABLED_TOOLTIP = "Make it Main or an Overlay to edit its channel settings"


class SnapshotsPanel(QWidget):
    """Tree of the Snapshot list: name (inline rename), Main, Overlay and Latest's copy button."""

    #: The "Add Measurement Data…" button was clicked; the window opens the pop-up.
    add_measurement_requested = Signal()
    #: Edit… on a Measurement (its entry id); the window reopens the pop-up for it.
    edit_measurement_requested = Signal(str)
    #: "Edit channel settings…" on an entry (its id); the window opens its channel settings dialog.
    edit_channel_settings_requested = Signal(str)

    def __init__(self, controller, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller
        self._refreshing = False
        # One button for the panel's lifetime: rebuilding the rows must not delete it while its click runs.
        self._copy_button = QToolButton(self)
        self._copy_button.setText("Copy")
        self._copy_button.setToolTip("Copy Latest into a new Snapshot")
        self._copy_button.setAccessibleName("Copy Latest")
        self._copy_button.clicked.connect(self._copy_latest)
        self._copy_button.hide()

        self.tree = _SnapshotsTree(self._on_drop, self)
        self.tree.setObjectName("snapshots_tree")
        self.tree.setColumnCount(4)
        self.tree.setHeaderLabels(["Name", "Main", "Overlay", ""])
        self._overlay_delegate = _OverlayBoxDelegate(self.tree)
        self.tree.setItemDelegateForColumn(OVERLAY_COLUMN, self._overlay_delegate)
        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(NAME_COLUMN, QHeaderView.ResizeMode.Stretch)
        for column in (MAIN_COLUMN, OVERLAY_COLUMN, ACTION_COLUMN):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.tree.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.tree.setDropIndicatorShown(True)
        self.tree.itemExpanded.connect(lambda item: self._on_folded(item, False))
        self.tree.itemCollapsed.connect(lambda item: self._on_folded(item, True))
        self.tree.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
            | QAbstractItemView.EditTrigger.SelectedClicked
        )
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._show_context_menu)
        self.tree.itemChanged.connect(self._on_item_changed)
        self.tree.currentItemChanged.connect(lambda *_: self._update_actions())

        self.rename_action = QAction("Rename", self)
        self.rename_action.setShortcut(QKeySequence(Qt.Key.Key_F2))
        self.rename_action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.rename_action.triggered.connect(self._rename_current)
        self.delete_action = QAction("Delete", self)
        self.delete_action.setShortcut(QKeySequence(QKeySequence.StandardKey.Delete))
        self.delete_action.setShortcutContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        self.delete_action.triggered.connect(self._delete_current)
        self.new_group_action = QAction("New Group", self)
        self.new_group_action.setToolTip("Put the selected Snapshot into a new Snapshot group")
        self.new_group_action.triggered.connect(self._new_group)
        self.ungroup_action = QAction("Ungroup", self)
        self.ungroup_action.setToolTip("Dissolve the group and keep its Snapshots")
        self.ungroup_action.triggered.connect(self._ungroup_current)
        self.reduce_action = QAction("Reduce to Compact", self)
        self.reduce_action.setToolTip(
            "Drop this Snapshot's pressure fields to shrink the project; this can't be undone"
        )
        self.reduce_action.triggered.connect(self._reduce_current)

        self.restore_action = QAction("Restore inputs", self)
        self.restore_action.setToolTip(
            "Replace the project's generator designs, imported meshes, physical system and channel settings"
        )
        self.restore_action.triggered.connect(self._restore_current)
        self.edit_measurement_action = QAction("Edit…", self)
        self.edit_measurement_action.setToolTip("Change this Measurement's channels, settings and files")
        self.edit_measurement_action.triggered.connect(self._edit_current_measurement)
        self.edit_channel_settings_action = QAction("Edit channel settings…", self)
        self.edit_channel_settings_action.triggered.connect(self._edit_current_channel_settings)
        self.tree.addActions((self.rename_action, self.delete_action))

        self.new_snapshots_combo = QComboBox(self)
        self.new_snapshots_combo.setObjectName("new_snapshots_combo")
        self.new_snapshots_combo.addItems((FULL, COMPACT))
        self.new_snapshots_combo.setToolTip(
            "How new Snapshots and Latest are saved: Full keeps the pressure fields observation planes need, "
            "Compact drops them"
        )
        self.new_snapshots_combo.currentTextChanged.connect(self._on_new_snapshots_changed)
        settings = QHBoxLayout()
        settings.setContentsMargins(4, 2, 4, 2)
        label = QLabel("New snapshots:", self)
        label.setBuddy(self.new_snapshots_combo)
        settings.addWidget(label)
        settings.addWidget(self.new_snapshots_combo)
        settings.addStretch(1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(settings)
        layout.addWidget(self.tree)
        self.add_measurement_button = QPushButton(ADD_MEASUREMENT_TEXT, self)
        self.add_measurement_button.setObjectName("add_measurement_button")
        self.add_measurement_button.clicked.connect(self.add_measurement_requested)
        layout.addWidget(self.add_measurement_button)

        controller.changed.connect(self.refresh)
        self.refresh()

    # -- queries ------------------------------------------------------------

    @property
    def copy_button(self) -> QToolButton | None:
        """Latest's copy button, or None while there is no Latest."""
        return self._copy_button if self.controller.snapshots.latest is not None else None

    def item_for(self, item_id: str) -> QTreeWidgetItem | None:
        """The row of an entry or group id."""
        for item in self._all_items():
            if item.data(NAME_COLUMN, ID_ROLE) == item_id:
                return item
        return None

    def overlay_box_enabled(self, entry_id: str) -> bool:
        """Whether the entry's Overlay box can be ticked or unticked (not Main's, not beyond the cap)."""
        item = self.item_for(entry_id)
        return item is not None and item.data(OVERLAY_COLUMN, OVERLAY_ENABLED_ROLE) is not False

    def row_names(self) -> list[str]:
        """Names of every row in display order (group members after their group)."""
        return [item.text(NAME_COLUMN) for item in self._all_items()]

    def current_entry(self) -> SnapshotEntry | None:
        item = self.tree.currentItem()
        item_id = None if item is None else item.data(NAME_COLUMN, ID_ROLE)
        try:
            return None if item_id is None else self.controller.snapshots.entry(item_id)
        except KeyError:
            return None

    def current_group(self) -> SnapshotGroup | None:
        item = self.tree.currentItem()
        item_id = None if item is None else item.data(NAME_COLUMN, ID_ROLE)
        try:
            return None if item_id is None else self.controller.snapshots.group(item_id)
        except KeyError:
            return None

    def context_menu_actions(self, item: QTreeWidgetItem) -> list[QAction]:
        """Actions offered for a row: groups can be renamed and ungrouped but never deleted."""
        try:
            self.controller.snapshots.group(item.data(NAME_COLUMN, ID_ROLE))
        except KeyError:
            actions = [self.edit_channel_settings_action, self.rename_action, self.delete_action, self.new_group_action]
            if self.controller.snapshots.entry(item.data(NAME_COLUMN, ID_ROLE)).is_measurement:
                return [self.edit_measurement_action, *actions]
            if self.reduce_action.isEnabled():
                actions.append(self.reduce_action)
            return [*actions, self.restore_action]
        return [self.rename_action, self.ungroup_action]

    # -- rendering ----------------------------------------------------------

    def refresh(self) -> None:
        current = self.tree.currentItem()
        current_id = None if current is None else current.data(NAME_COLUMN, ID_ROLE)
        snapshots = self.controller.snapshots
        self._refreshing = True
        try:
            self.new_snapshots_combo.setCurrentText(COMPACT if snapshots.compact_new_snapshots else FULL)
            if self._row_ids() == self._list_ids():
                # Same rows: update them in place, which is safe from inside an item's own signal.
                for item in self._all_items():
                    self._update_row(item)
                return
            self._copy_button.hide()
            self._copy_button.setParent(self)
            self.tree.clear()
            for item in snapshots.items():
                if isinstance(item, SnapshotGroup):
                    group_row = self._group_row(item)
                    self.tree.addTopLevelItem(group_row)
                    for member in item.members:
                        group_row.addChild(self._entry_row(member))
                    group_row.setExpanded(not item.folded)
                else:
                    self.tree.addTopLevelItem(self._entry_row(item))
            latest = snapshots.latest
            if latest is not None:
                holder = QWidget()
                holder_layout = QHBoxLayout(holder)
                holder_layout.setContentsMargins(0, 0, 0, 0)
                holder_layout.addWidget(self._copy_button)
                self._copy_button.show()
                self.tree.setItemWidget(self.item_for(latest.id), ACTION_COLUMN, holder)
            restored = None if current_id is None else self.item_for(current_id)
            if restored is not None:
                self.tree.setCurrentItem(restored)
        finally:
            self._refreshing = False
            self._update_actions()

    def _row_ids(self) -> list:
        return [item.data(NAME_COLUMN, ID_ROLE) for item in self._all_items()]

    def _list_ids(self) -> list:
        ids = []
        for item in self.controller.snapshots.items():
            ids.append(item.id)
            if isinstance(item, SnapshotGroup):
                ids.extend(member.id for member in item.members)
        return ids

    def _entry_row(self, entry: SnapshotEntry) -> QTreeWidgetItem:
        row = QTreeWidgetItem(["", "", "", ""])
        row.setData(NAME_COLUMN, ID_ROLE, entry.id)
        self._update_row(row)
        return row

    def _update_row(self, row: QTreeWidgetItem) -> None:
        snapshots = self.controller.snapshots
        item_id = row.data(NAME_COLUMN, ID_ROLE)
        try:
            entry = snapshots.entry(item_id)
        except KeyError:
            group = snapshots.group(item_id)
            row.setText(NAME_COLUMN, group.name)
            row.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsEditable
                | Qt.ItemFlag.ItemIsDragEnabled
                | Qt.ItemFlag.ItemIsDropEnabled
            )
            row.setExpanded(not group.folded)
            return
        row.setText(NAME_COLUMN, entry.name)
        flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if not entry.is_latest:
            flags |= Qt.ItemFlag.ItemIsEditable | Qt.ItemFlag.ItemIsDragEnabled
        is_main = snapshots.main is entry
        # Qt's user-checkable flag is per row: every row but Main's can be ticked Main. The Overlay box of a
        # row that can't be an Overlay is disabled per cell (OVERLAY_ENABLED_ROLE, see _OverlayBoxDelegate).
        if not is_main:
            flags |= Qt.ItemFlag.ItemIsUserCheckable
        row.setFlags(flags)
        is_overlay = snapshots.is_overlay(entry.id)
        row.setCheckState(MAIN_COLUMN, Qt.CheckState.Checked if is_main else Qt.CheckState.Unchecked)
        row.setCheckState(OVERLAY_COLUMN, Qt.CheckState.Checked if is_overlay else Qt.CheckState.Unchecked)
        row.setToolTip(MAIN_COLUMN, "Main: the entry the plots show")
        overlay_enabled = not is_main and (is_overlay or snapshots.can_add_overlay())
        row.setData(OVERLAY_COLUMN, OVERLAY_ENABLED_ROLE, overlay_enabled)
        if is_main:
            row.setToolTip(OVERLAY_COLUMN, "Main can't be an Overlay")
        elif not is_overlay and not snapshots.can_add_overlay():
            row.setToolTip(OVERLAY_COLUMN, OVERLAY_LIMIT_TOOLTIP)
        else:
            row.setToolTip(OVERLAY_COLUMN, "Overlay: draw over Main")
        name_tips = ["Latest: the most recent solve"] if entry.is_latest else []
        if entry.is_measurement:
            name_tips.extend(_measurement_tooltip_lines(entry))
        elif entry.content.compact:
            name_tips.append(COMPACT_TOOLTIP)
        row.setToolTip(NAME_COLUMN, "\n".join(name_tips))
        row.setIcon(NAME_COLUMN, self._measurement_icon() if entry.is_measurement else QIcon())

    def _measurement_icon(self) -> QIcon:
        return self.style().standardIcon(QStyle.StandardPixmap.SP_FileDialogDetailedView)

    def _group_row(self, group: SnapshotGroup) -> QTreeWidgetItem:
        row = QTreeWidgetItem(["", "", "", ""])
        row.setData(NAME_COLUMN, ID_ROLE, group.id)
        self._update_row(row)
        return row

    def _all_items(self):
        for index in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(index)
            yield top
            for child in range(top.childCount()):
                yield top.child(child)

    def _update_actions(self) -> None:
        entry = self.current_entry()
        main = self.controller.snapshots.main
        group = self.current_group()
        self.rename_action.setEnabled(group is not None or (entry is not None and not entry.is_latest))
        self.ungroup_action.setEnabled(group is not None)
        self.delete_action.setEnabled(entry is not None and not entry.is_latest and entry is not main)
        self.reduce_action.setEnabled(
            entry is not None and not entry.is_latest and not entry.content.compact and not entry.is_measurement
        )
        self.restore_action.setEnabled(entry is not None and self.controller.can_restore_inputs(entry.id))
        self.edit_measurement_action.setEnabled(entry is not None and entry.is_measurement)
        editable = entry is not None and self.controller.snapshots.can_edit_channel_settings(entry.id)
        self.edit_channel_settings_action.setEnabled(editable)
        if entry is None or (editable and not entry.is_latest):
            tooltip = ""
        else:
            tooltip = (
                EDIT_LATEST_CHANNEL_SETTINGS_TOOLTIP if entry.is_latest else EDIT_CHANNEL_SETTINGS_DISABLED_TOOLTIP
            )
        self.edit_channel_settings_action.setToolTip(tooltip)
        has_entries = bool(self.controller.snapshots.entries_in_list_order())
        self.add_measurement_button.setEnabled(has_entries)
        self.add_measurement_button.setToolTip(
            ADD_MEASUREMENT_TOOLTIP if has_entries else ADD_MEASUREMENT_DISABLED_TOOLTIP
        )

    # -- user actions ---------------------------------------------------------

    def _copy_latest(self) -> None:
        entry = self.controller.copy_latest()
        item = self.item_for(entry.id)
        if item is not None:
            self.tree.setCurrentItem(item)

    def _edit_current_measurement(self) -> None:
        entry = self.current_entry()
        if entry is not None and entry.is_measurement:
            self.edit_measurement_requested.emit(entry.id)

    def _edit_current_channel_settings(self) -> None:
        entry = self.current_entry()
        if entry is not None:
            self.edit_channel_settings_requested.emit(entry.id)

    def _rename_current(self) -> None:
        item = self.tree.currentItem()
        if item is not None and item.flags() & Qt.ItemFlag.ItemIsEditable:
            self.tree.editItem(item, NAME_COLUMN)

    def _delete_current(self) -> None:
        entry = self.current_entry()
        if entry is None:
            return
        try:
            self.controller.delete(entry.id)
        except SnapshotRuleError:
            self.refresh()

    def _reduce_current(self) -> None:
        entry = self.current_entry()
        if entry is None:
            return
        try:
            self.controller.reduce_to_compact(entry.id)
        except SnapshotRuleError:
            pass
        self.refresh()

    def _on_new_snapshots_changed(self, text: str) -> None:
        if not self._refreshing:
            self.controller.set_compact_new_snapshots(text == COMPACT)

    def _restore_current(self) -> None:
        entry = self.current_entry()
        if entry is not None:
            self.controller.restore_inputs(entry.id)

    def _on_item_changed(self, item: QTreeWidgetItem, column: int) -> None:
        if self._refreshing:
            return
        entry_id = item.data(NAME_COLUMN, ID_ROLE)
        try:
            if column == NAME_COLUMN and self._is_group_row(item):
                self.controller.rename_group(entry_id, item.text(NAME_COLUMN))
            elif column == NAME_COLUMN:
                self.controller.rename(entry_id, item.text(NAME_COLUMN))
            elif column == OVERLAY_COLUMN:
                self.controller.set_overlay(entry_id, item.checkState(OVERLAY_COLUMN) == Qt.CheckState.Checked)
            elif column == MAIN_COLUMN:
                self._on_main_ticked(entry_id, item.checkState(MAIN_COLUMN) == Qt.CheckState.Checked)
            else:
                return
        except (SnapshotRuleError, KeyError):
            pass
        # Re-render so a refused or empty edit shows the list's state again (a no-op edit emits nothing).
        self.refresh()

    def _new_group(self) -> None:
        entry = self.current_entry()
        members = () if entry is None or entry.is_latest else (entry.id,)
        group = self.controller.create_group(NEW_GROUP_NAME, members)
        item = self.item_for(group.id)
        if item is not None:
            self.tree.setCurrentItem(item)
            self.tree.editItem(item, NAME_COLUMN)

    def _ungroup_current(self) -> None:
        group = self.current_group()
        if group is not None:
            self.controller.ungroup(group.id)

    def _on_folded(self, item: QTreeWidgetItem, folded: bool) -> None:
        if not self._refreshing and self._is_group_row(item):
            self.controller.set_group_folded(item.data(NAME_COLUMN, ID_ROLE), folded)

    def _on_drop(self, dragged: QTreeWidgetItem, target: QTreeWidgetItem | None, where: DropPosition) -> bool:
        """Turn a drop into a list move; False when the list rules refuse it."""
        target_id = None if target is None else target.data(NAME_COLUMN, ID_ROLE)
        try:
            self.controller.move_relative(dragged.data(NAME_COLUMN, ID_ROLE), target_id, where)
        except (SnapshotRuleError, KeyError):
            return False
        return True

    def _is_group_row(self, item: QTreeWidgetItem) -> bool:
        try:
            self.controller.snapshots.group(item.data(NAME_COLUMN, ID_ROLE))
        except KeyError:
            return False
        return True

    def _on_main_ticked(self, entry_id: str, checked: bool) -> None:
        """Ticking makes the entry Main; Main can't be unticked (the refresh after this restores the tick)."""
        if checked:
            self.controller.set_main(entry_id)

    def _show_context_menu(self, position: QPoint) -> None:
        item = self.tree.itemAt(position)
        if item is None:
            return
        self.tree.setCurrentItem(item)
        menu = QMenu(self)
        menu.addActions(self.context_menu_actions(item))
        menu.exec(self.tree.viewport().mapToGlobal(position))


def _measurement_tooltip_lines(entry: SnapshotEntry) -> list[str]:
    """Where the Measurement's channel settings come from, then each plane taken from the other plane."""
    lines = [f"Channel settings from '{entry.content.measurement.source_name}'"]
    notes = getattr(entry.content.results.get("live_dataset"), "channel_notes", {})
    for channel, channel_notes in notes.items():
        lines.extend(f"{channel}: {note}" for note in channel_notes if note.kind is NoteKind.SUBSTITUTED)
    return lines
