import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent
from PySide6.QtWidgets import QApplication, QWidget

from blab.ui.dialogs import MeshDropTable
from blab.ui.main_window import AthScriptEditor

_APP = QApplication.instance() or QApplication([])


class _MimeData:
    def __init__(self, urls: list[QUrl]):
        self._urls = urls

    def hasUrls(self) -> bool:
        return bool(self._urls)

    def urls(self) -> list[QUrl]:
        return self._urls


class _DropEvent:
    def __init__(self, paths: list[Path]):
        self._mime_data = _MimeData([QUrl.fromLocalFile(str(path)) for path in paths])

    def mimeData(self) -> _MimeData:
        return self._mime_data


class _FileDropWidget(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.dropped = []

    def dragEnterEvent(self, event):  # noqa: N802 - Qt override
        event.acceptProposedAction()

    def dragMoveEvent(self, event):  # noqa: N802 - Qt override
        event.acceptProposedAction()

    def dropEvent(self, event):  # noqa: N802 - Qt override
        self.dropped.extend(event.mimeData().urls())
        event.acceptProposedAction()


def _send_file_drop(widget, path):
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path))])
    args = (Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    for event_type in (QDragEnterEvent, QDragMoveEvent, QDropEvent):
        event = event_type(QPointF(), *args)
        QApplication.sendEvent(widget, event)
        assert event.isAccepted()
    QApplication.processEvents()


@pytest.mark.parametrize("filename", ["speaker.BLAB", "speaker.blab.json"])
def test_project_drop_in_mesh_preview_uses_normal_project_open(main_window, tmp_path, monkeypatch, filename):
    viewer = _FileDropWidget(main_window.preview)
    workflow = main_window.project_workflow
    pending = []
    prompts = []

    def confirm(action):
        prompts.append(action)
        return True

    monkeypatch.setattr(workflow, "_load_project_from_path", pending.append)
    monkeypatch.setattr(workflow, "confirm_unsaved_project_changes", confirm)

    project = tmp_path / filename
    _send_file_drop(viewer, project)

    assert prompts == ["open_project"]
    assert pending == [project]
    assert viewer.dropped == []

    mesh = tmp_path / "speaker.msh"
    _send_file_drop(viewer, mesh)
    assert viewer.dropped == [QUrl.fromLocalFile(str(mesh))]
    assert pending == [project]


def test_project_drop_in_editor_respects_cancelling_the_unsaved_prompt(main_window, tmp_path, monkeypatch):
    editor = main_window.editor_pages.currentWidget()
    workflow = main_window.project_workflow
    pending = []
    monkeypatch.setattr(workflow, "_load_project_from_path", pending.append)
    monkeypatch.setattr(workflow, "confirm_unsaved_project_changes", lambda _action: False)

    content = editor.toPlainText()
    _send_file_drop(editor.viewport(), tmp_path / "speaker.blab")

    assert editor.toPlainText() == content
    assert pending == []


def test_ath_script_editor_accepts_cfg_drop_path(tmp_path: Path) -> None:
    cfg_path = tmp_path / "waveguide.CFG"
    txt_path = tmp_path / "notes.txt"

    assert AthScriptEditor._cfg_drop_path(_DropEvent([txt_path, cfg_path])) == cfg_path
    assert AthScriptEditor._cfg_drop_path(_DropEvent([txt_path])) is None


def test_mesh_drop_table_filters_msh_paths(tmp_path: Path) -> None:
    mesh_path = tmp_path / "cabinet.MSH"
    cfg_path = tmp_path / "waveguide.cfg"

    assert MeshDropTable._msh_drop_paths(_DropEvent([cfg_path, mesh_path])) == [mesh_path]
    assert MeshDropTable._msh_drop_paths(_DropEvent([cfg_path])) == []


def test_dropping_a_config_on_a_tab_reaches_the_project_workflow(main_window, tmp_path: Path) -> None:
    """The drop handlers are wired to the window, not to the controller.

    Nothing else covers this path, and it is only reachable by dragging a file
    onto a tab — so when the import moved to a controller, the stale call it
    left behind would have raised AttributeError in front of a user rather
    than in the suite.
    """
    from blab.generators.ath import ath_source_text

    cfg_path = tmp_path / "dropped.cfg"
    cfg_path.write_text("Source.Shape = 1;\n", encoding="utf-8")

    main_window.import_config_path(cfg_path)

    # A fresh project already has an active design, so the drop replaces its
    # source rather than adding a second one.
    active = main_window.active_generator_document()
    assert active is not None
    assert "Source.Shape = 1;" in ath_source_text(active)


def test_empty_design_tabs_keep_add_drop_target(main_window) -> None:
    window = main_window
    window.generator_documents = ()
    window.active_generator_document_id = None

    window.rebuild_generator_document_tabs()

    assert window.editor_tabs.count() == 1
    assert isinstance(window.editor_pages.widget(0), AthScriptEditor)
    assert window.editor_pages.widget(0).isReadOnly()
