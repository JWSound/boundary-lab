"""Controls for the local MCP application profile."""

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QToolTip,
    QWidget,
)

from blab.mcp.settings import McpSettings, stdio_command


class McpPreferences(QGroupBox):
    def __init__(self, settings: McpSettings, status, parent=None):
        super().__init__("MCP", parent)
        self.initial = settings
        self.current_status = status
        self.master = QCheckBox("Enable MCP")
        self.stdio = QCheckBox("stdio")
        self.http = QCheckBox("Streamable HTTP")
        self.port = QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(settings.port)
        self.command = QLineEdit(stdio_command())
        self.url = QLineEdit(settings.url)
        self.setup_url = QLineEdit(settings.setup_url)
        self.setup_url.setAccessibleName("Setup instructions URL")
        self.copy_prompt = QLabel(
            '<a href="copy-prompt">Click here</a> to copy a prompt to set this up in your favorite agent.'
        )
        self.copy_prompt.setTextFormat(Qt.RichText)
        self.copy_prompt.setWordWrap(True)
        # Reserve both lines when the dialog is resized to its minimum width.
        self.copy_prompt.setMinimumHeight(2 * self.copy_prompt.fontMetrics().lineSpacing())
        self.copy_prompt.setTextInteractionFlags(Qt.LinksAccessibleByMouse | Qt.LinksAccessibleByKeyboard)
        self.copy_prompt.linkActivated.connect(self._copy_setup_prompt)
        self.token = QLineEdit(settings.token)
        self.token.setEchoMode(QLineEdit.Password)
        for field in (self.command, self.url, self.setup_url, self.token):
            field.setReadOnly(True)

        self.status = QLabel()
        self.status.setWordWrap(True)
        self.copy_command = self._copy_button("Copy command", self.command)
        self.copy_url = self._copy_button("Copy URL", self.url)
        self.copy_token = self._copy_button("Copy token", self.token)
        self.regenerate = QPushButton("Regenerate")
        self.regenerate.clicked.connect(self._regenerate)

        form = QFormLayout(self)
        form.addRow(self.master)
        form.addRow(self.stdio, self._row(self.command, self.copy_command))
        form.addRow(self.http)
        form.addRow("Port", self._row(self.port, QLabel("This computer only"), stretch=True))
        form.addRow("Endpoint", self._row(self.url, self.copy_url))
        form.addRow("Setup instructions", self.setup_url)
        form.addRow(self.copy_prompt)
        form.addRow("Token", self._row(self.token, self.copy_token, self.regenerate))
        form.addRow("HTTP status", self.status)

        self.master.setChecked(settings.enabled)
        self.stdio.setChecked(settings.stdio)
        self.http.setChecked(settings.http)
        for toggle in (self.master, self.stdio, self.http):
            toggle.toggled.connect(self._refresh)
        self.port.valueChanged.connect(self._refresh)
        self.status_timer = QTimer(self)
        self.status_timer.setInterval(250)
        self.status_timer.timeout.connect(self._refresh_status)
        self.status_timer.start()
        self._refresh()

    @staticmethod
    def _row(*widgets, stretch=False):
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        for widget in widgets:
            layout.addWidget(widget)
        if stretch:
            layout.addStretch()
        return row

    @staticmethod
    def _copy_button(label, field):
        button = QPushButton(label)
        button.clicked.connect(lambda: QGuiApplication.clipboard().setText(field.text()))
        return button

    def _copy_setup_prompt(self):
        QGuiApplication.clipboard().setText(
            f"Read the local setup instructions at {self.setup_url.text()} "
            "and use them to configure Boundary Lab in this agent's MCP settings."
        )
        QToolTip.showText(self.copy_prompt.mapToGlobal(self.copy_prompt.rect().bottomLeft()), "Prompt copied.")

    def _regenerate(self):
        self.token.setText(self.settings().with_new_token().token)
        self._refresh()

    def settings(self) -> McpSettings:
        return McpSettings(
            enabled=self.master.isChecked(),
            stdio=self.stdio.isChecked(),
            http=self.http.isChecked(),
            port=self.port.value(),
            token=self.token.text(),
        )

    def mark_applied(self):
        self.initial = self.settings()
        self._refresh_status()

    def _refresh(self):
        draft = self.settings()
        http_enabled = draft.enabled and draft.http
        if http_enabled and not draft.token:
            draft = draft.with_new_token()
            self.token.setText(draft.token)

        self.url.setText(draft.url)
        self.setup_url.setText(draft.setup_url)
        for widget in (self.stdio, self.http):
            widget.setEnabled(draft.enabled)
        for widget in (self.command, self.copy_command):
            widget.setEnabled(draft.enabled and draft.stdio)
        for widget in (self.port, self.url, self.copy_url, self.token, self.copy_token, self.regenerate):
            widget.setEnabled(http_enabled)

        self._refresh_status()

    def _refresh_status(self):
        draft = self.settings()
        status = self.current_status()

        if draft != self.initial and ((draft.enabled and draft.http) or status != "Off"):
            status = f"{status}. Changes apply when saved."
        self.status.setText(status)
