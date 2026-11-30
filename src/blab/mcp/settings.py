"""MCP profile shared by the desktop and Qt-free launchers."""

from __future__ import annotations

import json
import os
import secrets
import shlex
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from platformdirs import user_config_path

HOST = "127.0.0.1"
DEFAULT_PORT = 8766
MCP_PATH = "/mcp"
INSTALL_PATH = "/install-mcp.txt"


def stdio_args() -> tuple[str, ...]:
    if not os.environ.get("BLAB_PACKAGED_BACKENDS"):
        return ("blab", "mcp", "--transport", "stdio")

    python = Path(sys.executable)

    if sys.platform == "win32":
        python = python.with_name("python.exe")

    return (str(python), "-I", "-m", "blab.desktop_runtime", "--cli", "mcp", "--transport", "stdio")


def stdio_command() -> str:
    args = stdio_args()
    return subprocess.list2cmdline(args) if sys.platform == "win32" else shlex.join(args)


def profile_path() -> Path:
    override = os.environ.get("BLAB_MCP_SETTINGS")
    return Path(override) if override else user_config_path("Boundary Lab", appauthor=False) / "mcp.json"


@dataclass(frozen=True)
class McpSettings:
    enabled: bool = False
    stdio: bool = True
    http: bool = True
    port: int = DEFAULT_PORT
    token: str = field(default="", repr=False)

    def __post_init__(self):
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("MCP port must be between 1 and 65535.")

        if any(type(value) is not bool for value in (self.enabled, self.stdio, self.http)):
            raise ValueError("MCP transport settings must be booleans.")

        if not isinstance(self.token, str) or (
            self.token and (not self.token.isascii() or not self.token.isprintable())
        ):
            raise ValueError("Invalid MCP bearer token.")

    @property
    def url(self) -> str:
        return f"{self._http_origin}{MCP_PATH}"

    @property
    def setup_url(self) -> str:
        return f"{self._http_origin}{INSTALL_PATH}"

    @property
    def _http_origin(self) -> str:
        return f"http://{HOST}:{self.port}"

    def with_new_token(self) -> McpSettings:
        return replace(self, token=secrets.token_urlsafe(32))


def load_settings() -> McpSettings:
    try:
        payload = json.loads(profile_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return McpSettings()
    return McpSettings(**payload)


def save_settings(settings: McpSettings) -> None:
    path = profile_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".mcp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(asdict(settings), stream)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
