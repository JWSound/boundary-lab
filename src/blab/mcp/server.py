"""Standard stdio and Streamable HTTP Model Context Protocol transports."""

from __future__ import annotations

import argparse
import hmac
import inspect
import json
import os
import socket
import sys
from collections.abc import Callable
from functools import partial, wraps
from threading import Thread
from typing import TYPE_CHECKING

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecurityMiddleware, TransportSecuritySettings

from blab.mcp.settings import DEFAULT_PORT, HOST, INSTALL_PATH, MCP_PATH, McpSettings, load_settings, stdio_args

if TYPE_CHECKING:
    from blab.mcp.tools import Tools


def build_server(operations: Tools, allowed: Callable[[], bool], port: int | None = None):
    security = None
    if port is not None:
        security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=[f"{HOST}:{port}", f"localhost:{port}"],
            allowed_origins=[f"http://{HOST}:{port}", f"http://localhost:{port}"],
        )

    server = FastMCP(
        "Boundary Lab",
        host=HOST,
        port=port or DEFAULT_PORT,
        streamable_http_path=MCP_PATH,
        stateless_http=True,
        json_response=True,
        transport_security=security,
    )

    def wrap(method):
        @wraps(method)
        async def call(*args, **kwargs):
            if not allowed():
                raise ValueError("MCP access is disabled.")
            return await anyio.to_thread.run_sync(partial(method, *args, **kwargs))

        call.__signature__ = inspect.signature(method, eval_str=True)
        return call

    # Discover tool methods on the class so bound instance callbacks stay private.
    for name, _ in inspect.getmembers(type(operations), predicate=inspect.isfunction):
        if name.startswith("_") or name == "close" or (name.startswith("desktop_") and not operations.desktop):
            continue
        server.add_tool(wrap(getattr(operations, name)), name=name)

    return server


def build_http_app(
    operations: Tools,
    settings: McpSettings,
    allowed: Callable[[], bool],
    stdio_enabled: Callable[[], bool] | None = None,
):
    from starlette.requests import Request
    from starlette.responses import PlainTextResponse

    server = build_server(operations, allowed, settings.port)
    security = TransportSecurityMiddleware(server.settings.transport_security)

    @server.custom_route(INSTALL_PATH, methods=["GET"], include_in_schema=False)
    async def setup_instructions(request: Request):
        rejected = await security.validate_request(request)

        if rejected is not None:
            return rejected

        text = (
            "Boundary Lab MCP setup\n\n"
            "Use your client's MCP configuration format to add a server named boundary-lab.\n"
            "For access to the running Boundary Lab window, choose Streamable HTTP.\n"
            f"Endpoint: {settings.url}\n"
            "Authorization: Bearer <token>\n"
            "Ask the user for the token from Boundary Lab Preferences → MCP → Copy token. "
            "Store it in the client's secret storage if supported.\n"
            "The client must be able to reach this computer's loopback interface. "
            "Keep Boundary Lab open while using HTTP.\n"
        )

        include_stdio = stdio_enabled() if stdio_enabled is not None else settings.stdio

        if include_stdio:
            command, *args = stdio_args()
            text += (
                "\nFor headless use, this profile also supports stdio. Configure the command and arguments below. "
                "No token is needed for stdio.\n"
                f"Command: {json.dumps(command, ensure_ascii=False)}\n"
                f"Arguments: {json.dumps(args, ensure_ascii=False)}\n"
            )

        text += "\nAfter applying the configuration, connect and list the MCP tools to verify it.\n"
        return PlainTextResponse(text, headers={"Cache-Control": "no-store"})

    return authenticated_http(server.streamable_http_app(), settings, allowed)


def authenticated_http(app, settings, allowed):
    from starlette.responses import PlainTextResponse

    expected = f"Bearer {settings.token}".encode("ascii")

    async def protected(scope, receive, send):
        # Forward the ASGI lifespan so the SDK can initialize its session manager.
        if scope["type"] == "http":
            if not allowed():
                response = PlainTextResponse("MCP access is disabled.", status_code=503)
                await response(scope, receive, send)
                return

            # Only the read-only setup instructions can be fetched without a token.
            setup_request = scope["path"] == INSTALL_PATH and scope["method"] in ("GET", "HEAD")
            headers = dict(scope["headers"])

            if not setup_request and not hmac.compare_digest(headers.get(b"authorization", b""), expected):
                response = PlainTextResponse(
                    "MCP bearer token required.",
                    status_code=401,
                    headers={"WWW-Authenticate": "Bearer"},
                )
                await response(scope, receive, send)
                return
        await app(scope, receive, send)

    return protected


class HttpListener:
    def __init__(self, settings: McpSettings, desktop, *, stdio_enabled: Callable[[], bool] | None = None):
        import uvicorn

        from blab.mcp.tools import Tools

        if not settings.token:
            raise ValueError("Streamable HTTP requires a bearer token.")

        self.active = True
        self.operations = Tools(desktop)
        app = build_http_app(self.operations, settings, lambda: self.active, stdio_enabled)
        self.server = uvicorn.Server(
            uvicorn.Config(
                app,
                host=HOST,
                port=settings.port,
                log_level="warning",
                access_log=False,
                proxy_headers=False,
                timeout_graceful_shutdown=2,
            )
        )
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.thread = Thread(target=self._serve, name="Boundary Lab MCP", daemon=True)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.socket.bind((HOST, settings.port))
            self.socket.listen()
            self.thread.start()
        except BaseException:
            self.socket.close()
            self.operations.close()
            raise

    def _serve(self):
        try:
            self.server.run(sockets=[self.socket])
        finally:
            self.active = False
            self.socket.close()

    @property
    def listening(self):
        return self.active and self.server.started and self.thread.is_alive()

    def close(self):
        self.active = False
        self.server.should_exit = True
        self.operations.close()
        self.thread.join(timeout=3)


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description=__doc__)
    parser.add_argument("--transport", required=True, choices=["stdio"])
    parser.parse_args(argv)

    def allowed():
        settings = load_settings()
        return settings.enabled and settings.stdio

    try:
        enabled = allowed()
    except (ValueError, OSError, TypeError) as error:
        parser.error(f"Could not read MCP preferences: {error}")

    if not enabled:
        parser.error("Enable MCP and stdio in Boundary Lab Preferences.")

    from mcp.server.stdio import stdio_server

    async def run(protocol):
        from blab.mcp.tools import Tools

        operations = Tools()
        server = build_server(operations, allowed)._mcp_server
        try:
            async with stdio_server(stdout=anyio.wrap_file(protocol)) as (reader, writer):
                await server.run(reader, writer, server.create_initialization_options())
        finally:
            operations.close()

    # Native Gmsh and solver dependencies may write to file descriptor 1.
    # Keep that output on stderr while the SDK owns a separate protocol stream.
    sys.stdout.flush()
    stdout_fd = sys.stdout.fileno()
    original = os.dup(stdout_fd)
    with os.fdopen(original, "w", encoding="utf-8", newline="\n") as protocol:
        os.dup2(sys.stderr.fileno(), stdout_fd)
        try:
            anyio.run(run, protocol)
        finally:
            sys.stdout.flush()
            os.dup2(protocol.fileno(), stdout_fd)
