"""Boundary Lab MCP protocol and project-session regressions."""

import asyncio
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

import httpx
import pytest
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from blab.mcp.server import authenticated_http, build_http_app, build_server
from blab.mcp.settings import McpSettings, load_settings, save_settings
from blab.mcp.tools import Tools
from blab.paths import APP_ROOT


def test_mcp_stdio_round_trip_and_enable_switch(tmp_path, monkeypatch):
    profile = tmp_path / "mcp.json"
    monkeypatch.setenv("BLAB_MCP_SETTINGS", str(profile))
    save_settings(McpSettings(enabled=True, http=False))
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "blab.cli", "mcp", "--transport", "stdio"],
        env={
            "BLAB_MCP_SETTINGS": str(profile),
            "PYTHONPATH": os.pathsep.join(str(Path(entry or ".").resolve()) for entry in sys.path),
        },
    )

    async def check():
        async with stdio_client(params) as (reader, writer), ClientSession(reader, writer) as client:
            await client.initialize()
            names = {tool.name for tool in (await client.list_tools()).tools}
            assert {
                "project_open",
                "project_validate",
                "generator_start",
                "results_report",
                "job_list",
                "solve_batch",
                "results_directivity",
            } <= names
            assert "desktop_action" not in names
            new = await client.call_tool("project_new", {"directory": str(tmp_path)})
            assert not new.isError
            assert new.structuredContent["project"]["generator_documents"]
            save_settings(replace(load_settings(), enabled=False))
            blocked = await client.call_tool("project_new", {})
            assert blocked.isError
            assert "disabled" in blocked.content[0].text

    asyncio.run(check())


def test_mcp_streamable_http_desktop_access_and_request_validation():
    settings = McpSettings(enabled=True, token="test-profile-token")
    operations = Tools(lambda action, args: {"action": action, "args": args})
    server = build_server(operations, lambda: True, settings.port)
    http = server.streamable_http_app()
    app = authenticated_http(http, settings, lambda: True)

    async def check():
        transport = httpx.ASGITransport(app=app)
        async with (
            http.router.lifespan_context(http),
            httpx.AsyncClient(
                transport=transport, headers={"Authorization": f"Bearer {settings.token}"}
            ) as http_client,
        ):
            denied = await http_client.post(settings.url, headers={"Authorization": "Bearer invalid"})
            assert denied.status_code == 401
            for headers, status in (({"Origin": "http://example.test"}, 403), ({"Host": "example.test"}, 421)):
                denied = await http_client.post(settings.url, json={}, headers=headers)
                assert denied.status_code == status

            async with (
                streamable_http_client(settings.url, http_client=http_client) as (reader, writer, _),
                ClientSession(reader, writer) as client,
            ):
                await client.initialize()
                result = await client.call_tool("desktop_inspect", {})
                assert result.structuredContent == {"action": "inspect", "args": {}}
                invalid = await client.call_tool(
                    "desktop_action", {"action": "project_new", "arguments": {"discard": "false"}}
                )
                assert invalid.isError

    try:
        asyncio.run(check())
    finally:
        operations.close()


def test_mcp_setup_instructions_are_local_read_only_and_contain_no_token(monkeypatch):
    monkeypatch.delenv("BLAB_PACKAGED_BACKENDS", raising=False)
    settings = McpSettings(enabled=True, port=9021, token="private-profile-token")
    operations = Tools()
    allowed = True
    stdio_enabled = True
    app = build_http_app(operations, settings, lambda: allowed, lambda: stdio_enabled)

    async def check():
        nonlocal allowed, stdio_enabled

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport) as client:
            setup = await client.get(settings.setup_url)
            assert setup.status_code == 200
            assert setup.headers["content-type"] == "text/plain; charset=utf-8"
            assert setup.headers["cache-control"] == "no-store"
            assert settings.url in setup.text
            assert 'Arguments: ["mcp", "--transport", "stdio"]' in setup.text
            assert settings.token not in setup.text
            assert (await client.head(settings.setup_url)).status_code == 200
            assert (await client.post(settings.setup_url)).status_code == 401
            assert (await client.post(settings.url)).status_code == 401

            for headers, status in (({"Origin": "http://example.test"}, 403), ({"Host": "example.test"}, 421)):
                assert (await client.get(settings.setup_url, headers=headers)).status_code == status

            stdio_enabled = False
            setup = await client.get(settings.setup_url.replace("127.0.0.1", "localhost"))
            assert setup.status_code == 200
            assert "Arguments:" not in setup.text

            allowed = False
            assert (await client.get(settings.setup_url)).status_code == 503

    try:
        asyncio.run(check())
    finally:
        operations.close()


def test_project_revision_save_package_and_validate(tmp_path):
    operations = Tools()
    project = APP_ROOT / "examples/Simple_Sealed/simple_sealed.blab.json"
    initial = operations.project_open(str(project))
    session = initial["session_id"]
    changed = operations.project_update(session, initial["revision"], {"project_preferences": {"freq_count": 3}})
    assert changed["project"]["project_preferences"]["freq_count"] == 3
    with pytest.raises(ValueError, match="revision changed"):
        operations.project_update(session, initial["revision"], {"symmetry": "x"})

    report = operations.project_validate(
        session,
        changed["revision"],
        request={"frequencies_hz": [400, 500, 630]},
        backend="beat_cpu",
    )
    assert report["frequency_count"] == 3
    target = tmp_path / "example.blab"
    saved = operations.project_save(session, changed["revision"], str(target))
    assert not saved["modified"]
    opened = operations.project_open(str(target))
    assert opened["project"]["project_preferences"]["freq_count"] == 3


def test_mcp_vented_generator_commits_coupled_design(tmp_path, monkeypatch):
    import time

    import blab.mcp.geometry

    monkeypatch.setattr(blab.mcp.geometry, "working_runs_root", lambda: tmp_path)
    operations = Tools()
    initial = operations.project_new(str(tmp_path))
    session = initial["session_id"]
    updated = operations.design_add(
        session,
        initial["revision"],
        "Vented",
        provider_id="blab.vented_enclosure",
    )
    design = updated["project"]["generator_documents"][-1]
    described = operations.generator_describe_source(design["provider_id"], design["source"])
    assert described["front"]["driver_radius_m"] > 0
    started = operations.generator_start(session, updated["revision"], design["id"])
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            state = operations.job_status(started["job_id"])
            if state["state"] not in {"running", "cancelling"}:
                break
            time.sleep(0.05)
        assert state["state"] == "completed", state["error"] or state
        generated = operations.project_inspect(session)["project"]
        assert len(generated["physical_system"]["regions"]) == 2
        assert generated["generator_documents"][-1]["artifact"]["meshes"]
        assert len(operations.mesh_inspect(session)["meshes"]) == 2
    finally:
        operations.close()


def test_mcp_preferences_desktop_changes_are_draft(main_window):
    from blab.ui.dialogs import PreferencesDialog
    from blab.ui.mcp_actions import dispatch

    runtime = main_window.mcp_runtime
    assert runtime.status() == "Off"
    dialog = PreferencesDialog(main_window.preferences, main_window, mcp_runtime=runtime)
    panel = dialog.mcp_preferences
    panel.master.setChecked(True)
    panel.http.setChecked(False)
    panel.port.setValue(9021)
    assert panel.settings().enabled
    assert not load_settings().enabled
    runtime.apply(panel.settings())
    assert load_settings().enabled
    assert load_settings().port == 9021
    initial = dispatch(main_window, "project_inspect", {})
    updated = dispatch(
        main_window,
        "project_update",
        {
            "expected_revision": initial["revision"],
            "changes": {"project_preferences": {"freq_count": 7}},
        },
    )
    assert updated["project"]["project_preferences"]["freq_count"] == 7
    assert updated["modified"]
    assert dispatch(main_window, "inspect", {})["actions"]["plot"]
    dialog.deleteLater()


def test_mcp_preferences_apply_keeps_dialog_open_and_cancel_discards_new_edits(main_window):
    from PySide6.QtWidgets import QDialogButtonBox

    from blab.ui.dialogs import PreferencesDialog

    window = main_window
    dialog = PreferencesDialog(
        window.preferences,
        window,
        mcp_runtime=window.mcp_runtime,
        apply_changes=window._apply_preferences_changes,
    )
    panel = dialog.mcp_preferences
    buttons = dialog.findChild(QDialogButtonBox)
    dialog.show()

    try:
        dialog.field_cache_size_spin.setValue(768)
        panel.master.setChecked(True)
        panel.http.setChecked(False)
        panel.port.setValue(9021)
        applied = panel.settings()
        buttons.button(QDialogButtonBox.Apply).click()

        assert dialog.isVisible()
        assert window.preferences.field_cache_size_mb == 768
        assert load_settings() == applied
        assert panel.status.text() == "Off"

        dialog.field_cache_size_spin.setValue(512)
        panel.http.setChecked(True)
        panel.port.setValue(9022)
        assert "Changes apply when saved" in panel.status.text()
        buttons.button(QDialogButtonBox.Cancel).click()

        assert not dialog.isVisible()
        assert window.preferences.field_cache_size_mb == 768
        assert load_settings() == applied
    finally:
        dialog.close()
        dialog.deleteLater()


def test_mcp_runtime_reports_missing_python_dependencies(main_window, monkeypatch):
    import builtins

    original_import = builtins.__import__

    def import_without_mcp(name, *args, **kwargs):
        if name == "blab.mcp.server":
            raise ModuleNotFoundError("No module named 'mcp'", name="mcp")

        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_mcp)
    runtime = main_window.mcp_runtime
    runtime.apply(McpSettings(enabled=True, token="test-profile-token"))

    assert runtime.listener is None
    assert runtime.status().startswith("Could not start HTTP on port 8766.")
    assert "Python environment" in runtime.status()
    assert "No module named 'mcp'" in runtime.status()


def test_mcp_preferences_copies_a_prompt_before_http_is_listening(qapp):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QToolTip

    from blab.ui.mcp_preferences import McpPreferences

    settings = McpSettings(port=9021, token="private-profile-token")
    status = "Off"
    panel = McpPreferences(settings, lambda: status)
    panel.resize(470, panel.sizeHint().height())
    panel.show()
    qapp.processEvents()

    try:
        assert panel.setup_url.isReadOnly()
        assert panel.setup_url.text() == "http://127.0.0.1:9021/install-mcp.txt"
        assert panel.status.text() == "Off"
        assert panel.copy_prompt.isEnabled()
        QTest.mouseClick(panel.copy_prompt, Qt.LeftButton, pos=QPoint(10, panel.copy_prompt.height() // 2))
        prompt = qapp.clipboard().text()
        assert settings.setup_url in prompt
        assert "configure Boundary Lab" in prompt
        assert settings.token not in prompt
        assert QToolTip.text() == "Prompt copied."

        panel.master.setChecked(True)
        panel.port.setValue(9022)
        assert panel.setup_url.text() == "http://127.0.0.1:9022/install-mcp.txt"
        assert "Changes apply when saved" in panel.status.text()

        status = "Could not start HTTP on port 9021. Address already in use."
        panel._refresh_status()
        panel.setup_url.setFocus()
        QTest.keyClick(panel.setup_url, Qt.Key_Tab)
        assert panel.copy_prompt.hasFocus()
        QTest.keyClick(panel.copy_prompt, Qt.Key_Tab)
        QTest.keyClick(panel.copy_prompt, Qt.Key_Return)
        assert panel.setup_url.text() in qapp.clipboard().text()
    finally:
        QToolTip.hideText()
        panel.close()


def test_mcp_loopback_listener_reports_port_conflict_and_closes():
    import socket
    import time

    from blab.mcp.server import HttpListener

    with socket.socket() as bound:
        try:
            bound.bind(("127.0.0.1", 0))
        except PermissionError:
            pytest.skip("local sockets are restricted by the test sandbox")
        port = bound.getsockname()[1]
        bound.listen()
        settings = McpSettings(enabled=True, port=port, token="test-listener-token")
        with pytest.raises(OSError):
            HttpListener(settings, None)

    listener = HttpListener(settings, None)
    try:
        deadline = time.monotonic() + 3
        while not listener.listening and time.monotonic() < deadline:
            time.sleep(0.02)
        assert listener.listening
        assert listener.socket.getsockname() == ("127.0.0.1", port)
        assert httpx.post(settings.url, timeout=2, trust_env=False).status_code == 401
        setup = httpx.get(settings.setup_url, timeout=2, trust_env=False)
        assert setup.status_code == 200
        assert settings.url in setup.text
        assert settings.token not in setup.text
    finally:
        listener.close()
    assert not listener.thread.is_alive()
    assert not listener.listening


def test_mcp_solve_commits_results_and_embeds_them_in_project(tmp_path, monkeypatch):
    import time

    import numpy as np

    import blab.mcp.tools as mcp_tools
    from blab.headless import run_headless_solve
    from blab.solve_eta import WarmUpKey
    from blab.solve_results.model import HORIZONTAL_POLAR_PRESSURE_ID
    from blab.system_contract import QuantityResult, SystemFrequencyResult

    class Solver:
        def create_system_session(self, request):
            self.request = request
            return self

        def warm_up_key(self):
            return WarmUpKey("cpu", "test", "1", False)

        def solve_stream(self, *, stop_requested):
            output = next(item for item in self.request.outputs if item.id == "ui:exterior-pressure")
            channels = self.request.excitation_port_ids
            values = np.full((len(channels), len(output.options["points_m"])), 1 + 2j)
            self.request.status_callback("┌ Warning: BEAT GMRES stopped; falling back to the dense LU.")
            self.request.status_callback("└ @ BeatEngineDenseSolve.jl:1069")
            for frequency in self.request.frequencies_hz:
                if stop_requested():
                    return
                yield SystemFrequencyResult(
                    freq_hz=frequency,
                    excitation_port_ids=channels,
                    quantities=(
                        QuantityResult(
                            id=output.id,
                            quantity=output.quantity,
                            unit="Pa",
                            values=values,
                            axes=("excitation", "observation"),
                        ),
                    ),
                )

        def stop(self):
            pass

    monkeypatch.setattr(
        mcp_tools,
        "run_headless_solve",
        lambda *args, **kwargs: run_headless_solve(*args, **(kwargs | {"backend": Solver()})),
    )
    monkeypatch.setattr(mcp_tools, "working_runs_root", lambda: tmp_path / "runs")
    operations = Tools()
    project = operations.project_open(str(APP_ROOT / "examples/Simple_Sealed/simple_sealed.blab.json"))
    session, revision = project["session_id"], project["revision"]
    output = str(tmp_path / "run")
    started = operations.solve_start(
        session,
        revision,
        output,
        request={"frequencies_hz": [400, 500]},
        backend="beat_cpu",
    )
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            job = operations.job_status(started["job_id"])
            if job["state"] != "running":
                break
            time.sleep(0.02)
        assert job["state"] == "completed", job["error"]
        assert "dense LU" in job["progress"]["warning"]
        result = operations.results_query(output, HORIZONTAL_POLAR_PRESSURE_ID, [400], {"observation": 0})
        assert result["samples"][0]["values"]["imag"] == [2]
        output_file = tmp_path / "on-axis.png"
        operations.results_report(output, "on-axis-frequency-response", format="png", output_path=str(output_file))
        assert output_file.read_bytes().startswith(b"\x89PNG")
        project_path = str(tmp_path / "result.blab")
        operations.project_save(session, revision, project_path, include_results=True)
        opened = operations.project_open(project_path)
        result = operations.session_results(opened["session_id"], HORIZONTAL_POLAR_PRESSURE_ID, 400)
        assert result["values"]["real"][0][0] == 1

        directivity = operations.results_directivity(project_path, [404], [-40, 40])
        sample = directivity["samples"][0]
        assert sample["frequency_hz"] == 400
        assert sample["horizontal"]["relative_db"] == pytest.approx([0, 0])
        assert sample["horizontal"]["beamwidth_deg"] is None
        assert operations.results_directivity(output, [404], [-40, 40])["samples"] == [sample]

        base = operations.project_open(str(APP_ROOT / "examples/Simple_Sealed/simple_sealed.blab.json"))
        base = operations.project_update(
            base["session_id"],
            base["revision"],
            {
                "project_preferences": {"freq_count": 2, "freq_min_hz": 400, "freq_max_hz": 500},
            },
        )
        items = [
            mcp_tools.SolveBatchItem(
                session_id=base["session_id"],
                expected_revision=base["revision"],
                project_output=str(tmp_path / filename),
            )
            for filename in ("batch-first.blab", "batch-second.blab")
        ]
        batch = operations.solve_batch(items, backend="beat_cpu")
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            batch = operations.job_status(batch["job_id"])

            if batch["state"] != "running":
                break
            time.sleep(0.02)
        assert batch["state"] == "completed", batch
        assert operations.job_list()["jobs"][0] == batch
        for item, row in zip(items, batch["result"]["items"], strict=True):
            assert row["state"] == "completed" and row["progress"]["solved_count"] == 2
            reopened = operations.project_open(item.project_output)
            assert operations.session_results(reopened["session_id"])["completion_mask"] == [True, True]
    finally:
        operations.close()


def test_directivity_uses_connected_beam_and_complex_channel_sum():
    from types import SimpleNamespace

    import numpy as np

    from blab.mcp.solution import directivity_summary
    from blab.polar_channels import PolarChannelBasis

    axes = np.array([-90, -60, -30, 0, 30, 60, 90])
    hf = 10 ** (np.array([3, -12, -6, 0, -6, -12, 3]) / 20) * (1 + 1j)
    pressures = np.array([[hf, -hf / 2]])
    basis = PolarChannelBasis(np.array([3000]), axes, ("HF", "MF"), pressures, pressures)
    dataset = SimpleNamespace(results=True, polar_channel_basis=lambda: basis, polar_observation_distance_m=1.0)
    total = directivity_summary(dataset, [3040], [0, 45], None)["samples"][0]["horizontal"]
    single = directivity_summary(dataset, [3040], [0, 45], ["HF"])["samples"][0]["horizontal"]
    assert total["beamwidth_deg"] == pytest.approx(60)
    assert total["pressure_pa"]["real"][0] == pytest.approx(0.5)
    assert total["on_axis_db_spl"] - single["on_axis_db_spl"] == pytest.approx(-6.0206)
    assert total["relative_db"][1] == pytest.approx(20 * np.log10(abs((hf[4] + hf[5]) / (2 * hf[3]))))


def test_solve_batch_cancel_leaves_pending_projects_unstarted(tmp_path, monkeypatch):
    import time
    from threading import Event

    from blab.mcp.tools import SolveBatchItem

    operations = Tools()
    project = operations.project_new(str(tmp_path))
    active = Event()
    calls = []

    def interruptible(path, payload, output, *, stop_requested, **options):
        calls.append(output)
        active.set()
        deadline = time.monotonic() + 5
        while not stop_requested() and time.monotonic() < deadline:
            time.sleep(0.01)
        return {"status": "interrupted"}

    monkeypatch.setattr(operations, "_solve_snapshot", interruptible)
    items = [
        SolveBatchItem(
            session_id=project["session_id"],
            expected_revision=project["revision"],
            project_output=str(tmp_path / filename),
        )
        for filename in ("first.blab", "second.blab")
    ]
    try:
        job_id = operations.solve_batch(items)["job_id"]
        assert active.wait(5)
        operations.job_cancel(job_id)
        deadline = time.monotonic() + 5
        while (job := operations.job_status(job_id))["state"] == "cancelling" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert job["state"] == "cancelled"
        assert [row["state"] for row in job["result"]["items"]] == ["cancelled", "cancelled"]
        assert len(calls) == 1
        assert not list(tmp_path.iterdir())
    finally:
        operations.close()


def test_mcp_http_operates_on_the_actual_desktop_session(main_window, qapp):
    import socket
    import time
    from concurrent.futures import ThreadPoolExecutor

    with socket.socket() as reserve:
        try:
            reserve.bind(("127.0.0.1", 0))
        except PermissionError:
            pytest.skip("local sockets are restricted by the test sandbox")
        port = reserve.getsockname()[1]

    settings = McpSettings(enabled=True, port=port).with_new_token()
    runtime = main_window.mcp_runtime
    runtime.apply(settings)

    async def exercise():
        headers = {"Authorization": f"Bearer {settings.token}"}
        async with (
            httpx.AsyncClient(headers=headers, timeout=4, trust_env=False) as http_client,
            streamable_http_client(settings.url, http_client=http_client) as (reader, writer, _),
            ClientSession(reader, writer) as client,
        ):
            await client.initialize()
            tools = {tool.name for tool in (await client.list_tools()).tools}
            assert "desktop_action" in tools and "desktop" not in tools
            current = await client.call_tool("project_inspect", {"session_id": "desktop"})
            assert not current.isError, current.content
            updated = await client.call_tool(
                "project_update",
                {
                    "session_id": "desktop",
                    "expected_revision": current.structuredContent["revision"],
                    "changes": {"project_preferences": {"freq_count": 9}},
                },
            )
            assert not updated.isError, updated.content
            return updated.structuredContent

    try:
        deadline = time.monotonic() + 4
        while runtime.status() == "Starting" and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        assert runtime.status() == "Listening"

        with ThreadPoolExecutor(1) as executor:
            task = executor.submit(asyncio.run, exercise())
            deadline = time.monotonic() + 8
            while not task.done() and time.monotonic() < deadline:
                qapp.processEvents()
                time.sleep(0.01)
            assert task.done()
            assert task.result()["modified"]
        assert main_window.project.project_preferences.freq_count == 9
    finally:
        runtime.apply(replace(settings, enabled=False))
    assert runtime.status() == "Off"


def test_rejected_mcp_mesh_repair_preserves_referenced_cache(tmp_path, monkeypatch):
    import meshio

    from blab.physical_model import physical_system_to_dict
    from test_mesh_quality import sliver_system

    monkeypatch.setattr("blab.mcp.tools.working_runs_root", lambda: tmp_path)
    system = sliver_system()
    source = tmp_path / "source.msh"
    cached = tmp_path / "existing-clean.msh"
    meshio.write(source, system.meshes[0].mesh_data.to_meshio(), file_format="gmsh22", binary=False)
    original = source.read_bytes()
    cached.write_bytes(original)
    resource = replace(system.meshes[0], file=str(cached), mesh_data=None)
    system = replace(system, meshes=(resource,))

    operations = Tools()
    project = operations.project_new(str(tmp_path))
    session = project["session_id"]
    project = operations.project_update(
        session,
        project["revision"],
        {
            "physical_system": physical_system_to_dict(system),
            "imported_meshes": [
                {
                    "name": "test",
                    "source_file": str(source),
                    "cleaned_file": str(cached),
                    "scale_factor": 1.0,
                }
            ],
        },
    )
    revision = project["revision"]
    operations.projects.record_run(session, revision, tmp_path / "run")

    with pytest.raises(ValueError, match="discard_results"):
        operations.mesh_repair(session, revision)

    assert cached.read_bytes() == original
    assert operations.project_inspect(session)["revision"] == revision
    assert not list(tmp_path.glob("imported_meshes/repair-*"))

    repaired = operations.mesh_repair(session, revision, discard_results=True)
    assert repaired["repaired_meshes"] == ["test"]
    updated = operations.project_inspect(session)
    repaired_path = Path(updated["project"]["imported_meshes"][0]["cleaned_file"])
    assert repaired_path != cached and repaired_path.is_file()
    assert cached.read_bytes() == source.read_bytes() == original


def test_gui_stop_settles_mcp_preparation_job(main_window, qapp, monkeypatch):
    from threading import Event
    from time import monotonic, sleep

    from blab.physical_model import physical_system_from_dict
    from blab.project.io import read_project_file
    from blab.ui.mcp_actions import dispatch

    payload = read_project_file(APP_ROOT / "examples/Simple_Sealed/simple_sealed.blab.json")
    main_window.project.physical_system = physical_system_from_dict(payload["physical_system"])
    monkeypatch.setattr(main_window, "has_solver_meshes", lambda: True)
    release = Event()

    def wait_for_stop(_entries):
        release.wait(5)
        raise ValueError("Fixture does not run a solver.")

    monkeypatch.setattr("blab.ui.main_window.solve_workflow.inspect_system_meshes", wait_for_stop)
    project = dispatch(main_window, "project_inspect", {})
    request = {"command": "solve", "expected_revision": project["revision"]}
    operations = Tools(desktop=lambda action, arguments: dispatch(main_window, action, arguments))
    assert project["has_solve_inputs"] and not project["busy"]
    with pytest.raises(ValueError, match="invalid_solve_mode"):
        operations.solve_start("desktop", project["revision"], backend="beat_cpu", execution_mode="desktop")
    started = operations.solve_start("desktop", project["revision"], execution_mode="desktop")
    assert operations.job_list()["jobs"][0]["revision"] == project["revision"]
    assert started["progress"]["phase"] == "preparing"
    assert dispatch(main_window, "project_inspect", {})["busy"]
    try:
        main_window.cancel_current_operation()
        stopped = dispatch(main_window, "operation", {"command": "status", "job_id": started["job_id"]})
        assert stopped["state"] == "cancelled"
    finally:
        release.set()

    deadline = monotonic() + 5
    while main_window.preparations.active and monotonic() < deadline:
        qapp.processEvents()
        sleep(0.01)

    next_run = dispatch(main_window, "operation", request)
    assert next_run["job_id"] != started["job_id"]
    main_window.cancel_current_operation()


def test_desktop_action_rejects_string_discard(main_window):
    from blab.ui.mcp_actions import dispatch

    main_window.project.channel_config_by_name = {"main": {"level_db": -3.0}}
    before = dispatch(main_window, "project_inspect", {})
    assert before["modified"]
    with pytest.raises(ValueError, match="discard must be a boolean"):
        dispatch(main_window, "project_new", {"expected_revision": before["revision"], "discard": "false"})
    assert dispatch(main_window, "project_inspect", {}) == before


def test_desktop_preview_returns_serializable_camera_coordinates(main_window, monkeypatch):
    from PySide6.QtWidgets import QLabel, QTreeWidget
    from pyvista.plotting.renderer import CameraPosition

    from blab.ui.mcp_actions import dispatch

    preview = main_window.preview
    coordinates = [(1.0, 2.0, 3.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
    monkeypatch.setattr(preview, "viewer", object(), raising=False)
    monkeypatch.setattr(preview, "_camera_position", lambda: CameraPosition(*coordinates), raising=False)
    monkeypatch.setattr(preview, "_hierarchy", None, raising=False)
    monkeypatch.setattr(preview, "body_tree", QTreeWidget(preview), raising=False)
    monkeypatch.setattr(preview, "dimensions_label", QLabel(preview), raising=False)
    monkeypatch.setattr(preview, "hover_label", QLabel(preview), raising=False)

    result = dispatch(main_window, "preview", {})

    assert result["camera"] == coordinates
    assert json.loads(json.dumps(result))["camera"] == [list(vector) for vector in coordinates]


def test_plot_exports_respect_overwrite_after_adding_suffix(tmp_path):
    import numpy as np
    from matplotlib.figure import Figure

    from blab.exporting import TraceQuantity, export_frequency_trace_table, export_plot_png

    target = tmp_path / "plot"
    png = target.with_suffix(".png")
    table = target.with_suffix(".txt")
    png.write_bytes(b"existing image")
    table.write_text("existing data", encoding="utf-8")
    figure = Figure()

    with pytest.raises(FileExistsError):
        export_plot_png(figure, target, dpi=40, overwrite=False)

    options = {
        "title": "Response",
        "frequency_hz": np.array([100]),
        "trace_names": np.array(["Sum"]),
        "quantities": (TraceQuantity("Level", "dB", np.array([[1]])),),
    }
    with pytest.raises(FileExistsError):
        export_frequency_trace_table(target, **options, overwrite=False)

    assert png.read_bytes() == b"existing image"
    assert table.read_text(encoding="utf-8") == "existing data"
    assert export_plot_png(figure, target, dpi=40, overwrite=True) == png
    assert export_frequency_trace_table(target, **options, overwrite=True) == table
