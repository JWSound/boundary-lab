"""Explicit desktop operations callable on the Qt application thread."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
from inspect import signature
from pathlib import Path
from time import monotonic
from uuid import uuid4

from blab.mcp.jobs import solve_error
from blab.observation_planes import ObservationPlane, observation_planes_from_payload
from blab.project.editing import ProjectEditRejected, edit_invalidates_results, edit_payload, revision
from blab.project.io import normalize_project_path
from blab.project.model import ProjectPreferencesState


def project_inspect(window):
    state = deepcopy(window.project_workflow.project_payload())
    result = window.solve_session.solved_system
    return {
        "session_id": "desktop",
        "revision": revision({"epoch": window.project_session.epoch, "project": state}),
        "path": str(window.project_path) if window.project_path else None,
        "modified": window._has_unsaved_project_changes(),
        "has_results": window.solve_session.has_solved_data(),
        "result_complete": result is not None and result.complete,
        "busy": window.generator_plugins_busy(),
        "has_solve_inputs": window.solve_workflow.provider_solve_system() is not None,
        "project": state,
    }


def _current(window, expected_revision, *, idle=True):
    state = project_inspect(window)

    if state["revision"] != expected_revision:
        raise ProjectEditRejected("revision_conflict: Project revision changed. Read the session before retrying.")

    if idle and state["busy"]:
        raise ProjectEditRejected("desktop_busy: The desktop is preparing, generating, or solving.")
    return state


def project_update(window, expected_revision, changes, discard_results=False):
    state = _current(window, expected_revision)
    project_path = Path(state["path"]) if state["path"] else None
    candidate = edit_payload(state["project"], changes, project_path.parent if project_path else Path.cwd())
    actual = {key for key in changes if candidate.get(key) != state["project"].get(key)}

    if not actual:
        return state

    if edit_invalidates_results(state["project"], candidate, actual):
        if state["has_results"] and not discard_results:
            raise ProjectEditRejected("This change invalidates the current solve. Set discard_results=true to proceed.")

        window.project_workflow.apply_project_edit(candidate)
        return project_inspect(window)

    project = window.project

    if "active_generator_document_id" in actual:
        available = {doc.id for doc in project.generator_documents}
        active = candidate["active_generator_document_id"]

        if active not in available:
            raise ValueError("Unknown generator design.")

        project.active_generator_document_id = active
        window.rebuild_generator_document_tabs()

    if "project_preferences" in actual:
        settings = ProjectPreferencesState.from_payload(candidate["project_preferences"]) or ProjectPreferencesState()
        project.project_preferences = settings
        window.project_workflow._apply_project_preferences(settings)

    if "observation_planes" in actual:
        project.observation_planes = observation_planes_from_payload(candidate["observation_planes"])
        window.observation_plane_controller.sync_view()

    if "max_spl_limits_by_channel" in actual:
        project.max_spl_limits_by_channel = candidate["max_spl_limits_by_channel"]
        window.solve_session.max_spl_requested = bool(project.max_spl_limits_by_channel)

    if "channel_config_by_name" in actual:
        project.channel_config_by_name = candidate["channel_config_by_name"]
        window.discard_channel_config_dialog()

    window.project_state_changed.emit("mcp_project_changed")
    window.refresh_project_presentation()
    return project_inspect(window)


def project_save(window, expected_revision, path=None, include_results=True, overwrite=False):
    state = _current(window, expected_revision)
    if path is None and not state["path"]:
        raise ValueError("An output path is required for an untitled project.")

    target = normalize_project_path(Path(path or state["path"]).resolve())
    if target.exists() and not overwrite:
        raise FileExistsError("Project already exists. Set overwrite=true to replace it.")

    if not window.project_workflow._save_project_to_path(target, include_results, raise_errors=True):
        raise ValueError("Desktop could not save the project.")
    return project_inspect(window)


def project_open(window, path: str, expected_revision: str, discard: bool = False):
    state = _current(window, expected_revision)

    if state["modified"] and not discard:
        raise ValueError("The desktop project has unsaved changes. Save it or set discard=true.")

    window.project_workflow.open_project_path(Path(path).resolve())
    return project_inspect(window)


def project_new(window, expected_revision: str, discard: bool = False):
    state = _current(window, expected_revision)

    if state["modified"] and not discard:
        raise ValueError("The desktop project has unsaved changes. Save it or set discard=true.")

    window.project_workflow.reset_project()
    return project_inspect(window)


def _job_status(window, job):
    job = dict(job)
    started = job.pop("_started_at")

    if job["state"] not in {"running", "cancelling"}:
        return job

    controller = window.solve_controller
    progress = controller.progress_snapshot()

    if "elapsed_s" not in progress:
        progress = job["progress"] | {"elapsed_s": monotonic() - started}
    return job | {"progress": progress}


def operation(window, command, expected_revision=None, job_id=None, mesh_warnings="reject"):
    """Start a desktop solve or control its job. Generation has the generator_start tool."""
    jobs = window.mcp_runtime.desktop_jobs

    if command == "list":
        return {"jobs": [_job_status(window, job) for job in reversed(jobs.values())]}

    if command in ("status", "stop"):
        if job_id not in jobs:
            raise solve_error("unknown_job", "Unknown desktop solve job.")

        job = jobs[job_id]
        if command == "stop" and job["state"] == "running":
            job["state"] = "cancelling"
            window.solve_workflow.cancel_provider_solve(job_id)
        return _job_status(window, job)

    if command != "solve":
        raise ValueError("Choose solve, list, status, or stop.")

    current = _current(window, expected_revision)

    if not current["has_solve_inputs"]:
        raise solve_error("solve_inputs_missing", "The desktop requires meshes and excitation ports before solving.")

    job_id = "desktop-" + uuid4().hex
    jobs[job_id] = {
        "job_id": job_id,
        "kind": "solve",
        "state": "running",
        "execution_mode": "desktop",
        "session_id": "desktop",
        "revision": current["revision"],
        "project_path": current["path"],
        "backend_id": window.preferences.solve_backend,
        "_started_at": monotonic(),
        "progress": {
            "phase": "preparing",
            "stage": "preparing",
            "message": "Preparing solve",
            "solved_count": 0,
            "frequency_count": window.frequency_range().count,
        },
    }
    try:
        if mesh_warnings not in ("reject", "continue"):
            raise ValueError("Choose reject or continue for mesh warnings.")

        window.solve_workflow.start_provider_solve(job_id, continue_mesh_warnings=mesh_warnings == "continue")
    except Exception:
        del jobs[job_id]
        raise
    return _job_status(window, jobs[job_id])


def inspect_desktop(window):
    return {
        "project": project_inspect(window),
        "status": window.status_label.text(),
        "operations": window._diagnostic_context()["operations"],
        "plots": [
            {
                "id": entry.plot_id,
                "title": entry.title,
                "available": window.plot_data_is_available(entry.plot_id),
                "visible": window.plot_docks[entry.plot_id].isVisible(),
            }
            for entry in window.plot_entries
        ],
        "actions": {
            name: str(signature(operation)).replace("(window, ", "(").replace("(window)", "()")
            for name, operation in ACTIONS.items()
        },
    }


def plot(
    window,
    plot_id,
    visible=None,
    trace=None,
    trace_visible=None,
    phase=None,
    spherical=None,
    limits=None,
    automatic_limits=False,
    contours=None,
    output_path=None,
    png=False,
    overwrite: bool = False,
    previous=None,
    cursor=None,
    clear_cursor=False,
    data=False,
):
    from blab.ui.plots import PlotAxisLimits

    entry = next((item for item in window.plot_entries if item.plot_id == plot_id), None)

    if entry is None:
        raise ValueError("Unknown plot ID.")

    widget = entry.widget

    if visible is not None:
        window.plot_view_actions[plot_id].setChecked(bool(visible))

    if trace is not None and not hasattr(widget, "set_series_visible"):
        raise ValueError("Trace selection is unavailable for this plot.")

    if trace is not None:
        widget.set_series_visible(trace, bool(trace_visible))

    if phase is not None:
        if not hasattr(widget, "show_phase_action"):
            raise ValueError("Phase selection is unavailable for this plot.")

        widget.show_phase_action.setChecked(bool(phase))

    if spherical is not None:
        if plot_id != "spinorama" or not window.spherical_spin_action.isEnabled():
            raise ValueError("Spherical Spinorama is unavailable.")

        window.spherical_spin_action.setChecked(bool(spherical))

    if limits is not None:
        widget.set_axis_limits(PlotAxisLimits(**limits).validated())
    elif automatic_limits:
        widget.set_axis_limits(None)

    if contours is not None:
        if contours not in ("capture", "clear") or plot_id not in window.capture_contour_actions:
            raise ValueError("Choose capture or clear on a horizontal or vertical isobar.")

        if contours == "capture":
            window.capture_isobar_contours(plot_id)
        else:
            window.clear_isobar_contours(plot_id)

    if previous is not None:
        if previous:
            widget.begin_comparison()
        else:
            widget._end_comparison()

    if clear_cursor:
        widget._hide_crosshair()
    elif cursor is not None:
        widget._set_crosshair_position(*cursor)

    paths = []

    if output_path:
        if not window.plot_data_is_available(plot_id):
            raise ValueError("No results are available for this plot.")

        target = Path(output_path).resolve()

        if png:
            paths = [window.write_plot_image(plot_id, target, overwrite=overwrite)]
        else:
            if not window.selected_plot_data_is_available(plot_id):
                raise ValueError("No selected plot data is available.")

            paths = window._write_plot_data(plot_id, target, overwrite=overwrite)

    result = {
        "id": plot_id,
        "visible": window.plot_docks[plot_id].isVisible(),
        "axis_limits": asdict(widget.displayed_axis_limits()),
        "artifacts": [str(path) for path in paths],
    }

    if data:
        from blab.solve_results.queries import json_values
        from blab.ui.plots import IsobarCanvas

        if isinstance(widget, IsobarCanvas):
            state = widget._current_plot_state()

            if state is None:
                dataset = window.prepared_live_dataset()

                if dataset is not None:
                    entry.update(dataset)
                    state = widget._current_plot_state()

            if state is not None:
                frequencies, angles, spl, minimum, maximum, _, contour = state
                result["isobar"] = {
                    "frequency_hz": json_values(frequencies),
                    "angle_deg": json_values(angles),
                    "normalized_spl_db": json_values(spl),
                    "clip_db": [minimum, maximum],
                    "contour_interval_db": contour,
                }
        result["traces"] = [
            {"label": line.get_label(), "x": json_values(line.get_xdata()), "y": json_values(line.get_ydata())}
            for axes in widget.figure.axes
            for line in axes.lines
            if line.get_visible() and not line.get_label().startswith("_")
        ]
    return result


def preview(
    window,
    panel_visible=None,
    motion_directions=None,
    boundary=None,
    camera=None,
    reset_camera=False,
    node_id=None,
    node_visible=True,
):
    from PySide6.QtCore import Qt

    from blab.ui.mesh_preview import _TREE_NODE_ID_ROLE, _tree_items

    widget = window.preview
    if getattr(widget, "viewer", None) is None:
        raise ValueError("The 3D preview is unavailable.")
    if panel_visible is not None:
        window.panel_view_actions["preview"].setChecked(bool(panel_visible))

    if motion_directions is not None:
        window.motion_directions_action.setChecked(bool(motion_directions))

    if boundary is not None:
        widget.highlight_boundary(tuple(boundary) if boundary else None)

    if node_id is not None:
        item = next(
            (item for item in _tree_items(widget.body_tree) if item.data(0, _TREE_NODE_ID_ROLE) == node_id), None
        )
        if item is None:
            raise ValueError("Unknown preview tree node.")

        item.setCheckState(0, Qt.CheckState.Checked if node_visible else Qt.CheckState.Unchecked)

    if camera is not None:
        widget.viewer.camera_position = camera
        widget.viewer.render()
    elif reset_camera:
        widget._reset_camera_to_home()
        widget.viewer.render()

    position = widget._camera_position()
    return {
        "camera": position.to_list() if position is not None else None,
        "motion_directions": window.motion_directions_action.isChecked(),
        "dimensions": widget.dimensions_label.text(),
        "hover": widget.hover_label.text(),
        "regions": [asdict(region) for region in widget._hierarchy.regions] if widget._hierarchy else [],
        "nodes": [
            {"id": item.data(0, _TREE_NODE_ID_ROLE), "name": item.text(0), "check": item.checkState(0).name}
            for item in _tree_items(widget.body_tree)
        ],
    }


def plane(
    window,
    plane_id,
    definition=None,
    delete=False,
    active=False,
    animate=None,
    sweep=None,
    sweep_rate=None,
    expected_revision=None,
):
    controller = window.observation_plane_controller
    if definition is not None or delete:
        _current(window, expected_revision)

    if delete:
        controller.delete_plane(plane_id)
    elif definition is not None:
        data = ObservationPlane.from_payload(definition | {"id": plane_id})
        if data is None:
            raise ValueError("Invalid observation plane.")

        if not controller._store_plane(data):
            window.project.observation_planes = (*window.project.observation_planes, data)

        controller.sync_view(selected_id=plane_id)

    if active:
        controller._activate_plane(plane_id)

    if animate is not None:
        if controller._find(plane_id) is None:
            raise ValueError("Unknown observation plane.")

        window.preview.set_observation_plane_animation(plane_id, bool(animate))

    if sweep is not None:
        if controller._find(plane_id) is None:
            raise ValueError("Unknown observation plane.")

        controller.open_properties(plane_id)
        dialog = controller._dialogs[plane_id]
        if sweep and not dialog.frequency_sweep_button.isEnabled():
            raise ValueError("A frequency sweep requires at least two solved frequencies.")

        if sweep_rate is not None:
            dialog.frequency_sweep_speed_slider.setValue(sweep_rate)

        dialog.frequency_sweep_button.setChecked(bool(sweep))

    return {
        "planes": [item.to_payload() for item in window.project.observation_planes],
        "revision": project_inspect(window)["revision"],
    }


def balloon(
    window,
    visible=True,
    frequency_index=None,
    azimuth_deg=None,
    slicer=None,
    panel=None,
    panel_visible=True,
    high_resolution=False,
    reset_layout=False,
    camera=None,
    output_path=None,
    export=None,
):
    if visible and not window.balloon_plot_action.isEnabled():
        raise ValueError("Balloon samples are unavailable.")

    if visible:
        window.open_balloon_plot()

    widget = window.balloon_window
    if widget is None:
        return {"visible": False}

    if not visible:
        widget.close()
        return {"visible": False}

    if frequency_index is not None:
        widget.frequency_slider.setValue(frequency_index)

    if azimuth_deg is not None:
        widget.protractor_angle_spin.setValue(azimuth_deg)

    if slicer is not None:
        widget.protractor_toggle.setChecked(bool(slicer))

    if panel is not None:
        panels = {
            "balloon": widget.balloon_dock,
            "radar": widget.radar_dock,
            "wavefront": widget.wavefront_shape_dock,
            "isobar": widget.isobar_dock,
        }
        panels[panel].setVisible(bool(panel_visible))

    if high_resolution:
        widget._render_high_resolution_isobar_slice()

    if reset_layout:
        widget.reset_window_layout()

    if camera is not None:
        widget.plotter.camera_position = camera
        widget.plotter.render()

    paths = []
    if output_path is not None:
        from blab.exporting import export_balloon_data, export_plot_png
        from blab.plotting import VisualizerConfig

        target = Path(output_path).resolve()
        if target.exists():
            raise FileExistsError(target)

        if export == "data":
            paths = export_balloon_data(widget._prepared_balloon_data(), target).files
        elif export in {"isobar", "beam-shape"}:
            if export == "isobar":
                widget._render_high_resolution_isobar_slice()
                canvas = widget.slice_plot
            else:
                widget._render_wavefront_shape_plot()
                canvas = widget.wavefront_shape_plot
            paths = [export_plot_png(canvas.figure, target, dpi=VisualizerConfig.figure_dpi, overwrite=False)]
        else:
            raise ValueError("Choose data, isobar, or beam-shape.")

    return {
        "visible": widget.isVisible(),
        "frequency_index": widget._current_frequency_index(),
        "azimuth_deg": widget.protractor_angle_spin.value(),
        "artifacts": [str(path) for path in paths],
    }


def recent(window, clear=False):
    from blab.ui.project_history import load_recent_project_paths

    if clear:
        window._clear_recent_projects()
    return {"paths": [str(path) for path in load_recent_project_paths(window.settings)]}


def layout(window, reset=False, editor_visible=None, dock=None, floating=None, tab_with=None):
    if reset:
        window.reset_window_layout()

    if editor_visible is not None:
        window.panel_view_actions["editor"].setChecked(bool(editor_visible))
    docks = {"editor": window.editor_dock, "preview": window.preview_dock, **window.plot_docks}
    if dock is not None:
        if dock not in docks or (tab_with and tab_with not in docks):
            raise ValueError("Unknown dock.")

        if floating is not None:
            docks[dock].setFloating(bool(floating))

        if tab_with:
            window.workspace.tabifyDockWidget(docks[tab_with], docks[dock])
    return {
        "docks": [
            {"id": key, "visible": panel.isVisible(), "floating": panel.isFloating()} for key, panel in docks.items()
        ]
    }


def diagnostics(window):
    from blab.ui.diagnostics import collect_diagnostics

    return collect_diagnostics(window.preferences, context=window._diagnostic_context())


def preferences(window, changes=None, discard_results=False):
    from blab.ui.settings import preferences_require_solve_invalidation

    allowed = {
        "theme",
        "solve_backend",
        "solve_server_url",
        "solve_server_access_key",
        "cuda_worker_reuse",
        "live_plot_streaming",
        "live_plot_quality",
        "field_cache_size_mb",
        "field_translation_target_fps",
    }
    if changes:
        if set(changes) - allowed:
            raise ValueError("Unknown application preference.")

        if window.generator_plugins_busy():
            raise ValueError("The desktop is busy.")

        updated = replace(window.preferences, **changes)
        invalidate = preferences_require_solve_invalidation(window.preferences, updated)
        invalidate |= window.backend_health.effective_symmetry(window.symmetry, updated) != window.symmetry
        if invalidate and window.solve_session.has_solved_data() and not discard_results:
            raise ValueError("This change invalidates the current solve. Set discard_results=true to proceed.")

        window.apply_application_preferences(updated)

    current = asdict(window.preferences)
    return {key: current[key] for key in allowed - {"solve_server_access_key"}} | {
        "server_access_key_configured": bool(current["solve_server_access_key"]),
    }


def generator_preferences(window, enable=None, disable=None, default=None, rescan=False):
    from blab.generators.catalog import provider_catalog
    from blab.mcp.geometry import providers

    if window.generator_plugins_busy() and (enable or disable or default or rescan):
        raise ValueError("The desktop is busy.")

    catalog = provider_catalog()
    if rescan:
        catalog.scan()

    if enable or disable or default:
        valid = {p.manifest.id for p in catalog.packages if p.manifest and not p.error}
        if set(enable or ()) - valid:
            raise ValueError("Only existing, valid generator plugins can be enabled.")

        if "ath" in (disable or ()):
            raise ValueError("The built-in Ath provider is always enabled.")

        enabled = (catalog.enabled | set(enable or ())) - set(disable or ())
        if default is not None and default not in enabled | {"ath"}:
            raise ValueError("Choose Ath or an enabled plugin as default.")

        catalog.enabled = enabled
        window.preferences = replace(window.preferences, enabled_geometry_providers=tuple(sorted(enabled)))
        window._save_preferences()
        configured_default = default or str(window.settings.value("providers/default", "ath"))
        window.settings.setValue("providers/default", configured_default if configured_default in enabled else "ath")
        window.rebuild_generator_document_tabs()

    return providers() | {"default": str(window.settings.value("providers/default", "ath"))}


def ath_setup(window, ath_executable=None, wine_executable=None, detect=False, save=False):
    from sys import platform

    from blab.ath_setup import ATH_PATH_KEY, WINE_PATH_KEY, discover_wine, validate_paths, wine_prefix

    if platform != "darwin":
        raise ValueError("Ath/Wine setup is available on macOS.")

    ath = ath_executable or str(window.settings.value(ATH_PATH_KEY, ""))
    wine = wine_executable or (discover_wine() if detect else str(window.settings.value(WINE_PATH_KEY, "")))
    if save:
        paths = validate_paths(ath, wine)
        ath, wine = map(str, paths)
        window.settings.setValue(ATH_PATH_KEY, ath)
        window.settings.setValue(WINE_PATH_KEY, wine)

    return {"ath_executable": ath, "wine_executable": wine, "wine_prefix": str(wine_prefix())}


def help_links(window):
    from blab.ui.dialogs import DONATE_URL
    from blab.ui.main_window.constants import HELP_GUIDE_PDF

    return {"guide": str(HELP_GUIDE_PDF), "guide_available": HELP_GUIDE_PDF.exists(), "donate_url": DONATE_URL}


def project_defaults(window, use_current=False):
    from blab.ui.settings import save_project_defaults

    if use_current:
        window.new_project_defaults = window._current_project_preferences()
        save_project_defaults(window.settings, window.new_project_defaults)
    return window.new_project_defaults.to_payload()


def syntax_highlighting(window, enabled=None):
    if enabled is not None:
        window.syntax_highlighting_action.setChecked(bool(enabled))
    return {"enabled": window.syntax_highlighting_enabled}


def session_results(window, quantity=None, frequency_hz=None, domain_id=None, field=None):
    from blab.mcp.solution import solution_quantity, solution_summary

    session = window.solve_session
    result = session.solved_system
    if session.result_builder is not None:
        result = session.result_builder.snapshot(status="running")

    if quantity is None and domain_id is None:
        return solution_summary(result)
    return solution_quantity(result, quantity, frequency_hz, domain_id, field)


ACTIONS = {
    "inspect": inspect_desktop,
    "project_inspect": project_inspect,
    "project_update": project_update,
    "project_save": project_save,
    "project_open": project_open,
    "project_new": project_new,
    "operation": operation,
    "plot": plot,
    "preview": preview,
    "plane": plane,
    "balloon": balloon,
    "recent": recent,
    "layout": layout,
    "diagnostics": diagnostics,
    "preferences": preferences,
    "generator_preferences": generator_preferences,
    "ath_setup": ath_setup,
    "help": help_links,
    "project_defaults": project_defaults,
    "syntax_highlighting": syntax_highlighting,
    "session_results": session_results,
}


def dispatch(window, action, arguments):
    if action == "_server_options":
        return {"url": window.preferences.solve_server_url, "token": window.preferences.solve_server_access_key}

    method = ACTIONS.get(action)

    if method is None:
        raise ValueError("Unknown desktop action. Use desktop_inspect to list supported actions.")
    action_signature = signature(method)
    bound = action_signature.bind(window, **arguments)

    for name, parameter in action_signature.parameters.items():
        if name in bound.arguments and type(parameter.default) is bool and type(bound.arguments[name]) is not bool:
            raise ValueError(f"{name} must be a boolean.")

    return method(*bound.args, **bound.kwargs)
