"""Solve orchestration: start, cancel, and per-frequency result handling.

This is a controller, not a mixin. It reaches the UI only through the three
declared protocols — :class:`WorkflowView`, :class:`PlotPresenter` and
:class:`SolveInputs` — reads live results from a :class:`SolveSession`, and
takes everything else as a constructor argument. It imports no Qt widgets, so
a UI revamp replaces its collaborators without touching it.

Follows the shape of :mod:`blab.ui.main_window.backend_health`.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from copy import deepcopy

import numpy as np
from PySide6.QtCore import QObject, Signal, Slot

from blab.acoustic_impedance import (
    ACOUSTIC_AREA_MISMATCH_WARNING_THRESHOLD,
    normalization_records,
)
from blab.config import MeshConfig
from blab.generators.resources import active_assembly_system
from blab.interface_radiation import InterfaceRadiationDataset
from blab.live import (
    AcousticLoadImpedanceDataset,
    ElectricalImpedanceDataset,
    InterfaceVelocityDataset,
    LiveSolveDataset,
    TransducerMotionDataset,
)
from blab.max_spl import max_spl_limits_from_payload, transducer_rated_resistance_ohm
from blab.mesh_inventory import inspect_system_meshes
from blab.mesh_quality import MeshQualityError, inspect_near_coincident_vertices, mesh_solve_failure_message
from blab.mesh_topology import analyze_exterior_mesh_topology
from blab.physical_model import (
    AcousticRegionKind,
    ComponentKind,
    ExcitationPortKind,
    PhysicalSolveKind,
    PhysicalSystem,
    infer_physical_solve_kind,
)
from blab.project.migration import (
    PhysicalSystemMigrationError,
)
from blab.project.model import ProjectDocument
from blab.solve_results import (
    SolvedSystemBuilder,
    SolveProvenance,
)
from blab.solve_results.live_projection import LiveResultProjector
from blab.solve_results.model import RADIATION_SOURCE_DOMAIN_ID
from blab.solvers.beat_engine_runtime import hold_beat_engine_idle_cleanup
from blab.speaker_package import (
    SpeakerPackageConfig,
    SpeakerPackageFidelity,
    export_speaker_package,
    prepare_speaker_package_solve,
)
from blab.speaker_symmetry import expand_speaker_system_for_export
from blab.system_contract import SystemFrequencyResult
from blab.system_editing import sync_physical_system_meshes
from blab.system_solve import (
    prepare_system_solve,
)
from blab.ui.application_state import OperationPhase, SolveCompletion
from blab.ui.main_window.solve_session import SolveSession
from blab.ui.main_window.workflow_view import PlotPresenter, SolveInputs, WorkflowView
from blab.ui.operation_controllers import (
    GeometryController,
    SolveController,
)
from blab.ui.plots import (
    FINAL_ISOBAR_ANGLE_SAMPLES,
    FINAL_ISOBAR_FREQ_SAMPLES,
)
from blab.ui.settings import (
    GuiPreferences,
    balloon_sampling_points,
)


class SolveWorkflowController(QObject):
    """Solve orchestration: start, cancel, and per-frequency result handling."""

    #: Emitted when a solve changes something the mesh preview derives from,
    #: so the host can invalidate anything downstream of it.
    mesh_state_changed = Signal(str)
    provider_preparation_failed = Signal(str, str)
    provider_preparation_cancelled = Signal(str)
    provider_solve_finished = Signal(str, object, object)

    def __init__(
        self,
        parent: QObject | None,
        *,
        view: WorkflowView,
        plots: PlotPresenter,
        inputs: SolveInputs,
        session: SolveSession,
        project: Callable[[], ProjectDocument],
        preferences: Callable[[], GuiPreferences],
        geometry_controller: GeometryController,
        solve_controller: SolveController,
        preparations=None,
    ) -> None:
        super().__init__(parent)
        self._view = view
        self._plots = plots
        self._inputs = inputs
        self._session = session
        self._project = project
        self._read_preferences = preferences
        self._geometry_controller = geometry_controller
        self._solve_controller = solve_controller
        self._preparations = preparations
        self._pending_speaker_package: SpeakerPackageConfig | None = None
        self._pending_speaker_package_temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._provider_job_id: str | None = None
        self._continue_provider_mesh_warnings = False

    def provider_solve_system(self) -> PhysicalSystem | None:
        system = self._project().physical_system
        return system if system and system.excitation_ports and self._inputs.has_solver_meshes() else None

    def start_provider_solve(self, job_id: str, *, continue_mesh_warnings: bool = False) -> None:
        """Use the regular preparation/results path without provider-owned settings."""
        if self._provider_job_id is not None or self._geometry_controller.active or self._solve_controller.active:
            raise ValueError("The host is busy.")
        system = self.provider_solve_system()

        if system is None:
            raise ValueError("The accepted physical system requires meshes and excitation ports before solving.")

        kind = infer_physical_solve_kind(system)
        self._provider_job_id = job_id
        self._continue_provider_mesh_warnings = continue_mesh_warnings
        try:
            self._prepare_system_solve(
                exterior=kind == PhysicalSolveKind.EXTERIOR_BEM,
                mesh_quality_action="continue" if continue_mesh_warnings else "ask",
            )
        except Exception:
            self._provider_job_id = None
            raise

    def cancel_provider_solve(self, job_id: str) -> None:
        if self._provider_job_id != job_id:
            return

        if self._solve_controller.active:
            self._solve_controller.cancel()
        else:
            if self._preparations is not None:
                self._preparations.cancel("solve")
            self._provider_job_id = None
            self.provider_preparation_cancelled.emit(job_id)
            self.provider_preparation_failed.emit(job_id, "Solve preparation cancelled")

    # -- starting a run -----------------------------------------------------

    def _begin_run(self, status: str) -> None:
        """Clear the previous run and lock the inputs for a starting solve.

        The same eleven lines opened all three solve paths; ``clear_plots``
        already resets the session, so the resets that used to bracket it were
        redundant.
        """
        self._plots.clear_plots()
        self._plots.apply_last_completed_comparison()
        self._view.set_balloon_plot_available(False)
        self._view.set_workflow_phase(OperationPhase.RUNNING)
        self._view.set_plot_exports_available(False)
        self._view.set_max_spl_available(False)
        self._view.set_max_spl_export_available(False)
        self._plots.refresh_contour_controls()
        self._view.show_status(status)

    @Slot()
    def start_solve(self) -> None:
        release_idle = hold_beat_engine_idle_cleanup()
        try:
            self._start_solve_reserved()
        finally:
            release_idle()

    def _start_solve_reserved(self) -> None:
        if (
            self._geometry_controller.active
            or self._solve_controller.active
            or (self._preparations is not None and self._preparations.active)
        ):
            return
        if not self._inputs.has_solver_meshes():
            self._view.warn("No mesh", "Enable at least one generated or imported mesh before solving.")
            return
        try:
            self._inputs.ensure_seeded_exterior_system(required=True)
        except PhysicalSystemMigrationError as exc:
            self._view.warn("Physical system migration", str(exc))
            return
        project = self._project()
        system = project.physical_system
        if system is None:
            self._view.warn(
                "Physical system migration",
                "This project has no physical system and could not be migrated automatically.",
            )
            return
        if not system.excitation_ports:
            self._view.warn(
                "No excitation ports",
                "Open System and add an excitation port to a physical component.",
            )
            return
        try:
            solve_kind = infer_physical_solve_kind(system)
        except ValueError as exc:
            self._view.warn("System solve", str(exc))
            return
        if solve_kind == PhysicalSolveKind.EXTERIOR_BEM:
            self._start_exterior_system_solve()
        else:
            self._start_coupled_system_solve()

    def start_speaker_package_solve(self, config: SpeakerPackageConfig) -> bool:
        release_idle = hold_beat_engine_idle_cleanup()
        try:
            return self._start_speaker_package_solve_reserved(config)
        finally:
            release_idle()

    def _start_speaker_package_solve_reserved(self, config: SpeakerPackageConfig) -> bool:
        """Prepare the requested package outputs, run once, then export on completion."""

        if (
            self._geometry_controller.active
            or self._solve_controller.active
            or (self._preparations is not None and self._preparations.active)
        ):
            return False
        if not self._inputs.has_solver_meshes():
            self._view.warn(
                "No mesh", "Enable at least one generated or imported mesh before exporting a speaker package."
            )
            return False
        try:
            normalized = config.normalized()
        except ValueError as exc:
            self._view.warn("Speaker package", str(exc))
            return False
        self._inputs.ensure_seeded_exterior_system()
        project = self._project()
        if project.physical_system is None:
            self._view.warn(
                "Speaker package",
                "Open System and configure a physical system before exporting a speaker package.",
            )
            return False
        preferences = self._read_preferences()
        temporary: tempfile.TemporaryDirectory[str] | None = None
        try:
            meshes = inspect_system_meshes(self._inputs.mesh_entries_for_symmetry(project.symmetry))
            system = sync_physical_system_meshes(project.physical_system, meshes)
            project.physical_system = system
            system = active_assembly_system(system, project.generator_documents)
            solve_symmetry = project.symmetry
            component_channels = project.component_channel_by_id
            if normalized.fidelity >= SpeakerPackageFidelity.COUPLED and project.symmetry != "off":
                temporary = tempfile.TemporaryDirectory(prefix="blab-speaker-full-")
                preferred_full_meshes = {
                    entry.name: entry.source_file
                    for entry in self._inputs.mesh_entries_for_symmetry("off")
                    if entry.locked
                }
                expanded = expand_speaker_system_for_export(
                    system,
                    symmetry=project.symmetry,
                    output_dir=temporary.name,
                    preferred_full_mesh_by_name=preferred_full_meshes,
                )
                system = expanded.system
                solve_symmetry = "off"
                component_channels = {
                    component_id: project.component_channel_by_id.get(source_id, "main")
                    for component_id, source_id in expanded.component_source_ids.items()
                }
            frequencies = self._view.frequency_range()
            prepared = prepare_system_solve(
                system,
                freq_min_hz=float(frequencies.min_hz),
                freq_max_hz=float(frequencies.max_hz),
                freq_count=frequencies.count,
                observation_distance_m=preferences.polar_observation_distance_m,
                polar_angle_step_deg=preferences.polar_angle_step_deg,
                spherical_sampling_enabled=False,
                spherical_sampling_points=0,
                component_channel_by_id=component_channels,
                backend_id=preferences.solve_backend,
                cuda_worker_reuse=preferences.cuda_worker_reuse,
                remote_options={
                    "url": preferences.solve_server_url,
                    "access_key": preferences.solve_server_access_key,
                },
                symmetry_mode=solve_symmetry,
                stitch_exterior_meshes=project.stitch_imported_meshes,
                stitch_tolerance_mm=preferences.stitch_tolerance_mm,
                observation_planes=(),
            )
            prepared = prepare_speaker_package_solve(
                prepared,
                fidelity=normalized.fidelity,
                coupled_representation=normalized.coupled_representation,
                training_band_hz=(float(frequencies.min_hz), float(frequencies.max_hz)),
                sphere_point_count=balloon_sampling_points(preferences.balloon_angle_precision_deg),
                sphere_radius_m=preferences.polar_observation_distance_m,
            )
        except Exception as exc:
            if temporary is not None:
                temporary.cleanup()
            self._view.show_stitch_or_generic_error("Speaker package preparation failed", exc)
            return False

        self._pending_speaker_package = normalized
        self._pending_speaker_package_temp_dir = temporary
        if not self._start_prepared_system_solve(prepared, "Initializing speaker package solve..."):
            self._pending_speaker_package = None
            self._pending_speaker_package_temp_dir = None
            if temporary is not None:
                temporary.cleanup()
            return False
        return True

    def _start_exterior_system_solve(self) -> None:
        if self._inputs.reconcile_symmetry_with_backend():
            self.mesh_state_changed.emit("symmetry_disabled_for_backend")
        self._prepare_system_solve(exterior=True)

    def _start_coupled_system_solve(self) -> None:
        self._prepare_system_solve(exterior=False)

    def _prepare_system_solve(self, *, exterior: bool, mesh_quality_action: str = "ask") -> None:
        release_idle = hold_beat_engine_idle_cleanup()
        try:
            self._prepare_system_solve_reserved(
                exterior=exterior, release_idle=release_idle, mesh_quality_action=mesh_quality_action
            )
        except BaseException:
            release_idle()
            raise

    def _prepare_system_solve_reserved(self, *, exterior: bool, release_idle, mesh_quality_action: str = "ask") -> None:
        # Capture all widget/project inputs before entering the worker. Only the
        # completion callback may publish the synchronized system or touch UI.
        self._view.show_status("Preparing solve...")
        project = self._project()
        snapshot = deepcopy(project)
        preferences = deepcopy(self._read_preferences())
        frequencies = self._view.frequency_range()
        title = "Exterior system preparation failed" if exterior else "FEM system solve"
        provider_job_id = self._provider_job_id

        def inputs_unchanged():
            return (
                self._project() is project
                and project == snapshot
                and self._read_preferences() == preferences
                and self._view.frequency_range() == frequencies
            )

        def failed(exc):
            release_idle()
            if provider_job_id is not None:
                if self._provider_job_id == provider_job_id:
                    self._provider_job_id = None
                    self.provider_preparation_failed.emit(provider_job_id, str(exc))
                return
            if isinstance(exc, MeshQualityError):
                if not inputs_unchanged():
                    self._view.show_status("Solve preparation discarded because inputs changed")
                    return
                action = self._view.choose_mesh_quality_action(exc.issues)
                if action in {"continue", "repair"} and inputs_unchanged():
                    self._prepare_system_solve(exterior=exterior, mesh_quality_action=action)
                else:
                    self._view.show_status("Solve cancelled")
                return
            self._view.show_status("Solve preparation failed")
            if mesh_quality_action == "repair":
                self._view.show_error(
                    "Mesh auto-repair or preparation failed",
                    "The solve was not started. Cleanup or validation of the repaired mesh failed. "
                    "Inspect or remesh the affected surfaces before retrying.\n\n" + str(exc),
                )
            elif exterior:
                self._view.show_stitch_or_generic_error(title, exc)
            else:
                self._view.warn(title, str(exc))

        try:
            entries = deepcopy(self._inputs.mesh_entries_for_symmetry(snapshot.symmetry))
            mesh_service = self._inputs.mesh_service() if mesh_quality_action == "repair" else None
        except Exception as exc:
            failed(exc)
            return

        def work(report):
            report("Inspecting meshes...")
            meshes = inspect_system_meshes(entries)
            system = sync_physical_system_meshes(snapshot.physical_system, meshes)
            issues = inspect_near_coincident_vertices(system)
            imported_meshes = snapshot.imported_meshes
            if issues and mesh_quality_action == "ask":
                raise MeshQualityError(issues)
            if issues and mesh_quality_action == "repair":
                report("Repairing nearly coincident mesh vertices...")
                system, imported_meshes = mesh_service.repair_near_coincident_meshes(
                    system, imported_meshes, issues, symmetry=snapshot.symmetry
                )
            prepared = prepare_system_solve(
                active_assembly_system(system, snapshot.generator_documents),
                freq_min_hz=float(frequencies.min_hz),
                freq_max_hz=float(frequencies.max_hz),
                freq_count=frequencies.count,
                observation_distance_m=preferences.polar_observation_distance_m,
                polar_angle_step_deg=preferences.polar_angle_step_deg,
                spherical_sampling_enabled=preferences.spherical_sampling_enabled,
                spherical_sampling_points=balloon_sampling_points(preferences.balloon_angle_precision_deg),
                component_channel_by_id=snapshot.component_channel_by_id,
                backend_id=preferences.solve_backend,
                cuda_worker_reuse=preferences.cuda_worker_reuse,
                remote_options={
                    "url": preferences.solve_server_url,
                    "access_key": preferences.solve_server_access_key,
                },
                symmetry_mode=snapshot.symmetry,
                stitch_exterior_meshes=snapshot.stitch_imported_meshes,
                stitch_tolerance_mm=preferences.stitch_tolerance_mm,
                observation_planes=snapshot.observation_planes,
                progress=report,
            )
            return system, prepared, imported_meshes

        def complete(result):
            if provider_job_id is not None and self._provider_job_id != provider_job_id:
                return
            if not inputs_unchanged():
                self._view.show_status("Solve preparation discarded because inputs changed")
                if provider_job_id is not None:
                    failed(ValueError("Solve preparation discarded because inputs changed"))
                return
            system, prepared, imported_meshes = result
            project.physical_system = system
            if mesh_quality_action == "repair":
                project.imported_meshes = imported_meshes
                self.mesh_state_changed.emit("mesh_auto_repaired")
            status = {
                PhysicalSolveKind.EXTERIOR_BEM: "Initializing exterior solver...",
                PhysicalSolveKind.INTERIOR_FEM: "Initializing interior FEM solver...",
            }.get(prepared.solve_kind, "Initializing coupled solver...")
            if not self._start_prepared_system_solve(prepared, status):
                if provider_job_id is not None:
                    failed(ValueError("The prepared solve could not start."))
                else:
                    self._view.show_status("Solve cancelled")

        if self._preparations is not None:
            self._preparations.submit(
                "solve",
                "Preparing solve...",
                work,
                complete,
                failed,
                report_progress=True,
                settled=release_idle,
            )
        else:
            # Non-window hosts can still use the synchronous controller seam.
            try:
                complete(work(self._view.show_status))
            except Exception as exc:
                failed(exc)
            finally:
                release_idle()

    def _start_prepared_system_solve(self, prepared, status: str) -> bool:
        if self._provider_job_id is not None and prepared.solve_kind == PhysicalSolveKind.EXTERIOR_BEM:
            report = analyze_exterior_mesh_topology(
                self._prepared_exterior_mesh_configs(prepared),
                symmetry=str(prepared.request.solver_options.get("symmetry", "off")),
            )
            if report.has_warnings and not self._continue_provider_mesh_warnings:
                raise ValueError("Provider solve requires valid exterior topology; inspect the mesh in the host.")
        if prepared.solve_kind == PhysicalSolveKind.EXTERIOR_BEM:
            if self._provider_job_id is None and not self._confirm_exterior_mesh_topology(
                self._prepared_exterior_mesh_configs(prepared),
                symmetry=str(prepared.request.solver_options.get("symmetry", "off")),
            ):
                return False
        compiled_system = prepared.request.compiled_system
        impedance_normalization = normalization_records(getattr(compiled_system, "metadata", {}))
        mismatched = [
            record
            for record in impedance_normalization.values()
            if record.relative_side_mismatch is not None
            and record.relative_side_mismatch > ACOUSTIC_AREA_MISMATCH_WARNING_THRESHOLD
        ]
        if mismatched and self._provider_job_id is None:
            details = "\n".join(
                f"• {record.component_name}: {record.positive_side_area_m2 * 10_000.0:.2f} cm² versus "
                f"{record.negative_side_area_m2 * 10_000.0:.2f} cm² "
                f"({record.relative_side_mismatch:.1%})"
                for record in mismatched
            )
            self._view.warn(
                "Diaphragm area mismatch",
                "Front and rear driven areas differ by more than 10%. "
                "Normalized acoustic impedance will use their average:\n\n" + details,
            )
        if getattr(prepared, "pattern_band_hz", None) is not None:
            self._view.set_workflow_phase(OperationPhase.RUNNING)
            self._view.show_status("Preparing continuous speaker package...")
            return self._solve_controller.start(prepared)
        self._begin_run(status)
        regions = tuple(getattr(compiled_system, "regions", ()))
        reference_region = regions[0] if regions else None
        self._session.acoustic_impedance_density_kg_per_m3 = float(getattr(reference_region, "density_kg_per_m3", 1.21))
        self._session.acoustic_impedance_sound_speed_m_per_s = float(
            getattr(reference_region, "sound_speed_m_per_s", 343.0)
        )
        channel_names = [str(value) for value in prepared.excitation_channel_names.tolist()]
        ports_by_id = {port.id: port for port in prepared.request.compiled_system.excitation_ports}
        excitation_ports = [ports_by_id[port_id] for port_id in prepared.request.excitation_port_ids]
        excitation_component_ids = [port.component_id for port in excitation_ports]
        if prepared.solve_kind == PhysicalSolveKind.EXTERIOR_BEM and all(
            component_id in impedance_normalization for component_id in excitation_component_ids
        ):
            self._session.acoustic_impedance_effective_areas_m2 = tuple(
                impedance_normalization[component_id].effective_area_m2 for component_id in excitation_component_ids
            )
        voltage_channels = {
            channel_name
            for channel_name, port in zip(
                channel_names,
                excitation_ports,
                strict=True,
            )
            if port.kind == ExcitationPortKind.VOLTAGE
        }
        prescribed_velocity_channels = {
            channel_name
            for channel_name, port in zip(
                channel_names,
                excitation_ports,
                strict=True,
            )
            if port.kind == ExcitationPortKind.NORMAL_VELOCITY
        }
        self._session.voltage_channel_names = frozenset(voltage_channels - prescribed_velocity_channels)
        transducers = [
            component
            for component in prepared.request.compiled_system.components
            if component.kind == ComponentKind.ELECTRODYNAMIC_TRANSDUCER
        ]
        interfaces = prepared.request.compiled_system.interfaces
        if prepared.solve_kind == PhysicalSolveKind.COUPLED_BEM_FEM and interfaces:
            self._session.interface_velocity = InterfaceVelocityDataset(
                excitation_port_ids=tuple(prepared.request.excitation_port_ids),
                excitation_channel_names=np.asarray(prepared.excitation_channel_names).copy(),
                voltage_excitation_mask=np.asarray(
                    [port.kind == ExcitationPortKind.VOLTAGE for port in excitation_ports]
                ),
                interface_ids=tuple(item.id for item in interfaces),
                interface_names=np.asarray([item.name for item in interfaces]),
            )
        radiation_domain = next((d for d in prepared.result_domains if d.id == RADIATION_SOURCE_DOMAIN_ID), None)
        if radiation_domain is not None:
            self._session.interface_radiation = InterfaceRadiationDataset(
                excitation_port_ids=tuple(prepared.request.excitation_port_ids),
                excitation_channel_names=np.asarray(prepared.excitation_channel_names).copy(),
                voltage_excitation_mask=np.asarray(
                    [port.kind == ExcitationPortKind.VOLTAGE for port in excitation_ports]
                ),
                source_ids=tuple(radiation_domain.coordinates["source_id"].astype(str)),
                source_names=np.asarray(radiation_domain.coordinates["name"]).copy(),
                points_m=np.asarray(radiation_domain.metadata["points_m"], dtype=float),
            )
        transducer_names = np.asarray([component.name for component in transducers])
        if transducer_names.size:
            channel_by_component_id = {
                port.component_id: channel_name
                for channel_name, port in zip(channel_names, excitation_ports, strict=True)
            }
            self._session.transducer_motion = TransducerMotionDataset(
                excitation_channel_names=np.asarray(prepared.excitation_channel_names).copy(),
                transducer_names=transducer_names,
                transducer_channel_names=np.asarray(
                    [channel_by_component_id.get(component.id, "main") for component in transducers]
                ),
                transducer_resistance_ohm=np.asarray(
                    [transducer_rated_resistance_ohm(component.parameters) for component in transducers],
                    dtype=np.float64,
                ),
            )
            voltage_channel_names = np.asarray(
                list(dict.fromkeys(name for name in channel_names if name in self._session.voltage_channel_names))
            )
            self._session.electrical_impedance = ElectricalImpedanceDataset(
                excitation_port_ids=tuple(prepared.request.excitation_port_ids),
                excitation_channel_names=np.asarray(prepared.excitation_channel_names).copy(),
                excitation_component_ids=np.asarray([port.component_id for port in excitation_ports]),
                transducer_component_ids=np.asarray([component.id for component in transducers]),
                physical_driver_orbit_counts=np.asarray(
                    [int(component.parameters.get("physical_driver_orbit_count", 1)) for component in transducers],
                    dtype=np.int64,
                ),
                channel_names=voltage_channel_names,
            )
            if prepared.solve_kind == PhysicalSolveKind.COUPLED_BEM_FEM:
                effective_areas = [
                    impedance_normalization[component.id].effective_area_m2
                    for component in transducers
                    if component.id in impedance_normalization
                ]
                self._session.acoustic_load_impedance = AcousticLoadImpedanceDataset(
                    excitation_port_ids=tuple(prepared.request.excitation_port_ids),
                    excitation_port_kinds=np.asarray([port.kind.value for port in excitation_ports]),
                    excitation_component_ids=np.asarray([port.component_id for port in excitation_ports]),
                    transducer_component_ids=np.asarray([component.id for component in transducers]),
                    transducer_names=np.asarray([component.name for component in transducers]),
                    bl_n_per_a=np.asarray(
                        [component.parameters["bl_n_per_a"] for component in transducers],
                        dtype=np.float64,
                    ),
                    mmd_kg=np.asarray(
                        [component.parameters["mmd_kg"] for component in transducers],
                        dtype=np.float64,
                    ),
                    cms_m_per_n=np.asarray(
                        [component.parameters["cms_m_per_n"] for component in transducers],
                        dtype=np.float64,
                    ),
                    rms_n_s_per_m=np.asarray(
                        [component.parameters["rms_n_s_per_m"] for component in transducers],
                        dtype=np.float64,
                    ),
                    effective_area_m2=(
                        np.asarray(effective_areas, dtype=np.float64)
                        if len(effective_areas) == len(transducers)
                        else None
                    ),
                    density_kg_per_m3=self._session.acoustic_impedance_density_kg_per_m3,
                    sound_speed_m_per_s=self._session.acoustic_impedance_sound_speed_m_per_s,
                )
        self._session.result_builder = SolvedSystemBuilder(
            frequencies_hz=prepared.request.frequencies_hz,
            excitation_ids=prepared.request.excitation_port_ids,
            provenance=SolveProvenance(
                backend_id=prepared.backend_id,
                solve_kind=prepared.solve_kind.value,
                solver_options=dict(prepared.request.solver_options),
            ),
            domains=prepared.result_domains,
            compiled_system=prepared.request.compiled_system,
        )
        self._session.live_projector = LiveResultProjector(prepared)
        self._solve_controller.start(prepared)
        return True

    def _confirm_exterior_mesh_topology(
        self,
        mesh_configs: tuple[MeshConfig, ...],
        *,
        symmetry: str,
    ) -> bool:
        try:
            report = analyze_exterior_mesh_topology(mesh_configs, symmetry=symmetry)
        except (OSError, ValueError) as exc:
            self._view.warn("Mesh topology validation failed", str(exc))
            return False
        self._view.show_mesh_topology_issues(report)
        if not report.has_warnings:
            return True
        return self._view.confirm_mesh_topology_warning(report)

    @staticmethod
    def _prepared_exterior_mesh_configs(prepared) -> tuple[MeshConfig, ...]:
        compiled = prepared.request.compiled_system
        exterior = next(region for region in compiled.regions if region.kind == AcousticRegionKind.UNBOUNDED_AIR)
        meshes_by_id = {mesh.id: mesh for mesh in compiled.meshes}
        return tuple(
            MeshConfig(
                name=meshes_by_id[mesh_id].name,
                file=meshes_by_id[mesh_id].file,
                scale_factor=meshes_by_id[mesh_id].scale_to_m,
                translation_m=meshes_by_id[mesh_id].translation_m,
                mesh_data=meshes_by_id[mesh_id].mesh_data,
            )
            for mesh_id in exterior.mesh_ids
        )

    # -- cancelling ---------------------------------------------------------

    @Slot()
    def cancel_current_operation(self) -> None:
        if (
            self._preparations is not None
            and self._preparations.active
            and not self._solve_controller.active
            and not self._geometry_controller.active
        ):
            if self._provider_job_id is not None:
                self.cancel_provider_solve(self._provider_job_id)

            self._preparations.cancel_all()
            self._view.show_status("Preparation cancelled")
            return

        if self._geometry_controller.active:
            self.cancel_geometry_generation()
            return
        self.cancel_solve()

    @Slot()
    def cancel_geometry_generation(self) -> None:
        self._view.set_workflow_phase(OperationPhase.CANCELLING)
        if self._geometry_controller.active:
            self._geometry_controller.cancel()
            self._view.show_status("Stop requested; ending geometry generation...")

    @Slot()
    def cancel_solve(self) -> None:
        if self._solve_controller.active:
            self._solve_controller.cancel()
            self._view.show_status("Stop requested; waiting for current frequency...")

    # -- results ------------------------------------------------------------

    @Slot(object, object)
    def _on_solver_initialized(
        self,
        angles: np.ndarray,
        radiator_names: np.ndarray,
        sphere_metadata: dict[str, np.ndarray] | None,
    ) -> None:
        sphere_metadata = sphere_metadata or {}
        preferences = self._read_preferences()
        system = self._project().physical_system
        exterior_sound_speed = next(
            (
                region.sound_speed_m_per_s
                for region in (() if system is None else system.regions)
                if region.kind == AcousticRegionKind.UNBOUNDED_AIR
            ),
            343.0,
        )
        self._session.live_dataset = LiveSolveDataset(
            polar_angle_deg=np.asarray(angles, dtype=np.float32),
            radiator_names=np.asarray(radiator_names),
            channel_configs=self._inputs.channel_configs(),
            flat_target_normalization_enabled=preferences.normalized_channel_correction,
            flat_target_reference_angle_deg=preferences.horizontal_normalization_angle,
            polar_observation_distance_m=preferences.polar_observation_distance_m,
            exterior_sound_speed_m_per_s=exterior_sound_speed,
            acoustic_impedance_effective_area_m2=(
                np.asarray(self._session.acoustic_impedance_effective_areas_m2, dtype=np.float64)
                if self._session.acoustic_impedance_effective_areas_m2 is not None
                and len(self._session.acoustic_impedance_effective_areas_m2) == len(radiator_names)
                else None
            ),
            acoustic_impedance_density_kg_per_m3=self._session.acoustic_impedance_density_kg_per_m3,
            sphere_r_distance_m=sphere_metadata.get("r_distance_m"),
            sphere_theta_polar_rad=sphere_metadata.get("theta_polar_rad"),
            sphere_phi_azimuth_rad=sphere_metadata.get("phi_azimuth_rad"),
            voltage_channel_names=self._session.voltage_channel_names,
        )
        self._view.show_status("Solving...")

    @Slot(object)
    def _on_frequency_result(self, result: SystemFrequencyResult) -> None:
        live_dataset = self._session.live_dataset
        if live_dataset is None:
            return
        try:
            self._session.add_result(result)
        except Exception as exc:
            self._solve_controller.reject_result(str(exc))
            return
        self._plots.set_spherical_spin_available(live_dataset.has_balloon_data)
        if not self._read_preferences().live_plot_streaming:
            return
        self._plots.request_live_refresh()

    @Slot(str, str)
    def _on_solve_failed(self, message: str, details: str = "") -> None:
        if self._provider_job_id is not None:
            self._view.show_status(f"Provider solve failed: {message}")
            return
        self._view.show_error("Solve failed", mesh_solve_failure_message(message), details or None)
        self._view.show_status("Solve failed")

    @Slot(object)
    def _on_solve_finished(self, completion: SolveCompletion) -> None:
        pending = self._pending_speaker_package
        if pending is not None:
            self._pending_speaker_package = None
            self._view.set_workflow_phase(OperationPhase.IDLE)
            trained = self._solve_controller.trained_pattern
            self._solve_controller.trained_pattern = None
            if completion.completed:
                try:
                    package = export_speaker_package(trained, pending)
                    self._view.show_status(f"Exported speaker package to {package.path}")
                except Exception as exc:
                    self._view.show_error("Speaker package export failed", str(exc))
            elif completion.phase == OperationPhase.CANCELLED:
                self._view.show_status("Speaker package export cancelled")
            if self._pending_speaker_package_temp_dir is not None:
                self._pending_speaker_package_temp_dir.cleanup()
                self._pending_speaker_package_temp_dir = None
            return
        self._plots.cancel_live_refresh()
        self._view.set_workflow_phase(OperationPhase.IDLE)
        session = self._session
        session.finalize_results(status=completion.phase.value)
        provider_job_id, self._provider_job_id = self._provider_job_id, None
        if provider_job_id is not None:
            self.provider_solve_finished.emit(provider_job_id, completion, session.solved_system)
        observation_planes = getattr(self._view, "observation_plane_controller", None)
        if observation_planes is not None:
            observation_planes.sync_view()
        elapsed_s = completion.elapsed_s
        if session.has_solved_data():
            solved_count = session.solved_count
            solve_completed = completion.completed
            interior_fem = (
                session.solved_system is not None and session.solved_system.provenance.solve_kind == "interior_fem"
            )
            eligible_max_spl_channels = (
                ()
                if session.transducer_motion is None
                else session.transducer_motion.eligible_max_spl_channel_names(session.voltage_channel_names)
            )
            configured_max_spl_limits = max_spl_limits_from_payload(self._project().max_spl_limits_by_channel)
            session.max_spl_requested = (
                solve_completed
                and not interior_fem
                and any(
                    configured_max_spl_limits.get(name) is not None and configured_max_spl_limits[name].enabled
                    for name in eligible_max_spl_channels
                )
            )
            session.use_final_isobar_resolution = solve_completed
            if solve_completed and not interior_fem:
                self._view.show_status("Rendering final high-resolution plots...")
            refreshed_dataset = None
            if self._read_preferences().live_plot_streaming or solve_completed:
                refreshed_dataset = self._plots.refresh_plots()
            if solve_completed:
                if refreshed_dataset is None:
                    refreshed_dataset = self._plots.prepared_live_dataset(
                        angle_samples=FINAL_ISOBAR_ANGLE_SAMPLES,
                        freq_samples=FINAL_ISOBAR_FREQ_SAMPLES,
                    )
                if refreshed_dataset is not None:
                    session.last_completed_visualization = refreshed_dataset.snapshot()
            session.final_isobar_plots_rendered = (
                solve_completed and not interior_fem and bool(self._plots.visible_isobar_plots())
            )
            self._view.set_plot_exports_available(True)
            self._view.set_balloon_plot_available(not interior_fem and session.live_dataset.has_balloon_data)
            self._view.set_max_spl_available(solve_completed and not interior_fem and bool(eligible_max_spl_channels))
            self._view.set_max_spl_export_available(
                solve_completed
                and not interior_fem
                and refreshed_dataset is not None
                and refreshed_dataset.max_spl is not None
            )
            self._plots.refresh_contour_controls()
            elapsed_text = f" in {elapsed_s:.1f} s"
            if completion.phase == OperationPhase.CANCELLED:
                self._view.show_status(f"Solve stopped: {session.solved_count} frequencies{elapsed_text}")
                return
            if completion.phase == OperationPhase.FAILED:
                self._view.show_status(f"Solve failed after {solved_count} frequencies{elapsed_text}")
                return
            self._view.show_status(f"Solve complete: {solved_count} frequencies{elapsed_text}")
        elif completion.phase == OperationPhase.CANCELLED:
            self._view.show_status("Solve stopped")
        else:
            self._view.set_max_spl_available(False)
            self._view.set_max_spl_export_available(False)
        self._plots.refresh_contour_controls()
