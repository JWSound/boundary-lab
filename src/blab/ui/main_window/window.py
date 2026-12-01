"""The MainWindow shell: construction, Qt overrides, and project state properties."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from PySide6.QtCore import QEvent, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QDockWidget,
    QLabel,
    QMainWindow,
    QMenu,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QWidget,
)

from blab import __version__
from blab.config import RadiatorConfig
from blab.generators.base import GeneratedGeometry, GeneratorDocument
from blab.live import (
    LiveSolveDataset,
)
from blab.paths import working_runs_root
from blab.project.model import (
    ImportedMeshState,
    ProjectDocument,
)
from blab.solve_results import SolvedSystem
from blab.ui.activity import ActivityController
from blab.ui.dialogs import (
    ChannelConfigDialog,
    MeshDialogEntry,
)
from blab.ui.drag_drop import project_drop_path
from blab.ui.electrical_impedance_plot import ElectricalImpedanceCanvas
from blab.ui.excursion_plot import (
    ExcursionCanvas,
    InterfaceRadiationCanvas,
    InterfaceVelocityCanvas,
    RealInputPowerCanvas,
)
from blab.ui.file_dialogs import FileDialogService
from blab.ui.frequency_range_control import FrequencyRangeControl
from blab.ui.group_delay_plot import GroupDelayCanvas
from blab.ui.main_window.backend_health import BackendHealthController
from blab.ui.main_window.channels import ChannelsMixin
from blab.ui.main_window.constants import (
    LIVE_PLOT_REFRESH_INTERVAL_MS,
)
from blab.ui.main_window.dialog_actions import DialogActionsMixin
from blab.ui.main_window.exports import ExportsMixin
from blab.ui.main_window.generator_documents import GeneratorDocumentsMixin
from blab.ui.main_window.geometry_store import GeometryStore
from blab.ui.main_window.geometry_workflow import GeometryWorkflowController
from blab.ui.main_window.mesh_workflow import MeshWorkflowMixin
from blab.ui.main_window.observation_planes import ObservationPlaneController
from blab.ui.main_window.panels import PanelVisibilityMixin
from blab.ui.main_window.plot_presenter import PlotPresenterMixin
from blab.ui.main_window.preferences import PreferencesMixin
from blab.ui.main_window.project_session import ProjectSession
from blab.ui.main_window.project_workflow import ProjectWorkflowController
from blab.ui.main_window.radiators import RadiatorsMixin
from blab.ui.main_window.solve_session import SolveSession
from blab.ui.main_window.solve_workflow import SolveWorkflowController
from blab.ui.main_window.state_sync import StateSyncMixin
from blab.ui.main_window.view_builder import ViewBuilderMixin
from blab.ui.main_window_widgets import (
    DesignTabBar,
    PlotDataExportSpec,
    PlotEntry,
)
from blab.ui.max_spl_plot import MaxSplCanvas
from blab.ui.mesh_assembly import (
    MeshAssemblyService,
)
from blab.ui.observation_plane_results import observation_field_results_from_solved_system
from blab.ui.operation_controllers import (
    GeometryController,
    SolveController,
)
from blab.ui.plots import (
    ImpedanceCanvas,
    IsobarCanvas,
    OnAxisResponseCanvas,
    SpinoramaCanvas,
)
from blab.ui.preparation_worker import PreparationController
from blab.ui.provider_host import DesktopProviderHost
from blab.ui.result_projection import (
    ResultProjectionService,
)
from blab.ui.settings import (
    application_settings,
    load_syntax_highlighting_enabled,
    project_preferences_from_gui,
    settings_int,
)

_FILE_DROP_EVENTS = (QEvent.Type.DragEnter, QEvent.Type.DragMove, QEvent.Type.Drop)


class MainWindow(
    ViewBuilderMixin,
    PanelVisibilityMixin,
    PreferencesMixin,
    GeneratorDocumentsMixin,
    StateSyncMixin,
    MeshWorkflowMixin,
    RadiatorsMixin,
    ChannelsMixin,
    ExportsMixin,
    DialogActionsMixin,
    PlotPresenterMixin,
    QMainWindow,
):
    mesh_state_changed = Signal(str)

    project_state_changed = Signal(str)

    solve_results_invalidated = Signal(str)

    visualization_settings_changed = Signal(str)

    def _project_document(self) -> ProjectDocument:
        return self._project_session().document

    def _project_session(self) -> ProjectSession:
        session = getattr(self, "project_session", None)
        if session is None:
            session = ProjectSession()
            self.project_session = session
        return session

    # The open project, its file and its save state live on ProjectSession;
    # these properties keep the historical attribute names working.

    @property
    def project(self) -> ProjectDocument:
        return self._project_session().document

    @project.setter
    def project(self, value: ProjectDocument) -> None:
        self._project_session().document = value

    @property
    def project_path(self) -> Path | None:
        return self._project_session().path

    @project_path.setter
    def project_path(self, value: Path | None) -> None:
        self._project_session().path = value

    @property
    def _project_clean_payload(self) -> dict | None:
        return self._project_session().clean_payload

    @_project_clean_payload.setter
    def _project_clean_payload(self, value: dict | None) -> None:
        self._project_session().clean_payload = value

    def _geometry_store(self) -> GeometryStore:
        store = getattr(self, "geometry_store", None)
        if store is None:
            store = GeometryStore()
            self.geometry_store = store
        return store

    def _solve_session(self) -> SolveSession:
        session = getattr(self, "solve_session", None)
        if session is None:
            session = SolveSession()
            self.solve_session = session
        return session

    # The live solve results are shared by seven modules; they live on
    # SolveSession, and these properties keep the historical attribute names
    # working for every reader.

    @property
    def live_dataset(self) -> LiveSolveDataset | None:
        return self._solve_session().live_dataset

    @live_dataset.setter
    def live_dataset(self, value: LiveSolveDataset | None) -> None:
        self._solve_session().live_dataset = value

    @property
    def solved_system(self) -> SolvedSystem | None:
        """Canonical raw result snapshot for the most recent solve."""

        return self._solve_session().solved_system

    @property
    def generated_geometry_by_document_id(self) -> dict[str, GeneratedGeometry]:
        return self._geometry_store().generated_by_document_id

    @generated_geometry_by_document_id.setter
    def generated_geometry_by_document_id(self, value: dict[str, GeneratedGeometry]) -> None:
        self._geometry_store().generated_by_document_id = dict(value)

    @property
    def imported_radiators(self) -> tuple[RadiatorConfig, ...]:
        return self._geometry_store().imported_radiators

    @imported_radiators.setter
    def imported_radiators(self, value: tuple[RadiatorConfig, ...]) -> None:
        self._geometry_store().imported_radiators = tuple(value)

    @property
    def generator_documents(self) -> tuple[GeneratorDocument, ...]:
        return self._project_document().generator_documents

    @generator_documents.setter
    def generator_documents(self, value: tuple[GeneratorDocument, ...]) -> None:
        self._project_document().generator_documents = tuple(value)

    @property
    def active_generator_document_id(self) -> str | None:
        return self._project_document().active_generator_document_id

    @active_generator_document_id.setter
    def active_generator_document_id(self, value: str | None) -> None:
        self._project_document().active_generator_document_id = value

    @property
    def imported_meshes(self) -> tuple[MeshDialogEntry, ...]:
        return tuple(
            MeshDialogEntry(
                name=mesh.name,
                source_file=mesh.source_file,
                cleaned_file=mesh.cleaned_file,
                scale_factor=mesh.scale_factor,
                translation_mm=mesh.translation_mm,
                enabled=mesh.enabled,
            )
            for mesh in self._project_document().imported_meshes
        )

    @imported_meshes.setter
    def imported_meshes(self, value: tuple[MeshDialogEntry, ...]) -> None:
        self._project_document().imported_meshes = tuple(
            ImportedMeshState(
                name=mesh.name,
                source_file=mesh.source_file,
                cleaned_file=mesh.cleaned_file,
                scale_factor=mesh.scale_factor,
                translation_mm=mesh.translation_mm,
                enabled=mesh.enabled,
            )
            for mesh in value
        )

    @property
    def stitch_imported_meshes(self) -> bool:
        return self._project_document().stitch_imported_meshes

    @stitch_imported_meshes.setter
    def stitch_imported_meshes(self, value: bool) -> None:
        self._project_document().stitch_imported_meshes = bool(value)

    @property
    def symmetry(self) -> str:
        return self._project_document().symmetry

    @symmetry.setter
    def symmetry(self, value: str) -> None:
        self._project_document().symmetry = value

    def __init__(self, startup_status: Callable[[str], None] | None = None):
        super().__init__()

        def startup(stage: str) -> None:
            if startup_status is not None:
                startup_status(stage)

        startup("Loading saved settings...")
        self.settings = application_settings()
        self.file_dialogs = FileDialogService(self.settings)
        self.setWindowTitle(f"Boundary Lab Beta {__version__}")
        self.resize(1500, 900)
        self.preferences = self._load_preferences()
        from blab.generators.catalog import provider_catalog

        provider_catalog().enabled = set(self.preferences.enabled_geometry_providers)
        provider_catalog().scan()
        # Needed before the design tabs are built.
        self.syntax_highlighting_enabled = load_syntax_highlighting_enabled(self.settings)
        self.project_session = ProjectSession()
        self.activities = ActivityController(self)
        self.preparations = PreparationController(self, self.activities)
        self._operation_activities = {}
        self.mesh_assembly_service = MeshAssemblyService(working_runs_root() / "imported_meshes")
        self.result_projection_service = ResultProjectionService()
        self.geometry_controller = GeometryController(self)
        self.solve_controller = SolveController(self)
        self.backend_health = BackendHealthController(self, preferences=lambda: self.preferences)
        self.backend_health.capability_changed.connect(self.mesh_state_changed)
        self._apply_theme()
        self.geometry_store = GeometryStore()
        self.solve_session = SolveSession()
        self.solve_workflow = SolveWorkflowController(
            self,
            view=self,
            plots=self,
            inputs=self,
            session=self.solve_session,
            project=self._project_document,
            preferences=lambda: self.preferences,
            geometry_controller=self.geometry_controller,
            solve_controller=self.solve_controller,
            preparations=self.preparations,
        )
        self.solve_workflow.mesh_state_changed.connect(self.mesh_state_changed)
        self.geometry_workflow = GeometryWorkflowController(
            self,
            view=self,
            plots=self,
            inputs=self,
            geometry_controller=self.geometry_controller,
            solve_controller=self.solve_controller,
        )
        self.geometry_workflow.mesh_state_changed.connect(self.mesh_state_changed)
        self.geometry_workflow.solve_results_invalidated.connect(self.solve_results_invalidated)
        self.project_workflow = ProjectWorkflowController(
            self,
            view=self,
            inputs=self,
            session=self.project_session,
            solve_session=self.solve_session,
            geometry_store=self.geometry_store,
            preferences=lambda: self.preferences,
            set_preferences=self._set_preferences,
            new_project_defaults=lambda: self.new_project_defaults,
            default_generator_provider=lambda: str(self.settings.value("providers/default", "ath")),
            remember_recent=lambda path: self._remember_recent_project(path),
            forget_recent=lambda path: self._remove_recent_project(path),
            activities=self.activities,
            preparations=self.preparations,
        )
        self.project_workflow.project_state_changed.connect(self.project_state_changed)
        self.project_workflow.solve_results_invalidated.connect(self.solve_results_invalidated)
        self.balloon_window: QWidget | None = None
        self.channel_config_dialog: ChannelConfigDialog | None = None
        self._last_imported_mesh_focus_check_at = 0.0
        self._imported_mesh_source_fingerprints: dict[str, tuple[int, int]] = {}
        self._plot_dpi_screen = None
        self._plot_dpi_window_handle = None
        self._plot_dpi_refresh_pending = False
        self._plot_activation_refresh_pending = False
        self._live_plot_refresh_dirty = False
        self._live_plot_refresh_timer = QTimer(self)
        self._live_plot_refresh_timer.setSingleShot(True)
        self._live_plot_refresh_timer.setInterval(LIVE_PLOT_REFRESH_INTERVAL_MS)
        self._live_plot_refresh_timer.timeout.connect(self.flush_live_refresh)
        startup("Building design editor...")
        self.editor_pages = QStackedWidget()
        self.editor_tabs = DesignTabBar()
        self.editor_tabs.setExpanding(False)
        self.editor_tabs.setUsesScrollButtons(True)
        self.editor_tabs.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.add_design_button = QToolButton()
        self.add_design_button.setText("+")
        self.add_design_button.setAccessibleName("Add design")
        self.add_design_button.setToolTip("Add design")
        self.add_design_button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.add_design_button.clicked.connect(self.choose_generator_plugin)
        self.add_design_menu = QMenu(self.add_design_button)
        self.add_design_menu.triggered.connect(lambda action: self.add_generator_document(action.data()))
        self.editor_tabs.setDocumentMode(True)
        self.editor_tabs.setTabsClosable(True)
        self.editor_tabs.currentChanged.connect(self.editor_pages.setCurrentIndex)
        self.editor_tabs.currentChanged.connect(self._on_active_generator_tab_changed)
        self.editor_tabs.tabCloseRequested.connect(self._remove_generator_document_at)

        startup("Creating mesh preview...")
        from blab.ui.mesh_preview import MeshPreview

        self.preview = MeshPreview()
        self._apply_field_preferences()
        self.observation_plane_controller = ObservationPlaneController(
            self,
            window=self,
            preview=self.preview,
            project=self._project_document,
            show_status=self.show_status,
            field_results=lambda: observation_field_results_from_solved_system(
                self.solved_system,
                component_channel_by_id=self.project.component_channel_by_id,
                channel_configs=self.channel_configs(),
                flat_target_enabled=self.preferences.normalized_channel_correction,
                flat_target_reference_angle_deg=self.preferences.horizontal_normalization_angle,
            ),
        )
        if self.has_solver_meshes():
            startup("Loading mesh preview...")
            self._refresh_mesh_preview()

        self.generate_button = QPushButton("Generate (F7)")
        self.generate_button.setShortcut(QKeySequence("F7"))
        self.solve_button = QPushButton("Solve (F5)")
        self.solve_button.setShortcut(QKeySequence("F5"))
        self.cancel_button = QPushButton("Stop (Shift+F5)")
        self.cancel_button.setShortcut(QKeySequence("Shift+F5"))
        self.cancel_button.setEnabled(False)
        self.mesh_config_button = QPushButton("Meshes")
        self.system_config_button = QPushButton("System")
        self.channel_config_button = QPushButton("Channels")
        self.system_config_button.setEnabled(self.has_solver_meshes())

        freq_min = settings_int(self.settings, "solve/freq_min_hz", 200)
        freq_max = settings_int(self.settings, "solve/freq_max_hz", 20000)
        freq_count = settings_int(self.settings, "solve/freq_count", 41)

        self.frequency_control = FrequencyRangeControl(freq_min, freq_max)
        self.freq_count_slider = self._make_slider(3, 200, freq_count)
        self.freq_count_slider.setSingleStep(2)

        self.freq_count_spin = self._make_spin(3, 200, freq_count)

        self.new_project_defaults = project_preferences_from_gui(
            self.preferences, freq_min_hz=max(1, freq_min), freq_max_hz=max(1, freq_max), freq_count=max(1, freq_count)
        )
        self.status_label = QLabel("Ready")
        startup("Creating plot panels...")
        self.horizontal_plot = IsobarCanvas("Horizontal Isobar")
        self.vertical_plot = IsobarCanvas("Vertical Isobar")
        self.impedance_plot = ImpedanceCanvas()
        self.electrical_impedance_plot = ElectricalImpedanceCanvas()
        self.on_axis_plot = OnAxisResponseCanvas()
        self.group_delay_plot = GroupDelayCanvas()
        self.excursion_plot = ExcursionCanvas()
        self.real_input_power_plot = RealInputPowerCanvas()
        self.real_input_power_plot.setEnabled(False)
        self.interface_radiation_plot = InterfaceRadiationCanvas()
        self.interface_radiation_plot.setEnabled(False)
        self.interface_velocity_plot = InterfaceVelocityCanvas()
        self.interface_velocity_plot.setEnabled(False)
        self.max_spl_plot = MaxSplCanvas()
        self.max_spl_plot.calculate_action.triggered.connect(self.calculate_max_spl)
        self.spinorama_plot = SpinoramaCanvas()
        self.plot_entries = (
            PlotEntry(
                "horizontal_isobar",
                "Horizontal Isobar",
                "horizontal_isobar.png",
                self.horizontal_plot,
                self._update_horizontal_plot,
                PlotDataExportSpec("horizontal_polar", target_kind="directory"),
            ),
            PlotEntry(
                "vertical_isobar",
                "Vertical Isobar",
                "vertical_isobar.png",
                self.vertical_plot,
                self._update_vertical_plot,
                PlotDataExportSpec("vertical_polar", target_kind="directory"),
            ),
            PlotEntry(
                "acoustic_impedance",
                "Acoustic Impedance",
                "acoustic_impedance.png",
                self.impedance_plot,
                self._update_impedance_plot,
                PlotDataExportSpec("acoustic_impedance.txt"),
            ),
            PlotEntry(
                "electrical_impedance",
                "Electrical Impedance",
                "electrical_impedance.png",
                self.electrical_impedance_plot,
                self._update_electrical_impedance_plot,
                PlotDataExportSpec("electrical_impedance.txt"),
            ),
            PlotEntry(
                "on_axis_frequency_response",
                "On-Axis Frequency Response",
                "on_axis_frequency_response.png",
                self.on_axis_plot,
                self._update_on_axis_plot,
                PlotDataExportSpec("on_axis_responses", target_kind="directory"),
            ),
            PlotEntry(
                "group_delay",
                "Group Delay",
                "group_delay.png",
                self.group_delay_plot,
                self._update_group_delay_plot,
                PlotDataExportSpec("group_delay.txt"),
            ),
            PlotEntry(
                "real_input_power",
                "Real Input Power",
                "real_input_power.png",
                self.real_input_power_plot,
                self._update_real_input_power_plot,
                PlotDataExportSpec("real_input_power.txt"),
            ),
            PlotEntry(
                "interface_radiation",
                "Radiated SPL by Interface",
                "interface_radiation.png",
                self.interface_radiation_plot,
                self._update_interface_radiation_plot,
                PlotDataExportSpec("interface_radiation.txt"),
            ),
            PlotEntry(
                "interface_velocity",
                "Interface Particle Velocity",
                "interface_velocity.png",
                self.interface_velocity_plot,
                self._update_interface_velocity_plot,
                PlotDataExportSpec("interface_velocity.txt"),
            ),
            PlotEntry(
                "transducer_excursion",
                "Transducer Excursion",
                "transducer_excursion.png",
                self.excursion_plot,
                self._update_excursion_plot,
                PlotDataExportSpec("transducer_excursion.txt"),
            ),
            PlotEntry(
                "max_spl",
                "Maximum SPL",
                "maximum_spl.png",
                self.max_spl_plot,
                self._update_max_spl_plot,
                PlotDataExportSpec("maximum_spl.txt"),
            ),
            PlotEntry(
                "spinorama",
                "Spinorama",
                "spinorama.png",
                self.spinorama_plot,
                self._update_spinorama_plot,
                PlotDataExportSpec("spinorama.txt"),
            ),
        )
        self.plot_view_actions: dict[str, QAction] = {}
        self.export_plot_actions: dict[str, QAction] = {}
        self.export_plot_data_actions: dict[str, QAction] = {}
        self.plot_limit_actions: dict[str, QAction] = {}
        self.panel_view_actions: dict[str, QAction] = {}
        self.plot_docks: dict[str, QDockWidget] = {}
        self.capture_contour_actions: dict[str, QAction] = {}
        self.clear_contour_actions: dict[str, QAction] = {}

        startup("Wiring controls...")
        self._wire_controls()
        startup("Building menus...")
        self._build_menu_bar()
        startup("Building main layout...")
        self._build_layout()
        self._connect_state_events()
        self._connect_operation_controllers()
        self.provider_host = DesktopProviderHost(self)
        self.geometry_controller.host_factory = self.provider_host.bind
        self.geometry_controller.state_changed.connect(self.update_provider_editor_states)
        self.solve_controller.state_changed.connect(self.update_provider_editor_states)
        startup("Restoring window layout...")
        self._restore_window_state()
        startup("Starting new project...")

        self.new_project()
        from blab.ui.mcp_runtime import McpRuntime

        self.mcp_runtime = McpRuntime(self)

        # Native viewports and text editors can accept URLs before they reach the window.
        self.setAcceptDrops(True)
        QApplication.instance().installEventFilter(self)

        # Splash updates process events during construction, before the status label exists.
        self.backend_health.availability_failed.connect(self.show_status)
        QTimer.singleShot(0, self.backend_health.check_selected_backend)

    # -- solve workflow ----------------------------------------------------
    # Buttons, menu actions and the F5/Shift+F5 shortcuts are connected to the
    # window; these forward to the controller that now owns the behaviour.

    @Slot()
    def start_solve(self) -> None:
        if self.preparations.active:
            return
        self.solve_workflow.start_solve()

    @Slot()
    def cancel_current_operation(self) -> None:
        self.solve_workflow.cancel_current_operation()

    @Slot()
    def cancel_geometry_generation(self) -> None:
        self.solve_workflow.cancel_geometry_generation()

    @Slot()
    def cancel_solve(self) -> None:
        self.solve_workflow.cancel_solve()

    @Slot()
    def generate_geometry(self) -> None:
        if self.preparations.active:
            return
        self.geometry_workflow.generate_geometry()

    # -- project workflow --------------------------------------------------
    # File menu actions, the recent-project list and the drag-and-drop config
    # handlers are connected to the window; these forward to the controller
    # that now owns the behaviour.

    def _set_preferences(self, preferences) -> None:
        self.preferences = preferences
        self._apply_field_preferences()

    @Slot()
    def new_project(self) -> None:
        self.project_workflow.new_project()

    @Slot()
    def save_project(self) -> bool:
        return self.project_workflow.save_project()

    @Slot()
    def save_project_as(self) -> bool:
        return self.project_workflow.save_project_as()

    @Slot()
    def load_project(self) -> None:
        self.project_workflow.load_project()

    @Slot()
    def open_recent_project(self, path: Path) -> None:
        self.project_workflow.open_recent_project(path)

    @Slot()
    def import_config(self) -> None:
        self.project_workflow.import_config()

    @Slot()
    def export_config(self) -> None:
        self.project_workflow.export_config()

    def import_config_path(self, path: Path, *, document_id: str | None = None) -> None:
        self.project_workflow.import_config_path(path, document_id=document_id)

    def _current_project_preferences(self):
        return self.project_workflow.current_project_preferences()

    def _has_unsaved_project_changes(self) -> bool:
        return self.project_workflow.has_unsaved_project_changes()

    def _confirm_unsaved_project_changes(self, action: str) -> bool:
        return self.project_workflow.confirm_unsaved_project_changes(action)

    def changeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().changeEvent(event)
        if event.type() == QEvent.Type.PaletteChange:
            self._refresh_plot_export_icons()
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            self._reload_updated_imported_meshes_on_focus()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        self.connect_dpi_signals()

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt override
        event_type = event.type()

        if event_type in _FILE_DROP_EVENTS and isinstance(watched, QWidget):
            window = watched.window()

            if window is self or (isinstance(window, QDockWidget) and window.parentWidget() is self):
                path = project_drop_path(event)

                if path is not None:
                    event.acceptProposedAction()

                    if event_type == QEvent.Type.Drop:
                        # Let Qt finish the drop before showing any unsaved-changes dialog.
                        QTimer.singleShot(0, self, lambda: self.project_workflow.open_selected_project(path))
                    return True

        if watched is self.editor_tabs and event_type == QEvent.Type.MouseButtonDblClick:
            index = self.editor_tabs.tabAt(event.position().toPoint())
            if 0 <= index < len(self.generator_documents):
                self.editor_tabs.setCurrentIndex(index)
                self.rename_active_generator_document()
                return True
        return super().eventFilter(watched, event)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        if not self._confirm_unsaved_project_changes("close"):
            event.ignore()
            return
        QApplication.instance().removeEventFilter(self)
        self._save_preferences()
        self._save_window_state()
        self.dispose_provider_editors()
        self.provider_host.close()
        self.mcp_runtime.close()
        self.backend_health.close()
        self.preparations.close()
        self.activities.clear()
        super().closeEvent(event)
