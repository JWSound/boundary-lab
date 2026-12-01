"""Preferences, theme, persisted window state, and the recent-project list."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QByteArray, QTimer, Slot
from PySide6.QtGui import QAction, QIcon, QPalette
from PySide6.QtWidgets import QDialog

from blab.ui.dialogs import (
    PreferencesDialog,
    ProjectConfigurationDialog,
)
from blab.ui.main_window.constants import (
    CAPTURE_CONTOURS_DARK_ICON,
    CAPTURE_CONTOURS_LIGHT_ICON,
    CLEAR_CONTOURS_DARK_ICON,
    CLEAR_CONTOURS_LIGHT_ICON,
    DEFAULT_DOCK_STATE_B64,
    EXPORT_DARK_ICON,
    EXPORT_LIGHT_ICON,
    PHASE_DARK_ICON,
    PHASE_LIGHT_ICON,
    PLOT_LIMITS_DARK_ICON,
    PLOT_LIMITS_LIGHT_ICON,
    SNAPSHOT_DARK_ICON,
    SNAPSHOT_LIGHT_ICON,
    SPHERICAL_SPIN_DARK_ICON,
    SPHERICAL_SPIN_LIGHT_ICON,
    SYNTAX_HIGHLIGHT_DARK_ICON,
    SYNTAX_HIGHLIGHT_LIGHT_ICON,
)
from blab.ui.project_history import (
    clear_recent_projects,
    load_recent_project_paths,
    remember_recent_project,
    remove_recent_project,
)
from blab.ui.settings import (
    GuiPreferences,
    gui_preferences_with_project_preferences,
    load_gui_preferences,
    preferences_require_solve_invalidation,
    preferences_require_visualization_refresh,
    save_application_preferences,
    save_project_defaults,
)
from blab.ui.theme import apply_application_theme

if TYPE_CHECKING:
    from blab.mcp.settings import McpSettings


class PreferencesMixin:
    """Preferences, theme, persisted window state, and the recent-project list.

    Mixed into :class:`~blab.ui.main_window.window.MainWindow`.
    """

    @Slot()
    def open_ath_setup(self) -> None:
        import sys

        if sys.platform != "darwin" or self.generator_plugins_busy():
            return
        from blab.ui.ath_setup import AthSetupDialog

        dialog = AthSetupDialog(self.settings, self)
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    def _load_preferences(self) -> GuiPreferences:
        return load_gui_preferences(self.settings)

    def _update_project_preferences(self, **changes) -> None:
        current = self.project.project_preferences or self._current_project_preferences()
        self.project.project_preferences = replace(current, **changes)
        self.preferences = replace(self.preferences, **changes)

    def _save_preferences(self) -> None:
        save_application_preferences(self.settings, self.preferences)

    def _apply_theme(self) -> None:
        apply_application_theme(self.preferences.theme)
        self._refresh_plot_export_icons()

    def _apply_field_preferences(self) -> None:
        preview = getattr(self, "preview", None)
        setter = getattr(preview, "set_observation_plane_field_preferences", None)
        if setter is not None:
            setter(
                cache_size_mb=self.preferences.field_cache_size_mb,
                translation_target_fps=self.preferences.field_translation_target_fps,
            )

    def _refresh_plot_export_icons(self) -> None:
        if not hasattr(self, "export_plot_actions"):
            return
        palette = self.palette()
        window_color = palette.color(QPalette.Window)
        light_theme = window_color.lightness() >= 128
        snapshot_icon = QIcon(str(SNAPSHOT_LIGHT_ICON if light_theme else SNAPSHOT_DARK_ICON))
        export_icon = QIcon(str(EXPORT_LIGHT_ICON if light_theme else EXPORT_DARK_ICON))
        capture_icon = QIcon(str(CAPTURE_CONTOURS_LIGHT_ICON if light_theme else CAPTURE_CONTOURS_DARK_ICON))
        clear_icon = QIcon(str(CLEAR_CONTOURS_LIGHT_ICON if light_theme else CLEAR_CONTOURS_DARK_ICON))
        syntax_icon = QIcon(str(SYNTAX_HIGHLIGHT_LIGHT_ICON if light_theme else SYNTAX_HIGHLIGHT_DARK_ICON))
        phase_icon = QIcon(str(PHASE_LIGHT_ICON if light_theme else PHASE_DARK_ICON))
        plot_limits_icon = QIcon(str(PLOT_LIMITS_LIGHT_ICON if light_theme else PLOT_LIMITS_DARK_ICON))
        spherical_spin_icon = QIcon(str(SPHERICAL_SPIN_LIGHT_ICON if light_theme else SPHERICAL_SPIN_DARK_ICON))
        for action in getattr(self, "export_plot_actions", {}).values():
            action.setIcon(snapshot_icon)
        for action in getattr(self, "export_plot_data_actions", {}).values():
            action.setIcon(export_icon)
        for action in getattr(self, "capture_contour_actions", {}).values():
            action.setIcon(capture_icon)
        for action in getattr(self, "clear_contour_actions", {}).values():
            action.setIcon(clear_icon)
        for action in getattr(self, "plot_limit_actions", {}).values():
            action.setIcon(plot_limits_icon)
        if hasattr(self, "syntax_highlighting_action"):
            self.syntax_highlighting_action.setIcon(syntax_icon)
        if hasattr(self, "spherical_spin_action"):
            self.spherical_spin_action.setIcon(spherical_spin_icon)
        on_axis_plot = getattr(self, "on_axis_plot", None)
        if on_axis_plot is not None:
            on_axis_plot.show_phase_action.setIcon(phase_icon)
        electrical_impedance_plot = getattr(self, "electrical_impedance_plot", None)
        if electrical_impedance_plot is not None:
            electrical_impedance_plot.show_phase_action.setIcon(phase_icon)

    @Slot()
    def _update_project_frequency(self) -> None:
        self.project.project_preferences = self._current_project_preferences()

    def _restore_window_state(self) -> None:
        geometry = self.settings.value("window/geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)

        dock_state = self.settings.value("window/dock_state")
        if dock_state is None:
            self.reset_window_layout()
            return
        self.workspace.restoreState(dock_state)
        self._sync_dock_view_actions()

    @Slot()
    def reset_window_layout(self) -> None:
        """Put every dock back where a first run would, hiding the plots."""
        for dock in (self.editor_dock, self.preview_dock, *self.plot_docks.values()):
            dock.setFloating(False)
        self.workspace.restoreState(QByteArray.fromBase64(DEFAULT_DOCK_STATE_B64.encode("ascii")))
        self.editor_dock.show()
        self.preview_dock.show()
        for dock in self.plot_docks.values():
            dock.hide()
        self._sync_dock_view_actions()

    def _sync_dock_view_actions(self) -> None:
        for dock_id in ("editor", "preview"):
            self._sync_panel_view_action(dock_id)
        for entry in self.plot_entries:
            action = self.plot_view_actions.get(entry.plot_id)
            dock = self.plot_docks.get(entry.plot_id)
            if action is not None and dock is not None:
                self._sync_plot_view_action(entry.plot_id)

    def _save_window_state(self) -> None:
        self.settings.setValue("window/geometry", self.saveGeometry())
        self.settings.setValue("window/dock_state", self.workspace.saveState())
        self.settings.sync()

    def _remember_recent_project(self, path: Path) -> None:
        remember_recent_project(self.settings, path)
        if hasattr(self, "open_recent_menu"):
            self._rebuild_open_recent_menu()

    def _remove_recent_project(self, path: Path) -> None:
        remove_recent_project(self.settings, path)
        if hasattr(self, "open_recent_menu"):
            self._rebuild_open_recent_menu()

    def _clear_recent_projects(self) -> None:
        clear_recent_projects(self.settings)
        self._rebuild_open_recent_menu()

    def _rebuild_open_recent_menu(self) -> None:
        self.open_recent_menu.clear()
        recent_paths = load_recent_project_paths(self.settings)
        if not recent_paths:
            empty_action = QAction("No Recent Projects", self)
            empty_action.setEnabled(False)
            self.open_recent_menu.addAction(empty_action)
            return

        for path in recent_paths:
            action = QAction(path.name or str(path), self)
            action.setToolTip(str(path))
            action.triggered.connect(lambda _checked=False, project_path=path: self.open_recent_project(project_path))
            self.open_recent_menu.addAction(action)

        self.open_recent_menu.addSeparator()
        clear_action = QAction("Clear Recent Projects", self)
        clear_action.triggered.connect(lambda _checked=False: self._clear_recent_projects())
        self.open_recent_menu.addAction(clear_action)

    @Slot()
    def open_project_configuration(self) -> None:
        current = self._current_project_preferences()
        dialog = ProjectConfigurationDialog(current, self)
        try:
            if dialog.exec() != QDialog.Accepted:
                return
            project = dialog.configuration()
            effective = gui_preferences_with_project_preferences(self.preferences, project)
            invalidate = preferences_require_solve_invalidation(self.preferences, effective)

            if invalidate and not self._confirm_clear_solved_data():
                return

            if project != current:
                self.preferences = effective
                self.project.project_preferences = project

                if invalidate:
                    self.solve_results_invalidated.emit("project_configuration_changed")
                else:
                    self.refresh_project_presentation()

            if dialog.use_as_defaults.isChecked():
                self.new_project_defaults = project
                save_project_defaults(self.settings, project)
            self.status_label.setText("Project configuration updated")
        finally:
            dialog.deleteLater()

    def refresh_project_presentation(self) -> None:
        """Apply the current presentation and drive settings to existing results."""
        preferences = self.preferences

        if self.live_dataset is not None:
            self.live_dataset.set_channel_synthesis(
                self.channel_configs(),
                flat_target_enabled=preferences.normalized_channel_correction,
                flat_target_reference_angle_deg=preferences.horizontal_normalization_angle,
            )

        if self.balloon_window is not None and self.balloon_window.isVisible():
            self.balloon_window.set_presentation(
                preferences.spl_min_db,
                preferences.spl_max_db,
                preferences.polar_smoothing,
            )

        self._refresh_channel_responses()

    @Slot()
    def open_preferences(self) -> None:
        dialog = PreferencesDialog(
            self.preferences,
            self,
            mcp_runtime=self.mcp_runtime,
            apply_changes=self._apply_preferences_changes,
        )
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    def _apply_preferences_changes(self, preferences: GuiPreferences, mcp_settings: McpSettings | None) -> bool:
        symmetry_will_be_disabled = (
            self.backend_health.effective_symmetry(
                self.symmetry,
                preferences,
            )
            != self.symmetry
        )
        requires_invalidation = symmetry_will_be_disabled or preferences_require_solve_invalidation(
            self.preferences, preferences
        )

        if requires_invalidation and not self._confirm_clear_solved_data():
            return False

        try:
            if mcp_settings is not None:
                self.mcp_runtime.apply(mcp_settings)
        except (OSError, ValueError) as error:
            self.show_error("Could not save MCP preferences", str(error))
            return False

        self.apply_application_preferences(preferences)
        return True

    def apply_application_preferences(self, preferences) -> None:
        previous_preferences = self.preferences
        self.preferences = preferences
        self._apply_field_preferences()
        self._save_preferences()
        symmetry_disabled = self.reconcile_symmetry_with_backend()
        QTimer.singleShot(0, self._apply_theme)
        self.mesh_state_changed.emit("preferences_changed")
        if symmetry_disabled or preferences_require_solve_invalidation(previous_preferences, self.preferences):
            self.solve_results_invalidated.emit("preferences_changed")
        elif preferences_require_visualization_refresh(previous_preferences, self.preferences):
            self.visualization_settings_changed.emit("preferences_changed")
        mcp_status = self.mcp_runtime.status()
        self.status_label.setText(mcp_status if mcp_status.startswith("Could not start") else "Preferences updated")
        self.backend_health.check_selected_backend()

    def generator_plugins_busy(self) -> bool:
        return self.geometry_controller.active or self.solve_controller.active or self.preparations.active

    @Slot()
    def open_generator_plugins(self) -> None:
        from blab.generators.catalog import provider_catalog
        from blab.ui.provider_preferences import ProviderPackagesDialog

        if self.generator_plugins_busy():
            self.status_label.setText("Generator Plugins are unavailable while preparing, generating or solving.")
            return
        dialog = ProviderPackagesDialog(
            self.preferences.enabled_geometry_providers,
            self,
            is_busy=self.generator_plugins_busy,
        )
        try:
            if dialog.exec() != QDialog.Accepted:
                return
            self.preferences.enabled_geometry_providers = tuple(sorted(dialog.enabled))
            provider_catalog().enabled = set(dialog.enabled)
            self._save_preferences()
            self.rebuild_generator_document_tabs()
            self.status_label.setText("Generator Plugins updated")
        finally:
            dialog.deleteLater()
