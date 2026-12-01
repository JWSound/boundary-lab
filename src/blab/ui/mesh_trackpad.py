"""Native macOS camera gestures for the mesh preview."""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite

import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QGuiApplication, QNativeGestureEvent, QWheelEvent


class MeshTrackpadNavigation(QObject):
    def __init__(
        self,
        viewer,
        *,
        has_mesh: Callable[[], bool],
        mesh_center: Callable[[], np.ndarray | None],
    ) -> None:
        super().__init__(viewer)
        self._viewer = viewer
        self._has_mesh = has_mesh
        self._mesh_center = mesh_center
        viewer.installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt override
        if event.type() == QEvent.Type.Wheel:
            return self._scroll(event)

        if event.type() == QEvent.Type.NativeGesture:
            return self._gesture(event)

        if event.type() == QEvent.Type.MouseMove and not event.buttons():
            interactor = self._viewer.iren

            if interactor is not None and interactor.interactor is not None:
                # VTK keeps dragging after a missed button release because its
                # mouse-move handler does not receive Qt's current button state.
                style = interactor.interactor.GetInteractorStyle()

                if style is not None and style.GetState():
                    style.StopState()
                    style.ReleaseFocus()

        return False

    def _scroll(self, event: QWheelEvent) -> bool:
        # Cocoa also estimates pixel deltas for a conventional wheel. Only its
        # phased, high-resolution scroll stream represents a touch gesture.
        if (
            event.phase() == Qt.ScrollPhase.NoScrollPhase
            or event.source() != Qt.MouseEventSource.MouseEventSynthesizedBySystem
            or event.buttons() != Qt.MouseButton.NoButton
        ):
            return False

        delta = event.pixelDelta()

        if self._has_mesh() and not delta.isNull():
            # Cocoa's horizontal scroll sign is opposite the camera-pan convention.
            self._pan(-delta.x(), delta.y())

        return True

    def _gesture(self, event: QNativeGestureEvent) -> bool:
        kind = event.gestureType()

        if kind not in (Qt.NativeGestureType.ZoomNativeGesture, Qt.NativeGestureType.RotateNativeGesture):
            return False

        if QGuiApplication.mouseButtons() != Qt.MouseButton.NoButton:
            return False

        value = event.value()

        if not self._has_mesh() or value == 0.0 or not isfinite(value):
            return True

        camera = self._viewer.camera

        if kind == Qt.NativeGestureType.ZoomNativeGesture:
            scale = 1.0 + value

            if scale <= 0.0:
                return True

            if camera.GetParallelProjection():
                camera.SetParallelScale(camera.GetParallelScale() / scale)
            else:
                camera.Dolly(scale)
                self._viewer.renderer.ResetCameraClippingRange()
        else:
            center = self._mesh_center()

            if center is None:
                return True

            from vtkmodules.vtkCommonTransforms import vtkTransform

            # Rotate the camera pose around the mesh center along the viewing
            # direction. Rolling in place would pivot around the viewport center.
            rotation = vtkTransform()
            rotation.Translate(*center)
            rotation.RotateWXYZ(-value, *camera.GetDirectionOfProjection())
            rotation.Translate(*(-center))
            camera.ApplyTransform(rotation)

        self._viewer.render()
        return True

    def _pan(self, x: int, y: int) -> None:
        renderer = self._viewer.renderer
        camera = self._viewer.camera
        focal = np.asarray(camera.GetFocalPoint())
        renderer.SetWorldPoint(*focal, 1.0)
        renderer.WorldToDisplay()
        display_x, display_y, depth = renderer.GetDisplayPoint()

        # Qt delivers logical pixels. VTK projects into the rendered framebuffer.
        ratio = self._viewer.devicePixelRatioF()
        renderer.SetDisplayPoint(display_x + x * ratio, display_y + y * ratio, depth)
        renderer.DisplayToWorld()
        target = np.asarray(renderer.GetWorldPoint())

        if not np.all(np.isfinite(target)) or target[3] == 0.0:
            return

        # Apply the scroll offset to the camera so the mesh moves in the opposite direction on screen.
        shift = target[:3] / target[3] - focal
        camera.SetFocalPoint(*(focal + shift))
        camera.SetPosition(*(np.asarray(camera.GetPosition()) + shift))
        self._viewer.render()
