from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QGuiApplication, QMouseEvent, QNativeGestureEvent, QPointingDevice, QWheelEvent
from PySide6.QtWidgets import QWidget
from vtkmodules.vtkInteractionStyle import vtkInteractorStyleTrackballCamera
from vtkmodules.vtkRenderingCore import vtkRenderer
from vtkmodules.vtkRenderingOpenGL2 import vtkGenericOpenGLRenderWindow
from vtkmodules.vtkRenderingUI import vtkGenericRenderWindowInteractor

from blab.ui.mesh_trackpad import MeshTrackpadNavigation


@pytest.fixture
def viewport(qapp):
    class Viewport(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.setMouseTracking(True)
            self.renderer = vtkRenderer()
            self.framebuffer = vtkGenericOpenGLRenderWindow()
            self.framebuffer.SetSize(800, 600)
            self.framebuffer.AddRenderer(self.renderer)
            interactor = vtkGenericRenderWindowInteractor()
            interactor.SetRenderWindow(self.framebuffer)
            interactor.SetInteractorStyle(vtkInteractorStyleTrackballCamera())
            interactor.SetEnableRender(False)
            interactor.Initialize()
            self.iren = SimpleNamespace(interactor=interactor)
            self.camera = self.renderer.GetActiveCamera()
            self.camera.SetPosition(0, 0, 10)
            self.camera.SetFocalPoint(0, 0, 0)
            self.camera.SetViewUp(0, 1, 0)
            self.has_mesh = True
            self.mesh_center = np.zeros(3)
            self.render_count = 0
            self.wheel_count = 0

        def devicePixelRatioF(self) -> float:  # noqa: N802 - Qt override
            return 2.0

        def wheelEvent(self, event) -> None:  # noqa: N802 - Qt override
            self.wheel_count += 1

        def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt override
            point = event.position().toPoint()
            self.iren.interactor.SetEventPosition(point.x(), point.y())
            self.iren.interactor.MouseMoveEvent()

        def render(self) -> None:
            self.render_count += 1

        def project(self, point):
            self.renderer.SetWorldPoint(*point, 1.0)
            self.renderer.WorldToDisplay()
            return self.renderer.GetDisplayPoint()[:2]

    viewer = Viewport()
    viewer.navigation = MeshTrackpadNavigation(
        viewer, has_mesh=lambda: viewer.has_mesh, mesh_center=lambda: viewer.mesh_center
    )
    yield viewer
    viewer.close()


def send_wheel(viewer, phase, delta=(12, -8), *, trackpad=True, buttons=Qt.MouseButton.NoButton):
    source = (
        Qt.MouseEventSource.MouseEventSynthesizedBySystem if trackpad else Qt.MouseEventSource.MouseEventNotSynthesized
    )
    event = QWheelEvent(
        QPointF(),
        QPointF(),
        QPoint(*delta),
        QPoint(0, 120),
        buttons,
        Qt.KeyboardModifier.NoModifier,
        phase,
        True,
        source,
    )
    QCoreApplication.sendEvent(viewer, event)


def send_gesture(viewer, kind, value, *, position=(0, 0)):
    point = QPointF(*position)
    event = QNativeGestureEvent(
        kind, QPointingDevice.primaryPointingDevice(), 2, point, point, point, value, QPointF(), 1
    )
    QCoreApplication.sendEvent(viewer, event)


@pytest.mark.parametrize(
    ("movement", "momentum", "offset"),
    [((12, 0), (-3, 0), (18, 0)), ((0, -8), (0, 1), (0, 14))],
    ids=("horizontal", "vertical"),
)
def test_two_finger_scroll_translates_in_framebuffer_pixels(viewport, movement, momentum, offset):
    before = viewport.project((0, 0, 0))
    send_wheel(viewport, Qt.ScrollPhase.ScrollBegin, (0, 0))
    send_wheel(viewport, Qt.ScrollPhase.ScrollUpdate, movement)
    send_wheel(viewport, Qt.ScrollPhase.ScrollMomentum, momentum)
    send_wheel(viewport, Qt.ScrollPhase.ScrollEnd, (0, 0))

    assert viewport.project((0, 0, 0)) == pytest.approx((before[0] + offset[0], before[1] + offset[1]))
    assert viewport.camera.GetDirectionOfProjection() == pytest.approx((0, 0, -1))
    assert viewport.camera.GetDistance() == pytest.approx(10)
    assert viewport.render_count == 2
    assert viewport.wheel_count == 0


@pytest.mark.parametrize("parallel", [False, True])
def test_pinch_scales_around_the_existing_view_center(viewport, parallel):
    viewport.camera.SetParallelProjection(parallel)
    dimension = viewport.camera.GetParallelScale if parallel else viewport.camera.GetDistance
    original = dimension()
    kind = Qt.NativeGestureType.ZoomNativeGesture

    send_gesture(viewport, kind, 0.25)
    assert dimension() == pytest.approx(original / 1.25)
    send_gesture(viewport, kind, -0.2)
    assert dimension() == pytest.approx(original)
    assert viewport.camera.GetFocalPoint() == pytest.approx((0, 0, 0))
    assert viewport.render_count == 2


@pytest.mark.parametrize("parallel", [False, True])
def test_clockwise_twist_keeps_the_mesh_center_fixed_after_pan(viewport, parallel):
    viewport.camera.SetParallelProjection(parallel)
    viewport.mesh_center = np.array((2.0, -1.0, 1.0))
    send_wheel(viewport, Qt.ScrollPhase.ScrollUpdate)
    center = viewport.mesh_center
    top = center + (0, 0.5, 0)
    pivot = viewport.project(center)
    original = viewport.project(top)
    initial_distance = viewport.camera.GetDistance()
    kind = Qt.NativeGestureType.RotateNativeGesture

    send_gesture(viewport, kind, 30, position=(71, 53))
    assert viewport.project(center) == pytest.approx(pivot)
    assert viewport.project(top)[0] > original[0]
    assert viewport.camera.GetDirectionOfProjection() == pytest.approx((0, 0, -1))
    assert viewport.camera.GetDistance() == pytest.approx(initial_distance)
    send_gesture(viewport, kind, -30, position=(607, 415))
    assert viewport.project(center) == pytest.approx(pivot)
    assert viewport.project(top) == pytest.approx(original)


def test_mouse_inputs_and_empty_view_preserve_camera(viewport, monkeypatch):
    send_wheel(viewport, Qt.ScrollPhase.NoScrollPhase, trackpad=False)
    send_wheel(viewport, Qt.ScrollPhase.ScrollUpdate, buttons=Qt.MouseButton.LeftButton)
    assert viewport.wheel_count == 2

    with monkeypatch.context() as pressed:
        pressed.setattr(QGuiApplication, "mouseButtons", lambda: Qt.MouseButton.LeftButton)
        send_gesture(viewport, Qt.NativeGestureType.RotateNativeGesture, 20)

    viewport.has_mesh = False
    send_wheel(viewport, Qt.ScrollPhase.ScrollUpdate)
    send_gesture(viewport, Qt.NativeGestureType.ZoomNativeGesture, 0.2)

    assert viewport.render_count == 0
    assert viewport.camera.GetViewUp() == (0, 1, 0)
    assert viewport.camera.GetPosition() == (0, 0, 10)


def test_pointer_motion_ends_vtk_drag_after_missed_release(viewport):
    interactor = viewport.iren.interactor
    interactor.SetEventPosition(150, 160)
    interactor.RightButtonPressEvent()

    def move(y, buttons):
        point = QPointF(150, y)
        event = QMouseEvent(
            QEvent.Type.MouseMove, point, point, Qt.MouseButton.NoButton, buttons, Qt.KeyboardModifier.NoModifier
        )
        QCoreApplication.sendEvent(viewport, event)

    move(240, Qt.MouseButton.RightButton)
    distance_after_drag = viewport.camera.GetDistance()
    assert distance_after_drag != pytest.approx(10)

    move(320, Qt.MouseButton.NoButton)
    assert viewport.camera.GetDistance() == pytest.approx(distance_after_drag)
    assert interactor.GetEventPosition() == (150, 320)
