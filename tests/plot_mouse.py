"""Send real Matplotlib mouse events to a plot canvas through its public callback registry."""

from __future__ import annotations

from matplotlib.backend_bases import MouseButton, MouseEvent


def _center(axes) -> tuple[float, float]:
    box = axes.bbox
    return (box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2


def mouse_event(canvas, name: str, button: MouseButton, *, axes=None) -> MouseEvent:
    """Dispatch ``name`` (e.g. ``"button_press_event"``) at the centre of ``axes`` (default: the main axes)."""
    x, y = _center(canvas.axes if axes is None else axes)
    event = MouseEvent(name, canvas, x, y, button)
    canvas.callbacks.process(name, event)
    return event


def press_right(canvas) -> None:
    mouse_event(canvas, "button_press_event", MouseButton.RIGHT)


def release_right(canvas) -> None:
    mouse_event(canvas, "button_release_event", MouseButton.RIGHT)
