"""Use stroke direction to disambiguate DollarPy swipe matches."""

from math import hypot

from dollarpy import Recognizer


def recognize_gesture(points, templates):
    dx = points[-1].x - points[0].x
    dy = points[-1].y - points[0].y
    path_length = sum(
        hypot(current.x - previous.x, current.y - previous.y)
        for previous, current in zip(points, points[1:])
    )
    if not path_length:
        return None, 0.0

    # A clear swipe travels mostly along one axis. Closed paths such as
    # circles have little net displacement and still use shape matching.
    if max(abs(dx), abs(dy)) >= 0.65 * path_length:
        if abs(dx) >= abs(dy):
            opposite = "Swipe Left" if dx > 0 else "Swipe Right"
        else:
            opposite = "Swipe Up" if dy > 0 else "Swipe Down"
        templates = [template for template in templates if template.name != opposite]

    return Recognizer(templates).recognize(points)
