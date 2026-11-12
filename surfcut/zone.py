"""Interactive wave-zone editor.

The current zone is shown with its corners; drag a corner to move it, click
anywhere else to add a corner (it joins the nearest side), right-click a corner
to remove it.
"""

from __future__ import annotations

import math
import os

# OpenCV's bundled Qt prints dozens of harmless font/locale warnings; keep the terminal clean.
os.environ.setdefault("QT_LOGGING_RULES", "*.debug=false;*.warning=false;default.warning=false")
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")  # what Qt picks on GNOME anyway, minus the warning

import cv2  # noqa: E402  (after the environment variable above)

from .preview import draw_zone

HELP = ("drag corner: move | click: add corner | right-click corner: delete | "
        "r: start over | Enter: save | Esc: cancel")
GRAB = 0.02  # how close (fraction of image width) a click must be to grab a corner


def nearest_corner(pts: list, x: float, y: float, radius: float) -> int | None:
    """Index of the corner within `radius` of (x, y), the closest one; None if none."""
    best, best_d = None, radius
    for i, (px, py) in enumerate(pts):
        d = math.hypot(px - x, py - y)
        if d <= best_d:
            best, best_d = i, d
    return best


def _segment_distance(x, y, a, b) -> float:
    (ax, ay), (bx, by) = a, b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / L2))
    return math.hypot(ax + t * dx - x, ay + t * dy - y)


def insert_index(pts: list, x: float, y: float) -> int:
    """Where a new corner at (x, y) goes: into the polygon side closest to it.
    With fewer than 3 corners (no polygon yet) it is appended."""
    if len(pts) < 3:
        return len(pts)
    sides = [(_segment_distance(x, y, pts[i], pts[(i + 1) % len(pts)]), i)
             for i in range(len(pts))]
    return min(sides)[1] + 1


def _visible(win: str) -> bool:
    try:
        return cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:  # the Qt backend raises once the window is gone
        return False


def render(frame, pts: list, active=frozenset()):
    """The editor image: zone, corners (active ones bigger and white), help line."""
    H, W = frame.shape[:2]
    norm = [[x / W, y / H] for x, y in pts]
    img = draw_zone(frame, norm) if len(pts) >= 3 else frame.copy()
    if len(pts) == 2:
        cv2.line(img, tuple(map(int, pts[0])), tuple(map(int, pts[1])), (0, 255, 255), 2)
    dot = max(6, W // 160)
    for i, (x, y) in enumerate(pts):
        r = dot * 2 if i in active else dot
        cv2.circle(img, (int(x), int(y)), r, (255, 255, 255) if i in active else (0, 0, 255), -1)
        cv2.circle(img, (int(x), int(y)), r, (0, 0, 0), 1)
    scale = W / 1280
    band = img[:int(34 * scale)]
    band[:] = (band * 0.35).astype(band.dtype)  # dark bar so the help is readable
    cv2.putText(img, HELP, (10, int(23 * scale)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale,
                (255, 255, 255), max(1, int(scale)), cv2.LINE_AA)
    return img


def edit_zone(frame, initial: list) -> list | None:
    """Show the frame and let the user edit the zone polygon.
    Returns normalised points, or None if cancelled."""
    H, W = frame.shape[:2]
    pts = [[x * W, y * H] for x, y in initial]
    radius = GRAB * W
    state = {"drag": None, "hover": None}
    win = "surfcut zone"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            i = nearest_corner(pts, x, y, radius)
            if i is None:
                i = insert_index(pts, x, y)
                pts.insert(i, [x, y])
            state["drag"] = i
        elif event == cv2.EVENT_MOUSEMOVE:
            if state["drag"] is not None:
                pts[state["drag"]] = [min(max(x, 0), W - 1), min(max(y, 0), H - 1)]
            state["hover"] = nearest_corner(pts, x, y, radius)
        elif event == cv2.EVENT_LBUTTONUP:
            state["drag"] = None
        elif event == cv2.EVENT_RBUTTONDOWN:
            i = nearest_corner(pts, x, y, radius)
            if i is not None:
                pts.pop(i)
                state["hover"] = None

    # GUI_NORMAL: no Qt toolbar, status bar or right-click menu (right-click deletes a corner).
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    try:
        while True:
            img = render(frame, pts, {state["hover"], state["drag"]})
            cv2.imshow(win, img)
            key = cv2.waitKey(30) & 0xFF
            # Closed with the window's X button: treat as cancel (imshow would reopen it).
            if not _visible(win):
                return None
            if key in (13, 10) and len(pts) >= 3:
                return [[round(x / W, 4), round(y / H, 4)] for x, y in pts]
            if key == 27:
                return None
            if key == ord("r"):
                pts.clear()
    finally:
        try:
            cv2.destroyWindow(win)
        except cv2.error:  # already closed by the user
            pass
