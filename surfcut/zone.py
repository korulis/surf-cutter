"""Interactive wave-zone editor."""

from __future__ import annotations

import cv2

from .preview import draw_zone

HELP = "left click: add point | right click: undo | Enter: save | r: reset | Esc or close: cancel"


def _visible(win: str) -> bool:
    try:
        return cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:  # the Qt backend raises once the window is gone
        return False


def edit_zone(frame, initial: list) -> list | None:
    """Show the frame and let the user click a polygon. Returns normalised points or None."""
    H, W = frame.shape[:2]
    pts = [[x * W, y * H] for x, y in initial]
    win = "surfcut zone"

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            pts.append([x, y])
        elif event == cv2.EVENT_RBUTTONDOWN and pts:
            pts.pop()

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    try:
        while True:
            norm = [[x / W, y / H] for x, y in pts]
            img = draw_zone(frame, norm) if len(pts) >= 3 else frame.copy()
            for x, y in pts:
                cv2.circle(img, (int(x), int(y)), 5, (0, 0, 255), -1)
            cv2.putText(img, HELP, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3,
                        cv2.LINE_AA)
            cv2.putText(img, HELP, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                        cv2.LINE_AA)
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
