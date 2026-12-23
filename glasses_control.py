"""Glasses/head tracking controller for the Touchless Media Controller.

Requires best.pt beside this file. Tracks the glasses bounding-box center,
calibrates a neutral position, and streams continuous movement to the GUI.
Optional directional navigation is sent separately and can be enabled/disabled
in the GUI's Dev Panel without stopping head tracking.
"""
import json
import math
import os
import time
from pathlib import Path

import cv2
from ultralytics import YOLO
from websockets.sync.client import connect

CAMERA_INDEX = int(os.environ.get("GLASSES_CAMERA_INDEX", "0"))
CONFIDENCE = 0.50
START_DELAY = 2.0
REMOVE_DELAY = 2.0
DEAD_X = 0.22
DEAD_Y = 0.12
SMOOTHING = 0.35
CENTER_TIME = 1.5
REPEAT_DELAY = 0.0
CLICK_DELAY = 1.5
MOVE_SEND_INTERVAL = 0.05  # 20 updates/second
WS_URL = "ws://localhost:8765"

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best.pt"
if not MODEL_PATH.exists():
    raise SystemExit(
        f"Missing model: {MODEL_PATH}\n"
        "Copy your existing best.pt file into the Touch-free-music-player folder."
    )

model = YOLO(str(MODEL_PATH))
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
websocket = None


def send(message):
    """Send one JSON message, reconnecting if the server is unavailable."""
    global websocket
    try:
        if websocket is None:
            websocket = connect(WS_URL, open_timeout=1, close_timeout=1)
        websocket.send(json.dumps(message))
        return True
    except Exception as error:
        print("WebSocket not reachable:", error)
        try:
            if websocket:
                websocket.close()
        except Exception:
            pass
        websocket = None
        return False


def is_glasses_worn(glasses, face):
    gx1, gy1, gx2, gy2 = glasses
    fx, fy, fw, fh = face
    cx, cy = (gx1 + gx2) / 2, (gy1 + gy2) / 2
    return (
        fx + 0.08 * fw <= cx <= fx + 0.92 * fw
        and fy + 0.25 * fh <= cy <= fy + 0.65 * fh
        and 0.35 <= (gx2 - gx1) / fw <= 1.15
    )


smooth = center = direction = None
samples, center_start = [], None
armed = False
last_step = rest_start = last_seen = 0.0
last_move_send = 0.0


def recenter():
    global smooth, center, direction, samples, center_start, armed
    smooth = center = direction = center_start = None
    samples, armed = [], False


def navigate(box, now):
    """Send continuous relative movement plus optional navigation suggestions."""
    global smooth, center, direction, center_start
    global armed, last_step, rest_start, last_seen, last_move_send

    if now - last_seen > 0.7:
        rest_start = now
    last_seen = now

    x1, y1, x2, y2 = box
    width = max(x2 - x1, 1)
    point = ((x1 + x2) / 2, (y1 + y2) / 2)
    smooth = point if smooth is None else tuple(
        s + SMOOTHING * (p - s) for s, p in zip(smooth, point)
    )

    if center is None:
        if samples and math.dist(point, samples[0]) > 0.10 * width:
            samples.clear()
            center_start = None
            smooth = point
        center_start = center_start or now
        samples.append(point)
        if now - center_start >= CENTER_TIME:
            center = tuple(sum(v) / len(v) for v in zip(*samples))
            send({"type": "glasses_status", "active": True, "state": "Ready"})
        return

    # Normalized head offset from the calibrated center. Positive x = right.
    dx = (smooth[0] - center[0]) / width / DEAD_X
    dy = (smooth[1] - center[1]) / width / DEAD_Y
    dx = max(-1.0, min(1.0, dx))
    dy = max(-1.0, min(1.0, dy))

    if now - last_move_send >= MOVE_SEND_INTERVAL:
        send({"type": "glasses_move", "x": round(dx, 4), "y": round(dy, 4)})
        last_move_send = now

    new = None
    if max(abs(dx), abs(dy)) >= 1:
        if abs(dx) > abs(dy):
            new = "right" if dx > 0 else "left"
        else:
            new = "down" if dy > 0 else "up"

    # Navigation events are independent of continuous movement. The GUI
    # ignores them unless "Page navigation" is enabled in the Dev Panel.
    if new:
        if new != direction:
            send({"type": "nav", "dir": new})
            last_step, armed = now, True
        rest_start = now
    elif armed and now - rest_start >= CLICK_DELAY:
        send({"type": "glasses_click"})
        armed = False
    direction = new


def open_camera():
    # Do not silently fall back to camera 0: with --with-hand that camera is
    # already owned by the hand recognizer and would cause a device conflict.
    for index in [CAMERA_INDEX]:
        for driver in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            camera = cv2.VideoCapture(index, driver)
            for _ in range(20):
                if camera.isOpened() and camera.read()[0]:
                    print("Using camera", index)
                    return camera
                time.sleep(0.1)
            camera.release()
    raise SystemExit(
        "No camera gave a picture. Close other programs using the camera "
        "and check Windows Settings > Privacy & security > Camera."
    )


cap = open_camera()
worn_start = None
last_worn = 0.0
active = False
send({"type": "glasses_status", "active": False, "state": "Waiting for glasses"})

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("No picture from the camera.")
            break
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(
            gray, 1.1, 5, minSize=(80, 80)
        )
        result = model(frame, conf=CONFIDENCE, imgsz=640, verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy().astype(int).tolist()
        on_face = [b for b in boxes if any(is_glasses_worn(b, f) for f in faces)]
        # Track only glasses detections located on a face. Arbitrary YOLO
        # detections must never move the pointer when no glasses are worn.
        largest = max(on_face, default=None,
                      key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        now = time.time()

        if any(is_glasses_worn(b, f) for b in boxes for f in faces):
            worn_start = worn_start or now
            last_worn = now
            active = active or now - worn_start >= START_DELAY
        else:
            if now - last_worn > 0.5:
                worn_start = None
            if now - last_worn >= REMOVE_DELAY:
                if active:
                    send({"type": "glasses_status", "active": False,
                          "state": "Glasses not detected"})
                active = False
                recenter()

        if active and largest:
            navigate(largest, now)

        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2),
                          (0, 255, 0) if active else (0, 0, 255), 2)
        if active and center and largest:
            w = largest[2] - largest[0]
            cv2.rectangle(
                frame,
                (int(center[0] - DEAD_X * w), int(center[1] - DEAD_Y * w)),
                (int(center[0] + DEAD_X * w), int(center[1] + DEAD_Y * w)),
                (0, 255, 255), 2,
            )
        if largest:
            dot = ((largest[0] + largest[2]) // 2,
                   (largest[1] + largest[3]) // 2)
            cv2.circle(frame, dot, 5, (0, 0, 255), -1)

        if not boxes:
            status = "1. Glasses not detected"
        elif not active and len(faces) == 0:
            status = "2. Face not detected"
        elif not active:
            status = "3. Put glasses on your eyes and wait"
        elif center is None:
            status = "4. Hold still: setting center"
        else:
            status = "READY: " + (direction or "move your head")
        server_text = "Server: connected" if websocket else "Server: not connected"
        for label, y in ((status, 30), (server_text, 60)):
            cv2.putText(frame, label, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 0), 4)
            cv2.putText(frame, label, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 255), 2)
        cv2.putText(frame, "Look at the screen; press C to re-center; Q to quit",
                    (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 255), 2)
        cv2.imshow("Glasses Head Control", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            recenter()
finally:
    cap.release()
    cv2.destroyAllWindows()
    send({"type": "glasses_status", "active": False, "state": "Stopped"})
    if websocket:
        websocket.close()
