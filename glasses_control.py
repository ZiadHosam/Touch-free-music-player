"""Glasses control: head movements move between the website's buttons."""
import json
import math
import time
from pathlib import Path

import cv2
from ultralytics import YOLO
from websockets.sync.client import connect

CAMERA_INDEX = 0     # try 1 if you use a second webcam for the glasses
CONFIDENCE = 0.50
START_DELAY = 2.0    # seconds wearing the glasses before control starts
REMOVE_DELAY = 2.0
DEAD_X = 0.22        # fraction of glasses width: left/right dead zone
DEAD_Y = 0.12        # up/down dead zone
SMOOTHING = 0.35
CENTER_TIME = 1.5    # seconds to hold still while the center is set
REPEAT_DELAY = 0.9   # seconds between steps while the head stays turned
CLICK_DELAY = 3.0    # seconds resting in the yellow box before a click

BASE_DIR = Path(__file__).resolve().parent
model = YOLO(str(BASE_DIR / "best.pt"))
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

websocket = None


def send(message):
    global websocket
    try:
        if websocket is None:
            websocket = connect("ws://localhost:8765", open_timeout=1)
        websocket.send(json.dumps(message))
        print("Sent:", message)
    except Exception as error:
        print("Server not reachable:", error)
        websocket = None


def is_glasses_worn(glasses, face):
    gx1, gy1, gx2, gy2 = glasses
    fx, fy, fw, fh = face
    cx, cy = (gx1 + gx2) / 2, (gy1 + gy2) / 2
    return (fx + 0.08 * fw <= cx <= fx + 0.92 * fw
            and fy + 0.25 * fh <= cy <= fy + 0.65 * fh
            and 0.35 <= (gx2 - gx1) / fw <= 1.15)


smooth = center = direction = None
samples, center_start = [], None
armed = False        # one move allows one click
last_step = rest_start = last_seen = 0.0


def recenter():
    global smooth, center, direction, samples, center_start, armed
    smooth = center = direction = center_start = None
    samples, armed = [], False


def navigate(box, now):
    global smooth, center, direction, center_start
    global armed, last_step, rest_start, last_seen

    if now - last_seen > 0.7:    # glasses were lost: restart the timer
        rest_start = now
    last_seen = now

    x1, y1, x2, y2 = box
    width = max(x2 - x1, 1)
    point = ((x1 + x2) / 2, (y1 + y2) / 2)
    smooth = point if smooth is None else tuple(
        s + SMOOTHING * (p - s) for s, p in zip(smooth, point))

    if center is None:
        if samples and math.dist(point, samples[0]) > 0.10 * width:
            samples.clear()          # head moved: start measuring again
            center_start = None
            smooth = point
        center_start = center_start or now
        samples.append(point)
        if now - center_start >= CENTER_TIME:
            center = tuple(sum(v) / len(v) for v in zip(*samples))
        return

    dx = (smooth[0] - center[0]) / width / DEAD_X
    dy = (smooth[1] - center[1]) / width / DEAD_Y
    new = None
    if max(abs(dx), abs(dy)) > 1:
        if abs(dx) > abs(dy):
            new = "right" if dx > 0 else "left"
        else:
            new = "down" if dy > 0 else "up"

    if new:
        if now - last_step >= REPEAT_DELAY:
            send({"type": "nav", "dir": new})
            last_step, armed = now, True
        rest_start = now
    elif armed and now - rest_start >= CLICK_DELAY:
        send({"type": "click"})
        armed = False
    direction = new


def open_camera():
    """Try several cameras and drivers until one gives a picture."""
    for index in dict.fromkeys([CAMERA_INDEX, 0, 1, 2]):
        for driver in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            camera = cv2.VideoCapture(index, driver)
            for _ in range(20):    # some webcams need time to start
                if camera.isOpened() and camera.read()[0]:
                    print("Using camera", index)
                    return camera
                time.sleep(0.1)
            camera.release()
    raise SystemExit(
        "No camera gave a picture. Close other programs using the camera "
        "and check Windows Settings > Privacy & security > Camera.")


cap = open_camera()

# Camera window: stays on top so you can see yourself
# WINDOW = "Glasses Control"
# cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
# cv2.resizeWindow(WINDOW, 480, 360)
# cv2.moveWindow(WINDOW, 20, 20)
# send({"type": "hello"})    # connect now so the status is correct

worn_start = None
last_worn = 0.0
active = False

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("No picture from the camera.")
            break
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))
        result = model(frame, conf=CONFIDENCE, imgsz=640, verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy().astype(int).tolist()
        on_face = [b for b in boxes
                   if any(is_glasses_worn(b, f) for f in faces)]
        largest = max(on_face or boxes, default=None,
                      key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        now = time.time()

        if any(is_glasses_worn(b, f) for b in boxes for f in faces):
            worn_start = worn_start or now
            last_worn = now
            active = active or now - worn_start >= START_DELAY
        else:
            if now - last_worn > 0.5:    # ignore a few missed frames
                worn_start = None
            if now - last_worn >= REMOVE_DELAY:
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
                (0, 255, 255), 2)

        if largest:    # red dot: the point being tracked
            dot = ((largest[0] + largest[2]) // 2,
                   (largest[1] + largest[3]) // 2)
            cv2.circle(frame, dot, 5, (0, 0, 255), -1)

        # Tell the user which step is missing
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
        server_text = "Server: connected" if websocket else "Server: not connected yet"
        for text, y in ((status, 30), (server_text, 60)):
            cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 0), 4)
            cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 255), 2)

        cv2.putText(frame, "Look at the screen and press C to re-center",
                    (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 255, 255), 2)
        # cv2.imshow(WINDOW, frame)
        # cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("c"):
            recenter()
finally:
    cap.release()
    cv2.destroyAllWindows()
    if websocket:
        websocket.close()
