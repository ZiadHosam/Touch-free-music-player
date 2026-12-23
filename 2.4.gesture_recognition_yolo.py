import argparse


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


parser = argparse.ArgumentParser()
parser.add_argument("--evaluate", action="store_true", help="Run guided distance trials")
parser.add_argument("--distances", nargs="+", type=positive_int, default=[100, 150, 300],
                    help="Measured hand-to-camera distances in cm")
parser.add_argument("--trials", type=positive_int, default=5,
                    help="Trials per gesture at each distance")
parser.add_argument("--output-dir", default="evaluation_results")
args = parser.parse_args()
if args.evaluate and len(set(args.distances)) != len(args.distances):
    parser.error("--distances must contain distinct values")

import cv2
from collections import deque
import mediapipe as mp
import numpy as np
import time
import json
import os
import math

from mediapipe.framework.formats import landmark_pb2
from dollarpy import Template, Point
from websockets.sync.client import connect
from gesture_template_store import append_template_record, load_template_records
from gesture_evaluation import GestureEvaluation
from gesture_matching import recognize_gesture


# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Second detector, used only on cropped regions. static_image_mode=True makes it
# re-detect the hand on every crop, because the crop moves around between frames.
hands_roi = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=0.5
)


# ---------------------------------------------------------------------
# EXPERIMENT TOGGLES - press the key in the camera window to flip them
# ---------------------------------------------------------------------
USE_ROI = True              # O : crop around the hand before running MediaPipe
USE_SMOOTHING = True        # S : smooth the fingertip position
USE_SCALED_THRESH = True    # H : scale movement thresholds by hand size
USE_MIN_SCORE = False       # M : reject weak gesture matches
USE_YOLO = True             # Y : YOLO rescues hands MediaPipe cannot find
USE_YOLO_ENHANCEMENT = False  # E : enhance contrast on YOLO rescue crops
TEXT_PRIMARY = (235, 243, 248)
TEXT_MUTED = (192, 207, 218)
TEXT_ACCENT = (222, 216, 155)
TEXT_SUCCESS = (168, 225, 168)
TEXT_ERROR = (162, 176, 247)
SHOW_YOLO_PREVIEW = False    # P : show a live zoomed hand inset
SHOW_DOLLAR_PATH = False     # J : show the last input trajectory
last_dollar_path = ()
YOLO_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

# Camera
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

# ROI tuning
ROI_SCALE = 2.2             # crop side = ROI_SCALE x the hand's longer side
ROI_MIN_SIDE = 192          # smallest crop, in pixels
ROI_MAX_MISSES = 15         # frames to keep the old crop after the hand is lost

# Smoothing tuning (higher = smoother but laggier)
SMOOTH_KEEP = 0.6
PREVIEW_CROP_KEEP = 0.8
TIP_JUMP_PALMS = 0.45

# Hand-size scaled thresholds, measured in palm lengths (wrist to middle knuckle).
# Starting values = the old fixed thresholds divided by a typical close-range
# palm length of roughly 0.17 of the frame. Watch the HUD numbers and adjust.
MOVE_PALM = 0.03
RANGE_PALM = 0.30

# Minimum dollarpy score when USE_MIN_SCORE is on (0 to 1, higher = better match).
# Do a few gestures first and read the printed scores before choosing this.
MIN_SCORE = 0.6

# YOLO hand detector. It only runs while MediaPipe cannot find the hand
# on the full frame, and hands MediaPipe a zoomed crop around what it found.
YOLO_MODEL_NAME = "hand_yolov8n.onnx"   # looked up next to this script, or in models/
YOLO_CONF = 0.35            # minimum detection confidence (0 to 1)
YOLO_EVERY_N = 1           # run YOLO on every Nth frame while no hand is tracked
YOLO_PAD = 1.8              # crop side = YOLO_PAD x the YOLO box's longer side

# Runtime state for the experiments above
roi_box = None              # (x, y, width, height) in pixels
roi_misses = 0
smooth_tip = None
tip_offset = None
pending_tip_offset = None
preview_crop = None
palm_norm = None

frame_count = 0
yolo_inference_calls = 0
yolo_session = None
yolo_input_name = None
yolo_input_h = 640
yolo_input_w = 640
yolo_ms = 0.0               # duration of the last YOLO run
last_yolo_box = None        # (x1, y1, x2, y2) in pixels, used for drawing
last_yolo_time = 0.0


def remap_landmarks(hand_landmarks, x0, y0, crop_w, crop_h, frame_w, frame_h):
    """Convert landmarks from crop coordinates back to full-frame coordinates (0 to 1)."""

    remapped = landmark_pb2.NormalizedLandmarkList()

    for lm in hand_landmarks.landmark:
        remapped.landmark.add(
            x=(x0 + lm.x * crop_w) / frame_w,
            y=(y0 + lm.y * crop_h) / frame_h,
            z=lm.z
        )

    return remapped


def square_around(center_x, center_y, size, scale, frame_w, frame_h, min_side=ROI_MIN_SIDE):
    """Square box (pixels) of side size x scale, centred on a point, kept inside the frame."""

    side = max(size * scale, min_side)
    side = int(min(side, frame_w, frame_h))

    x0 = int(min(max(center_x - side / 2, 0), frame_w - side))
    y0 = int(min(max(center_y - side / 2, 0), frame_h - side))

    return x0, y0, side, side


def compute_roi(hand_landmarks, frame_w, frame_h, scale=ROI_SCALE, min_side=ROI_MIN_SIDE):
    """Square crop box (pixels) centred on the hand, kept inside the frame."""

    xs = [lm.x * frame_w for lm in hand_landmarks.landmark]
    ys = [lm.y * frame_h for lm in hand_landmarks.landmark]

    hand_size = max(max(xs) - min(xs), max(ys) - min(ys))

    center_x = (max(xs) + min(xs)) / 2
    center_y = (max(ys) + min(ys)) / 2

    return square_around(
        center_x, center_y, hand_size, scale, frame_w, frame_h, min_side
    )


def load_yolo():
    """Load the ONNX hand detector if onnxruntime and the model file are available."""

    global yolo_session, yolo_input_name, yolo_input_h, yolo_input_w

    try:
        import onnxruntime as ort

    except ImportError:
        print("YOLO unavailable: run  pip install onnxruntime  (or onnxruntime-gpu)")
        return

    script_dir = os.path.dirname(os.path.abspath(__file__))

    candidates = [
        os.path.join(script_dir, YOLO_MODEL_NAME),
        os.path.join(script_dir, "models", YOLO_MODEL_NAME)
    ]

    model_path = next((p for p in candidates if os.path.exists(p)), None)

    if model_path is None:
        print("YOLO unavailable: model file not found. Looked in:")

        for candidate in candidates:
            print("  ", candidate)

        return

    # Use the GPU when onnxruntime-gpu is installed, otherwise the CPU
    available = ort.get_available_providers()

    providers = [
        p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
        if p in available
    ]

    try:
        session = ort.InferenceSession(model_path, providers=providers)

    except Exception as error:
        print("YOLO unavailable: could not load model:", error)
        return

    input_info = session.get_inputs()[0]
    shape = input_info.shape

    # Static [1, 3, H, W] inputs give the size; dynamic ones fall back to 640
    if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
        yolo_input_h = shape[2]
        yolo_input_w = shape[3]

    yolo_input_name = input_info.name
    yolo_session = session

    print(
        "YOLO model loaded:", model_path,
        "| provider:", session.get_providers()[0],
        "| input:", yolo_input_w, "x", yolo_input_h
    )


def run_yolo(rgb):
    """Find the most confident hand in the full frame.

    Returns (x1, y1, x2, y2, score) in frame pixels, or None.
    """

    global yolo_ms

    start = time.time()

    frame_h, frame_w = rgb.shape[:2]

    # Letterbox: shrink to fit, keep the aspect ratio, pad the rest with grey
    ratio = min(yolo_input_h / frame_h, yolo_input_w / frame_w)

    new_w = int(round(frame_w * ratio))
    new_h = int(round(frame_h * ratio))

    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((yolo_input_h, yolo_input_w, 3), 114, dtype=np.uint8)

    pad_x = (yolo_input_w - new_w) // 2
    pad_y = (yolo_input_h - new_h) // 2

    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

    blob = canvas.astype(np.float32) / 255.0
    blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]

    global yolo_inference_calls
    yolo_inference_calls += 1
    output = yolo_session.run(None, {yolo_input_name: blob})[0]

    yolo_ms = (time.time() - start) * 1000

    prediction = np.squeeze(output)

    if prediction.ndim != 2:
        return None

    # The model outputs [4 + classes, anchors]; flip it to [anchors, 4 + classes]
    if prediction.shape[0] < prediction.shape[1]:
        prediction = prediction.T

    scores = prediction[:, 4:].max(axis=1)
    best = int(np.argmax(scores))

    # Only one hand is tracked, so the single best candidate is enough
    if scores[best] < YOLO_CONF:
        return None

    cx, cy, w, h = prediction[best, :4]

    # Undo the padding and scaling to get back to frame pixels
    x1 = (cx - w / 2 - pad_x) / ratio
    y1 = (cy - h / 2 - pad_y) / ratio
    x2 = (cx + w / 2 - pad_x) / ratio
    y2 = (cy + h / 2 - pad_y) / ratio

    x1 = float(min(max(x1, 0), frame_w))
    x2 = float(min(max(x2, 0), frame_w))
    y1 = float(min(max(y1, 0), frame_h))
    y2 = float(min(max(y2, 0), frame_h))

    if x2 - x1 < 2 or y2 - y1 < 2:
        return None

    return x1, y1, x2, y2, float(scores[best])


def enhance_yolo_crop(crop):
    """Boost local contrast on the lightness channel of the RGB crop."""
    lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB)
    lightness, a, b = cv2.split(lab)
    enhanced = cv2.merge((YOLO_CLAHE.apply(lightness), a, b))
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)


def detect_with_yolo(rgb, frame_w, frame_h):
    """Last resort: let YOLO find the hand, then run MediaPipe on a crop around it."""

    global roi_box, roi_misses, last_yolo_box, last_yolo_time

    if not USE_YOLO or yolo_session is None:
        return None

    # YOLO is slower than MediaPipe, so only run it on some frames
    if frame_count % YOLO_EVERY_N != 0:
        return None

    found = run_yolo(rgb)

    if found is None:
        return None

    x1, y1, x2, y2, _ = found

    last_yolo_box = (x1, y1, x2, y2)
    last_yolo_time = time.time()

    x0, y0, side, _ = square_around(
        (x1 + x2) / 2,
        (y1 + y2) / 2,
        max(x2 - x1, y2 - y1),
        YOLO_PAD,
        frame_w,
        frame_h
    )

    crop = np.ascontiguousarray(rgb[y0:y0 + side, x0:x0 + side])

    if USE_YOLO_ENHANCEMENT:
        crop = enhance_yolo_crop(crop)

    crop_result = hands_roi.process(crop)

    if crop_result.multi_hand_landmarks:

        landmarks = remap_landmarks(
            crop_result.multi_hand_landmarks[0],
            x0, y0, side, side, frame_w, frame_h
        )

        if USE_ROI:
            roi_box = compute_roi(landmarks, frame_w, frame_h)
            roi_misses = 0

        return landmarks

    # YOLO saw something but MediaPipe could not read it yet: keep tracking
    # that area for a few frames so the crop detector gets more chances.
    if USE_ROI:
        roi_box = (x0, y0, side, side)
        roi_misses = 0

    return None


# Load the YOLO model once at startup; the toggle is disabled if it is missing
load_yolo()

if yolo_session is None:
    USE_YOLO = False


def detect_hand(rgb, frame_w, frame_h):
    """Return the hand landmarks in full-frame coordinates, or None.

    With USE_ROI on, the previous hand position defines a crop that is
    zoomed on first. If that fails, the whole frame is searched, and if
    MediaPipe still finds nothing, YOLO gets a try (when USE_YOLO is on).
    """

    global roi_box, roi_misses, frame_count

    frame_count += 1

    if USE_ROI and roi_box is not None:

        x0, y0, crop_w, crop_h = roi_box
        crop = np.ascontiguousarray(rgb[y0:y0 + crop_h, x0:x0 + crop_w])

        roi_result = hands_roi.process(crop)

        if roi_result.multi_hand_landmarks:

            roi_misses = 0

            landmarks = remap_landmarks(
                roi_result.multi_hand_landmarks[0],
                x0, y0, crop_w, crop_h, frame_w, frame_h
            )

            roi_box = compute_roi(landmarks, frame_w, frame_h)

            return landmarks #does this mean early return if roi is detected?

        # Crop missed: keep the box for a few frames in case the hand is
        # only briefly lost, but try the full frame right now.
        roi_misses += 1

        if roi_misses >= ROI_MAX_MISSES:
            roi_box = None

    full_result = hands.process(rgb)

    if full_result.multi_hand_landmarks:

        landmarks = full_result.multi_hand_landmarks[0]

        if USE_ROI:
            roi_box = compute_roi(landmarks, frame_w, frame_h)
            roi_misses = 0

        return landmarks #does this mean early return if full frame is detected?

    # MediaPipe found nothing on the full frame: ask YOLO
    yolo_landmarks = detect_with_yolo(rgb, frame_w, frame_h)

    if yolo_landmarks is not None:
        return yolo_landmarks

    if not USE_ROI:
        roi_box = None

    return None


def palm_size(hand_landmarks):
    """Wrist-to-middle-knuckle distance, in normalised frame units."""

    wrist = hand_landmarks.landmark[0]
    knuckle = hand_landmarks.landmark[9]

    return math.hypot(wrist.x - knuckle.x, wrist.y - knuckle.y)


def move_threshold():

    if USE_SCALED_THRESH and palm_norm:
        return MOVE_PALM * palm_norm

    return MOVEMENT_THRESHOLD


def range_threshold():

    if USE_SCALED_THRESH and palm_norm:
        return RANGE_PALM * palm_norm

    return MIN_GESTURE_RANGE


def score_ok(score):

    return (not USE_MIN_SCORE) or score >= MIN_SCORE


def filter_fingertip(hand, palm, accepted_offset, pending_offset):
    """Require a second consistent sample for large finger-only jumps."""
    tip = hand.landmark[8]
    knuckle = hand.landmark[5]
    offset = (tip.x - knuckle.x, tip.y - knuckle.y)
    limit = TIP_JUMP_PALMS * max(palm, 1e-6)
    if accepted_offset is not None and math.dist(offset, accepted_offset) > limit:
        if pending_offset is None or math.dist(offset, pending_offset) > limit / 2:
            return None, accepted_offset, offset
    return (tip.x, tip.y), offset, None


def draw_yolo_preview(frame, rgb, detected_hand, tracked_tip):
    global preview_crop
    height, width = frame.shape[:2]
    side = min(220, height // 3, width // 3)
    if side < 32:
        return
    x, y = width - side - 10, 30
    box = (
        compute_roi(detected_hand, width, height, scale=1.35, min_side=24)
        if detected_hand is not None else roi_box
    )
    if box is None:
        preview_crop = None
        cv2.rectangle(frame, (x, y), (x + side, y + side), (30, 30, 30), -1)
        cv2.putText(frame, "No hand", (x + 6, y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, TEXT_MUTED, 1)
        return

    box_x, box_y, box_w, _ = box
    target = (box_x + box_w / 2, box_y + box_w / 2, box_w)
    preview_crop = (
        tuple(PREVIEW_CROP_KEEP * old + (1 - PREVIEW_CROP_KEEP) * new
              for old, new in zip(preview_crop, target))
        if preview_crop is not None else target
    )
    crop_x, crop_y, crop_w, crop_h = square_around(
        *preview_crop, 1.0, width, height, min_side=24
    )
    crop = rgb[crop_y:crop_y + crop_h, crop_x:crop_x + crop_w]
    if USE_YOLO_ENHANCEMENT:
        crop = enhance_yolo_crop(crop)
    preview = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), (side, side),
                         interpolation=cv2.INTER_LINEAR)
    if detected_hand is not None:
        for index, landmark in enumerate(detected_hand.landmark):
            if index == 8 and tracked_tip is None:
                continue
            lm_x, lm_y = tracked_tip if index == 8 else (landmark.x, landmark.y)
            px = int((lm_x * width - crop_x) * side / crop_w)
            py = int((lm_y * height - crop_y) * side / crop_h)
            if 0 <= px < side and 0 <= py < side:
                center = (px, py)
                radius = 4 if index == 8 else 2
                color = (0, 255, 255) if index == 8 else (255, 255, 255)
                cv2.circle(preview, center, radius + 1, (0, 0, 0), -1)
                cv2.circle(preview, center, radius, color, -1)
    frame[y:y + side, x:x + side] = preview
    cv2.rectangle(frame, (x, y), (x + side, y + side), (0, 255, 255), 1)
    label = "Live crop: " + ("enhanced" if USE_YOLO_ENHANCEMENT else "raw")
    cv2.putText(frame, label, (max(0, width - 250), y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_ACCENT, 2)


def recognize_with_path(points):
    global last_dollar_path
    last_dollar_path = tuple((point.x, point.y) for point in points)
    return recognize_gesture(points, templates)


def draw_dollar_path(frame):
    height, width = frame.shape[:2]
    pixels = np.array([(round(x * width), round(y * height))
                       for x, y in last_dollar_path], dtype=np.int32)
    label = "DollarPy path: waiting for a gesture"
    if len(pixels):
        cv2.polylines(frame, [pixels], False, (255, 255, 0), 2, cv2.LINE_AA)
        for x, y in pixels:
            cv2.circle(frame, (int(x), int(y)), 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, tuple(pixels[0]), 5, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.circle(frame, tuple(pixels[-1]), 5, (0, 0, 255), -1, cv2.LINE_AA)
        label = f"DollarPy path: {len(pixels)} samples | green start, red end"
    cv2.putText(frame, label, (20, height - 140), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, TEXT_ACCENT, 2, cv2.LINE_AA)


def toggle_status():

    def flag(value):
        return "ON" if value else "off"

    yolo_text = "n/a" if yolo_session is None else flag(USE_YOLO)

    return (
        "ROI:" + flag(USE_ROI)
        + "  Smooth:" + flag(USE_SMOOTHING)
        + "  HandScale:" + flag(USE_SCALED_THRESH)
        + "  MinScore:" + flag(USE_MIN_SCORE)
        + "  YOLO:" + yolo_text
        + "  Enhance:" + flag(USE_YOLO_ENHANCEMENT)
        + "  Preview:" + flag(SHOW_YOLO_PREVIEW)
    )


def handle_toggle_key(key):

    global USE_ROI, USE_SMOOTHING, USE_SCALED_THRESH, USE_MIN_SCORE, USE_YOLO
    global USE_YOLO_ENHANCEMENT
    global SHOW_YOLO_PREVIEW, preview_crop, SHOW_DOLLAR_PATH
    global roi_box, roi_misses, smooth_tip, last_yolo_box

    if key == ord('o'):
        USE_ROI = not USE_ROI
        roi_box = None
        roi_misses = 0

    elif key == ord('s'):
        USE_SMOOTHING = not USE_SMOOTHING
        smooth_tip = None

    elif key == ord('h'):
        USE_SCALED_THRESH = not USE_SCALED_THRESH

    elif key == ord('m'):
        USE_MIN_SCORE = not USE_MIN_SCORE

    elif key == ord('y'):

        if yolo_session is None:
            print("YOLO model is not loaded, so the toggle does nothing.")
            return

        USE_YOLO = not USE_YOLO
        last_yolo_box = None

    elif key == ord('e'):
        USE_YOLO_ENHANCEMENT = not USE_YOLO_ENHANCEMENT

    elif key == ord('p'):
        SHOW_YOLO_PREVIEW = not SHOW_YOLO_PREVIEW
        preview_crop = None

    elif key == ord('j'):
        SHOW_DOLLAR_PATH = not SHOW_DOLLAR_PATH

    else:
        return

    print("Toggles ->", toggle_status())


def save_template(template):
    append_template_record({
        "name": template.name,
        "points": [
            {"x": point.x, "y": point.y, "stroke_id": point.stroke_id}
            for point in template
        ],
    })


def load_templates():
    templates = []
    for item in load_template_records():
        try:
            points = [Point(p["x"], p["y"], p["stroke_id"]) for p in item["points"]]
            templates.append(Template(item["name"], points))
        except (KeyError, TypeError, ValueError) as error:
            print("Skipping invalid gesture template:", error)
    print(f"Loaded {len(templates)} templates.")
    return templates


# Load saved templates
templates = load_templates()


# Map DollarPy gestures to website actions
GESTURE_ACTIONS = {
    "Swipe Left": "prev",
    "Swipe Right": "next",
    "Swipe Up": "volup",
    "Swipe Down": "voldown",
    "Circle": "play"
}


evaluation = None
websocket = None
live_performance = deque(maxlen=100)
if args.evaluate:
    missing = GESTURE_ACTIONS.keys() - {template.name for template in templates}
    if missing:
        hands.close()
        hands_roi.close()
        raise SystemExit("Record templates first for: " + ", ".join(sorted(missing)))
    evaluation = GestureEvaluation(args.distances, GESTURE_ACTIONS, args.trials)
else:
    try:

        websocket = connect("ws://localhost:8765")
        print("Connected to WebSocket server!")

    except OSError as error:

        print("Could not connect to WebSocket server.")
        print("Start websocket_server.py first.")
        print(error)

        hands.close()
        hands_roi.close()
        raise SystemExit

cooldown = 5.0
last_gesture_time = 0
# Send recognized gesture to website
def send_gesture(action, score):
   
    message = {
        "type": "gesture",
        "id": action,
        "score": score
    }

    try:
        websocket.send(json.dumps(message))
        print("Sent to web app:", action)

    except Exception as error:
        print("Could not send gesture:", error)


# Manual recording variables
recording = False
recording_label = ""
manual_test_result = ""
points = []
start_time = 0

RECORD_DURATION = 1.5


# Automatic recognition variables
auto_recording = False
auto_points = []

previous_tip = None

last_movement_time = 0
last_auto_sample_time = 0

AUTO_IDLE_TIME = 0.45
AUTO_SAMPLE_INTERVAL = 0.03

MOVEMENT_THRESHOLD = 0.005
MIN_GESTURE_RANGE = 0.05


# Open webcam
cap = cv2.VideoCapture(0)

# Ask for 720p (the camera may pick the closest mode it supports)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

print(
    "Camera resolution:",
    int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
    "x",
    int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
)

print("\nGESTURE CONTROLS")
print("L = Record Swipe Left")
print("R = Record Swipe Right")
print("U = Record Swipe Up")
print("D = Record Swipe Down")
print("C = Record Circle")
print("T = Manual test")
print("Q = Quit")

print("\nEXPERIMENT TOGGLES")
print("O = ROI crop on/off")
print("S = Fingertip smoothing on/off")
print("H = Hand-size scaled thresholds on/off")
print("M = Minimum score filter on/off")
print("Y = YOLO rescue detector on/off")
print("E = YOLO crop enhancement on/off")
print("P = Live crop preview on/off")
print("J = Last DollarPy input path on/off")
print("Current ->", toggle_status())

print("\nAutomatic recognition is enabled!")
print("Perform a gesture after recording your templates.")
EVALUATION_PREP_SECONDS = 3
EVALUATION_DISTANCE_SECONDS = 10
EVALUATION_TRIAL_SECONDS = 5
evaluation_countdown = None
evaluation_countdown_duration = EVALUATION_PREP_SECONDS
evaluation_paused_for = None
evaluation_done_at = None
evaluation_button = None
evaluation_window = "Gesture Recognition"


def start_evaluation():
    global evaluation_countdown
    if evaluation_button is not None and evaluation_countdown is None:
        evaluation_countdown = time.monotonic() + EVALUATION_PREP_SECONDS


def toggle_evaluation_pause():
    global evaluation_countdown, evaluation_countdown_duration, evaluation_paused_for
    global auto_recording, auto_points, previous_tip

    now = time.monotonic()
    if evaluation_paused_for is not None:
        evaluation_countdown_duration = evaluation_paused_for
        evaluation_countdown = now + evaluation_countdown_duration
        evaluation_paused_for = None
    elif evaluation.started is not None:
        # Restart the interrupted gesture so its path has no pause gap.
        evaluation.started = None
        auto_recording = False
        auto_points = []
        previous_tip = None
        evaluation_paused_for = EVALUATION_PREP_SECONDS
    elif evaluation_countdown is not None:
        evaluation_paused_for = evaluation_countdown_duration
        evaluation_countdown = None
    else:
        start_evaluation()


def draw_evaluation_card(frame, title, subtitle, feedback, feedback_color):
    height, width = frame.shape[:2]
    center_y = height // 2
    left, right = max(0, width // 2 - 310), min(width - 1, width // 2 + 310)
    cv2.rectangle(frame, (left, center_y - 66), (right, center_y + 84), (43, 38, 33), -1)
    for text, offset, scale, color in (
        (title, -16, 1.45, TEXT_PRIMARY),
        (subtitle, 25, 0.9, TEXT_ACCENT),
        (feedback, 62, 0.7, feedback_color),
    ):
        font = cv2.FONT_HERSHEY_DUPLEX
        (text_width, _), _ = cv2.getTextSize(text, font, scale, 2)
        if text_width > right - left - 18:
            scale *= (right - left - 18) / text_width
            (text_width, _), _ = cv2.getTextSize(text, font, scale, 2)
        cv2.putText(frame, text, ((width - text_width) // 2, center_y + offset),
                    font, scale, color, 2, cv2.LINE_AA)


def evaluation_click(event, x, y, flags, userdata):
    if event == cv2.EVENT_LBUTTONUP and evaluation_button is not None:
        left, top, right, bottom = evaluation_button
        if left <= x <= right and top <= y <= bottom:
            start_evaluation()


if evaluation:
    print("Measure from the camera lens to your hand and hold that depth during each gesture.")
    print("Click Start Evaluation or press Space to begin. Space also pauses and resumes.")
    cv2.namedWindow(evaluation_window)
    cv2.setMouseCallback(evaluation_window, evaluation_click)


try:

    while cap.isOpened():

        if (evaluation_countdown is not None and evaluation.started is None
                and time.monotonic() >= evaluation_countdown):
            evaluation_countdown = None
            previous_tip = None
            last_auto_sample_time = 0
            evaluation.start(time.monotonic())
            print(evaluation.prompt, flush=True)

        measuring = evaluation is not None and evaluation.started is not None
        frame_started = time.perf_counter()
        calls_before = yolo_inference_calls
        roi_enabled = USE_ROI

        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        # Convert to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect hand (inside a zoomed crop when ROI is on)
        frame_h, frame_w = frame.shape[:2]

        detected_hand = detect_hand(rgb, frame_w, frame_h)
        tracked_tip = None
        detected_hands = [detected_hand] if detected_hand is not None else []

        if detected_hands:

            for hand_landmarks in detected_hands:

                # Draw hand landmarks
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                # Track hand size (smoothed, since the palm foreshortens when tilted)
                palm = palm_size(hand_landmarks)

                if palm_norm is None:
                    palm_norm = palm
                else:
                    palm_norm = 0.8 * palm_norm + 0.2 * palm

                # Get index fingertip
                tip, tip_offset, pending_tip_offset = filter_fingertip(
                    hand_landmarks, palm_norm, tip_offset, pending_tip_offset
                )
                if tip is None:
                    continue
                tip_x, tip_y = tip

                if USE_SMOOTHING:

                    if smooth_tip is None:
                        smooth_tip = (tip_x, tip_y)
                    else:
                        smooth_tip = (
                            SMOOTH_KEEP * smooth_tip[0] + (1 - SMOOTH_KEEP) * tip_x,
                            SMOOTH_KEEP * smooth_tip[1] + (1 - SMOOTH_KEEP) * tip_y
                        )

                    tip_x, tip_y = smooth_tip

                else:
                    smooth_tip = None

                tracked_tip = (tip_x, tip_y)
                current_point = Point(
                    tip_x,
                    tip_y,
                    1
                )

                # Manual template recording
                if recording:

                    points.append(current_point)

                # Automatic gesture detection
                elif evaluation is None or evaluation.started is not None:

                    current_time = time.time()

                    if previous_tip is not None:

                        movement = math.hypot(
                            current_point.x - previous_tip.x,
                            current_point.y - previous_tip.y
                        )

                        if movement > move_threshold():

                            if not auto_recording:

                                auto_recording = True

                                auto_points = [
                                    Point(
                                        previous_tip.x,
                                        previous_tip.y,
                                        1
                                    )
                                ]

                                print("Movement detected...")

                            last_movement_time = current_time

                    # Collect points while gesture is active
                    if auto_recording:

                        if current_time - last_auto_sample_time >= AUTO_SAMPLE_INTERVAL:

                            auto_points.append(current_point)
                            last_auto_sample_time = current_time

                previous_tip = current_point

        else:

            previous_tip = None
            smooth_tip = None
            tip_offset = None
            pending_tip_offset = None

        # Display manual recording status
        if evaluation and evaluation.started is not None:
            evaluation.hand_seen |= detected_hand is not None
            if time.monotonic() - evaluation.started >= EVALUATION_TRIAL_SECONDS:
                evaluation.finish(time.monotonic())
                auto_recording = False
                auto_points = []
                previous_tip = None

        if recording:

            cv2.putText(
                frame,
                "Recording: " + recording_label,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                TEXT_SUCCESS,
                2
            )

            # Check if manual recording finished
            if time.time() - start_time >= RECORD_DURATION:

                recording = False

                if len(points) >= 10:

                    if recording_label == "TEST":

                        if len(templates) > 0:

                            result = recognize_with_path(points)

                            gesture_name = result[0]
                            score = float(result[1])

                            print("Gesture:", gesture_name)
                            print("Similarity Score:", score)

                            action = GESTURE_ACTIONS.get(gesture_name)
                            manual_test_result = f"Test result: {gesture_name or 'No gesture recognized'}"
                            if action and not score_ok(score):
                                manual_test_result += " (low score)"

                            if action and score_ok(score):
                                send_gesture(action, score)

                            elif action:
                                print("Rejected: score below", MIN_SCORE)

                        else:
                            print("Record templates first!")

                    else:

                        template = Template(
                            recording_label,
                            points.copy()
                        )

                        try:
                            save_template(template)
                        except (OSError, ValueError) as error:
                            print("Could not save template:", error)
                        else:
                            templates.append(template)
                            saved_windows = sum(item.name == recording_label for item in templates)
                            print(recording_label, "template saved!", "Points:", len(points),
                                  "| Recording windows:", saved_windows)

                else:
                    print("Not enough points detected. Try again.")
                    if recording_label == "TEST":
                        manual_test_result = "Test result: Not enough points"

                points = []

        # Finish automatic gesture when hand movement stops
        if auto_recording and not recording:

            if time.time() - last_movement_time >= AUTO_IDLE_TIME:

                auto_recording = False

                if len(auto_points) >= 10 and len(templates) > 0:

                    xs = [p.x for p in auto_points]
                    ys = [p.y for p in auto_points]

                    gesture_range = max(
                        max(xs) - min(xs),
                        max(ys) - min(ys)
                    )

                    # Ignore very small movements
                    min_range = range_threshold()

                    if gesture_range >= min_range:

                        result = recognize_with_path(auto_points)

                        gesture_name = result[0]
                        score = float(result[1])

                        print("\nAutomatic Gesture:", gesture_name)
                        print("Similarity Score:", score)

                        action = GESTURE_ACTIONS.get(gesture_name)

                        if action and score_ok(score):
                            if evaluation:
                                evaluation.finish(time.monotonic(), gesture_name, score)
                            else:
                                send_gesture(action, score)

                        elif action:
                            print("Rejected: score below", MIN_SCORE)
                            if evaluation:
                                evaluation.rejection = "low_score"
                        elif evaluation:
                            evaluation.rejection = "unmapped_gesture"

                    else:
                        if evaluation:
                            evaluation.rejection = "small_movement"
                        print(
                            "Small movement ignored (range",
                            round(gesture_range, 3),
                            "< needed",
                            round(min_range, 3),
                            ")"
                        )

                elif len(templates) == 0:
                    print("Record gesture templates first!")
                elif evaluation:
                    evaluation.rejection = "too_few_points"

                auto_points = []
                previous_tip = None

        # Display automatic recognition status
        cv2.putText(
            frame,
            (f"Evaluation | {len(evaluation.rows)}/{len(evaluation.schedule)} completed"
             if evaluation else "Automatic Recognition: ON"),
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            TEXT_PRIMARY,
            2
        )

        # Display experiment toggles and the live numbers used for tuning
        cv2.putText(
            frame,
            toggle_status(),
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            TEXT_MUTED,
            2
        )

        if palm_norm:
            cv2.putText(
                frame,
                "palm=" + format(palm_norm, ".3f")
                + "  move>" + format(move_threshold(), ".4f")
                + "  range>" + format(range_threshold(), ".3f"),
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                TEXT_MUTED,
                2
            )

        # Show the crop box that MediaPipe is currently looking at
        if USE_ROI and roi_box is not None:

            box_x, box_y, box_w, box_h = roi_box

            cv2.rectangle(
                frame,
                (box_x, box_y),
                (box_x + box_w, box_y + box_h),
                (255, 128, 0),
                2
            )

        # Show what YOLO last found (pink box) and how long it took
        if USE_YOLO and last_yolo_box is not None and time.time() - last_yolo_time < 0.5:

            yx1, yy1, yx2, yy2 = last_yolo_box

            cv2.rectangle(
                frame,
                (int(yx1), int(yy1)),
                (int(yx2), int(yy2)),
                (255, 0, 255),
                2
            )

        if yolo_session is not None and yolo_ms > 0:
            cv2.putText(
                frame,
                "yolo=" + format(yolo_ms, ".0f") + " ms",
                (20, 130),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                TEXT_MUTED,
                2
            )

        # Display controls
        cv2.putText(
            frame,
            "O: ROI | S: Smooth | H: HandScale | M: MinScore | Y: YOLO | E: Enhance | P: Preview | J: Path",
            (20, frame.shape[0] - 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            TEXT_MUTED,
            2
        )

        cv2.putText(
            frame,
            ("Space: Start / pause / resume | Q: Quit and save" if evaluation else
             "L: Left | R: Right | U: Up | D: Down | C: Circle | T: Test | Q: Quit"),
            (20, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            TEXT_MUTED,
            2
        )

        if manual_test_result:
            cv2.putText(
                frame, manual_test_result, (20, frame.shape[0] - 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_PRIMARY, 2
            )

        state = "ON" if roi_enabled else "OFF"
        metrics = "Measuring..."
        if live_performance:
            frames = len(live_performance)
            calls = sum(calls for calls, _ in live_performance)
            seconds = sum(seconds for _, seconds in live_performance)
            metrics = (f"{frames / seconds:.1f} FPS | "
                       f"{100 * calls / frames:.1f} YOLO calls / 100 frames")
        cv2.putText(
            frame, f"ROI {state} | {metrics}", (20, frame.shape[0] - 110),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_ACCENT, 2
        )

        if SHOW_DOLLAR_PATH:
            draw_dollar_path(frame)
        if SHOW_YOLO_PREVIEW:
            draw_yolo_preview(frame, rgb, detected_hand, tracked_tip)

        if measuring and evaluation.started is None:
            now = time.monotonic()
            if evaluation.done:
                evaluation_done_at = now
            else:
                next_distance = evaluation.schedule[len(evaluation.rows)][0]
                changed = next_distance != evaluation.rows[-1]["distance_cm"]
                evaluation_countdown_duration = (
                    EVALUATION_DISTANCE_SECONDS if changed else EVALUATION_PREP_SECONDS
                )
                evaluation_countdown = now + evaluation_countdown_duration

        if evaluation:
            feedback, feedback_color = "", TEXT_MUTED
            if evaluation.rows:
                last = evaluation.rows[-1]
                if last["outcome"] == "correct":
                    feedback, feedback_color = f"Correct: {last['expected']}", TEXT_SUCCESS
                else:
                    prediction = last["predicted"] or "No gesture detected"
                    feedback = f"Wrong: {prediction} (expected {last['expected']})"
                    feedback_color = TEXT_ERROR

            evaluation_button = None
            if evaluation.done:
                draw_evaluation_card(frame, "Evaluation complete", "", feedback, feedback_color)
            else:
                distance, gesture, _ = evaluation.schedule[len(evaluation.rows)]
                title = f"{gesture}  |  {distance} cm"
                now = time.monotonic()
                if evaluation_paused_for is not None:
                    subtitle = "Paused. Press Space to resume"
                elif evaluation.started is not None:
                    remaining = max(0, math.ceil(EVALUATION_TRIAL_SECONDS - (now - evaluation.started)))
                    subtitle = f"Perform now  {remaining}s"
                elif evaluation_countdown is not None:
                    remaining = max(0, math.ceil(evaluation_countdown - now))
                    changing = evaluation.rows and evaluation.rows[-1]["distance_cm"] != distance
                    action = "Move to new distance" if changing else "Get ready"
                    subtitle = f"{action}  {remaining}s"
                else:
                    left = max(0, (frame_w - 260) // 2)
                    top = frame_h // 2
                    evaluation_button = (left, top, left + 260, top + 50)
                    subtitle = ""
                if evaluation_button is None:
                    draw_evaluation_card(frame, title, subtitle, feedback, feedback_color)
                else:
                    cv2.rectangle(frame, (left, top), (left + 260, top + 50), (100, 78, 49), -1)
                    cv2.putText(frame, "Start Evaluation", (left + 15, top + 34),
                                cv2.FONT_HERSHEY_DUPLEX, 0.85, TEXT_PRIMARY, 2, cv2.LINE_AA)
        cv2.imshow(evaluation_window, frame)

        key = cv2.waitKey(1) & 0xFF
        frame_calls = yolo_inference_calls - calls_before
        frame_seconds = time.perf_counter() - frame_started
        live_performance.append((frame_calls, frame_seconds))

        # Experiment toggles (O, S, H, M)
        handle_toggle_key(key)
        if USE_ROI != roi_enabled:
            live_performance.clear()

        if evaluation:
            if key == ord('q') or (evaluation_done_at is not None
                                  and time.monotonic() - evaluation_done_at >= 2):
                break
            if key == ord(' ') and not evaluation.done:
                toggle_evaluation_pause()
            continue

        # Clear automatic movement before manual recording/testing
        if key in [
            ord('l'), ord('r'), ord('u'),
            ord('d'), ord('c'), ord('t')
        ] and not recording:

            auto_recording = False
            auto_points = []
            previous_tip = None

        # Record Swipe Left
        if key == ord('l') and not recording:

            recording = True
            recording_label = "Swipe Left"
            points = []
            start_time = time.time()

            print("Perform Swipe Left now!")

        # Record Swipe Right
        elif key == ord('r') and not recording:

            recording = True
            recording_label = "Swipe Right"
            points = []
            start_time = time.time()

            print("Perform Swipe Right now!")

        # Record Swipe Up
        elif key == ord('u') and not recording:

            recording = True
            recording_label = "Swipe Up"
            points = []
            start_time = time.time()

            print("Perform Swipe Up now!")

        # Record Swipe Down
        elif key == ord('d') and not recording:

            recording = True
            recording_label = "Swipe Down"
            points = []
            start_time = time.time()

            print("Perform Swipe Down now!")

        # Record Circle
        elif key == ord('c') and not recording:

            recording = True
            recording_label = "Circle"
            points = []
            start_time = time.time()

            print("Perform Circle now!")

        # Manual test (optional)
        elif key == ord('t') and not recording:

            if len(templates) == 0:

                print("Record gesture templates first!")

            else:

                recording = True
                recording_label = "TEST"
                manual_test_result = ""
                points = []
                start_time = time.time()

                print("Perform a gesture!")

        # Quit
        elif key == ord('q'):
            break


finally:

    cap.release()
    hands.close()
    hands_roi.close()
    cv2.destroyAllWindows()
    if websocket is not None:
        websocket.close()
        print("WebSocket disconnected.")
    if evaluation:
        evaluation.save(args.output_dir)
    print("Program closed.")
