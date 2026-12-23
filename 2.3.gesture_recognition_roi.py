
import cv2
import mediapipe as mp
import numpy as np
import time
import json
import os
import math

from mediapipe.framework.formats import landmark_pb2
from dollarpy import Recognizer, Template, Point
from websockets.sync.client import connect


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

# Camera
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720

# ROI tuning
ROI_SCALE = 2.2             # crop side = ROI_SCALE x the hand's longer side
ROI_MIN_SIDE = 192          # smallest crop, in pixels
ROI_MAX_MISSES = 15         # frames to keep the old crop after the hand is lost

# Smoothing tuning (higher = smoother but laggier)
SMOOTH_KEEP = 0.6

# Hand-size scaled thresholds, measured in palm lengths (wrist to middle knuckle).
# Starting values = the old fixed thresholds divided by a typical close-range
# palm length of roughly 0.17 of the frame. Watch the HUD numbers and adjust.
MOVE_PALM = 0.03
RANGE_PALM = 0.30

# Minimum dollarpy score when USE_MIN_SCORE is on (0 to 1, higher = better match).
# Do a few gestures first and read the printed scores before choosing this.
MIN_SCORE = 0.6

# Runtime state for the experiments above
roi_box = None              # (x, y, width, height) in pixels
roi_misses = 0
smooth_tip = None
palm_norm = None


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


def compute_roi(hand_landmarks, frame_w, frame_h):
    """Square crop box (pixels) centred on the hand, kept inside the frame."""

    xs = [lm.x * frame_w for lm in hand_landmarks.landmark]
    ys = [lm.y * frame_h for lm in hand_landmarks.landmark]

    hand_size = max(max(xs) - min(xs), max(ys) - min(ys))

    side = max(hand_size * ROI_SCALE, ROI_MIN_SIDE)
    side = int(min(side, frame_w, frame_h))

    center_x = (max(xs) + min(xs)) / 2
    center_y = (max(ys) + min(ys)) / 2

    x0 = int(min(max(center_x - side / 2, 0), frame_w - side))
    y0 = int(min(max(center_y - side / 2, 0), frame_h - side))

    return x0, y0, side, side


def detect_hand(rgb, frame_w, frame_h):
    """Return the hand landmarks in full-frame coordinates, or None.

    With USE_ROI on, the previous hand position defines a crop that is
    zoomed on first. If that fails, the whole frame is searched as a fallback.
    """

    global roi_box, roi_misses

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

            return landmarks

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

        return landmarks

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


def toggle_status():

    def flag(value):
        return "ON" if value else "off"

    return (
        "ROI:" + flag(USE_ROI)
        + "  Smooth:" + flag(USE_SMOOTHING)
        + "  HandScale:" + flag(USE_SCALED_THRESH)
        + "  MinScore:" + flag(USE_MIN_SCORE)
    )


def handle_toggle_key(key):

    global USE_ROI, USE_SMOOTHING, USE_SCALED_THRESH, USE_MIN_SCORE
    global roi_box, roi_misses, smooth_tip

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

    else:
        return

    print("Toggles ->", toggle_status())


# Store gesture templates in JSON file
TEMPLATE_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "gesture_templates.json"
)


def save_templates(templates):

    data = []

    for template in templates:

        points_data = []

        for p in template:
            points_data.append({
                "x": p.x,
                "y": p.y,
                "stroke_id": p.stroke_id
            })

        data.append({
            "name": template.name,
            "points": points_data
        })

    with open(TEMPLATE_FILE, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    print("Templates saved successfully!")


def load_templates():

    if not os.path.exists(TEMPLATE_FILE):
        print("No saved templates found. Record your gestures.")
        return []

    try:
        with open(TEMPLATE_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        loaded_templates = []

        for item in data:

            points = []

            for p in item["points"]:
                points.append(
                    Point(p["x"], p["y"], p["stroke_id"])
                )

            loaded_templates.append(
                Template(item["name"], points)
            )

        print("Loaded", len(loaded_templates), "templates!")

        return loaded_templates

    except (json.JSONDecodeError, KeyError, OSError, TypeError, ValueError) as error:
        print("Could not load templates:", error)
        return []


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


# Connect to WebSocket server
try:

    websocket = connect("ws://localhost:8765", legacy=True)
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
print("Current ->", toggle_status())

print("\nAutomatic recognition is enabled!")
print("Perform a gesture after recording your templates.")


try:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        # Convert to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect hand (inside a zoomed crop when ROI is on)
        frame_h, frame_w = frame.shape[:2]

        detected_hand = detect_hand(rgb, frame_w, frame_h)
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
                fingertip = hand_landmarks.landmark[8]

                tip_x = fingertip.x
                tip_y = fingertip.y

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

                current_point = Point(
                    tip_x,
                    tip_y,
                    1
                )

                # Manual template recording
                if recording:

                    points.append(current_point)

                # Automatic gesture detection
                else:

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

        # Display manual recording status
        if recording:

            cv2.putText(
                frame,
                "Recording: " + recording_label,
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            # Check if manual recording finished
            if time.time() - start_time >= RECORD_DURATION:

                recording = False

                if len(points) >= 10:

                    if recording_label == "TEST":

                        if len(templates) > 0:

                            recognizer = Recognizer(templates)
                            result = recognizer.recognize(points)

                            gesture_name = result[0]
                            score = float(result[1])

                            print("Gesture:", gesture_name)
                            print("Similarity Score:", score)

                            action = GESTURE_ACTIONS.get(gesture_name)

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

                        templates.append(template)
                        save_templates(templates)

                        print(
                            recording_label,
                            "template saved!",
                            "Points:",
                            len(points)
                        )

                else:
                    print("Not enough points detected. Try again.")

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

                        recognizer = Recognizer(templates)
                        result = recognizer.recognize(auto_points)

                        gesture_name = result[0]
                        score = float(result[1])

                        print("\nAutomatic Gesture:", gesture_name)
                        print("Similarity Score:", score)

                        action = GESTURE_ACTIONS.get(gesture_name)

                        if action and score_ok(score):
                            send_gesture(action, score)

                        elif action:
                            print("Rejected: score below", MIN_SCORE)

                    else:
                        print(
                            "Small movement ignored (range",
                            round(gesture_range, 3),
                            "< needed",
                            round(min_range, 3),
                            ")"
                        )

                elif len(templates) == 0:
                    print("Record gesture templates first!")

                auto_points = []
                previous_tip = None

        # Display automatic recognition status
        cv2.putText(
            frame,
            "Automatic Recognition: ON",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        # Display experiment toggles and the live numbers used for tuning
        cv2.putText(
            frame,
            toggle_status(),
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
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
                (0, 255, 0),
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

        # Display controls
        cv2.putText(
            frame,
            "O: ROI | S: Smooth | H: HandScale | M: MinScore",
            (20, frame.shape[0] - 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "L: Left | R: Right | U: Up | D: Down | C: Circle | T: Test | Q: Quit",
            (20, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        cv2.imshow("Gesture Recognition", frame)

        key = cv2.waitKey(1) & 0xFF

        # Experiment toggles (O, S, H, M)
        handle_toggle_key(key)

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
    websocket.close()

    print("WebSocket disconnected.")
    print("Program closed.")
