import argparse


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


parser = argparse.ArgumentParser()
parser.add_argument("--evaluate", action="store_true", help="Run guided distance trials")
parser.add_argument("--distances", nargs="+", type=positive_int, default=[200, 300, 450],
                    help="Measured hand-to-camera distances in cm")
parser.add_argument("--trials", type=positive_int, default=5,
                    help="Trials per gesture at each distance")
parser.add_argument("--output-dir", default="evaluation_results")
args = parser.parse_args()
if args.evaluate and len(set(args.distances)) != len(args.distances):
    parser.error("--distances must contain distinct values")

import cv2
import mediapipe as mp
import time
import json
import math

from dollarpy import Template, Point
from websockets.sync.client import connect
from gesture_evaluation import GestureEvaluation
from gesture_matching import recognize_gesture
from gesture_template_store import append_template_record, load_template_records


# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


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


# Connect to WebSocket server
evaluation = None
websocket = None
if args.evaluate:
    missing = GESTURE_ACTIONS.keys() - {template.name for template in templates}
    if missing:
        hands.close()
        raise SystemExit("Record templates first for: " + ", ".join(sorted(missing)))
    evaluation = GestureEvaluation(args.distances, GESTURE_ACTIONS, args.trials)
else:
    try:
        websocket = connect("ws://localhost:8765")
        print("Connected to WebSocket server!")
    except OSError as error:
        print("Could not connect to WebSocket server. Start websocket_server.py first.")
        print(error)
        hands.close()
        raise SystemExit(1)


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
auto_recognition_enabled = True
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

print("\nGESTURE CONTROLS")
print("L = Record Swipe Left")
print("R = Record Swipe Right")
print("U = Record Swipe Up")
print("D = Record Swipe Down")
print("C = Record Circle")
print("T = Manual test")
print("A = Toggle automatic recognition")
print("Q = Quit")

print("\nAutomatic recognition is enabled!")
print("Perform a gesture after recording your templates.")
if evaluation:
    print("Measure from the camera lens to your hand and hold that depth during each gesture.")
    print(evaluation.prompt)


try:

    while cap.isOpened():

        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        # Convert to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect hand
        results = hands.process(rgb)

        auto_detection_active = (
            evaluation.started is not None if evaluation else auto_recognition_enabled
        ) and not recording

        if results.multi_hand_landmarks:

            for hand_landmarks in results.multi_hand_landmarks:

                # Draw hand landmarks
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                # Get index fingertip
                fingertip = hand_landmarks.landmark[8]

                current_point = Point(
                    fingertip.x,
                    fingertip.y,
                    1
                )

                # Manual template recording
                if recording:

                    points.append(current_point)

                # Automatic gesture detection
                elif auto_detection_active:

                    current_time = time.time()

                    if previous_tip is not None:

                        movement = math.hypot(
                            current_point.x - previous_tip.x,
                            current_point.y - previous_tip.y
                        )

                        if movement > MOVEMENT_THRESHOLD:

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

                previous_tip = current_point if auto_detection_active else None

        else:

            previous_tip = None

        if evaluation and evaluation.started is not None:
            evaluation.hand_seen |= bool(results.multi_hand_landmarks)
            if time.monotonic() - evaluation.started >= 5:
                evaluation.finish(time.monotonic())
                auto_recording = False
                auto_points = []
                previous_tip = None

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

                            result = recognize_gesture(points, templates)

                            gesture_name = result[0]
                            score = float(result[1])

                            print("Gesture:", gesture_name)
                            print("Similarity Score:", score)

                            action = GESTURE_ACTIONS.get(gesture_name)
                            manual_test_result = f"Test result: {gesture_name or 'No gesture recognized'}"

                            if action:
                                send_gesture(action, score)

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
                            saved_windows = sum(
                                item.name == recording_label for item in templates
                            )
                            print(
                                recording_label, "template saved!",
                                "Points:", len(points),
                                "| Recording windows:", saved_windows
                            )

                else:
                    print("Not enough points detected. Try again.")
                    if recording_label == "TEST":
                        manual_test_result = "Test result: Not enough points"

                points = []

        # Finish automatic gesture when hand movement stops
        if auto_recording and auto_detection_active:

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
                    if gesture_range >= MIN_GESTURE_RANGE:

                        result = recognize_gesture(auto_points, templates)

                        gesture_name = result[0]
                        score = float(result[1])

                        print("\nAutomatic Gesture:", gesture_name)
                        print("Similarity Score:", score)

                        action = GESTURE_ACTIONS.get(gesture_name)

                        if evaluation:
                            if action:
                                evaluation.finish(time.monotonic(), gesture_name, score)
                            else:
                                evaluation.rejection = "unmapped_gesture"
                        elif action:
                            send_gesture(action, score)

                    else:
                        print("Small movement ignored.")
                        if evaluation:
                            evaluation.rejection = "small_movement"

                elif len(templates) == 0:
                    print("Record gesture templates first!")
                elif evaluation:
                    evaluation.rejection = "too_few_points"

                auto_points = []
                previous_tip = None

        # Display automatic recognition status
        cv2.putText(
            frame,
            (evaluation.prompt if evaluation else
             f"Automatic Recognition: {'ON' if auto_recognition_enabled else 'OFF'}"),
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2
        )

        # Display controls
        cv2.putText(
            frame,
            (f"{evaluation.latest} | Q: Quit and save" if evaluation else
             "L/R/U/D/C: Record | T: Test | A: Toggle auto | Q: Quit"),
            (20, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        if manual_test_result:
            cv2.putText(
                frame, manual_test_result, (20, frame.shape[0] - 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
            )

        cv2.imshow("Gesture Recognition", frame)

        key = cv2.waitKey(1) & 0xFF

        if evaluation:
            if key == ord('q') or evaluation.done:
                break
            if key == ord(' ') and evaluation.started is None:
                previous_tip = None
                last_auto_sample_time = 0
                evaluation.start(time.monotonic())
                print(evaluation.prompt, flush=True)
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
        if key == ord('a'):
            auto_recognition_enabled = not auto_recognition_enabled
            auto_recording = False
            auto_points = []
            previous_tip = None
            last_auto_sample_time = 0
            print(f"Automatic recognition: {'ON' if auto_recognition_enabled else 'OFF'}")

        elif key == ord('l') and not recording:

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
    cv2.destroyAllWindows()
    if websocket is not None:
        websocket.close()
        print("WebSocket disconnected.")
    if evaluation:
        evaluation.save(args.output_dir)
    print("Program closed.")
