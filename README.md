# Touch-Free Music Player

A web music player controlled without touching it: hand gestures, head movement, gaze, facial expression and Face ID.

## Features

| Feature | What it does | Main files |
|---|---|---|
| Face ID | Register and sign in; each user has their own playlist and gesture history | `face_auth.py`, `extras.py` |
| YOLO detection and tracking | Detects glasses and uses head movement to navigate | `glasses_control.py`, `best.pt` |
| $1 gesture recognition (skeleton) | Recognizes hand gestures from MediaPipe landmarks | `2.2.gesture_recognition.py` |
| $1 gesture recognition (YOLO-assisted) | Uses YOLO to help locate the hand before recognition | `2.4.gesture_recognition_yolo.py`, `hand_yolov8n.onnx` |
| Emotion adaptive interface | Changes colour, message and music mood with your expression | `emotion_feedback.py` |
| Gaze heatmap and adaptive interface | Tracks where you look and adapts the page | `gaze_tracker.py`, `gaze.js` |
| Bluetooth identification | Recognizes a user's nearby phone | `bluetooth_scanner.py` |

## Requirements

- Python 3.10 to 3.12
- A webcam
- Chrome or Edge
- Bluetooth (optional)

## Setup

```sh
git clone <repository-url>
cd <repository-folder>
python -m venv .venv
```

Activate the environment:

```sh
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Install the packages:

```sh
pip install -r requirements.txt
```

## Run

```sh
python main.py
```

This starts the local server, the gaze tracker and the Bluetooth scanner, and opens the web app. Press `Ctrl+C` to stop.

1. On the first screen, sign in with Face ID. New users pick their name (or **+ New user**) and register.
2. Open the **Dev panel** to start each feature.

Only one camera feature runs at a time.

## Evaluate gesture accuracy

Record templates for all five gestures first, then run:

```sh
python 2.2.gesture_recognition.py --evaluate --distances 100 150 300 --trials 5
```

Use `2.4.gesture_recognition_yolo.py` to test the YOLO-assisted version. Each run saves an accuracy table (%) to `evaluation_results/`. Add `--output-dir <folder>` to keep users or recognizers apart.

## Gesture templates

Existing recordings are in `gesture_templates.json`. New ones are added to `gesture_templates.jsonl`. Back up both.

## Limitations and privacy

- Face ID compares facial landmark geometry. It is a course demo, not secure authentication.
- Face data, history and playlists are stored locally in JSON files. Do not commit them.
- The server listens on `localhost` only.
