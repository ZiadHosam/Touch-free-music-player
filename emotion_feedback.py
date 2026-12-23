"""
Emotion Feedback 
Owner: not Mo2men

Detects facial emotion from webcam (happy/sad/neutral/surprised/angry)
and shows a creative supportive message on screen.

Standalone run:
    python emotion_feedback.py

Optional: send detected emotion to the project's WebSocket server
(for integration with interface.html / Claude merge):
    python emotion_feedback.py --ws ws://localhost:8765
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import time
import urllib.request
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


# ----------------------------- Feedback messages ----------------------------- #

MESSAGES: dict[str, list[str]] = {
    "happy": [
        "I want to see you always happy like this!",
        "Your smile is the vibe. Keep shining!",
        "That happiness looks good on you. Never lose it!",
        "Happy looks perfect on you. Keep that energy!",
    ],
    "sad": [
        "Do not be sad. You are doing better than you think.",
        "Hey, tough moments pass. You've got this.",
        "It's okay to feel down. Take a breath - you're not alone.",
        "Small step, big progress. Be kind to yourself today.",
    ],
    "angry": [
        "Pause for a second. Breathe in... breathe out. You're in control.",
        "Strong feelings happen. Channel that power into something great.",
        "Take a deep breath. A calm mind wins.",
    ],
    "surprised": [
        "Whoa! Surprise! Hope it's a good one.",
        "Didn't see that coming? You're handling it like a pro.",
        "Surprise moment! Keep that curiosity alive.",
    ],
    "neutral": [
        "I'm here with you. Show me a smile when you're ready :)",
        "Steady and calm. Ready when you are.",
        "How are you feeling? Let your face tell the story.",
    ],
    "no_face": [
        "I can't see your face yet. Come closer to the camera.",
    ],
}

# Colors (BGR)
COLORS: dict[str, tuple[int, int, int]] = {
    "happy": (0, 215, 255),      # gold
    "sad": (255, 180, 120),       # soft blue/orange-ish in BGR
    "angry": (80, 80, 255),
    "surprised": (255, 180, 0),
    "neutral": (200, 200, 200),
    "no_face": (120, 120, 120),
}


@dataclass
class EmotionResult:
    emotion: str
    confidence: float
    scores: dict[str, float]


# ----------------------------- Emotion classifier ---------------------------- #

class EmotionClassifier:
    """
    Lightweight rule-based emotion classifier using MediaPipe FaceMesh landmarks.
    Proof of concept: no heavy ML model, easy to run and integrate.

    Supports both MediaPipe APIs:
    - legacy: mp.solutions.face_mesh (mediapipe < 0.10.30)
    - tasks:  mp.tasks.vision.FaceLandmarker (mediapipe >= 0.10.30 / 1.x)
    """

    MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
    )

    def __init__(self) -> None:
        self._mode = "solutions" if hasattr(mp, "solutions") else "tasks"
        self._face_mesh = None
        self._landmarker = None

        if self._mode == "solutions":
            self.mp_face_mesh = mp.solutions.face_mesh
            self._face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        else:
            self._init_tasks_api()

    def _ensure_model(self) -> Path:
        cache_dir = Path.home() / ".cache" / "emotion_feedback"
        cache_dir.mkdir(parents=True, exist_ok=True)
        model_path = cache_dir / "face_landmarker.task"
        if not model_path.exists():
            print(f"Downloading face landmarker model (one-time) to {model_path} ...")
            urllib.request.urlretrieve(self.MODEL_URL, model_path)
            print("Model downloaded.")
        return model_path

    def _init_tasks_api(self) -> None:
        # Support mediapipe 0.10.30+ / 1.x tasks API (layout varies slightly by version).
        try:
            BaseOptions = mp.tasks.BaseOptions
            vision = mp.tasks.vision
            FaceLandmarker = vision.FaceLandmarker
            FaceLandmarkerOptions = vision.FaceLandmarkerOptions
            RunningMode = vision.RunningMode
        except Exception:
            from mediapipe.tasks.python import BaseOptions  # type: ignore
            from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, RunningMode  # type: ignore

        model_path = self._ensure_model()
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self._ts_ms = 0

    def close(self) -> None:
        if self._face_mesh is not None:
            self._face_mesh.close()
        if self._landmarker is not None:
            self._landmarker.close()

    @staticmethod
    def _dist(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b))

    def _get_landmarks(self, frame_bgr: np.ndarray):
        """Return (pts Nx2 array in pixel coords, face_landmarks_like) or (None, None)."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if self._mode == "solutions":
            results = self._face_mesh.process(rgb)
            if not results.multi_face_landmarks:
                return None, None
            lm = results.multi_face_landmarks[0].landmark
            pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)
            return pts, results.multi_face_landmarks[0]

        # tasks API
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        # VIDEO mode requires monotonically increasing timestamps in ms.
        self._ts_ms += 33  # ~30fps step; monotonic is what matters
        result = self._landmarker.detect_for_video(mp_image, self._ts_ms)
        if not result.face_landmarks:
            return None, None
        lm = result.face_landmarks[0]
        pts = np.array([[p.x * w, p.y * h] for p in lm], dtype=np.float32)

        # Create a lightweight object with .landmark for drawing compatibility.
        class _Face:
            pass
        face = _Face()
        face.landmark = lm
        return pts, face

    def classify(self, frame_bgr: np.ndarray) -> tuple[EmotionResult, object | None]:
        pts, face_landmarks = self._get_landmarks(frame_bgr)
        if pts is None:
            return EmotionResult("no_face", 0.0, {}), None

        # Key landmarks (MediaPipe FaceMesh indices)
        left_mouth = pts[61]
        right_mouth = pts[291]
        upper_lip = pts[13]
        lower_lip = pts[14]
        left_eye_top = pts[159]
        left_eye_bottom = pts[145]
        right_eye_top = pts[386]
        right_eye_bottom = pts[374]
        left_brow = pts[105]
        right_brow = pts[334]
        left_brow_inner = pts[107]
        right_brow_inner = pts[336]
        nose_tip = pts[1]
        chin = pts[152]
        forehead = pts[10]

        mouth_width = self._dist(left_mouth, right_mouth) + 1e-6
        mouth_open = self._dist(upper_lip, lower_lip) / mouth_width
        mouth_corner_avg_y = (left_mouth[1] + right_mouth[1]) / 2.0
        mouth_center_y = (upper_lip[1] + lower_lip[1]) / 2.0
        # Positive when corners are higher (smile). Normalized by mouth width.
        smile_score = (mouth_center_y - mouth_corner_avg_y) / mouth_width

        eye_open = (
            self._dist(left_eye_top, left_eye_bottom)
            + self._dist(right_eye_top, right_eye_bottom)
        ) / (2.0 * mouth_width)

        face_height = self._dist(forehead, chin) + 1e-6
        brow_raise = (
            ((left_eye_top[1] - left_brow[1]) + (right_eye_top[1] - right_brow[1])) / 2.0
        ) / face_height
        brow_furrow = self._dist(left_brow_inner, right_brow_inner) / mouth_width

        # Score each emotion (simple heuristic scores, 0..1-ish)
        scores = {
            "happy": max(0.0, min(1.0, (smile_score - 0.010) / 0.045)) * max(0.0, 1.0 - abs(mouth_open - 0.05) * 2.0),
            "sad": max(0.0, min(1.0, (-smile_score - 0.005) / 0.040)) * max(0.0, 1.0 - mouth_open * 1.5),
            "surprised": max(0.0, min(1.0, (mouth_open - 0.18) / 0.25)) * max(0.0, min(1.0, (eye_open - 0.12) / 0.12)),
            "angry": max(0.0, min(1.0, (0.95 - brow_furrow) / 0.25)) * max(0.0, min(1.0, (0.11 - brow_raise) / 0.05)) * max(0.0, 1.0 - mouth_open * 2.0),
        }

        # Neutral is the fallback when no strong signal.
        best_emotion = max(scores, key=scores.get)
        best_score = scores[best_emotion]

        # Thresholds tuned for a proof of concept (forgiving, easy to demo).
        thresholds = {"happy": 0.35, "sad": 0.25, "surprised": 0.35, "angry": 0.25}
        if best_score < thresholds.get(best_emotion, 0.3):
            # Distinguish a mild sad face from neutral.
            if smile_score < -0.015:
                emotion = "sad"
                confidence = min(1.0, 0.35 + (-smile_score) * 5)
            elif smile_score > 0.015:
                emotion = "happy"
                confidence = min(1.0, 0.35 + smile_score * 5)
            else:
                emotion = "neutral"
                confidence = 0.6
        else:
            emotion = best_emotion
            confidence = min(1.0, best_score)

        # Package debug scores for display.
        display_scores = {**scores, "neutral": 1.0 - max(scores.values())}
        return EmotionResult(emotion, confidence, display_scores), face_landmarks


# ----------------------------- UI helpers ----------------------------------- #

def draw_face_box(frame: np.ndarray, face_landmarks: object, emotion: str) -> None:
    h, w = frame.shape[:2]
    xs = [int(p.x * w) for p in face_landmarks.landmark]
    ys = [int(p.y * h) for p in face_landmarks.landmark]
    x1, x2 = max(min(xs) - 20, 0), min(max(xs) + 20, w)
    y1, y2 = max(min(ys) - 20, 0), min(max(ys) + 20, h)
    color = COLORS.get(emotion, (200, 200, 200))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label = f"{emotion.upper()}"
    cv2.rectangle(frame, (x1, y1 - 32), (x1 + 180, y1), color, -1)
    cv2.putText(frame, label, (x1 + 8, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2)


def wrap_text(text: str, max_chars: int = 42) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = (current + " " + word).strip()
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [text]


def draw_message_panel(frame: np.ndarray, emotion: str, message: str, confidence: float) -> None:
    h, w = frame.shape[:2]
    panel_h = 140
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - panel_h), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    color = COLORS.get(emotion, (200, 200, 200))
    cv2.putText(frame, f"Emotion: {emotion.upper()} ({confidence:.0%})", (20, h - panel_h + 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    lines = wrap_text(message, max_chars=52)
    y = h - panel_h + 72
    for line in lines[:2]:
        cv2.putText(frame, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (245, 245, 245), 2)
        y += 34


def draw_hud(frame: np.ndarray, fps: float) -> None:
    cv2.putText(frame, " Emotion Feedback ", (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(frame, "Show: Happy / Sad / Surprised / Angry / Neutral | Press Q to quit", (16, 54),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (220, 220, 220), 1)
    cv2.putText(frame, f"FPS: {fps:.1f}", (16, 78),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 255, 180), 1)


# ----------------------------- Optional WebSocket ---------------------------- #

async def ws_send(uri: str, payload: dict) -> None:
    """Send a single message to the project's websocket server (best-effort)."""
    try:
        import websockets  # type: ignore

        async with websockets.connect(uri) as ws:
            await ws.send(json.dumps(payload))
    except Exception:
        # Standalone mode should never fail because WS is unavailable.
        pass


def send_emotion_event(uri: str | None, emotion: str, confidence: float, message: str) -> None:
    if not uri:
        return
    payload = {
        "type": "emotion",
        "user": "mo2men",
        "emotion": emotion,
        "confidence": round(confidence, 3),
        "message": message,
        "timestamp": time.time(),
    }
    try:
        asyncio.run(ws_send(uri, payload))
    except RuntimeError:
        # If an event loop is already running (unlikely in this script), skip WS.
        pass


# ----------------------------- Main loop ------------------------------------ #

def pick_message(emotion: str, last_emotion: str | None, current_message: str | None) -> str:
    options = MESSAGES.get(emotion, MESSAGES["neutral"])
    if emotion != last_emotion or not current_message:
        return random.choice(options)
    return current_message


def run(camera_index: int = 0, ws_uri: str | None = None) -> None:
    classifier = EmotionClassifier()
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        classifier.close()
        raise RuntimeError(
            f"Could not open camera index {camera_index}. "
            "Try --camera 1 or check camera permissions."
        )

    # Smooth predictions so the label doesn't flicker.
    window: deque[str] = deque(maxlen=10)
    stable_emotion: str = "no_face"
    last_emotion: str | None = None
    current_message: str | None = None
    last_sent_at = 0.0
    last_frame_time = time.time()
    fps = 0.0

    print("Emotion Feedback running. Press 'q' to quit.")
    print("Tip: show a clear happy or sad face to the camera.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame not available. Exiting.")
                break

            frame = cv2.flip(frame, 1)
            result, face_landmarks = classifier.classify(frame)
            window.append(result.emotion)

            # Stable emotion = majority vote in the recent window.
            stable_emotion = Counter(window).most_common(1)[0][0]
            current_message = pick_message(stable_emotion, last_emotion, current_message)

            # Emit to websocket only when emotion changes (and not too frequently).
            now = time.time()
            if ws_uri and stable_emotion != last_emotion and (now - last_sent_at) > 1.0:
                send_emotion_event(ws_uri, stable_emotion, result.confidence, current_message)
                last_sent_at = now

            if stable_emotion != last_emotion:
                print(f"[emotion] {stable_emotion} ({result.confidence:.2f}) -> {current_message}")
                last_emotion = stable_emotion

            # FPS
            dt = now - last_frame_time
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else (1.0 / dt)
            last_frame_time = now

            # Draw UI
            if face_landmarks is not None:
                draw_face_box(frame, face_landmarks, stable_emotion)
            draw_hud(frame, fps)
            draw_message_panel(frame, stable_emotion, current_message or "", result.confidence)

            cv2.imshow("Emotion Feedback ", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        cap.release()
        classifier.close()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=" face emotion feedback ")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default: 0)")
    parser.add_argument("--ws", type=str, default=None, help="Optional WebSocket URI, e.g. ws://localhost:8765")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(camera_index=args.camera, ws_uri=args.ws)
