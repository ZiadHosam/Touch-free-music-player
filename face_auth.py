"""On-device face recognition used by the "Face ID" login option.

A face is represented by its MediaPipe FaceMesh landmark geometry, normalised
for head position and size.  No photo is stored: only this numeric signature is
written to ``user_profiles.json``.
"""

import base64
import threading

import cv2
import numpy as np
import mediapipe as mp

# Mean absolute landmark error.  Same person, similar framing -> well below this.
# Tune here if cameras/lighting in your setup give different scores.
FACE_MATCH_THRESHOLD = 0.12

_MODEL_LOCK = threading.RLock()
_FACE_MESH = None


def _mesh():
    global _FACE_MESH
    with _MODEL_LOCK:
        if _FACE_MESH is None:
            _FACE_MESH = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        return _FACE_MESH


def decode_image(data_url):
    """Convert a canvas data URL (or raw base64) into an OpenCV BGR image."""
    if not isinstance(data_url, str) or not data_url:
        raise ValueError("No image received.")
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    pixels = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(pixels, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not read the captured image.")
    return image


def extract_signature(data_url):
    """Return a flat list of normalised face-landmark coordinates."""
    image = decode_image(data_url)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    with _MODEL_LOCK:
        result = _mesh().process(rgb)

    if not result.multi_face_landmarks:
        raise ValueError("No face detected. Move into the light and look at the camera.")

    points = np.array(
        [[point.x, point.y, point.z] for point in result.multi_face_landmarks[0].landmark],
        dtype=np.float64,
    )

    # Landmark 1 = nose tip, 33 / 263 = outer eye corners (inter-ocular distance).
    center = points[1]
    scale = float(np.linalg.norm(points[33, :2] - points[263, :2]))
    if scale < 1e-6:
        raise ValueError("Face is too small in the frame.")

    normalised = (points - center) / scale
    return [round(float(value), 6) for value in normalised.flatten()]


def compare(signature_a, signature_b):
    """Mean absolute difference between two signatures (lower = better)."""
    if not signature_a or not signature_b or len(signature_a) != len(signature_b):
        return float("inf")
    return float(np.mean(np.abs(np.asarray(signature_a) - np.asarray(signature_b))))


def match_face(signature, profiles):
    """Return (user_id, score, distance_of_second_best) for the closest profile."""
    best_id, best_score = None, float("inf")
    second_score = float("inf")

    for user_id, profile in profiles.items():
        stored = profile.get("face_signature")
        if not stored:
            continue
        score = compare(stored, signature)
        if score < best_score:
            second_score = best_score
            best_score, best_id = score, user_id
        elif score < second_score:
            second_score = score

    if best_id is not None and best_score <= FACE_MATCH_THRESHOLD:
        return best_id, best_score, second_score
    return None, best_score, second_score
