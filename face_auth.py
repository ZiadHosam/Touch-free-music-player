"""On-device face recognition used by the "Face ID" login option.

A face is represented by its MediaPipe FaceMesh landmark geometry, normalised
for head position and size.  No photo is stored: only this numeric signature is
written to the local profile store.

Security notes
--------------
* Matching is intentionally conservative: an unknown face must be rejected.
* A match requires both a low distance to the best profile and a clear margin
  over the second-best profile to avoid ambiguous logins.
* Enrollment is rejected when the new face is too similar to a different
  registered user.
"""

import base64
import threading
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

# mediapipe 0.10+ uses the Tasks API (mp.solutions was removed in newer builds).
try:
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    _TASKS_API = True
except Exception:
    mp_python = None
    mp_vision = None
    _TASKS_API = False

MODEL_PATH = Path(__file__).resolve().parent / "face_landmarker.task"

# Mean absolute landmark error. Lower = stricter.
# Face ID is compared against the stored signature for each registered user.
# Only a confident, unambiguous match is accepted; unknown faces are rejected.
FACE_MATCH_THRESHOLD = 0.040
# Best match must be this much better than the next profile (ambiguity guard).
FACE_MATCH_MARGIN = 0.010
# A new enrollment is rejected when it is this close to another user's face.
FACE_ENROLL_DUPLICATE_THRESHOLD = 0.050

_MODEL_LOCK = threading.RLock()
_FACE_MESH = None
_FACE_LANDMARKER = None


def _mesh():
    """Legacy mediapipe Solutions face mesh (when available)."""
    global _FACE_MESH
    with _MODEL_LOCK:
        if _FACE_MESH is None:
            if not hasattr(mp, "solutions"):
                raise RuntimeError(
                    "Face ID is unavailable: mediapipe 'solutions' API not found."
                )
            _FACE_MESH = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
        return _FACE_MESH


def _landmarker():
    """MediaPipe Tasks face landmarker (mediapipe >= 0.10 new API)."""
    global _FACE_LANDMARKER
    with _MODEL_LOCK:
        if _FACE_LANDMARKER is None:
            if not _TASKS_API:
                raise RuntimeError("Face ID is unavailable: mediapipe tasks API not found.")
            if not MODEL_PATH.exists():
                raise RuntimeError(
                    "Face ID model is missing. Expected face_landmarker.task in the project folder."
                )
            base_options = mp_python.BaseOptions(model_asset_path=str(MODEL_PATH))
            options = mp_vision.FaceLandmarkerOptions(
                base_options=base_options,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
            )
            _FACE_LANDMARKER = mp_vision.FaceLandmarker.create_from_options(options)
        return _FACE_LANDMARKER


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


SIGNATURE_LENGTH = 478 * 3


def extract_signature(data_url):
    """Return a flat list of normalised face-landmark coordinates."""
    image = decode_image(data_url)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    points = None
    with _MODEL_LOCK:
        if hasattr(mp, "solutions"):
            result = _mesh().process(rgb)
            if result.multi_face_landmarks:
                points = np.array(
                    [[p.x, p.y, p.z] for p in result.multi_face_landmarks[0].landmark],
                    dtype=np.float64,
                )
        else:
            landmarker = _landmarker()
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)
            if result.face_landmarks:
                points = np.array(
                    [[p.x, p.y, p.z] for p in result.face_landmarks[0]],
                    dtype=np.float64,
                )

    if points is None or len(points) == 0:
        raise ValueError("No face detected. Move into the light and look at the camera.")

    # Landmark 1 = nose tip, 33 / 263 = outer eye corners (inter-ocular distance).
    center = points[1]
    scale = float(np.linalg.norm(points[33, :2] - points[263, :2]))
    if scale < 1e-6:
        raise ValueError("Face is too small in the frame.")

    normalised = (points - center) / scale
    signature = [round(float(value), 6) for value in normalised.flatten()]
    if len(signature) != SIGNATURE_LENGTH:
        raise ValueError("Face signature was incomplete. Please try again.")
    return signature


def compare(signature_a, signature_b):
    """Mean absolute difference between two signatures (lower = better)."""
    if not signature_a or not signature_b or len(signature_a) != len(signature_b):
        return float("inf")
    return float(np.mean(np.abs(np.asarray(signature_a) - np.asarray(signature_b))))


def _rank_matches(signature, profiles, exclude_user_id=None):
    matches = []
    for user_id, profile in profiles.items():
        if exclude_user_id is not None and str(user_id) == str(exclude_user_id):
            continue
        stored = profile.get("face_signature")
        if not stored:
            continue
        matches.append((str(user_id), compare(stored, signature)))
    matches.sort(key=lambda item: item[1])
    return matches


def match_face(signature, profiles):
    """Return (user_id, score, second_score) for a clear, confident match.

    No user is returned unless the best score is below ``FACE_MATCH_THRESHOLD``
    and clearly better than the runner-up.
    """
    matches = _rank_matches(signature, profiles)
    if not matches:
        return None, float("inf"), float("inf")

    best_id, best_score = matches[0]
    second_score = matches[1][1] if len(matches) > 1 else float("inf")
    margin = second_score - best_score

    if best_score <= FACE_MATCH_THRESHOLD and margin >= FACE_MATCH_MARGIN:
        return best_id, best_score, second_score
    return None, best_score, second_score


def find_duplicate_face(signature, profiles, exclude_user_id=None):
    """Return the closest conflicting user for a new enrollment, if any."""
    matches = _rank_matches(signature, profiles, exclude_user_id=exclude_user_id)
    if not matches:
        return None, float("inf")
    user_id, score = matches[0]
    if score <= FACE_ENROLL_DUPLICATE_THRESHOLD:
        return user_id, score
    return None, score
