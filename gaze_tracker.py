"""Webcam gaze tracker: MediaPipe iris + head pose, calibrated to the browser window."""
import asyncio, json, time, urllib.request
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
from websockets.asyncio.client import connect

MODEL = Path(__file__).parent / "face_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
EYES = [(33, 133, 468, 159, 145), (362, 263, 473, 386, 374)]  # corners, iris, lids
# Smallest spread per feature, so tiny noise is not blown up during calibration
FLOOR = np.array([.02, .02, .03, .05, .05, 2, 2, 4])


def make_extractor():
    """Returns a function: camera frame -> feature list, or None (no face / blink)."""
    if not MODEL.exists():
        print("Downloading face model...")
        urllib.request.urlretrieve(MODEL_URL, MODEL)
    v = mp.tasks.vision
    landmarker = v.FaceLandmarker.create_from_options(v.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        output_facial_transformation_matrixes=True))

    def extract(frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.face_landmarks:
            return None
        p = np.array([(m.x * w, m.y * h) for m in res.face_landmarks[0]])
        eyes = []
        for a, b, iris, top, bottom in EYES:
            axis = p[b] - p[a]
            width = np.linalg.norm(axis)
            off = p[iris] - (p[a] + p[b]) / 2
            eyes.append((off @ axis / width**2,
                         off @ np.array([-axis[1], axis[0]]) / width**2,
                         np.linalg.norm(p[top] - p[bottom]) / width))
        u, down, lid = np.mean(eyes, axis=0)
        if lid < 0.12:  # blink
            return None
        m = np.array(res.facial_transformation_matrixes[0])
        return [u, down, lid, m[0, 2], m[1, 2], m[0, 3], m[1, 3], m[2, 3]]

    return extract


def clean(frames, keep=0.7):
    """Drops the frames furthest from the typical one (glances away, half blinks)."""
    F = np.array(frames)
    dist = (np.abs(F - np.median(F, axis=0)) / FLOOR).sum(1)
    return list(F[np.argsort(dist)[:int(len(F) * keep)]])


def fit(samples, targets, ridge=0.5):
    """Ridge regression from features to screen position (0-1)."""
    X, Y = np.array(samples), np.array(targets)
    mean, std = X.mean(0), np.maximum(X.std(0), FLOOR)

    def expand(F):
        Z = (F - mean) / std
        u, d = Z[..., :1], Z[..., 1:2]  # curved terms for the two iris features
        return np.concatenate([Z, u * u, d * d, u * d], axis=-1)

    Z = expand(X)
    zm = Z.mean(0)
    Z = Z - zm
    W = np.linalg.solve(Z.T @ Z + ridge * np.eye(Z.shape[1]), Z.T @ (Y - Y.mean(0)))
    return lambda f: (expand(np.array(f)) - zm) @ W + Y.mean(0)


async def run(ws, extract):
    s = {"cam": None, "target": None, "left": 0, "X": [], "Y": [], "buf": [], "recent": [], "model": None, "smooth": None}

    async def send(**msg):
        await ws.send(json.dumps(msg))

    def release():
        if s["cam"]:
            s["cam"].release()
        s.update(cam=None, target=None, X=[], Y=[], buf=[], recent=[], model=None, smooth=None)

    async def commands():
        async for text in ws:
            m = json.loads(text)
            if m.get("type") != "gaze_cmd":
                continue
            if m["cmd"] == "start":
                release()
                s["cam"] = cv2.VideoCapture(0)
                if s["cam"].isOpened():
                    await send(type="gaze_status", status="ready")
                else:
                    release()
                    await send(type="gaze_status", status="no_camera")
            elif m["cmd"] == "sample":
                # Wait a moment so the eyes have settled on the dot
                s.update(target=(m["x"], m["y"]), buf=[], after=time.time() + 0.6)
            elif m["cmd"] == "fit" and s["X"]:
                s["model"] = fit(s["X"], s["Y"])
            elif m["cmd"] == "stop":
                release()

    listener = asyncio.create_task(commands())
    try:
        while not listener.done():
            cam = s["cam"]
            if not cam:
                await asyncio.sleep(0.1)
                continue
            ok, frame = await asyncio.to_thread(cam.read)
            f = extract(frame) if ok else None
            await asyncio.sleep(0.01)
            if f is None or cam is not s["cam"]:
                continue
            if s["target"] and time.time() > s["after"]:
                s["buf"].append(f)
                left = 40 - len(s["buf"])
                if left and left % 10 == 0:  # drives the countdown on the dot
                    await send(type="gaze_status", status="progress", count=left // 10)
                if not left:
                    good = clean(s["buf"])
                    s["X"] += good
                    s["Y"] += [s["target"]] * len(good)
                    s["target"] = None
                    await send(type="gaze_status", status="sampled")
            elif s["model"]:
                # The median of the last few points ignores single-frame jumps
                s["recent"] = (s["recent"] + [np.clip(s["model"](f), 0, 1)])[-7:]
                xy = np.median(s["recent"], axis=0)
                s["smooth"] = xy if s["smooth"] is None else 0.75 * s["smooth"] + 0.25 * xy
                await send(type="gaze", x=float(s["smooth"][0]), y=float(s["smooth"][1]))
        listener.result()
    finally:
        listener.cancel()
        release()


async def main():
    extract = make_extractor()
    async for ws in connect("ws://localhost:8765"):  # reconnects automatically
        try:
            print("Gaze tracker ready")
            await run(ws, extract)
        except Exception as error:
            print("Gaze tracker:", error)
            await asyncio.sleep(1)


if __name__ == "__main__":
    asyncio.run(main())
