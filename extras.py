"""Dev panel backend: starts/stops camera modules, Face ID, per-user gesture history."""
import asyncio, json, subprocess, sys, time
from pathlib import Path

BASE = Path(__file__).resolve().parent
MODULES = {  # fixed list: the page can never run anything else
    "yolo": ["glasses_control.py"],
    "skeleton": ["2.2.gesture_recognition.py"],
    "objects": ["2.4.gesture_recognition_yolo.py"],
    "emotion": ["emotion_feedback.py", "--ws", "ws://localhost:8765"],
}
TYPES = {"module", "face_enroll", "face_login", "history_get", "history_add", "users_get"}
running = None  # (name, process); only one, because they share the webcam
lock = asyncio.Lock()


def read(name):
    try:
        return json.loads((BASE / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write(name, data):
    (BASE / name).write_text(json.dumps(data), encoding="utf-8")


def stop():
    global running
    if running:
        running[1].terminate()
        try:
            running[1].wait(timeout=5)
        except subprocess.TimeoutExpired:
            running[1].kill()
        running = None


def face(data, users, save_users):
    import face_auth  # imported here so the server starts even without mediapipe
    signature = face_auth.extract_signature(data.get("image"))
    profiles = read("face_profiles.json")
    if data["type"] == "face_login":
        user_id = face_auth.match_face(signature, profiles)[0]
        if not user_id or user_id not in users:
            raise ValueError("Face not recognized. Register it first.")
    else:
        name = str(data.get("name") or "").strip()[:40] or "New user"
        user_id = next((i for i, u in users.items() if u["name"].casefold() == name.casefold()), None)
        old = profiles.get(user_id)
        if old and face_auth.compare(old["face_signature"], signature) > face_auth.FACE_MATCH_THRESHOLD:
            raise ValueError("That name is registered with a different face.")
        user_id = user_id or str(max([int(i) for i in users if i.isdigit()], default=1000) + 1)
        if face_auth.find_duplicate_face(signature, profiles, user_id)[0]:
            raise ValueError("This face is already registered to another user.")
        users.setdefault(user_id, {"name": name, "context": "workout", "songs": []})
        save_users()
        profiles[user_id] = {"face_signature": signature, }
        write("face_profiles.json", profiles)
    return {"id": user_id, "name": users[user_id]["name"]}


async def watch(send_all):
    """Tells the page when a module closes by itself (q pressed or crashed)."""
    global running
    while True:
        await asyncio.sleep(1)
        if running and running[1].poll() is not None:
            name, code, running = running[0], running[1].returncode, None
            await send_all({"type": "module_status", "running": None,
                            "error": f"{name} exited with code {code}, see terminal" if code else None})


async def handle(data, ws, send_all, users, save_users):
    global running
    kind = data["type"]
    if kind == "users_get":
        await ws.send(json.dumps({"type": "users", "users": [
            [i, u["name"], u.get("context", "workout")] for i, u in users.items()]}))
    elif kind == "module":
        async with lock:
            name = data.get("name")
            if name or data.get("action") == "stop":
                await asyncio.to_thread(stop)
            if data.get("action") == "start" and name in MODULES:
                script, *args = MODULES[name]
                running = (name, subprocess.Popen([sys.executable, str(BASE / script), *args], cwd=BASE))
            await send_all({"type": "module_status", "running": running and running[0]})
    elif kind.startswith("face_"):
        try:
            user = await asyncio.to_thread(face, data, users, save_users)
            reply = {"ok": True, "enrolled": kind == "face_enroll", **user}
        except Exception as error:
            reply = {"ok": False, "message": str(error)}
        await ws.send(json.dumps({"type": "face_result", **reply}))
    else:
        history = read("gesture_history.json")
        user_id = str(data.get("id", ""))
        items = history.get(user_id, [])
        if kind == "history_add" and user_id:
            items = [[str(data.get("gesture")), int(time.time() * 1000)], *items][:50]
            history[user_id] = items
            write("gesture_history.json", history)
        else:
            await ws.send(json.dumps({"type": "history_data", "id": user_id, "items": items}))
