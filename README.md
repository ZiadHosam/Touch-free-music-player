# Touch-free-music-player

Touchless media controller: camera hand gestures (MediaPipe + DollarPy) are sent
over WebSocket to a small web interface.

## Login + per-user checkpoint

The interface now has a **Sign in** screen with three options:

| Option | How it works |
| --- | --- |
| **Face ID** | The browser captures one frame; the WebSocket server matches a facial-landmark signature against `user_profiles.json`. |
| **Bluetooth** | `bluetooth_scanner.py` detects a registered phone by advertised name (or a remembered MAC) and identifies the nearest user. |
| **Skip** | Demo mode, no user profile. |

On login the server sends the user's saved checkpoint with the `user` message,
and the interface restores service, context, track, position, volume, playback
state, gesture settings and history. Every gesture / volume / context change is
saved back to `checkpoints/<user_id>.json` (debounced in the browser, written by
the WebSocket server).

### Files

- `user_profiles.py` — profile + checkpoint storage helpers (shared by all components).
- `user_profiles.json` — created on first run; seeded with the old hard-coded Bluetooth users (Mohamed, Mohsen, Ziad). Add `bluetooth_names` / `bluetooth_addresses` here for your own phone.
- `face_auth.py` — FaceMesh landmark signature extraction and matching. Only numbers are stored, never the photo.
- `checkpoints/<user_id>.json` — one checkpoint file per user.
- `websocket_server.py` — relay plus `face_enroll`, `face_login`, `checkpoint_save`, `checkpoint_request`.
- `bluetooth_scanner.py` — scans on startup and whenever the UI sends `bluetooth_scan`.

### First-time Face ID setup

1. Open the interface and go to **Sign in → Register my face**.
2. Enter a name, look at the camera, press **Capture**.
3. A new profile is created (or an existing profile with the same name is updated) and you are logged in immediately.
4. Use **Continue with Face ID** afterwards. If the score is too strict/loose, change `FACE_MATCH_THRESHOLD` in `face_auth.py` (default `0.12`, lower = stricter).

### Bluetooth setup

Add your phone's advertised name under a profile in `user_profiles.json`, e.g.:

```json
"1004": {
  "user_id": "1004",
  "name": "Alex",
  "context": "focus",
  "bluetooth_names": ["alex's phone"],
  "bluetooth_addresses": [],
  "face_signature": null
}
```

Then press **Continue with Bluetooth** in the interface (or wait for the
automatic scan on startup). The strongest registered signal wins. Because
phones randomise BLE MAC addresses, the scanner also remembers the last seen
address as a fallback.

## Run

```bash
python main.py
```

This starts the WebSocket server (`localhost:8765`), opens `interface.html`,
then starts the Bluetooth login service and gesture recognition.

## Dependencies

`opencv-python`, `mediapipe`, `dollarpy`, `websockets`, `bleak`, `numpy`.

MediaPipe 0.10.x needs `protobuf>=4.25.3,<5`. If you see
`FieldDescriptor has no attribute 'label'` or `MessageFactory.GetPrototype`,
pin it with:

```bash
pip install "protobuf==4.25.8"
```
