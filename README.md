# Touch-free-music-player

Touchless media controller: camera hand gestures (MediaPipe + DollarPy) are sent
over WebSocket to a small web interface.

## Identity, themes and history

### Sign-in

The **Sign in** screen still supports the same three options:

| Option | How it works |
| --- | --- |
| **Face ID** | The browser captures one frame; the WebSocket server matches a facial-landmark signature against stored profiles. |
| **Bluetooth** | `bluetooth_scanner.py` detects a registered phone by advertised name (or remembered MAC) and identifies the nearest user. |
| **Skip** | Demo mode with playback controls, but no personal history is saved. |

A successful login mints a random, connection-bound `session_token` on the
server. Every history, checkpoint and profile request derives `user_id` from
that token; any `user_id` sent by the browser is ignored.

### Gender-based UI themes

Each user profile has a `gender` field (`male` or `female`). The authenticated
profile theme is applied automatically at login — there is no manual theme
choice on every start. The UI keeps a reusable `THEMES` configuration:

- **Midnight** (male profile) — high-contrast, focused blue/green palette.
- **Aurora** (female profile) — deeper violet/pink palette with softer contours.

Both themes expose exactly the same controls and features; gender changes
visuals only. The choice is stored in SQLite and also cached in `localStorage`
for the pre-login screen. It can be changed later under
**Settings → Account & Appearance**.

### Personal activity history

History is real server-side data in `touchless_users.db`, never hardcoded in
the interface. Every activity row includes the authenticated `user_id`,
action, generated label, track, volume, extra details and a timestamp.

The **History** screen:

- lists only the signed-in user's activities, newest first;
- loads 20 rows at a time with **Load more** pagination;
- opens a detail view for an individual activity;
- shows a clear empty state before any activity exists;
- asks the user to sign in when no session is present.

Every recognized gesture / volume / context change saves a `history_add`
message with the session token. The server writes the row under the token's
user. `history_detail` and `history_list` are scoped to that same user, so
User A cannot read or fetch User B's activities.

Saved checkpoints still restore service, context, track, position, volume,
playback state and gesture settings, but history is no longer duplicated inside
checkpoint files.

### Storage files

- `database.py` — SQLite model layer: `users` (including `gender`) and `history`.
- `touchless_users.db` — created automatically; imported from `user_profiles.json` on first run.
- `user_profiles.py` — shared profile/checkpoint helpers used by all components.
- `user_profiles.json` — legacy/seed identity file; existing entries now include `gender`.
- `checkpoints/<user_id>.json` — one playback checkpoint file per user.
- `websocket_server.py` — WebSocket router, sessions, authenticated history/profile endpoints.
- `bluetooth_scanner.py` — BLE login service; registers as `bluetooth_scanner` with the hub.
- `interface.html` — single-file UI with the reusable theme system and history screens.

### WebSocket messages

Backend → UI:

```text
user {id,name,gender,method,context,session_token,checkpoint}
login_result {ok,id,name,gender,method,session_token,...}
history_list {items,total,limit,offset,request_id}
history_added {record,request_id}
history_detail {id,record,request_id}
profile_updated {profile,request_id}
checkpoint | checkpoint_saved | logout | auth_required | auth_failed
gesture | landmarks | nohand | context | scan_started
```

UI → backend:

```text
face_enroll {name,gender,image} | face_login {image} | bluetooth_scan
history_list {session_token,limit,offset,request_id}
history_add {session_token,action,track,volume,details,request_id}
history_detail {session_token,id,request_id}
profile_update {session_token,gender,request_id}
checkpoint_save {session_token,checkpoint} | logout {session_token}
action | context | settings
```

### First-time Face ID setup

1. Open the interface and go to **Sign in → Register my face**.
2. Enter a name and choose the profile theme (male / female).
3. Look at the camera and press **Capture**.
4. A new profile is created (or an existing profile with the same name is updated) and you are logged in immediately.
5. Use **Continue with Face ID** afterwards. If matching is too strict/loose, change `FACE_MATCH_THRESHOLD` in `face_auth.py` (default `0.12`, lower = stricter).

### Bluetooth setup

Add a phone's advertised name under a profile in `user_profiles.json`, or set it
from a registered Face ID profile, then press **Continue with Bluetooth**. The
strongest registered signal wins. Because phones randomise BLE MAC addresses,
the scanner also remembers the last seen address as a fallback.

## Run

```bash
python main.py
```

This starts the WebSocket server (`localhost:8765`), opens `interface.html`,
then starts the Bluetooth login service and gesture recognition.

For camera access in browsers that restrict `file://`, serve the folder instead:

```bash
python -m http.server 8000
# open http://localhost:8000/interface.html
```

## Tests

```bash
python -m unittest test_gender_history -v
```

The suite covers authentication requirements, connection-bound tokens, User A /
User B history isolation, activity ownership, detail authorization, Bluetooth
session issuance, gender persistence after re-initialization, and the reusable
theme configuration.

## Dependencies

`opencv-python`, `mediapipe`, `dollarpy`, `websockets`, `bleak`, `numpy`.

MediaPipe 0.10.x needs `protobuf>=4.25.3,<5`. If you see
`FieldDescriptor has no attribute 'label'` or `MessageFactory.GetPrototype`,
pin it with:

```bash
pip install "protobuf==4.25.8"
```
