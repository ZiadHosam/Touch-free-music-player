"""WebSocket hub for the touch-free media player.

Owns identity, authenticated sessions and per-user activity history.

Session rules
-------------
* Face/Bluetooth login is resolved by backend code only.
* A successful login mints a random ``session_token`` bound to the requesting
  WebSocket connection.
* History/checkpoint/profile endpoints derive ``user_id`` from that token.  A
  ``user_id`` supplied by the browser is always ignored.

Protocol updates are documented in ``interface.html``.
"""

import asyncio
import json
import secrets

from websockets.asyncio.server import serve

import database
import face_auth
import user_profiles

connected_clients = set()
scanner_sockets = set()
bluetooth_waiters = set()

# session_token -> {"user_id": str, "websocket": connection}
sessions = {}
# websocket connection -> session_token
socket_sessions = {}

# Messages that are simply relayed to the other components.
FORWARD_TYPES = {
    "gesture",
    "context",
    "landmarks",
    "nohand",
    "auth_failed",
    "scan_started",
}

VALID_ACTIONS = {"play", "next", "prev", "volup", "voldown"}
ACTION_LABELS = {
    "play": "Play / Pause",
    "next": "Next song",
    "prev": "Previous song",
    "volup": "Volume up",
    "voldown": "Volume down",
}
VALID_CONTEXTS = {"focus", "workout", "chill"}


async def send_json(websocket, data):
    try:
        await websocket.send(json.dumps(data))
        return True
    except Exception as error:  # a dead client must not stop the hub
        print("Could not send message:", error)
        return False


async def broadcast(data, sender=None, include_sender=False):
    sent = 0
    for client in list(connected_clients):
        if client is sender and not include_sender:
            continue
        if await send_json(client, data):
            sent += 1
    return sent


def issue_session(websocket, user_id):
    """Bind an authenticated user to this WebSocket and return a new token."""
    previous = socket_sessions.pop(websocket, None)
    if previous:
        sessions.pop(previous, None)
    token = secrets.token_urlsafe(32)
    sessions[token] = {"user_id": str(user_id), "websocket": websocket}
    socket_sessions[websocket] = token
    return token


def clear_session(websocket):
    token = socket_sessions.pop(websocket, None)
    if token:
        sessions.pop(token, None)


def authenticated_user(websocket, data=None):
    """Return the server-derived user id, or None when not authenticated."""
    token = (data or {}).get("session_token") or socket_sessions.get(websocket)
    record = sessions.get(token)
    if not record or record.get("websocket") is not websocket:
        return None
    return record.get("user_id")


def sanitise_details(value):
    if not isinstance(value, dict):
        return {}
    return {
        str(key)[:40]: str(item)[:200]
        for key, item in list(value.items())[:10]
    }


def build_user_message(user_id, profile, method, checkpoint=None, session_token=None):
    return {
        "type": "user",
        "id": str(user_id),
        "name": profile.get("name", str(user_id)),
        "gender": database.normalise_gender(profile.get("gender")),
        "context": profile.get("context", "workout"),
        "method": method,
        "session_token": session_token,
        "checkpoint": checkpoint
        if checkpoint is not None
        else user_profiles.load_checkpoint(user_id),
    }


async def announce_login(websocket, user_id, method, receipt=None):
    """Persist the login, mint a session and send it only to this connection."""
    profile = user_profiles.get_profile(str(user_id))
    if profile is None:
        profile = {"user_id": str(user_id), "name": str(user_id), "context": "workout"}

    user_profiles.touch_login(user_id, method)
    token = issue_session(websocket, user_id)
    message = build_user_message(
        user_id, profile, method, session_token=token
    )
    await send_json(websocket, message)

    result = {
        "type": "login_result",
        "ok": True,
        "id": str(user_id),
        "name": profile.get("name", str(user_id)),
        "gender": database.normalise_gender(profile.get("gender")),
        "method": method,
        "session_token": token,
        "checkpoint": message["checkpoint"],
    }
    if receipt:
        result.update(receipt)
    await send_json(websocket, result)

    print(f"User logged in: {profile.get('name')} ({user_id}) via {method}")


def enroll_face(name, image, user_id=None, gender=None, allow_update_existing=False):
    """Create or update a profile with a face signature.

    Security rules:
    - A new registration creates a NEW unique user_id; it never reuses an
      existing account by name.
    - A face that is already registered to a different account is rejected.
    - An existing account's face can only be replaced when the caller is the
      authenticated owner of that account (allow_update_existing=True).
    """
    signature = face_auth.extract_signature(image)
    profiles = user_profiles.load_profiles()

    key = str(user_id) if user_id and str(user_id) in profiles else None

    if key is None:
        # New registration: block duplicate faces before creating an account.
        duplicate_id, _score = face_auth.find_duplicate_face(signature, profiles)
        if duplicate_id:
            other = profiles.get(duplicate_id, {})
            other_name = other.get("name") or f"User {duplicate_id}"
            raise ValueError(
                "This face is already registered to another account. "
                "Use Face ID sign-in instead. "
                f"(Matched existing profile: {other_name})"
            )

        key = user_profiles.next_user_id(profiles)
        profiles[key] = {
            "user_id": key,
            "name": (str(name).strip()[:80] or f"User {key}"),
            "gender": database.normalise_gender(gender),
            "context": "workout",
            "bluetooth_names": [],
            "bluetooth_addresses": [],
            "face_signature": None,
        }
    else:
        if not allow_update_existing:
            raise PermissionError("You cannot enroll a face for another account.")
        # Re-enrollment for the same authenticated user: reject only if the new
        # face belongs to a different user.
        duplicate_id, _score = face_auth.find_duplicate_face(
            signature, profiles, exclude_user_id=key
        )
        if duplicate_id:
            raise ValueError(
                "This face matches a different registered account. "
                "A face can only belong to one user."
            )

    profiles[key]["face_signature"] = signature
    if name and str(name).strip():
        profiles[key]["name"] = str(name).strip()[:80]
    elif not profiles[key].get("name"):
        profiles[key]["name"] = f"User {key}"
    if gender:
        profiles[key]["gender"] = database.normalise_gender(gender)
    user_profiles.save_profiles(profiles)
    return key, profiles[key]


def login_with_face(image):
    signature = face_auth.extract_signature(image)
    profiles = user_profiles.load_profiles()
    user_id, score, second = face_auth.match_face(signature, profiles)
    return user_id, score, second


async def handle_client(websocket):
    connected_clients.add(websocket)
    print("Client connected!")

    try:
        async for message in websocket:
            try:
                data = json.loads(message)
            except json.JSONDecodeError:
                print("Invalid JSON:", message)
                continue

            message_type = data.get("type")

            try:
                if message_type == "register" and data.get("role") == "bluetooth_scanner":
                    scanner_sockets.add(websocket)
                    print("Bluetooth scanner registered.")
                    continue

                if message_type == "face_enroll":
                    try:
                        authed_user = authenticated_user(websocket, data)
                        # Never trust a client-supplied user_id. A logged-in user may
                        # only re-enroll their own face; a logged-out user creates a
                        # brand new account.
                        user_id, profile = await asyncio.to_thread(
                            enroll_face,
                            data.get("name"),
                            data.get("image"),
                            authed_user,
                            data.get("gender"),
                            bool(authed_user),
                        )
                        await announce_login(
                            websocket,
                            user_id,
                            "face",
                            receipt={"message": "Face registered. You are logged in."},
                        )
                        print(profile.get("name"), "enrolled for face login.")
                    except (ValueError, PermissionError) as error:
                        print("Face enroll rejected:", error)
                        await send_json(
                            websocket,
                            {
                                "type": "auth_failed",
                                "method": "face",
                                "message": str(error),
                            },
                        )
                    except Exception as error:
                        print("Face enroll error:", error)
                        await send_json(
                            websocket,
                            {
                                "type": "auth_failed",
                                "method": "face",
                                "message": "Face registration failed. Please try again.",
                            },
                        )

                elif message_type == "face_login":
                    try:
                        user_id, score, second = await asyncio.to_thread(
                            login_with_face, data.get("image")
                        )
                        if user_id:
                            # Successful match is the ONLY path that creates a session.
                            await announce_login(
                                websocket,
                                user_id,
                                "face",
                                receipt={"message": "Face recognized"},
                            )
                        else:
                            print(
                                "Face login rejected:",
                                f"best={score:.4f}",
                                f"second={second:.4f}",
                            )
                            reason = (
                                "No registered face found. Please register your face first."
                                if second == float("inf")
                                else "Face not recognized. Access denied."
                            )
                            await send_json(
                                websocket,
                                {
                                    "type": "auth_failed",
                                    "method": "face",
                                    "message": reason,
                                },
                            )
                    except ValueError as error:
                        print("Face login rejected:", error)
                        await send_json(
                            websocket,
                            {
                                "type": "auth_failed",
                                "method": "face",
                                "message": str(error),
                            },
                        )
                    except Exception as error:
                        print("Face login error:", error)
                        await send_json(
                            websocket,
                            {
                                "type": "auth_failed",
                                "method": "face",
                                "message": "Face verification failed. Please try again.",
                            },
                        )

                elif message_type == "bluetooth_scan":
                    bluetooth_waiters.add(websocket)
                    await broadcast(data, sender=websocket)

                elif message_type == "user":
                    # Only the Bluetooth scanner process may announce a user.
                    if websocket not in scanner_sockets:
                        await send_json(
                            websocket,
                            {
                                "type": "auth_required",
                                "for": "user",
                                "message": "Only the Bluetooth scanner can announce a user.",
                            },
                        )
                        continue

                    user_id = str(data.get("id") or "")
                    profile = user_profiles.get_profile(user_id)
                    if not profile:
                        await send_json(
                            websocket,
                            {
                                "type": "auth_failed",
                                "method": "bluetooth",
                                "message": "Unknown Bluetooth user.",
                            },
                        )
                        continue

                    method = "bluetooth"
                    user_profiles.touch_login(user_id, method)
                    targets = [
                        client
                        for client in bluetooth_waiters
                        if client in connected_clients
                    ]
                    bluetooth_waiters.clear()
                    for target in targets:
                        token = issue_session(target, user_id)
                        await send_json(
                            target,
                            build_user_message(
                                user_id, profile, method, session_token=token
                            ),
                        )
                        await send_json(
                            target,
                            {
                                "type": "login_result",
                                "ok": True,
                                "id": str(user_id),
                                "name": profile.get("name", user_id),
                                "gender": database.normalise_gender(
                                    profile.get("gender")
                                ),
                                "method": method,
                                "session_token": token,
                            },
                        )
                    print(f"Bluetooth login: {profile.get('name')} ({user_id})")

                elif message_type in ("checkpoint_save", "checkpoint_request"):
                    user_id = authenticated_user(websocket, data)
                    if not user_id:
                        await send_json(
                            websocket,
                            {
                                "type": "auth_required",
                                "for": message_type,
                                "message": "Sign in again to save your session.",
                            },
                        )
                        continue

                    if message_type == "checkpoint_save":
                        path = user_profiles.save_checkpoint(
                            user_id, data.get("checkpoint")
                        )
                        await send_json(
                            websocket,
                            {
                                "type": "checkpoint_saved",
                                "user_id": user_id,
                                "ok": bool(path),
                            },
                        )
                    else:
                        await send_json(
                            websocket,
                            {
                                "type": "checkpoint",
                                "user_id": user_id,
                                "checkpoint": user_profiles.load_checkpoint(user_id),
                            },
                        )

                elif message_type == "history_list":
                    user_id = authenticated_user(websocket, data)
                    if not user_id:
                        await send_json(
                            websocket,
                            {
                                "type": "auth_required",
                                "for": "history_list",
                                "message": "Sign in to view your history.",
                            },
                        )
                        continue
                    try:
                        limit = int(data.get("limit", 20))
                        offset = int(data.get("offset", 0))
                    except (TypeError, ValueError):
                        limit, offset = 20, 0
                    items, total = database.list_history(user_id, limit, offset)
                    await send_json(
                        websocket,
                        {
                            "type": "history_list",
                            "items": items,
                            "total": total,
                            "limit": limit,
                            "offset": offset,
                            "user_id": user_id,
                            "request_id": data.get("request_id"),
                        },
                    )

                elif message_type == "history_detail":
                    user_id = authenticated_user(websocket, data)
                    if not user_id:
                        await send_json(
                            websocket,
                            {
                                "type": "auth_required",
                                "for": "history_detail",
                                "message": "Sign in to view activity details.",
                            },
                        )
                        continue
                    try:
                        history_id = int(data.get("id"))
                    except (TypeError, ValueError):
                        history_id = -1
                    await send_json(
                        websocket,
                        {
                            "type": "history_detail",
                            "id": history_id,
                            "record": database.get_history(user_id, history_id),
                            "request_id": data.get("request_id"),
                        },
                    )

                elif message_type == "history_add":
                    user_id = authenticated_user(websocket, data)
                    if not user_id:
                        await send_json(
                            websocket,
                            {
                                "type": "auth_required",
                                "for": "history_add",
                                "message": "Sign in to save activity.",
                            },
                        )
                        continue
                    action = str(data.get("action") or "")
                    if action not in VALID_ACTIONS:
                        await send_json(
                            websocket,
                            {
                                "type": "history_error",
                                "message": "Unknown activity.",
                                "request_id": data.get("request_id"),
                            },
                        )
                        continue

                    volume = data.get("volume")
                    try:
                        volume = int(volume) if volume is not None else None
                    except (TypeError, ValueError):
                        volume = None
                    if volume is not None:
                        volume = max(0, min(100, volume))

                    record = database.add_history(
                        user_id,
                        action,
                        label=ACTION_LABELS[action],
                        track=str(data.get("track") or "")[:200] or None,
                        volume=volume,
                        details=sanitise_details(data.get("details")),
                    )
                    await send_json(
                        websocket,
                        {
                            "type": "history_added",
                            "record": record,
                            "request_id": data.get("request_id"),
                        },
                    )

                elif message_type == "profile_update":
                    user_id = authenticated_user(websocket, data)
                    if not user_id:
                        await send_json(
                            websocket,
                            {
                                "type": "auth_required",
                                "for": "profile_update",
                                "message": "Sign in to change your appearance.",
                            },
                        )
                        continue
                    changes = {}
                    if "gender" in data:
                        changes["gender"] = database.normalise_gender(data.get("gender"))
                    if "name" in data:
                        changes["name"] = str(data.get("name") or "").strip()[:80]
                    if data.get("context") in VALID_CONTEXTS:
                        changes["context"] = data.get("context")
                    profile = database.update_profile(user_id, **changes)
                    public_profile = {
                        key: value
                        for key, value in (profile or {}).items()
                        if key in ("user_id", "name", "gender", "context")
                    }
                    await send_json(
                        websocket,
                        {
                            "type": "profile_updated",
                            "profile": public_profile,
                            "request_id": data.get("request_id"),
                        },
                    )

                elif message_type == "logout":
                    clear_session(websocket)
                    bluetooth_waiters.discard(websocket)
                    # Reply only to this connection; other signed-in clients keep
                    # their own sessions.
                    await send_json(websocket, {"type": "logout"})

                elif message_type in FORWARD_TYPES:
                    await broadcast(data, sender=websocket)

                else:
                    print("Other message:", data)

            except Exception as error:
                print("Handler error for", message_type, ":", error)

    finally:
        connected_clients.discard(websocket)
        scanner_sockets.discard(websocket)
        bluetooth_waiters.discard(websocket)
        clear_session(websocket)
        print("Client disconnected!")


async def main():
    async with serve(handle_client, "localhost", 8765):
        print("WebSocket server started!")
        print("Address: ws://localhost:8765")
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
