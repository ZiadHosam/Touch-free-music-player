"""WebSocket hub for the touch-free media player.

Besides relaying gestures, the server now owns the identity flow:

* ``face_enroll`` / ``face_login`` -> recognition runs in a worker thread
* ``bluetooth_scan``               -> forwarded to bluetooth_scanner.py
* ``checkpoint_save`` / request    -> per-user state in checkpoints/<id>.json
"""

import asyncio
import json

from websockets.asyncio.server import serve

import face_auth
import user_profiles

connected_clients = set()

# Messages that are simply relayed to the other components.
FORWARD_TYPES = {
    "gesture",
    "user",
    "context",
    "landmarks",
    "nohand",
    "bluetooth_scan",
    "auth_failed",
    "scan_started",
    "logout",
    "checkpoint",
}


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


def build_user_message(user_id, profile, method, checkpoint=None):
    return {
        "type": "user",
        "id": str(user_id),
        "name": profile.get("name", str(user_id)),
        "context": profile.get("context"),
        "method": method,
        "checkpoint": checkpoint if checkpoint is not None else user_profiles.load_checkpoint(user_id),
    }


async def announce_login(websocket, user_id, method, include_sender=True, receipt=None):
    """Persist the login and tell every UI which user just came back."""
    profiles = user_profiles.load_profiles()
    profile = profiles.get(str(user_id))
    if profile is None:
        profile = {"user_id": str(user_id), "name": str(user_id), "context": "workout"}

    user_profiles.touch_login(user_id, method)
    message = build_user_message(user_id, profile, method)
    await broadcast(message, sender=websocket, include_sender=include_sender)

    if receipt:
        receipt_message = {
            "type": "login_result",
            "ok": True,
            "id": str(user_id),
            "name": profile.get("name", str(user_id)),
            "method": method,
            "checkpoint": message["checkpoint"],
        }
        receipt_message.update(receipt)
        await send_json(websocket, receipt_message)

    print(f"User logged in: {profile.get('name')} ({user_id}) via {method}")


def enroll_face(name, image, user_id=None):
    """Create or update a profile with a new face signature."""
    signature = face_auth.extract_signature(image)
    profiles = user_profiles.load_profiles()

    key = str(user_id) if user_id and str(user_id) in profiles else None
    if key is None:
        wanted = (name or "").strip().casefold()
        key = next(
            (
                uid
                for uid, profile in profiles.items()
                if (profile.get("name") or "").strip().casefold() == wanted
            ),
            None,
        )

    if key is None:
        key = user_profiles.next_user_id(profiles)
        profiles[key] = {
            "user_id": key,
            "name": (name or f"User {key}").strip(),
            "context": "workout",
        }

    profiles[key]["face_signature"] = signature
    profiles[key]["name"] = (name or profiles[key].get("name") or f"User {key}").strip()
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
                if message_type == "face_enroll":
                    try:
                        user_id, profile = await asyncio.to_thread(
                            enroll_face,
                            data.get("name"),
                            data.get("image"),
                            data.get("user_id"),
                        )
                        await announce_login(
                            websocket,
                            user_id,
                            "face",
                            include_sender=True,
                            receipt={
                                "ok": True,
                                "message": "Face registered. You are logged in.",
                            },
                        )
                        print(profile.get("name"), "enrolled for face login.")
                    except Exception as error:
                        await send_json(
                            websocket,
                            {
                                "type": "auth_failed",
                                "method": "face",
                                "message": str(error),
                            },
                        )

                elif message_type == "face_login":
                    try:
                        user_id, score, second = await asyncio.to_thread(
                            login_with_face, data.get("image")
                        )
                        if user_id:
                            await announce_login(
                                websocket,
                                user_id,
                                "face",
                                include_sender=True,
                                receipt={
                                    "ok": True,
                                    "message": "Face recognized",
                                    "score": round(score, 4),
                                },
                            )
                        else:
                            reason = (
                                "No registered face matched. Register your face first."
                                if second == float("inf")
                                else f"Face did not match (score {score:.3f}). Try again."
                            )
                            await send_json(
                                websocket,
                                {
                                    "type": "auth_failed",
                                    "method": "face",
                                    "message": reason,
                                    "score": score,
                                },
                            )
                    except Exception as error:
                        await send_json(
                            websocket,
                            {
                                "type": "auth_failed",
                                "method": "face",
                                "message": str(error),
                            },
                        )

                elif message_type == "user":
                    # Usually sent by bluetooth_scanner.py: add the saved checkpoint
                    # before passing it on so the UI can restore the session.
                    user_id = str(data.get("id", ""))
                    profiles = user_profiles.load_profiles()
                    profile = profiles.get(user_id)
                    if profile:
                        data["name"] = data.get("name") or profile.get("name")
                        data["context"] = data.get("context") or profile.get("context")
                    method = data.get("method") or "bluetooth"
                    data["method"] = method
                    data["checkpoint"] = user_profiles.load_checkpoint(user_id)
                    if profile:
                        user_profiles.touch_login(user_id, method)
                    await broadcast(data, sender=websocket)

                elif message_type == "checkpoint_save":
                    user_id = str(data.get("user_id") or "")
                    path = user_profiles.save_checkpoint(user_id, data.get("checkpoint"))
                    await send_json(
                        websocket,
                        {"type": "checkpoint_saved", "user_id": user_id, "ok": bool(path)},
                    )

                elif message_type == "checkpoint_request":
                    user_id = str(data.get("user_id") or "")
                    await send_json(
                        websocket,
                        {
                            "type": "checkpoint",
                            "user_id": user_id,
                            "checkpoint": user_profiles.load_checkpoint(user_id),
                        },
                    )

                elif message_type in FORWARD_TYPES:
                    await broadcast(data, sender=websocket)

                else:
                    print("Other message:", data)

            except Exception as error:
                print("Handler error for", message_type, ":", error)

    finally:
        connected_clients.discard(websocket)
        print("Client disconnected!")


async def main():
    async with serve(handle_client, "localhost", 8765):
        print("WebSocket server started!")
        print("Address: ws://localhost:8765")
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
