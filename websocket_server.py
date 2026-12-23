import asyncio
import json
import os
from pathlib import Path
from websockets.asyncio.server import serve
import extras

connected_clients = set()
BASE_DIR = Path(__file__).resolve().parent
PLAYLISTS_FILE = BASE_DIR / "user_playlists.json"

DEFAULT_USERS = {
    "1001": {"name": "Mohamed", "context": "focus", "songs": [["Weightless", "Marconi Union", "🌙", "#1f3a5f"], ["Experience", "Ludovico Einaudi", "🎹", "#3b2f5e"]]},
    "1002": {"name": "Mohsen", "context": "workout", "songs": [["Blinding Lights", "The Weeknd", "🔥", "#8a1c1c"], ["Stronger", "Kanye West", "⚡", "#7a5a10"]]},
    "1003": {"name": "Ziad", "context": "chill", "songs": [["Sunset Lover", "Petit Biscuit", "🌅", "#a0522d"], ["Instant Crush", "Daft Punk", "🎧", "#24506b"]]},
    "1004": {"name": "Omar", "context": "study", "songs": [["A Moment Apart", "ODESZA", "🌄", "#315b72"], ["Sun Models", "ODESZA", "☀️", "#8a6b35"]]},
    "1005": {"name": "Moaz", "context": "sleepy", "songs": [["Believer", "Imagine Dragons", "⚡", "#75412d"], ["The Nights", "Avicii", "🌟", "#315b82"]]},
    "1006": {"name": "Moamen", "context": "family", "songs": [["Perfect", "Ed Sheeran", "🎸", "#75465b"], ["Yellow", "Coldplay", "💛", "#8a7830"]]},
}


def load_store():
    if not PLAYLISTS_FILE.exists():
        return {"users": DEFAULT_USERS.copy()}
    try:
        data = json.loads(PLAYLISTS_FILE.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("users"), dict):
            raise ValueError("Expected an object containing a 'users' object")
        # Add any newly registered users without overwriting existing playlists.
        for user_id, profile in DEFAULT_USERS.items():
            data["users"].setdefault(user_id, profile)
        return data
    except (json.JSONDecodeError, ValueError) as error:
        print(f"Could not read {PLAYLISTS_FILE}: {error}. Starting from defaults.")
        return {"users": DEFAULT_USERS.copy()}


def save_store(data):
    temp_path = PLAYLISTS_FILE.with_suffix(".json.tmp")
    temp_path.write_text(json.dumps(data, indent=4, ensure_ascii=False), encoding="utf-8")
    os.replace(temp_path, PLAYLISTS_FILE)


store = load_store()
save_store(store)


def clean_songs(songs):
    if not isinstance(songs, list) or len(songs) > 500:
        raise ValueError("songs must be a list with at most 500 entries")
    cleaned = []
    for song in songs:
        if not isinstance(song, list) or len(song) != 4:
            raise ValueError("each song must contain title, artist, emoji, and color")
        title, artist, emoji, color = song
        if not all(isinstance(value, str) for value in song):
            raise ValueError("song fields must be strings")
        if not title.strip() or not artist.strip() or len(title) > 100 or len(artist) > 100 or len(emoji) > 8 or len(color) > 20:
            raise ValueError("song fields are empty or too long")
        cleaned.append([title.strip(), artist.strip(), emoji, color])
    return cleaned


async def send_all(data):
    for client in list(connected_clients):
        try:
            await client.send(json.dumps(data))
        except Exception:
            pass


async def handle_client(websocket):
    connected_clients.add(websocket)
    print("Client connected!")
    try:
        async for message in websocket:
            try:
                data = json.loads(message)
                message_type = data.get("type")

                if message_type in extras.TYPES:
                    await extras.handle(data, websocket, send_all, store["users"], lambda: save_store(store))

                elif message_type in ["gaze", "gaze_cmd", "gaze_status", "emotion"]:
                    for client in list(connected_clients):  # too frequent to log
                        if client != websocket:
                            try:
                                await client.send(message)
                            except Exception:
                                pass

                elif message_type == "playlist_get":
                    user_id = str(data.get("id", ""))
                    profile = store["users"].get(user_id)
                    if profile is None:
                        await websocket.send(json.dumps({"type": "playlist_error", "id": user_id, "message": "Unknown user ID"}))
                    else:
                        await websocket.send(json.dumps({"type": "playlist_data", "id": user_id, "songs": profile.get("songs", [])}))

                elif message_type == "playlist_save":
                    user_id = str(data.get("id", ""))
                    if user_id not in store["users"]:
                        await websocket.send(json.dumps({"type": "playlist_error", "id": user_id, "message": "Unknown user ID"}))
                        continue
                    try:
                        songs = clean_songs(data.get("songs"))
                        store["users"][user_id]["songs"] = songs
                        save_store(store)
                        await websocket.send(json.dumps({"type": "playlist_saved", "id": user_id}))
                        print(f"Saved playlist for {store['users'][user_id]['name']} (ID {user_id})")
                    except ValueError as error:
                        await websocket.send(json.dumps({"type": "playlist_error", "id": user_id, "message": str(error)}))

                elif message_type in ["gesture", "user", "glasses_move", "glasses_status", "nav", "glasses_click"]:
                    print("\nMessage received:")
                    print(json.dumps(data, indent=4, ensure_ascii=False))
                    sent_count = 0
                    for client in list(connected_clients):
                        if client != websocket:
                            try:
                                await client.send(json.dumps(data))
                                sent_count += 1
                            except Exception as error:
                                print("Could not forward message:", error)
                    print("Forwarded to", sent_count, "client(s)")
                else:
                    print("Other message:", data)
            except json.JSONDecodeError:
                print("Invalid JSON:", message)
    finally:
        connected_clients.discard(websocket)
        print("Client disconnected!")


async def main():
    print(f"Playlist storage: {PLAYLISTS_FILE}")
    # Only the local page ("null" = opened from a file) and the Python scripts may connect.
    async with serve(handle_client, "localhost", 8765, origins=[None, "null"]):
        print("WebSocket server started!")
        print("Address: ws://localhost:8765")
        try:
            await extras.watch(send_all)
        finally:
            extras.stop()


if __name__ == "__main__":
    asyncio.run(main())
