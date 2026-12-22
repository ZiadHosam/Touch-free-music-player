"""Shared user profiles and per-user checkpoints.

The public API is unchanged so websocket_server.py and bluetooth_scanner.py keep
working.  Profiles are now stored in SQLite (see database.py); checkpoints stay
in ``checkpoints/<user_id>.json``.
"""

import copy
import json
import re
import threading
from pathlib import Path

import database

BASE_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = BASE_DIR / "checkpoints"

_LOCK = threading.RLock()

# Legacy seed data, imported into SQLite by database.init_db() on first run.
DEFAULT_PROFILES = {
    "1001": {
        "user_id": "1001",
        "name": "Mohamed",
        "gender": "male",
        "context": "focus",
        "bluetooth_names": ["realme c55"],
        "bluetooth_addresses": [],
        "face_signature": None,
    },
    "1002": {
        "user_id": "1002",
        "name": "Mohsen",
        "gender": "male",
        "context": "workout",
        "bluetooth_names": ["pixel 5"],
        "bluetooth_addresses": [],
        "face_signature": None,
    },
    "1003": {
        "user_id": "1003",
        "name": "Ziad",
        "gender": "male",
        "context": "chill",
        "bluetooth_names": ["poco x3 gt"],
        "bluetooth_addresses": [],
        "face_signature": None,
    },
}

DEFAULT_CHECKPOINT = {
    "service": None,
    "context": "workout",
    "track_index": 0,
    "position": 0,
    "volume": 68,
    "playing": True,
    "sensitivity": 50,
    "hand_tracking": True,
    "sound": True,
    "performance": False,
}

database.init_db()


def _read_json(path, fallback):
    try:
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)
        return data
    except (OSError, json.JSONDecodeError, ValueError):
        return copy.deepcopy(fallback)


def _write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def safe_id(user_id):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(user_id)) or "unknown"


def load_profiles():
    """All profiles keyed by user id, including gender."""
    with _LOCK:
        return database.all_users()


def save_profiles(profiles):
    with _LOCK:
        for profile in profiles.values():
            database.upsert_user(profile)


def get_profile(user_id):
    if not user_id:
        return None
    return database.get_user(user_id)


def get_gender(user_id):
    profile = get_profile(user_id)
    return profile.get("gender", "male") if profile else "male"


def set_gender(user_id, gender):
    with _LOCK:
        return database.set_gender(user_id, gender)


def next_user_id(profiles):
    ids = []
    for key in profiles:
        digits = re.sub(r"\D", "", str(key))
        if digits:
            ids.append(int(digits))
    return str(max(ids) + 1) if ids else "1001"


def find_user_by_bluetooth(advertised_name, address=None):
    name_key = (advertised_name or "").strip().casefold()
    address_key = (address or "").strip().upper()
    for user_id, profile in load_profiles().items():
        names = [str(n).strip().casefold() for n in profile.get("bluetooth_names", [])]
        if name_key and name_key in names:
            return user_id, profile
        addresses = [str(a).strip().upper() for a in profile.get("bluetooth_addresses", [])]
        if address_key and address_key in addresses:
            return user_id, profile
    return None, None


def remember_bluetooth_address(user_id, address, advertised_name=None):
    if not user_id or not address:
        return
    profile = get_profile(user_id)
    if not profile:
        return
    addresses = list(profile.get("bluetooth_addresses", []))
    if address not in addresses:
        profile["bluetooth_addresses"] = (addresses + [address])[-5:]
    if advertised_name:
        names = list(profile.get("bluetooth_names", []))
        if advertised_name not in names:
            profile["bluetooth_names"] = (names + [advertised_name])[-10:]
    save_profiles({str(user_id): profile})


def touch_login(user_id, method):
    if user_id:
        database.set_last_login(user_id, method)


def load_checkpoint(user_id):
    if not user_id:
        return copy.deepcopy(DEFAULT_CHECKPOINT)
    path = CHECKPOINT_DIR / f"{safe_id(user_id)}.json"
    data = _read_json(path, {})
    checkpoint = copy.deepcopy(DEFAULT_CHECKPOINT)
    if isinstance(data, dict):
        for key in DEFAULT_CHECKPOINT:
            if key in data:
                checkpoint[key] = data[key]
        checkpoint["updated_at"] = data.get("updated_at")
    return checkpoint


def save_checkpoint(user_id, checkpoint):
    if not user_id or not isinstance(checkpoint, dict) or not get_profile(user_id):
        return None
    data = copy.deepcopy(DEFAULT_CHECKPOINT)
    for key in DEFAULT_CHECKPOINT:
        if key in checkpoint:
            data[key] = checkpoint[key]
    from datetime import datetime

    data["updated_at"] = datetime.now().astimezone().isoformat()
    path = CHECKPOINT_DIR / f"{safe_id(user_id)}.json"
    _write_json(path, data)
    return path
