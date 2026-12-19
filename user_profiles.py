"""Shared user profiles and per-user checkpoints.

Every user has one profile in ``user_profiles.json`` and one checkpoint file in
``checkpoints/<user_id>.json``.  The WebSocket server, the Bluetooth scanner and
the face-login code all import this module so they agree on the same schema.
"""

import copy
import json
import re
import threading
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
PROFILES_FILE = BASE_DIR / "user_profiles.json"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"

_LOCK = threading.RLock()

# Seed the store with the users that used to be hard-coded in bluetooth_scanner.py.
# Keeping them means existing installs keep working after the upgrade.
DEFAULT_PROFILES = {
    "1001": {
        "user_id": "1001",
        "name": "Mohamed",
        "context": "focus",
        "bluetooth_names": ["realme c55"],
        "bluetooth_addresses": [],
        "face_signature": None,
    },
    "1002": {
        "user_id": "1002",
        "name": "Mohsen",
        "context": "workout",
        "bluetooth_names": ["pixel 5"],
        "bluetooth_addresses": [],
        "face_signature": None,
    },
    "1003": {
        "user_id": "1003",
        "name": "Ziad",
        "context": "chill",
        "bluetooth_names": ["poco x3 gt"],
        "bluetooth_addresses": [],
        "face_signature": None,
    },
}

# A checkpoint is the minimal playback state that should come back after login.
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
    "history": [],
}


def _now():
    return datetime.now().astimezone().isoformat()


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
    """Turn a user id into a safe file name component."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(user_id)) or "unknown"


def load_profiles():
    """Load profiles, creating the file with the seeded users on first run."""
    with _LOCK:
        profiles = _read_json(PROFILES_FILE, {})
        if not isinstance(profiles, dict) or not profiles:
            profiles = copy.deepcopy(DEFAULT_PROFILES)
            _write_json(PROFILES_FILE, profiles)
        # Make sure older profile files gain the new fields.
        for user_id, profile in profiles.items():
            profile.setdefault("user_id", user_id)
            profile.setdefault("name", str(user_id))
            profile.setdefault("context", "workout")
            profile.setdefault("bluetooth_names", [])
            profile.setdefault("bluetooth_addresses", [])
            profile.setdefault("face_signature", None)
        return profiles


def save_profiles(profiles):
    with _LOCK:
        _write_json(PROFILES_FILE, profiles)


def get_profile(user_id):
    if not user_id:
        return None
    return load_profiles().get(str(user_id))


def next_user_id(profiles):
    ids = []
    for key in profiles:
        digits = re.sub(r"\D", "", str(key))
        if digits:
            ids.append(int(digits))
    return str(max(ids) + 1001 - 1000) if ids else "1001"


def find_user_by_bluetooth(advertised_name, address=None):
    """Match a detected BLE device to a profile by advertised name or MAC."""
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
    """BLE privacy changes MACs, so store the most recent one for fallback login."""
    if not user_id or not address:
        return
    profiles = load_profiles()
    profile = profiles.get(str(user_id))
    if not profile:
        return
    addresses = list(profile.get("bluetooth_addresses", []))
    if address not in addresses:
        addresses.append(address)
        profile["bluetooth_addresses"] = addresses[-5:]
    if advertised_name:
        names = list(profile.get("bluetooth_names", []))
        name_key = advertised_name.strip()
        if name_key and name_key not in names:
            names.append(name_key)
            profile["bluetooth_names"] = names[-10:]
    save_profiles(profiles)


def touch_login(user_id, method):
    profiles = load_profiles()
    profile = profiles.get(str(user_id))
    if not profile:
        return
    profile["last_login"] = _now()
    profile["last_method"] = method
    save_profiles(profiles)


def load_checkpoint(user_id):
    """Return the saved checkpoint, merged over defaults so old files stay valid."""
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
    if not user_id:
        return None
    if not isinstance(checkpoint, dict):
        return None
    data = copy.deepcopy(DEFAULT_CHECKPOINT)
    for key in DEFAULT_CHECKPOINT:
        if key in checkpoint:
            data[key] = checkpoint[key]
    data["updated_at"] = _now()
    path = CHECKPOINT_DIR / f"{safe_id(user_id)}.json"
    _write_json(path, data)
    return path
