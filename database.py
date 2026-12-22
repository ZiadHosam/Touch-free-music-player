"""SQLite storage for user profiles and personal activity history.

The application talks to the backend over WebSocket, so these functions are the
"model layer" used by websocket_server.py and user_profiles.py.  Every history
row is owned by a user_id; callers must pass the authenticated user id.
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_FILE = BASE_DIR / "touchless_users.db"
PROFILES_FILE = BASE_DIR / "user_profiles.json"

VALID_GENDERS = ("male", "female")


def _now():
    return datetime.now().astimezone().isoformat()


def _connect():
    connection = sqlite3.connect(DB_FILE, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def _connection():
    """Commit on success and always close (important on Windows)."""
    connection = _connect()
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def init_db():
    """Create schema, apply additive migrations, and import legacy JSON users."""
    DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    with _connection() as connection:
        connection.execute("PRAGMA journal_mode = WAL")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                gender TEXT NOT NULL DEFAULT 'male',
                context TEXT NOT NULL DEFAULT 'workout',
                bluetooth_names TEXT NOT NULL DEFAULT '[]',
                bluetooth_addresses TEXT NOT NULL DEFAULT '[]',
                face_signature TEXT,
                last_login TEXT,
                last_method TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
                action TEXT NOT NULL,
                label TEXT,
                track TEXT,
                volume INTEGER,
                details TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_history_user_id_id ON history(user_id, id DESC)"
        )

        columns = {row["name"] for row in connection.execute("PRAGMA table_info(users)")}
        migrations = {
            "gender": "TEXT NOT NULL DEFAULT 'male'",
            "context": "TEXT NOT NULL DEFAULT 'workout'",
            "bluetooth_names": "TEXT NOT NULL DEFAULT '[]'",
            "bluetooth_addresses": "TEXT NOT NULL DEFAULT '[]'",
            "face_signature": "TEXT",
            "last_login": "TEXT",
            "last_method": "TEXT",
        }
        for column, definition in migrations.items():
            if column not in columns:
                connection.execute(f"ALTER TABLE users ADD COLUMN {column} {definition}")

        count = connection.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if count == 0 and PROFILES_FILE.exists():
            try:
                legacy = json.loads(PROFILES_FILE.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError, ValueError):
                legacy = {}
            for user_id, profile in legacy.items():
                if not isinstance(profile, dict):
                    continue
                connection.execute(
                    """
                    INSERT OR IGNORE INTO users
                      (user_id, name, gender, context, bluetooth_names,
                       bluetooth_addresses, face_signature, last_login,
                       last_method, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(user_id),
                        profile.get("name", str(user_id)),
                        normalise_gender(profile.get("gender")),
                        profile.get("context", "workout"),
                        json.dumps(profile.get("bluetooth_names", [])),
                        json.dumps(profile.get("bluetooth_addresses", [])),
                        json.dumps(profile["face_signature"])
                        if profile.get("face_signature")
                        else None,
                        profile.get("last_login"),
                        profile.get("last_method"),
                        _now(),
                    ),
                )


def normalise_gender(gender):
    value = str(gender or "").strip().casefold()
    return value if value in VALID_GENDERS else "male"


def _row_to_user(row):
    if row is None:
        return None
    user = dict(row)
    user["face_signature"] = json.loads(user["face_signature"]) if user["face_signature"] else None
    user["bluetooth_names"] = json.loads(user["bluetooth_names"] or "[]")
    user["bluetooth_addresses"] = json.loads(user["bluetooth_addresses"] or "[]")
    return user


def get_user(user_id):
    if not user_id:
        return None
    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM users WHERE user_id = ?", (str(user_id),)
        ).fetchone()
    return _row_to_user(row)


def all_users():
    with _connection() as connection:
        rows = connection.execute("SELECT * FROM users ORDER BY user_id").fetchall()
    return {row["user_id"]: _row_to_user(row) for row in rows}


def upsert_user(profile):
    """Insert or update a full user profile."""
    user_id = str(profile["user_id"])
    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO users
              (user_id, name, gender, context, bluetooth_names,
               bluetooth_addresses, face_signature, last_login, last_method, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
              name = excluded.name,
              gender = excluded.gender,
              context = excluded.context,
              bluetooth_names = excluded.bluetooth_names,
              bluetooth_addresses = excluded.bluetooth_addresses,
              face_signature = excluded.face_signature,
              last_login = excluded.last_login,
              last_method = excluded.last_method
            """,
            (
                user_id,
                profile.get("name", user_id),
                normalise_gender(profile.get("gender")),
                profile.get("context", "workout"),
                json.dumps(profile.get("bluetooth_names", [])),
                json.dumps(profile.get("bluetooth_addresses", [])),
                json.dumps(profile["face_signature"]) if profile.get("face_signature") else None,
                profile.get("last_login"),
                profile.get("last_method"),
                _now(),
            ),
        )
    return get_user(user_id)


def set_gender(user_id, gender):
    value = normalise_gender(gender)
    with _connection() as connection:
        connection.execute(
            "UPDATE users SET gender = ? WHERE user_id = ?", (value, str(user_id))
        )
    return get_user(user_id)


def update_profile(user_id, **changes):
    """Update the safe, visually relevant fields of one existing profile."""
    profile = get_user(user_id)
    if profile is None:
        return None
    for key in ("name", "gender", "context"):
        if key in changes and changes[key] is not None:
            value = str(changes[key]).strip()
            if key == "gender":
                value = normalise_gender(value)
            if value:
                profile[key] = value
    return upsert_user(profile)


def set_last_login(user_id, method):
    with _connection() as connection:
        connection.execute(
            "UPDATE users SET last_login = ?, last_method = ? WHERE user_id = ?",
            (_now(), method, str(user_id)),
        )


def add_history(user_id, action, label=None, track=None, volume=None, details=None):
    """Add one activity row for the given (already authenticated) user."""
    if not get_user(user_id):
        return None
    created_at = _now()
    with _connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO history (user_id, action, label, track, volume, details, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(user_id),
                str(action),
                label,
                track,
                volume,
                json.dumps(details or {}, ensure_ascii=False),
                created_at,
            ),
        )
        history_id = cursor.lastrowid
    return {
        "id": history_id,
        "user_id": str(user_id),
        "action": str(action),
        "label": label,
        "track": track,
        "volume": volume,
        "details": details or {},
        "created_at": created_at,
    }


def _row_to_history(row):
    record = dict(row)
    record["details"] = json.loads(record["details"] or "{}")
    return record


def list_history(user_id, limit=20, offset=0):
    """Return (rows, total) for one user only, newest first."""
    limit = max(1, min(int(limit), 100))
    offset = max(0, int(offset))
    with _connection() as connection:
        total = connection.execute(
            "SELECT COUNT(*) FROM history WHERE user_id = ?", (str(user_id),)
        ).fetchone()[0]
        rows = connection.execute(
            """
            SELECT id, user_id, action, label, track, volume, details, created_at
            FROM history WHERE user_id = ?
            ORDER BY id DESC LIMIT ? OFFSET ?
            """,
            (str(user_id), limit, offset),
        ).fetchall()
    return [_row_to_history(row) for row in rows], total


def get_history(user_id, history_id):
    """Fetch a history row only when it belongs to user_id."""
    with _connection() as connection:
        row = connection.execute(
            """
            SELECT id, user_id, action, label, track, volume, details, created_at
            FROM history WHERE user_id = ? AND id = ?
            """,
            (str(user_id), history_id),
        ).fetchone()
    return _row_to_history(row) if row else None
