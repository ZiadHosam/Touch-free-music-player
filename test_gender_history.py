"""Focused tests for authenticated sessions, themes and per-user history.

Run with:  python -m unittest test_gender_history -v
"""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import database
import user_profiles
import websocket_server


class FakeWebSocket:
    """Minimal websockets connection double used by handle_client."""

    def __init__(self, messages=None, auto_close=True):
        self.inbox = asyncio.Queue()
        for message in messages or []:
            self.inbox.put_nowait(json.dumps(message))
        if auto_close:
            self.inbox.put_nowait(None)
        self.sent = []

    async def send(self, text):
        self.sent.append(json.loads(text))

    def __aiter__(self):
        return self

    async def __anext__(self):
        message = await self.inbox.get()
        if message is None:
            raise StopAsyncIteration
        return message

    def of_type(self, message_type):
        return [item for item in self.sent if item.get("type") == message_type]


class GenderHistoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

        self.db_patch = mock.patch.object(database, "DB_FILE", self.root / "test.db")
        self.profiles_patch = mock.patch.object(
            database, "PROFILES_FILE", self.root / "missing_profiles.json"
        )
        self.checkpoints_patch = mock.patch.object(
            user_profiles, "CHECKPOINT_DIR", self.root / "checkpoints"
        )
        self.db_patch.start()
        self.profiles_patch.start()
        self.checkpoints_patch.start()

        database.init_db()
        database.upsert_user(
            {"user_id": "A", "name": "Alex", "gender": "male", "context": "focus"}
        )
        database.upsert_user(
            {"user_id": "B", "name": "Blair", "gender": "female", "context": "chill"}
        )

        websocket_server.connected_clients.clear()
        websocket_server.scanner_sockets.clear()
        websocket_server.bluetooth_waiters.clear()
        websocket_server.sessions.clear()
        websocket_server.socket_sessions.clear()

        self.login_patch = mock.patch.object(
            websocket_server,
            "login_with_face",
            side_effect=lambda image: (image, 0.01, 1.0),
        )
        self.login_patch.start()

    def tearDown(self):
        self.login_patch.stop()
        self.checkpoints_patch.stop()
        self.profiles_patch.stop()
        self.db_patch.stop()
        self.tmp.cleanup()
        websocket_server.connected_clients.clear()
        websocket_server.scanner_sockets.clear()
        websocket_server.bluetooth_waiters.clear()
        websocket_server.sessions.clear()
        websocket_server.socket_sessions.clear()

    async def run_client(self, socket):
        await websocket_server.handle_client(socket)

    async def test_auth_required_without_login(self):
        socket = FakeWebSocket([{"type": "history_list", "limit": 20, "offset": 0}])
        await self.run_client(socket)
        errors = socket.of_type("auth_required")
        self.assertEqual(len(errors), 1)
        self.assertEqual(errors[0]["for"], "history_list")
        self.assertEqual(socket.of_type("history_list"), [])

    async def test_history_is_owned_by_server_derived_user(self):
        alice = FakeWebSocket(
            [
                {"type": "face_login", "image": "A"},
                {
                    "type": "history_add",
                    "action": "play",
                    "user_id": "B",  # must be ignored
                    "track": "Weightless",
                    "volume": 71,
                    "details": {"Gesture": "Circle"},
                },
                {
                    "type": "checkpoint_save",
                    "user_id": "B",  # must be ignored
                    "checkpoint": {"context": "focus", "volume": 71},
                },
                {
                    "type": "history_list",
                    "user_id": "B",  # must be ignored
                    "limit": 20,
                    "offset": 0,
                },
                {"type": "logout"},
            ]
        )
        await self.run_client(alice)

        login = alice.of_type("login_result")[0]
        self.assertEqual(login["id"], "A")
        self.assertEqual(login["gender"], "male")
        self.assertTrue(login["session_token"])

        listed = alice.of_type("history_list")[0]
        self.assertEqual(listed["user_id"], "A")
        self.assertEqual(listed["total"], 1)
        self.assertEqual(listed["items"][0]["action"], "play")
        self.assertEqual(listed["items"][0]["volume"], 71)

        self.assertEqual(len(database.list_history("B", 20, 0)[0]), 0)
        self.assertTrue((self.root / "checkpoints" / "A.json").exists())
        self.assertFalse((self.root / "checkpoints" / "B.json").exists())

        bob = FakeWebSocket(
            [
                {"type": "face_login", "image": "B"},
                {"type": "history_add", "action": "next", "track": "Instant Crush"},
                {
                    "type": "history_list",
                    "user_id": "A",  # must be ignored
                    "limit": 20,
                    "offset": 0,
                },
            ]
        )
        await self.run_client(bob)

        bob_login = bob.of_type("login_result")[0]
        self.assertEqual(bob_login["gender"], "female")
        self.assertNotEqual(bob_login["session_token"], login["session_token"])
        bob_listed = bob.of_type("history_list")[0]
        self.assertEqual(bob_listed["user_id"], "B")
        self.assertEqual(bob_listed["total"], 1)
        self.assertEqual(bob_listed["items"][0]["action"], "next")

    async def test_history_detail_is_authorized_and_scoped(self):
        owner = FakeWebSocket(
            [
                {"type": "face_login", "image": "A"},
                {"type": "history_add", "action": "volup"},
            ]
        )
        await self.run_client(owner)
        owner_id = owner.of_type("history_added")[0]["record"]["id"]

        other = FakeWebSocket(
            [
                {"type": "face_login", "image": "B"},
                {
                    "type": "history_detail",
                    "id": owner_id,
                    "session_token": owner.of_type("login_result")[0]["session_token"],
                },
                {"type": "history_detail", "id": owner_id},
            ]
        )
        await self.run_client(other)

        details = other.of_type("history_detail")
        self.assertEqual(len(details), 1)
        self.assertIsNone(details[0]["record"])  # B does not own A's activity
        self.assertEqual(len(other.of_type("auth_required")), 1)  # stolen token blocked

    async def test_gender_update_persists_after_reinit(self):
        socket = FakeWebSocket(
            [
                {"type": "face_login", "image": "B"},
                {"type": "profile_update", "gender": "male"},
            ]
        )
        await self.run_client(socket)

        updated = socket.of_type("profile_updated")[0]
        self.assertEqual(updated["profile"]["gender"], "male")
        self.assertEqual(database.get_user("B")["gender"], "male")

        database.init_db()  # simulates a fresh app start
        self.assertEqual(database.get_user("B")["gender"], "male")

    async def test_bluetooth_login_issues_session_to_waiting_ui(self):
        ui = FakeWebSocket([{"type": "bluetooth_scan"}], auto_close=False)
        scanner = FakeWebSocket(
            [
                {"type": "register", "role": "bluetooth_scanner"},
                {"type": "user", "id": "B", "name": "Blair", "method": "bluetooth"},
            ]
        )

        ui_task = asyncio.create_task(self.run_client(ui))
        await asyncio.sleep(0)  # let the UI register as a scan waiter
        await self.run_client(scanner)

        users = ui.of_type("user")
        self.assertEqual(len(users), 1)
        self.assertEqual(users[0]["id"], "B")
        self.assertEqual(users[0]["gender"], "female")
        token = users[0]["session_token"]
        self.assertTrue(token)
        self.assertEqual(
            websocket_server.authenticated_user(ui, {"session_token": token}), "B"
        )

        ui.inbox.put_nowait(None)
        await ui_task

    async def test_face_enroll_saves_selected_gender(self):
        with mock.patch.object(
            websocket_server.face_auth, "extract_signature", return_value=[0.1, 0.2] * 717
        ):
            user_id, profile = websocket_server.enroll_face(
                "Casey", "image-data", gender="female"
            )
        self.assertEqual(profile["gender"], "female")
        self.assertEqual(database.get_user(user_id)["gender"], "female")

    async def test_unknown_face_login_is_rejected(self):
        with mock.patch.object(
            websocket_server,
            "login_with_face",
            side_effect=lambda image: (None, 0.22, 0.30),
        ):
            socket = FakeWebSocket([{"type": "face_login", "image": "intruder"}])
            await self.run_client(socket)
        self.assertEqual(socket.of_type("login_result"), [])
        self.assertEqual(socket.of_type("user"), [])
        auth = socket.of_type("auth_failed")
        self.assertEqual(len(auth), 1)
        self.assertEqual(auth[0]["method"], "face")
        self.assertIn("denied", auth[0]["message"].lower())

    async def test_different_face_cannot_log_in_as_existing_user(self):
        def strict_login(image):
            if image == "face-A":
                return "A", 0.02, 0.25
            return None, 0.24, 0.26

        with mock.patch.object(websocket_server, "login_with_face", side_effect=strict_login):
            user_a = FakeWebSocket([{"type": "face_login", "image": "face-A"}])
            intruder = FakeWebSocket([{"type": "face_login", "image": "face-B"}])
            await self.run_client(user_a)
            await self.run_client(intruder)

        self.assertEqual(user_a.of_type("login_result")[0]["id"], "A")
        self.assertEqual(intruder.of_type("login_result"), [])
        self.assertEqual(intruder.of_type("user"), [])
        self.assertEqual(intruder.of_type("auth_failed")[0]["method"], "face")

    async def test_enroll_rejects_face_already_owned_by_other_user(self):
        profiles = user_profiles.load_profiles()
        profiles["A"]["face_signature"] = [0.0] * 1434
        profiles["B"]["face_signature"] = [1.0] * 1434
        user_profiles.save_profiles(profiles)

        with mock.patch.object(
            websocket_server.face_auth, "extract_signature", return_value=[0.0] * 1434
        ), mock.patch.object(
            websocket_server.face_auth, "find_duplicate_face", return_value=("A", 0.01)
        ):
            socket = FakeWebSocket([
                {"type": "face_enroll", "name": "Intruder", "gender": "male", "image": "img"}
            ])
            await self.run_client(socket)

        self.assertEqual(socket.of_type("login_result"), [])
        failed = socket.of_type("auth_failed")
        self.assertEqual(len(failed), 1)
        self.assertIn("already registered", failed[0]["message"].lower())
        users = database.all_users()
        self.assertEqual(set(users.keys()), {"A", "B"})

    async def test_client_cannot_enroll_face_for_other_account(self):
        profiles = user_profiles.load_profiles()
        profiles["A"]["face_signature"] = [0.0] * 1434
        profiles["B"]["face_signature"] = [1.0] * 1434
        user_profiles.save_profiles(profiles)

        with mock.patch.object(
            websocket_server.face_auth, "extract_signature", return_value=[0.5] * 1434
        ), mock.patch.object(
            websocket_server.face_auth, "find_duplicate_face", return_value=(None, 9.0)
        ):
            socket = FakeWebSocket([
                {"type": "face_login", "image": "A"},
                {"type": "face_enroll", "name": "B", "user_id": "B", "image": "img"},
            ])
            await self.run_client(socket)

        self.assertEqual(database.get_user("B")["face_signature"], [1.0] * 1434)
        logins = socket.of_type("login_result")
        self.assertTrue(all(m["id"] == "A" for m in logins))

    async def test_logout_clears_session_and_blocks_private_data(self):
        socket = FakeWebSocket([
            {"type": "face_login", "image": "A"},
            {"type": "history_add", "action": "play"},
            {"type": "logout"},
            {"type": "history_list", "limit": 20, "offset": 0},
        ])
        await self.run_client(socket)

        self.assertEqual(len(socket.of_type("history_added")), 1)
        self.assertEqual(len(socket.of_type("logout")), 1)
        auth_required = socket.of_type("auth_required")
        self.assertTrue(any(m.get("for") == "history_list" for m in auth_required))
        items, total = database.list_history("A", 20, 0)
        self.assertEqual(total, 1)

    async def test_match_face_rejects_unknown_and_ambiguous(self):
        import face_auth
        profiles = {
            "A": {"user_id": "A", "face_signature": [0.0] * 1434},
            "B": {"user_id": "B", "face_signature": [0.2] * 1434},
        }
        user_id, score, second = face_auth.match_face([0.5] * 1434, profiles)
        self.assertIsNone(user_id)
        # Ambiguous: equally close to A and B.
        amb = [0.1] * 1434
        user_id2, score2, second2 = face_auth.match_face(amb, profiles)
        self.assertIsNone(user_id2)
        # Clear match.
        user_id3, score3, second3 = face_auth.match_face([0.0] * 1434, profiles)
        self.assertEqual(user_id3, "A")


class ThemeConfigTests(unittest.TestCase):
    def test_ui_uses_profile_driven_reusable_themes(self):
        html = Path("interface.html").read_text(encoding="utf-8")
        self.assertIn('const THEMES={\n male:', html)
        self.assertIn("female:{label:'Aurora'", html)
        self.assertIn("applyTheme(m.gender)", html)
        self.assertIn("applyTheme(m.profile.gender)", html)
        self.assertNotIn("hist:[['play'", html)  # no hardcoded demo history
        self.assertNotIn("demoFarah", html)


if __name__ == "__main__":
    unittest.main()
