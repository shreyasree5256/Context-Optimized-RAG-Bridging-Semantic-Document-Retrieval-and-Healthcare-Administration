"""Chat History Sidebar: conversations are listed, reopened, continued and isolated."""
import os
import re
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import database
import main

ANSWER = ("Answer text.", [], "General knowledge answer")


class ChatSidebarTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        users_path = str(root / "users.db")
        appointments_path = str(root / "appointments.db")
        self.patches = [
            patch.object(main.hospital, "USERS_DB_PATH", users_path),
            patch.object(main.hospital, "APPOINTMENTS_DB_PATH", appointments_path),
            patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}, clear=False),
        ]
        for item in self.patches:
            item.start()
        main.hospital.init_db()
        main.hospital.init_appointment_db()
        database.configure_databases(
            users_url=f"sqlite:///{Path(users_path).as_posix()}",
            appointments_url=f"sqlite:///{Path(appointments_path).as_posix()}",
        )
        database.init_orm_database()
        conn = main.hospital.users_db_connection()
        conn.executemany(
            "INSERT INTO users(fullname, mobile, username, password) VALUES(?, ?, ?, ?)",
            [("Patient A", "1", "patient-a", "test-password"),
             ("Patient B", "2", "patient-b", "test-password")],
        )
        conn.commit()
        conn.close()
        main.hospital.LOGIN_LIMITER.reset()
        self.client = TestClient(main.app)
        self.client.__enter__()
        self.csrf = self._login(self.client, "patient-a")

    def tearDown(self):
        self.client.__exit__(None, None, None)
        database.users_engine.dispose()
        database.appointments_engine.dispose()
        for item in reversed(self.patches):
            item.stop()
        self.temp_dir.cleanup()

    @staticmethod
    def _login(client, username):
        page = client.get("/login")
        token = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
        client.post("/login", data={"username": username, "password": "test-password",
                                    "csrf_token": token})
        chat = client.get("/chat")
        return re.search(r'<meta name="csrf-token" content="([^"]+)"', chat.text).group(1)

    def ask(self, question, conversation_id=None, client=None, csrf=None, answer=ANSWER):
        with patch.object(main, "answer_with_rag", return_value=answer) as engine:
            response = (client or self.client).post(
                "/api/ask",
                json={"question": question, "conversation_id": conversation_id},
                headers={"X-CSRF-Token": csrf or self.csrf},
            )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json(), engine

    def test_new_question_starts_conversation_titled_by_question(self):
        data, _ = self.ask("What are the ICU visiting hours?")
        conversation_id = data["conversation_id"]
        self.assertIsInstance(conversation_id, int)
        listing = self.client.get("/api/conversations").json()["conversations"]
        self.assertEqual(len(listing), 1)
        self.assertEqual(listing[0]["id"], conversation_id)
        self.assertEqual(listing[0]["title"], "What are the ICU visiting hours?")
        self.assertEqual(listing[0]["messages"], 1)

    def test_follow_up_continues_conversation_with_only_its_context(self):
        first, _ = self.ask("First topic question")
        other, _ = self.ask("Unrelated other topic")
        follow, engine = self.ask("Follow-up", conversation_id=first["conversation_id"])
        self.assertEqual(follow["conversation_id"], first["conversation_id"])
        context = engine.call_args.kwargs["conversation_history"]
        self.assertIn("First topic question", context)
        self.assertNotIn("Unrelated other topic", context)

        listing = self.client.get("/api/conversations").json()["conversations"]
        self.assertEqual([c["id"] for c in listing][0], first["conversation_id"])  # most recent first
        self.assertEqual({c["id"]: c["messages"] for c in listing},
                         {first["conversation_id"]: 2, other["conversation_id"]: 1})

    def test_new_chat_has_no_previous_context(self):
        self.ask("Earlier question")
        _, engine = self.ask("Brand new chat question")
        self.assertEqual(engine.call_args.kwargs["conversation_history"], "No prior conversation.")

    def test_clicking_a_conversation_reloads_its_messages(self):
        first, _ = self.ask("Question about cardiology")
        self.ask("Question about billing")
        page = self.client.get(f"/chat?c={first['conversation_id']}").text
        self.assertIn("Question about cardiology", page)
        self.assertNotIn("<b>User:</b> Question about billing", page)
        self.assertIn('aria-current="page"', page)
        self.assertIn(f'href="/chat?c={first["conversation_id"]}"', page)
        self.assertIn(f'name="conversation_id" value="{first["conversation_id"]}"', page)

    def test_chat_opens_latest_conversation_and_new_chat_is_empty(self):
        self.ask("Older conversation")
        latest, _ = self.ask("Latest conversation")
        page = self.client.get("/chat").text
        self.assertIn("<b>User:</b> Latest conversation", page)
        self.assertIn(f'name="conversation_id" value="{latest["conversation_id"]}"', page)
        new_page = self.client.get("/chat?new=1").text
        self.assertNotIn("<b>User:</b>", new_page)
        self.assertIn('name="conversation_id" value=""', new_page)
        self.assertIn("Latest conversation", new_page)  # still listed in the sidebar

    def test_other_patients_conversation_is_never_shown_or_continued(self):
        mine, _ = self.ask("My private question")
        other_client = TestClient(main.app)
        other_csrf = self._login(other_client, "patient-b")
        page = other_client.get(f"/chat?c={mine['conversation_id']}").text
        self.assertNotIn("My private question", page)
        self.assertEqual(other_client.get("/api/conversations").json()["conversations"], [])
        data, engine = self.ask("Trying to continue", conversation_id=mine["conversation_id"],
                                client=other_client, csrf=other_csrf)
        self.assertNotEqual(data["conversation_id"], mine["conversation_id"])
        self.assertNotIn("My private question", engine.call_args.kwargs["conversation_history"])
        history = other_client.get(f"/api/chat/history?conversation_id={mine['conversation_id']}")
        self.assertEqual(history.json()["history"], [])
        other_client.close()

    def test_clients_without_conversation_field_continue_latest_conversation(self):
        first, _ = self.ask("Question from an older client")
        with patch.object(main, "answer_with_rag", return_value=ANSWER) as engine:
            response = self.client.post("/api/ask", json={"question": "Legacy follow-up"},
                                        headers={"X-CSRF-Token": self.csrf})
        self.assertEqual(response.json()["conversation_id"], first["conversation_id"])
        self.assertIn("Question from an older client",
                      engine.call_args.kwargs["conversation_history"])

    def test_conversations_api_requires_login(self):
        self.assertEqual(TestClient(main.app).get("/api/conversations").status_code, 401)

    def test_clear_chat_removes_conversations(self):
        self.ask("Something")
        response = self.client.post("/clear_chat", headers={"X-CSRF-Token": self.csrf})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.client.get("/api/conversations").json()["conversations"], [])

    def test_titles_are_escaped_and_shortened(self):
        long_question = "<script>alert(1)</script> " + "word " * 40
        self.ask(long_question)
        page = self.client.get("/chat").text
        self.assertNotIn("<script>alert(1)</script>", page)
        title = self.client.get("/api/conversations").json()["conversations"][0]["title"]
        self.assertLessEqual(len(title), main.hospital.CONVERSATION_TITLE_LENGTH)
        self.assertTrue(title.endswith("…"))


class LegacyBackfillTests(unittest.TestCase):
    """Messages saved before conversations existed are grouped by time gaps."""

    def test_backfill_groups_by_gap_and_user_without_losing_messages(self):
        conn = sqlite3.connect(":memory:")
        cursor = conn.cursor()
        cursor.execute("CREATE TABLE chat_history(id INTEGER PRIMARY KEY, username TEXT, question TEXT,"
                       " answer TEXT, res_type TEXT, sources TEXT, timestamp DATETIME, conversation_id INTEGER)")
        cursor.execute("CREATE TABLE conversations(id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT NOT NULL,"
                       " title TEXT NOT NULL, created_at DATETIME, updated_at DATETIME)")
        rows = [
            ("demo", "Q1", "2026-12-07 08:00:00"),
            ("demo", "Q2", "2026-12-07 08:10:00"),   # same conversation (10 min gap)
            ("demo", "Q3", "2026-12-07 10:00:00"),   # new conversation (>30 min gap)
            ("other", "R1", "2026-12-07 08:05:00"),  # different user
        ]
        cursor.executemany("INSERT INTO chat_history(username, question, answer, res_type, sources, timestamp)"
                           " VALUES(?, ?, 'a', 'success', '[]', ?)", rows)
        main.hospital.backfill_conversations(cursor)
        grouped = dict(cursor.execute("SELECT question, conversation_id FROM chat_history").fetchall())
        self.assertEqual(grouped["Q1"], grouped["Q2"])
        self.assertNotEqual(grouped["Q2"], grouped["Q3"])
        self.assertNotIn(grouped["R1"], (grouped["Q1"], grouped["Q3"]))
        titles = dict(cursor.execute("SELECT id, title FROM conversations").fetchall())
        self.assertEqual(titles[grouped["Q1"]], "Q1")
        self.assertEqual(cursor.execute("SELECT count(*) FROM chat_history").fetchone()[0], 4)
        # Idempotent: a second run creates nothing new.
        main.hospital.backfill_conversations(cursor)
        self.assertEqual(cursor.execute("SELECT count(*) FROM conversations").fetchone()[0], 3)


if __name__ == "__main__":
    unittest.main()
