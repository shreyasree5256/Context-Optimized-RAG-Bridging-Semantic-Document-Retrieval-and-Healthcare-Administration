import json
import os
import re
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.documents import Document

import database
import main
from database import Appointment, AppointmentsSession, ChatHistory, UsersSession


class FastAPIBackendTests(unittest.TestCase):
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
            [
                ("API Patient", "1234567890", "api-patient", "test-password"),
                ("Second Patient", "1234567891", "second-patient", "test-password"),
            ],
        )
        conn.commit()
        conn.close()

        main.hospital.LOGIN_LIMITER.reset()
        self.client = TestClient(main.app)
        self.client.__enter__()
        self.csrf_token = self._login(self.client, "api-patient")

    def tearDown(self):
        self.client.__exit__(None, None, None)
        database.users_engine.dispose()
        database.appointments_engine.dispose()
        for item in reversed(self.patches):
            item.stop()
        self.temp_dir.cleanup()

    @staticmethod
    def _form_csrf(client, path="/login"):
        # Sign-in forms are CSRF-protected; the token comes from the form page.
        page = client.get(path)
        match = re.search(r'name="csrf_token" value="([^"]+)"', page.text)
        if not match:
            raise AssertionError(f"{path} did not provide a CSRF token.")
        return match.group(1)

    @classmethod
    def _admin_login(cls, client, data):
        return client.post(
            "/admin_login", data={**data, "csrf_token": cls._form_csrf(client)}
        )

    @classmethod
    def _login(cls, client, username):
        response = client.post(
            "/login",
            data={
                "username": username,
                "password": "test-password",
                "csrf_token": cls._form_csrf(client),
            },
        )
        if response.status_code != 200:
            raise AssertionError(f"Login failed: HTTP {response.status_code}")
        chat = client.get("/chat")
        match = re.search(r'<meta name="csrf-token" content="([^"]+)"', chat.text)
        if not match:
            raise AssertionError("Chat page did not provide a CSRF token.")
        return match.group(1)

    def test_fastapi_serves_health_and_legacy_pages(self):
        self.assertEqual(self.client.get("/api/health").json(), {"status": "ok"})
        self.assertEqual(self.client.get("/dashboard").status_code, 200)

    def test_admin_login_requires_configured_credentials(self):
        credentials = {"admin_user": "configured-admin", "admin_pass": "safe-test-password"}
        with patch.dict(os.environ, {"ADMIN_USERNAME": "", "ADMIN_PASSWORD": ""}):
            unavailable = self._admin_login(self.client, credentials)
        # Unconfigured admin login is rejected without revealing configuration state.
        self.assertEqual(unavailable.status_code, 401)
        self.assertNotIn("ADMIN_USERNAME", unavailable.text)
        self.assertNotIn("not configured", unavailable.text)

        with patch.dict(
            os.environ,
            {
                "ADMIN_USERNAME": "configured-admin",
                "ADMIN_PASSWORD": "safe-test-password",
            },
        ):
            accepted = self._admin_login(self.client, credentials)
        self.assertEqual(accepted.status_code, 200)
        self.assertIn("Sunrise Admin", accepted.text)

    def test_admin_sidebar_links_open_working_dashboard_sections(self):
        credentials = {
            "ADMIN_USERNAME": "configured-admin",
            "ADMIN_PASSWORD": "safe-test-password",
        }
        with patch.dict(os.environ, credentials):
            login = self._admin_login(
                self.client,
                {
                    "admin_user": credentials["ADMIN_USERNAME"],
                    "admin_pass": credentials["ADMIN_PASSWORD"],
                },
            )
        self.assertEqual(login.status_code, 200)

        conn = main.hospital.users_db_connection()
        conn.execute(
            """
            INSERT INTO chat_history (username, question, answer, res_type)
            VALUES (?, ?, ?, ?)
            """,
            ("api-patient", "Test question", "Test answer", "success"),
        )
        conn.commit()
        conn.close()

        dashboard = self.client.get("/admin_dashboard")
        self.assertEqual(dashboard.status_code, 200)
        for target in ("dashboard", "appointments", "patients", "analytics"):
            self.assertIn(f'href="/admin_dashboard#{target}"', dashboard.text)
            self.assertIn(f'id="{target}"', dashboard.text)
        self.assertIn("API Patient", dashboard.text)
        self.assertIn("AI Assistant Analytics", dashboard.text)
        self.assertRegex(
            dashboard.text,
            r"Total Chat Responses</h3>\s*<p>1</p>",
        )

    def test_admin_upload_api_validates_session_and_accepts_patient_report(self):
        credentials = {
            "ADMIN_USERNAME": "configured-admin",
            "ADMIN_PASSWORD": "safe-test-password",
        }
        with patch.dict(os.environ, credentials):
            page = self._admin_login(
                self.client,
                {
                    "admin_user": credentials["ADMIN_USERNAME"],
                    "admin_pass": credentials["ADMIN_PASSWORD"],
                },
            )
        self.assertEqual(page.status_code, 200)
        csrf_match = re.search(
            r'name="csrf_token" value="([^"]+)"',
            page.text,
        )
        self.assertIsNotNone(csrf_match)
        csrf_token = csrf_match.group(1)

        with patch.object(
            main.hospital,
            "index_admin_document",
            return_value={
                "id": "test-upload",
                "name": "report.txt",
                "type": ".txt",
                "status": "ready",
                "error": None,
            },
        ) as index_upload:
            response = self.client.post(
                "/api/upload_report",
                headers={"X-CSRF-Token": csrf_token},
                data={"patient_username": "api-patient"},
                files={"file": ("report.txt", b"patient report", "text/plain")},
            )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["name"], "report.txt")
        index_upload.assert_called_once()

    def test_ask_endpoint_uses_orm_history_and_requires_session_csrf(self):
        anonymous = TestClient(main.app)
        self.assertEqual(
            anonymous.post("/api/ask", json={"question": "hello"}).status_code,
            401,
        )
        self.assertEqual(
            self.client.post(
                "/api/ask",
                json={"question": "hello"},
                headers={"X-CSRF-Token": "incorrect"},
            ).status_code,
            403,
        )

        with patch.object(
            main,
            "answer_with_rag",
            return_value=(
                "Grounded answer.",
                [
                    Document(
                        page_content="Policy content",
                        metadata={"source_name": "Visitor Policy.pdf", "page_number": 3},
                    )
                ],
                "Uploaded document answer",
            ),
        ):
            response = self.client.post(
                "/api/ask",
                json={"question": "When can I visit?"},
                headers={"X-CSRF-Token": self.csrf_token},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "Grounded answer.")
        self.assertEqual(response.json()["sources"][0]["page"], 3)
        self.assertEqual(
            response.json()["source_label"],
            "Uploaded document answer",
        )
        with UsersSession() as db:
            saved = (
                db.query(ChatHistory)
                .filter(ChatHistory.username == "api-patient")
                .one()
            )
        self.assertEqual(saved.question, "When can I visit?")
        self.assertEqual(
            json.loads(saved.sources),
            {
                "items": [{"name": "Visitor Policy.pdf", "page": 3}],
                "label": "Uploaded document answer",
            },
        )
        self.assertEqual(
            main.hospital.load_chat_history("api-patient")[0]["source_label"],
            "Uploaded document answer",
        )

        with patch.object(
            main,
            "answer_with_rag",
            return_value=(
                "A fever is a temporary rise in body temperature.",
                [],
                "General knowledge answer",
            ),
        ):
            general_response = self.client.post(
                "/api/ask",
                json={"question": "What is a fever?"},
                headers={"X-CSRF-Token": self.csrf_token},
            )

        self.assertEqual(general_response.status_code, 200)
        self.assertEqual(
            general_response.json()["source_label"],
            "General knowledge answer",
        )
        self.assertEqual(general_response.json()["sources"], [])

        with patch.object(
            main,
            "answer_with_rag",
            return_value=(
                "CONTACT_SUPPORT",
                [],
                "Hospital information unavailable",
            ),
        ):
            unavailable_response = self.client.post(
                "/api/ask",
                json={"question": "What are Sunrise Hospital's visiting hours?"},
                headers={"X-CSRF-Token": self.csrf_token},
            )

        self.assertEqual(unavailable_response.status_code, 200)
        self.assertEqual(
            unavailable_response.json()["source_label"],
            "Hospital information unavailable",
        )
        self.assertIn(
            "I couldn't find this information in the uploaded documents.",
            unavailable_response.json()["answer"],
        )

    def test_chat_alias_and_history_endpoint_preserve_user_scope(self):
        anonymous = TestClient(main.app)
        self.assertEqual(anonymous.get("/api/chat/history").status_code, 401)

        with patch.object(
            main,
            "answer_with_rag",
            return_value=("Chat alias answer.", [], "General knowledge answer"),
        ):
            response = self.client.post(
                "/api/chat",
                json={"question": "What is a fever?"},
                headers={"X-CSRF-Token": self.csrf_token},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "Chat alias answer.")
        history = self.client.get("/api/chat/history")
        self.assertEqual(history.status_code, 200)
        self.assertEqual(history.json()["history"][0]["question"], "What is a fever?")

        second_client = TestClient(main.app)
        self._login(second_client, "second-patient")
        self.assertEqual(second_client.get("/api/chat/history").json()["history"], [])
        second_client.close()

    def test_chat_api_returns_friendly_provider_rate_limit_error(self):
        class FakeRateLimit(Exception):
            status_code = 429

        with patch.dict(
            os.environ,
            {"GEMINI_API_KEY": "test-gemini-key", "GROQ_API_KEY": ""},
        ), patch.object(
            main,
            "answer_with_rag",
            side_effect=FakeRateLimit("raw provider response"),
        ):
            response = self.client.post(
                "/api/chat",
                json={"question": "What is a fever?"},
                headers={"X-CSRF-Token": self.csrf_token},
            )

        self.assertEqual(response.status_code, 503)
        self.assertIn("Gemini is rate-limiting", response.json()["detail"])
        self.assertNotIn("raw provider response", response.text)

    def test_appointment_api_uses_database_constraints_and_returns_token(self):
        appointment_day = date.today() + timedelta(days=1)
        while appointment_day.weekday() == 6:
            appointment_day += timedelta(days=1)
        payload = {
            "department": "Cardiology",
            "appointment_date": appointment_day.isoformat(),
            "time_slot": "09:00",
        }
        headers = {"X-CSRF-Token": self.csrf_token}
        booked = self.client.post(
            "/api/book_appointment",
            json=payload,
            headers=headers,
        )

        self.assertEqual(booked.status_code, 200)
        self.assertRegex(booked.json()["token_number"], r"^T-[A-Z0-9]{4}$")
        slip = self.client.get(booked.json()["slip_url"])
        self.assertEqual(slip.status_code, 200)
        self.assertTrue(slip.headers["content-type"].startswith("application/pdf"))
        self.assertTrue(slip.content.startswith(b"%PDF"))
        with AppointmentsSession() as db:
            stored = db.query(Appointment).one()
            self.assertEqual(stored.token_number, booked.json()["token_number"])

        second_client = TestClient(main.app)
        second_token = self._login(second_client, "second-patient")
        conflict = second_client.post(
            "/api/assistant",
            json={
                "intent": "book_appointment",
                "appointment": payload,
            },
            headers={"X-CSRF-Token": second_token},
        )
        self.assertEqual(conflict.status_code, 409)
        second_client.close()


if __name__ == "__main__":
    unittest.main()
