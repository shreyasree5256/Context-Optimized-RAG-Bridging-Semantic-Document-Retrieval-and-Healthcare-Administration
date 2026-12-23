"""Shared fixtures for the A4 (security / appointments / admin) tests.

Not collected by unittest discovery (name does not start with ``test``).
"""

import os
import sqlite3
import tempfile
import threading
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

from fpdf import FPDF
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

import app as hospital_app
import appointments_service

_BASE_STORE_DOCS = [
    Document(
        page_content="Hospital visiting hours are from four to six PM.",
        metadata={"source": "Hospital_Overview.pdf", "page": 0},
    )
]


def future_weekday(days=3):
    day = date.today() + timedelta(days=days)
    while day.weekday() == 6:
        day += timedelta(days=1)
    return day.isoformat()


def pdf_bytes(text):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 10, text)
    return bytes(pdf.output())


class HospitalAppTestCase(unittest.TestCase):
    """Isolated databases, upload folder, FAISS index and legacy records dir."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.legacy_dir = root / "patient_records"
        self.legacy_dir.mkdir()
        self.patches = [
            patch.object(hospital_app, "USERS_DB_PATH", str(root / "users.db")),
            patch.object(hospital_app, "APPOINTMENTS_DB_PATH", str(root / "appointments.db")),
            patch.object(hospital_app, "UPLOAD_FOLDER", str(root / "uploads")),
            patch.object(hospital_app, "DB_FAISS_PATH", str(root / "faiss")),
            patch.object(hospital_app, "LEGACY_RECORDS_DIR", str(self.legacy_dir)),
            patch.object(hospital_app, "UPLOAD_LOCK", threading.RLock()),
            patch.object(
                hospital_app,
                "vectorstore",
                FAISS.from_documents(_BASE_STORE_DOCS, hospital_app.embedding_model),
            ),
            patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}, clear=False),
            patch.dict(hospital_app.app.config, {"TESTING": True}),
        ]
        for item in self.patches:
            item.start()
        os.makedirs(hospital_app.UPLOAD_FOLDER, exist_ok=True)
        hospital_app.init_db()
        hospital_app.init_appointment_db()
        hospital_app.LOGIN_LIMITER.reset()
        self.client = hospital_app.app.test_client()

    def tearDown(self):
        hospital_app.LOGIN_LIMITER.reset()
        for item in reversed(self.patches):
            item.stop()
        self.temp_dir.cleanup()

    # ---- users / sessions ----
    @staticmethod
    def create_user(username, password="test-password", role="patient", hashed=False,
                    fullname=None):
        stored = hospital_app.security.hash_password(password) if hashed else password
        conn = hospital_app.users_db_connection()
        conn.execute(
            "INSERT INTO users(fullname, mobile, username, password, role) VALUES(?,?,?,?,?)",
            (fullname or username.title(), "1234567890", username, stored, role),
        )
        conn.commit()
        conn.close()

    @staticmethod
    def stored_password(username):
        conn = hospital_app.users_db_connection()
        row = conn.execute("SELECT password FROM users WHERE username=?", (username,)).fetchone()
        conn.close()
        return row[0] if row else None

    @staticmethod
    def set_patient(client, username, csrf="test-csrf-token"):
        with client.session_transaction() as state:
            state.clear()
            state["user"] = username
            state["name"] = username
            state["csrf_token"] = csrf

    @staticmethod
    def set_admin(client, csrf="test-admin-csrf-token"):
        with client.session_transaction() as state:
            state.clear()
            state["admin_logged_in"] = True
            state["admin_csrf_token"] = csrf

    @staticmethod
    def anonymous_csrf(client, path="/login"):
        client.get(path)
        with client.session_transaction() as state:
            return state["csrf_token"]

    def login(self, client, username, password="test-password"):
        token = self.anonymous_csrf(client)
        return client.post(
            "/login",
            data={"username": username, "password": password, "csrf_token": token},
        )

    def admin_login(self, client, username, password):
        token = self.anonymous_csrf(client)
        return client.post(
            "/admin_login",
            data={"admin_user": username, "admin_pass": password, "csrf_token": token},
        )

    # ---- data helpers ----
    @staticmethod
    def appointments_conn():
        conn = sqlite3.connect(hospital_app.APPOINTMENTS_DB_PATH)
        conn.row_factory = sqlite3.Row
        return conn

    def insert_appointment(self, username, department="Cardiology", day=None, time="09:00",
                           token=None, status="booked"):
        conn = self.appointments_conn()
        cursor = conn.execute(
            """
            INSERT INTO appointments(username, doctor, appointment_date, appointment_time,
                                     token_number, status)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (username, department, day or future_weekday(), time,
             token or appointments_service.generate_token(), status),
        )
        conn.commit()
        conn.close()
        return cursor.lastrowid

    def appointment_row(self, appointment_id):
        conn = self.appointments_conn()
        row = conn.execute("SELECT * FROM appointments WHERE id=?", (appointment_id,)).fetchone()
        conn.close()
        return dict(row) if row else None

    @staticmethod
    def audit_rows(action=None):
        conn = hospital_app.users_db_connection()
        conn.row_factory = sqlite3.Row
        if action:
            rows = conn.execute(
                "SELECT * FROM audit_log WHERE action=? ORDER BY id", (action,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM audit_log ORDER BY id").fetchall()
        conn.close()
        return [dict(row) for row in rows]
