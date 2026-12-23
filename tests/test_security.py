import importlib
import io
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import app as hospital_app  # noqa: E402
import security  # noqa: E402
from a4_support import HospitalAppTestCase, future_weekday  # noqa: E402


class PasswordAndLoginTests(HospitalAppTestCase):
    def test_plaintext_password_is_rehashed_on_next_login_only(self):
        self.create_user("legacy-a", "old-secret")
        self.create_user("legacy-b", "other-secret")

        response = self.login(self.client, "legacy-a", "old-secret")
        self.assertEqual(response.status_code, 302)
        stored = self.stored_password("legacy-a")
        self.assertTrue(security.is_password_hash(stored))
        self.assertNotIn("old-secret", stored)
        # Never bulk-rewritten: the other account keeps its legacy value until it signs in.
        self.assertEqual(self.stored_password("legacy-b"), "other-secret")
        hospital_app.init_db()
        self.assertEqual(self.stored_password("legacy-b"), "other-secret")

        second = hospital_app.app.test_client()
        self.assertEqual(self.login(second, "legacy-a", "old-secret").status_code, 302)
        self.assertEqual(self.login(second, "legacy-a", "wrong").status_code, 401)

    def test_signup_hashes_immediately_and_validates_username(self):
        token = self.anonymous_csrf(self.client, "/signup")
        response = self.client.post("/signup", data={
            "fullname": "New Patient", "mobile": "9876543210",
            "username": "New.Patient_1", "password": "long-enough-pw",
            "csrf_token": token,
        })
        self.assertEqual(response.status_code, 302)
        stored = self.stored_password("new.patient_1")
        self.assertTrue(security.is_password_hash(stored))
        self.assertEqual(self.login(hospital_app.app.test_client(), "new.patient_1",
                                    "long-enough-pw").status_code, 302)

        for bad in ("../etc", "a/b", "admin", "__hospital__", "ab", "x" * 33,
                    ".hidden", "a..b", "name with space", "patient_records\\x"):
            with self.subTest(username=bad):
                token = self.anonymous_csrf(self.client, "/signup")
                result = self.client.post("/signup", data={
                    "fullname": "X", "mobile": "9876543210", "username": bad,
                    "password": "long-enough-pw", "csrf_token": token,
                })
                self.assertEqual(result.status_code, 400)
                self.assertIsNone(self.stored_password(bad.lower()))

    def test_duplicate_signup_message_does_not_confirm_username_exists(self):
        self.create_user("taken")
        token = self.anonymous_csrf(self.client, "/signup")
        response = self.client.post("/signup", data={
            "fullname": "X", "mobile": "9876543210", "username": "taken",
            "password": "long-enough-pw", "csrf_token": token,
        })
        page = response.get_data(as_text=True)
        self.assertNotIn("already exists", page)
        self.assertIn("couldn&#39;t create an account", page)

    def test_login_lockout_after_repeated_failures(self):
        self.create_user("victim", "right-password")
        for _ in range(hospital_app.LOGIN_LIMITER.max_attempts - 1):
            self.assertEqual(self.login(self.client, "victim", "wrong").status_code, 401)
        locked = self.login(self.client, "victim", "wrong")
        self.assertEqual(locked.status_code, 429)
        self.assertIn("Too many failed sign-in attempts", locked.get_data(as_text=True))
        # Even the right password is refused while locked out.
        self.assertEqual(self.login(self.client, "victim", "right-password").status_code, 429)
        failures = self.audit_rows("login")
        self.assertTrue(any(row["outcome"] == "locked" for row in failures))
        self.assertTrue(any(row["outcome"] == "failure" for row in failures))

    def test_admin_login_lockout_and_generic_error(self):
        with patch.dict(os.environ, {"ADMIN_USERNAME": "boss", "ADMIN_PASSWORD": "pw-123456"}):
            for _ in range(hospital_app.LOGIN_LIMITER.max_attempts - 1):
                self.assertEqual(self.admin_login(self.client, "boss", "bad").status_code, 401)
            self.assertEqual(self.admin_login(self.client, "boss", "bad").status_code, 429)
            self.assertEqual(self.admin_login(self.client, "boss", "pw-123456").status_code, 429)
        with patch.dict(os.environ, {"ADMIN_USERNAME": "", "ADMIN_PASSWORD": ""}):
            hospital_app.LOGIN_LIMITER.reset()
            page = self.admin_login(self.client, "boss", "pw-123456")
        self.assertEqual(page.status_code, 401)
        self.assertNotIn("ADMIN_USERNAME", page.get_data(as_text=True))
        # The admin tab (not the patient tab) is shown with the error.
        html = page.get_data(as_text=True)
        self.assertNotRegex(html, r'id="adminForm"[^>]*\bhidden\b')
        self.assertRegex(html, r'id="patientForm"[^>]*\bhidden\b')
        self.assertIn("Invalid Admin Credentials", html)

    def test_rate_limiter_expires_and_caps_per_ip(self):
        now = [1000.0]
        limiter = security.LoginRateLimiter(
            max_attempts=3, window_seconds=60, lockout_seconds=120, max_ip_failures=5,
            clock=lambda: now[0],
        )
        for _ in range(3):
            limiter.record_failure("1.1.1.1", "alice")
        self.assertGreater(limiter.retry_after("1.1.1.1", "alice"), 0)
        self.assertEqual(limiter.retry_after("2.2.2.2", "alice"), 0)
        now[0] += 121
        self.assertEqual(limiter.retry_after("1.1.1.1", "alice"), 0)
        for name in ("u1", "u2", "u3", "u4", "u5"):
            limiter.record_failure("9.9.9.9", name)
        self.assertGreater(limiter.retry_after("9.9.9.9", "someone-else"), 0)

    def test_compare_helpers_handle_non_ascii_without_errors(self):
        self.assertFalse(security.secrets_equal("abc", "ü😀"))
        self.assertTrue(security.secrets_equal("ü😀", "ü😀"))
        self.assertFalse(security.secrets_equal("", ""))
        token = self.anonymous_csrf(self.client)
        self.assertTrue(token)
        response = self.client.post("/login", data={
            "username": "x", "password": "y", "csrf_token": "ü😀",
        })
        self.assertEqual(response.status_code, 400)
        self.set_patient(self.client, "patient-a")
        response = self.client.post("/api/uploads", headers={"X-CSRF-Token": "ü"})
        self.assertEqual(response.status_code, 403)


class CsrfTests(HospitalAppTestCase):
    def setUp(self):
        super().setUp()
        self.create_user("patient-a")

    def test_sign_in_forms_require_csrf(self):
        self.create_user("someone", "pw-12345678")
        self.assertEqual(self.client.post("/login", data={
            "username": "someone", "password": "pw-12345678"}).status_code, 400)
        self.assertEqual(self.client.post("/signup", data={
            "fullname": "A", "mobile": "9876543210", "username": "newbie",
            "password": "long-enough-pw"}).status_code, 400)
        self.assertIsNone(self.stored_password("newbie"))
        with patch.dict(os.environ, {"ADMIN_USERNAME": "boss", "ADMIN_PASSWORD": "pw-123456"}):
            response = self.client.post("/admin_login", data={
                "admin_user": "boss", "admin_pass": "pw-123456"})
        self.assertEqual(response.status_code, 400)
        with self.client.session_transaction() as state:
            self.assertNotIn("admin_logged_in", state)

    def test_patient_state_changes_require_csrf(self):
        self.set_patient(self.client, "patient-a")
        self.assertEqual(
            self.client.post("/chat", data={"question": "hi"}).status_code, 403
        )
        booking = self.client.post("/book_slot", data={
            "doctor": "Cardiology", "date": future_weekday(), "time": "09:00"})
        self.assertEqual(booking.status_code, 403)
        appointment_id = self.insert_appointment("patient-a", day=future_weekday(5))
        self.client.post(f"/cancel_appointment/{appointment_id}")
        self.assertEqual(self.appointment_row(appointment_id)["status"], "booked")
        self.client.post("/logout")
        with self.client.session_transaction() as state:
            self.assertEqual(state.get("user"), "patient-a")
        self.client.post("/logout", data={"csrf_token": "test-csrf-token"})
        with self.client.session_transaction() as state:
            self.assertNotIn("user", state)

    def test_admin_state_changes_require_csrf(self):
        appointment_id = self.insert_appointment("patient-a", day=future_weekday(5))
        self.set_admin(self.client)
        self.client.post("/admin/users/patient-a/role", data={"role": "clinician"})
        self.client.post(f"/admin/appointments/{appointment_id}/status",
                         data={"status": "no_show"})
        self.client.post(f"/admin/appointments/{appointment_id}/cancel")
        self.assertEqual(hospital_app.get_user_role("patient-a"), "patient")
        self.assertEqual(self.appointment_row(appointment_id)["status"], "booked")

    def test_logout_get_renders_post_form_instead_of_logging_out(self):
        self.set_patient(self.client, "patient-a")
        page = self.client.get("/logout")
        self.assertEqual(page.status_code, 200)
        self.assertIn('action="/logout"', page.get_data(as_text=True))
        with self.client.session_transaction() as state:
            self.assertEqual(state.get("user"), "patient-a")


class IsolationTests(HospitalAppTestCase):
    def setUp(self):
        super().setUp()
        self.create_user("patient-a")
        self.create_user("patient-b")
        self.client_b = hospital_app.app.test_client()
        self.set_patient(self.client, "patient-a")
        self.set_patient(self.client_b, "patient-b", csrf="csrf-b")

    def test_patient_cannot_read_or_cancel_another_patients_appointment(self):
        appointment_id = self.insert_appointment("patient-a", day=future_weekday(5))
        self.assertEqual(self.client_b.get(f"/download_slip/{appointment_id}").status_code, 404)
        self.client_b.post(f"/cancel_appointment/{appointment_id}",
                           data={"csrf_token": "csrf-b"})
        self.assertEqual(self.appointment_row(appointment_id)["status"], "booked")
        self.assertEqual(self.client.get(f"/download_slip/{appointment_id}").status_code, 200)
        dashboard_b = self.client_b.get("/dashboard?booked_token=" +
                                        self.appointment_row(appointment_id)["token_number"])
        self.assertNotIn("Appointment confirmed", dashboard_b.get_data(as_text=True))

    def test_chat_history_is_per_user_and_not_in_cookie(self):
        with patch.object(hospital_app, "answer_with_rag",
                          return_value=("Private answer alpha.", [], "General knowledge answer")):
            response = self.client.post("/chat", data={
                "question": "my secret question", "csrf_token": "test-csrf-token"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("my secret question", response.get_data(as_text=True))
        with self.client.session_transaction() as state:
            self.assertNotIn("chat_history", state)
            self.assertNotIn("my secret question", repr(dict(state)))
        cookie_header = " ".join(response.headers.getlist("Set-Cookie"))
        self.assertNotIn("secret", cookie_header)
        other = self.client_b.get("/chat").get_data(as_text=True)
        self.assertNotIn("my secret question", other)
        # History reloads from the database on a fresh page view.
        self.assertIn("my secret question", self.client.get("/chat").get_data(as_text=True))

    def test_patient_cannot_use_admin_routes_or_apis(self):
        appointment_id = self.insert_appointment("patient-a", day=future_weekday(5))
        for path in ("/admin_dashboard", "/admin/verify", "/admin/patients/patient-b"):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 302)
        self.client.post("/admin/users/patient-a/role",
                         data={"role": "clinician", "csrf_token": "test-csrf-token"})
        self.assertEqual(hospital_app.get_user_role("patient-a"), "patient")
        self.client.post(f"/admin/appointments/{appointment_id}/status",
                         data={"status": "completed", "csrf_token": "test-csrf-token"})
        self.assertEqual(self.appointment_row(appointment_id)["status"], "booked")
        response = self.client.post("/admin_upload", data={
            "csrf_token": "test-csrf-token",
            "policy_file": (io.BytesIO(b"%PDF fake"), "p.pdf"),
        }, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 302)
        conn = hospital_app.users_db_connection()
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM uploaded_documents").fetchone()[0], 0)
        conn.close()

    def test_patient_cannot_delete_hospital_report_but_can_delete_own_upload(self):
        hospital_app.index_admin_document(
            b"Report text cobalt marker.", "report.txt", "patient-a", include_patient_record=True
        )
        uploads = self.client.get("/api/uploads").get_json()["uploads"]
        self.assertEqual(len(uploads), 1)
        self.assertFalse(uploads[0]["removable"])
        denied = self.client.delete(f"/api/uploads/{uploads[0]['id']}",
                                    headers={"X-CSRF-Token": "test-csrf-token"})
        self.assertEqual(denied.status_code, 403)
        self.assertEqual(len(self.client.get("/api/uploads").get_json()["uploads"]), 1)

        own = self.client.post("/api/uploads", data={
            "files": [(io.BytesIO(b"My own notes."), "notes.txt")]},
            headers={"X-CSRF-Token": "test-csrf-token"}, content_type="multipart/form-data",
        ).get_json()["results"][0]
        self.assertEqual(self.client.delete(f"/api/uploads/{own['id']}",
                                            headers={"X-CSRF-Token": "test-csrf-token"}).status_code, 200)

    def test_internal_errors_are_not_stored_or_returned(self):
        with patch.object(hospital_app, "extract_upload_documents",
                          side_effect=ValueError("C:\\secret\\internal\\path exploded")), \
                patch.object(hospital_app.app.logger, "exception"):
            result = self.client.post("/api/uploads", data={
                "files": [(io.BytesIO(b"data"), "x.txt")]},
                headers={"X-CSRF-Token": "test-csrf-token"}, content_type="multipart/form-data",
            ).get_json()["results"][0]
        self.assertEqual(result["status"], "failed")
        self.assertNotIn("secret", result["error"])
        conn = hospital_app.users_db_connection()
        stored = conn.execute("SELECT error FROM uploaded_documents").fetchone()[0]
        conn.close()
        self.assertEqual(stored, hospital_app.GENERIC_UPLOAD_ERROR)


class LegacyRecordTests(HospitalAppTestCase):
    def test_orphan_legacy_files_are_not_granted_by_username(self):
        (self.legacy_dir / "newuser.txt").write_text("Old diagnosis: orphan marker", encoding="utf-8")
        (self.legacy_dir / "newuser.pdf").write_bytes(b"%PDF-1.4 fake")
        self.create_user("newuser")
        self.set_patient(self.client, "newuser")
        self.assertEqual(hospital_app.get_patient_history_text("newuser"),
                         "No past medical history recorded.")
        page = self.client.get("/patient_history").get_data(as_text=True)
        self.assertNotIn("orphan marker", page)
        self.assertNotIn("Legacy medical report", page)

        admin = hospital_app.app.test_client()
        self.set_admin(admin)
        admin.post("/admin/legacy/link", data={
            "filename": "newuser.txt", "username": "newuser",
            "csrf_token": "test-admin-csrf-token"})
        self.assertIn("orphan marker", hospital_app.get_patient_history_text("newuser"))
        self.assertTrue(self.audit_rows("legacy.link"))
        admin.post("/admin/legacy/unlink", data={
            "filename": "newuser.txt", "csrf_token": "test-admin-csrf-token"})
        self.assertNotIn("orphan marker", hospital_app.get_patient_history_text("newuser"))

    def test_legacy_paths_cannot_escape_records_directory(self):
        (self.legacy_dir / "ok.txt").write_text("fine", encoding="utf-8")
        self.assertIsNotNone(hospital_app.resolve_legacy_record_path("ok.txt"))
        outside = os.path.join(self.temp_dir.name, "outside.txt")
        with open(outside, "w", encoding="utf-8") as handle:
            handle.write("outside")
        for name in ("../outside.txt", "..\\outside.txt", outside, "..", "ok.exe",
                     "sub/ok.txt", ""):
            with self.subTest(name=name):
                self.assertIsNone(hospital_app.resolve_legacy_record_path(name))
        self.create_user("eve")
        admin = hospital_app.app.test_client()
        self.set_admin(admin)
        admin.post("/admin/legacy/link", data={
            "filename": "../outside.txt", "username": "eve",
            "csrf_token": "test-admin-csrf-token"})
        conn = hospital_app.users_db_connection()
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM legacy_record_links").fetchone()[0], 0)
        conn.close()


class HeadersAndMessagesTests(HospitalAppTestCase):
    def test_security_headers_and_cookie_flags(self):
        response = self.client.get("/login")
        self.assertEqual(response.headers["X-Frame-Options"], "DENY")
        self.assertEqual(response.headers["X-Content-Type-Options"], "nosniff")
        self.assertIn("Referrer-Policy", response.headers)
        csp = response.headers["Content-Security-Policy"]
        self.assertIn("frame-ancestors 'none'", csp)
        self.assertIn("object-src 'none'", csp)
        cookie = response.headers.get("Set-Cookie", "")
        self.assertIn("HttpOnly", cookie)
        self.assertIn("SameSite=Lax", cookie)
        self.assertFalse(hospital_app.app.config["SESSION_COOKIE_SECURE"])

    def test_query_string_messages_cannot_be_spoofed(self):
        self.create_user("patient-a")
        self.set_patient(self.client, "patient-a")
        page = self.client.get("/dashboard?booked_token=T-FAKE&msg=HACKED").get_data(as_text=True)
        self.assertNotIn("Appointment confirmed", page)
        self.assertNotIn("HACKED", page)
        self.set_admin(self.client)
        admin_page = self.client.get("/admin_dashboard?message=HACKED").get_data(as_text=True)
        self.assertNotIn("HACKED", admin_page)

    def test_every_page_template_has_viewport_meta(self):
        templates_dir = os.path.join(os.path.dirname(hospital_app.__file__), "templates")
        for name in os.listdir(templates_dir):
            if name.endswith(".html") and not name.startswith("_"):
                with self.subTest(template=name):
                    with open(os.path.join(templates_dir, name), encoding="utf-8") as handle:
                        self.assertIn('name="viewport"', handle.read())


class ApiDocsFlagTests(unittest.TestCase):
    def test_docs_can_be_disabled_by_environment(self):
        import main
        from fastapi.testclient import TestClient

        try:
            with patch.dict(os.environ, {"ENABLE_API_DOCS": "0"}):
                importlib.reload(main)
                client = TestClient(main.app)
                self.assertEqual(client.get("/openapi.json").status_code, 404)
                self.assertEqual(client.get("/api/health").json(), {"status": "ok"})
                self.assertEqual(client.get("/api/health").headers["X-Frame-Options"], "DENY")
        finally:
            with patch.dict(os.environ, {"ENABLE_API_DOCS": "1"}):
                importlib.reload(main)
        self.assertEqual(TestClient(main.app).get("/openapi.json").status_code, 200)


if __name__ == "__main__":
    unittest.main()
