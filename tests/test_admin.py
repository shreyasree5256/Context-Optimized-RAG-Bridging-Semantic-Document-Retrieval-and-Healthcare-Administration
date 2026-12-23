import io
import os
import re
import sys
import unittest
from html.parser import HTMLParser
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import app as hospital_app  # noqa: E402
import appointments_service as svc  # noqa: E402
from a4_support import HospitalAppTestCase, future_weekday, pdf_bytes  # noqa: E402

ADMIN_CSRF = "test-admin-csrf-token"


class _TagBalance(HTMLParser):
    VOID = {"meta", "input", "br", "hr", "img", "link", "option"}

    def __init__(self):
        super().__init__()
        self.stack = []
        self.errors = []

    def handle_starttag(self, tag, attrs):
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in self.VOID:
            return
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"unexpected </{tag}> (open: {self.stack[-3:]})")
            if tag in self.stack:
                while self.stack and self.stack.pop() != tag:
                    pass
        else:
            self.stack.pop()


class AdminTestCase(HospitalAppTestCase):
    def setUp(self):
        super().setUp()
        self.create_user("patient-a", fullname="Asha Patient")
        self.create_user("patient-b", fullname="Bala Patient")
        self.set_admin(self.client)

    def post(self, path, **data):
        data.setdefault("csrf_token", ADMIN_CSRF)
        return self.client.post(path, data=data)


class DashboardTests(AdminTestCase):
    def test_dashboard_markup_is_balanced_and_has_health_card(self):
        response = self.client.get("/admin_dashboard")
        html = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        checker = _TagBalance()
        checker.feed(html)
        self.assertEqual(checker.errors, [])
        self.assertNotIn("AI Core Online", html)
        self.assertIn("Search index (FAISS)", html)
        self.assertRegex(html, r"loaded</span> · \d+ vectors")
        self.assertIn("Groq <span class=\"ok\">yes</span>", html)
        self.assertIn("Users DB: <span class=\"ok\">reachable", html)
        self.assertNotIn("#SR-", html)
        with patch.dict(os.environ, {"GROQ_API_KEY": "", "GEMINI_API_KEY": ""}):
            degraded = self.client.get("/admin_dashboard").get_data(as_text=True)
        self.assertIn("Attention needed", degraded)

    def test_patient_search_and_pagination(self):
        for index in range(25):
            self.create_user(f"bulk{index:02d}", fullname=f"Bulk Person {index:02d}")
        first = self.client.get("/admin_dashboard").get_data(as_text=True)
        self.assertIn("Page 1 of 2", first)
        second = self.client.get("/admin_dashboard?patients_page=2").get_data(as_text=True)
        self.assertIn("Page 2 of 2", second)
        found = self.client.get("/admin_dashboard?q=asha").get_data(as_text=True)
        self.assertIn("<td>patient-a</td>", found)
        self.assertNotIn("<td>bulk00</td>", found)
        none = self.client.get("/admin_dashboard?q=nobody-zz").get_data(as_text=True)
        self.assertIn("No patients match", none)

    def test_audit_log_viewer_lists_and_paginates(self):
        for index in range(25):
            hospital_app.audit_event("test.event", target=f"t{index}", actor="admin", role="admin")
        page = self.client.get("/admin_dashboard").get_data(as_text=True)
        self.assertIn("test.event", page)
        self.assertIn("t24", page)
        older = self.client.get("/admin_dashboard?audit_page=2").get_data(as_text=True)
        self.assertIn("t0<", older)


class RoleTests(AdminTestCase):
    def test_promote_and_demote_clinician(self):
        patient = hospital_app.app.test_client()
        self.set_patient(patient, "patient-a")
        patient.get("/dashboard")
        with patient.session_transaction() as state:
            self.assertEqual(state["role"], "patient")

        response = self.post("/admin/users/patient-a/role", role="clinician")
        self.assertEqual(response.status_code, 302)
        self.assertEqual(hospital_app.get_user_role("patient-a"), "clinician")
        patient.get("/dashboard")  # role refreshes on the next request
        with patient.session_transaction() as state:
            self.assertEqual(state["role"], "clinician")
        with hospital_app.app.test_request_context():
            from flask import session
            session["user"] = "patient-a"
            session["role"] = "clinician"
            self.assertEqual(hospital_app.current_role(), "clinician")
            session.clear()
            session["admin_logged_in"] = True
            self.assertEqual(hospital_app.current_role(), "admin")
            session.clear()
            self.assertIsNone(hospital_app.current_role())

        self.post("/admin/users/patient-a/role", role="patient")
        self.assertEqual(hospital_app.get_user_role("patient-a"), "patient")
        self.post("/admin/users/patient-a/role", role="admin")  # not assignable
        self.assertEqual(hospital_app.get_user_role("patient-a"), "patient")
        changes = self.audit_rows("role.change")
        self.assertEqual([row["outcome"] for row in changes], ["success", "success"])
        self.assertIn("patient -> clinician", changes[0]["detail"])

    def test_login_sets_role_in_session(self):
        self.create_user("doc", "doc-password", role="clinician")
        client = hospital_app.app.test_client()
        self.assertEqual(self.login(client, "doc", "doc-password").status_code, 302)
        with client.session_transaction() as state:
            self.assertEqual(state["role"], "clinician")
            self.assertEqual(state["user"], "doc")


class AppointmentManagementTests(AdminTestCase):
    def setUp(self):
        super().setUp()
        self.day = future_weekday(4)
        self.a = self.insert_appointment("patient-a", "Cardiology", self.day, "09:00", "T-AAA1")
        self.b = self.insert_appointment("patient-b", "Neurology", self.day, "10:00", "T-BBB1")

    def test_filters_and_status_changes(self):
        by_dept = self.client.get("/admin_dashboard?apt_department=Neurology").get_data(as_text=True)
        self.assertIn("T-BBB1", by_dept)
        self.assertNotIn("T-AAA1", by_dept)
        by_token = self.client.get("/admin_dashboard?apt_q=aaa1").get_data(as_text=True)
        self.assertIn("T-AAA1", by_token)
        self.assertNotIn("T-BBB1", by_token)

        self.post(f"/admin/appointments/{self.a}/status", status="completed")
        self.assertEqual(self.appointment_row(self.a)["status"], "completed")
        completed = self.client.get("/admin_dashboard?apt_status=completed").get_data(as_text=True)
        self.assertIn("T-AAA1", completed)
        self.assertNotIn("T-BBB1", completed)
        self.post(f"/admin/appointments/{self.a}/status", status="bogus")
        self.assertEqual(self.appointment_row(self.a)["status"], "completed")

    def test_admin_cancel_releases_slot_and_blocks_further_changes(self):
        self.post(f"/admin/appointments/{self.b}/cancel")
        row = self.appointment_row(self.b)
        self.assertEqual(row["status"], "cancelled")
        self.assertIn("10:00", svc.get_available_slots("Neurology", self.day))
        self.post(f"/admin/appointments/{self.b}/status", status="booked")
        self.assertEqual(self.appointment_row(self.b)["status"], "cancelled")
        by_date = self.client.get(f"/admin_dashboard?apt_date={self.day}").get_data(as_text=True)
        self.assertIn("T-BBB1", by_date)
        self.assertIn("Cancelled", by_date)

    def test_open_redirect_is_not_followed(self):
        response = self.post(f"/admin/appointments/{self.a}/status", status="checked_in",
                             next="https://evil.example/")
        self.assertNotIn("evil.example", response.headers["Location"])


class DocumentManagementTests(AdminTestCase):
    def _upload_policy(self, text="Visitor parking closes at nine PM sharp."):
        response = self.client.post("/admin_upload", data={
            "csrf_token": ADMIN_CSRF,
            "policy_file": (io.BytesIO(pdf_bytes(text)), "Parking Policy.pdf"),
        }, content_type="multipart/form-data", follow_redirects=True)
        self.assertIn("uploaded and indexed successfully", response.get_data(as_text=True))
        conn = hospital_app.users_db_connection()
        upload_id, source = conn.execute(
            "SELECT id, source FROM uploaded_documents WHERE username=?",
            (hospital_app.HOSPITAL_DOCUMENT_OWNER,),
        ).fetchone()
        conn.close()
        self.assertEqual(source, "hospital_policy")
        return upload_id

    def _vector_texts(self):
        return [doc.page_content for doc in hospital_app.vectorstore.docstore._dict.values()]

    def test_policy_list_reindex_and_delete(self):
        upload_id = self._upload_policy()
        page = self.client.get("/admin_dashboard").get_data(as_text=True)
        self.assertIn("Parking_Policy.pdf", page)
        self.assertIn(f"/admin/documents/{upload_id}/delete", page)
        before = sum("Visitor parking" in text for text in self._vector_texts())

        self.post(f"/admin/documents/{upload_id}/reindex")
        after = sum("Visitor parking" in text for text in self._vector_texts())
        self.assertEqual(before, after)
        self.assertTrue(any(r["outcome"] == "success" for r in self.audit_rows("admin.document_reindex")))

        self.post(f"/admin/documents/{upload_id}/delete")
        self.assertFalse(any("Visitor parking" in text for text in self._vector_texts()))
        conn = hospital_app.users_db_connection()
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM uploaded_documents").fetchone()[0], 0)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM uploaded_chunks").fetchone()[0], 0)
        conn.close()
        self.assertTrue(self.audit_rows("admin.document_delete"))
        self.assertTrue(self.audit_rows("admin.upload"))

    def test_patient_detail_lists_reports_and_admin_can_delete(self):
        response = self.client.post("/admin_upload", data={
            "csrf_token": ADMIN_CSRF, "patient_username": "patient-a",
            "report_file": (io.BytesIO(b"Report: ruby marker."), "lab.txt"),
        }, content_type="multipart/form-data", follow_redirects=True)
        self.assertIn("uploaded and indexed successfully", response.get_data(as_text=True))
        detail = self.client.get("/admin/patients/patient-a").get_data(as_text=True)
        self.assertIn("lab.txt", detail)
        self.assertIn("Hospital staff", detail)
        self.assertNotIn("ruby marker", detail)  # contents are not dumped on the page
        views = self.audit_rows("admin.record_view")
        self.assertEqual(views[-1]["target"], "patient-a")

        upload_id = re.search(r"/admin/documents/([0-9a-f]+)/delete", detail).group(1)
        self.post(f"/admin/documents/{upload_id}/delete", next="/admin/patients/patient-a")
        self.assertIn("No past medical history",
                      hospital_app.get_patient_history_text("patient-a"))
        self.assertEqual(self.client.get("/admin/patients/missing").status_code, 302)

    def test_report_upload_rejects_reserved_or_unknown_owner(self):
        for owner in (hospital_app.HOSPITAL_DOCUMENT_OWNER, "ghost"):
            with self.subTest(owner=owner):
                response = self.client.post("/admin_upload", data={
                    "csrf_token": ADMIN_CSRF, "patient_username": owner,
                    "report_file": (io.BytesIO(b"x"), "r.txt"),
                }, content_type="multipart/form-data", follow_redirects=True)
                self.assertIn("No patient account matches", response.get_data(as_text=True))
        conn = hospital_app.users_db_connection()
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM uploaded_documents").fetchone()[0], 0)
        conn.close()

    def test_uploaded_message_comes_from_database_not_query(self):
        upload_id = self._upload_policy("Cafeteria opens at seven AM.")
        page = self.client.get(f"/admin_dashboard?uploaded={upload_id}").get_data(as_text=True)
        self.assertIn("Parking_Policy.pdf indexed successfully", page)
        bogus = self.client.get("/admin_dashboard?uploaded=<script>").get_data(as_text=True)
        self.assertNotIn("<script> indexed", bogus)


class FastApiAdminGuardTests(HospitalAppTestCase):
    def test_patient_session_cannot_use_admin_upload_apis(self):
        import main
        from fastapi.testclient import TestClient

        self.create_user("patient-a", "pw-12345678")
        client = TestClient(main.app)
        page = client.get("/login")
        token = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
        client.post("/login", data={"username": "patient-a", "password": "pw-12345678",
                                    "csrf_token": token})
        chat = client.get("/chat")
        csrf = re.search(r'<meta name="csrf-token" content="([^"]+)"', chat.text).group(1)
        for endpoint in ("/api/upload_policy", "/api/upload_report"):
            with self.subTest(endpoint=endpoint):
                response = client.post(
                    endpoint, headers={"X-CSRF-Token": csrf},
                    data={"patient_username": "patient-a"},
                    files={"file": ("p.pdf", b"%PDF-1.4", "application/pdf")},
                )
                self.assertEqual(response.status_code, 401)
        booked = client.post("/api/book_appointment", headers={"X-CSRF-Token": csrf}, json={
            "department": "General Medicine", "appointment_date": future_weekday(),
            "time_slot": "11:00"})
        self.assertEqual(booked.status_code, 200)
        self.assertTrue(any(r["outcome"] == "success" for r in self.audit_rows("appointment.book")))
        cap = None
        with patch.dict(os.environ, {"APPOINTMENT_MAX_ACTIVE_BOOKINGS": "1"}):
            cap = client.post("/api/book_appointment", headers={"X-CSRF-Token": csrf}, json={
                "department": "Cardiology", "appointment_date": future_weekday(),
                "time_slot": "11:30"})
        self.assertEqual(cap.status_code, 409)
        client.close()


if __name__ == "__main__":
    unittest.main()
