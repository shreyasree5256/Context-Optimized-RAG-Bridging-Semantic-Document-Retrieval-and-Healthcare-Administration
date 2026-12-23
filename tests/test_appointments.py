import io
import os
import sqlite3
import sys
import tempfile
import unittest
from datetime import date, datetime, timedelta
from unittest.mock import patch

from PyPDF2 import PdfReader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import app as hospital_app  # noqa: E402
import appointments_service as svc  # noqa: E402
from a4_support import HospitalAppTestCase, future_weekday  # noqa: E402


def sunday_ahead():
    day = date.today() + timedelta(days=1)
    while day.weekday() != 6:
        day += timedelta(days=1)
    return day.isoformat()


class SchemaMigrationTests(unittest.TestCase):
    def test_legacy_table_gets_additive_status_columns_idempotently(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "legacy.db")
            conn = sqlite3.connect(path)
            conn.execute("""
                CREATE TABLE appointments(
                    id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, doctor TEXT,
                    appointment_date TEXT, appointment_time TEXT, token_number TEXT,
                    UNIQUE(doctor, appointment_date, appointment_time),
                    UNIQUE(username, appointment_date, appointment_time),
                    UNIQUE(token_number))
            """)
            conn.execute("INSERT INTO appointments(username, doctor, appointment_date, "
                         "appointment_time, token_number) VALUES ('old','Cardiology',"
                         "'2026-01-05','09:00',NULL)")
            conn.commit()
            conn.close()

            svc.init_schema(path)
            svc.init_schema(path)  # idempotent

            conn = sqlite3.connect(path)
            columns = {row[1] for row in conn.execute("PRAGMA table_info(appointments)")}
            row = conn.execute("SELECT status, token_number FROM appointments").fetchone()
            journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
            indexes = {row[1] for row in conn.execute("PRAGMA index_list(appointments)")}
            conn.close()
            self.assertTrue({"status", "created_at", "cancelled_at", "cancelled_time"} <= columns)
            self.assertEqual(row, ("booked", "SR-0001"))
            self.assertEqual(journal.lower(), "wal")
            self.assertIn("idx_appointments_user_date", indexes)
            self.assertEqual(svc.verify_token("sr-0001", db_path=path)["username"], "old")


class DepartmentTests(HospitalAppTestCase):
    def test_single_department_source_includes_general_medicine(self):
        departments = svc.list_departments()
        self.assertIn("General Medicine", departments)
        self.assertEqual(hospital_app.APPOINTMENT_DEPARTMENTS, set(departments))
        self.create_user("patient-a")
        self.set_patient(self.client, "patient-a")
        page = self.client.get("/appointment").get_data(as_text=True)
        for department in departments:
            self.assertIn(f'value="{department}"', page)

        import main
        from pydantic import ValidationError

        main.AppointmentRequest(department="General Medicine",
                                appointment_date=future_weekday(), time_slot="09:00")
        with self.assertRaises(ValidationError):
            main.AppointmentRequest(department="Dermatology",
                                    appointment_date=future_weekday(), time_slot="09:00")


class BookingRuleTests(HospitalAppTestCase):
    def setUp(self):
        super().setUp()
        for name in ("patient-a", "patient-b"):
            self.create_user(name)
        self.set_patient(self.client, "patient-a")

    def book(self, client=None, department="Cardiology", day=None, time="09:00",
             csrf="test-csrf-token"):
        return (client or self.client).post("/book_slot", data={
            "doctor": department, "date": day or future_weekday(), "time": time,
            "csrf_token": csrf,
        })

    def test_booking_sets_status_and_created_at_and_audits(self):
        response = self.book(department="General Medicine")
        self.assertEqual(response.status_code, 302)
        conn = self.appointments_conn()
        row = dict(conn.execute("SELECT * FROM appointments").fetchone())
        conn.close()
        self.assertEqual(row["status"], "booked")
        self.assertTrue(row["created_at"])
        self.assertRegex(row["token_number"], r"^T-[A-Z0-9]{4}$")
        self.assertTrue(any(r["outcome"] == "success" for r in self.audit_rows("appointment.book")))
        dashboard = self.client.get(response.headers["Location"]).get_data(as_text=True)
        self.assertIn("Appointment confirmed", dashboard)

    def test_double_booking_is_rejected(self):
        day = future_weekday()
        self.assertEqual(self.book(day=day).status_code, 302)
        other = hospital_app.app.test_client()
        self.set_patient(other, "patient-b", csrf="csrf-b")
        clash = self.book(client=other, day=day, csrf="csrf-b")
        self.assertEqual(clash.status_code, 200)
        self.assertIn("Slot already booked", clash.get_data(as_text=True))
        with self.assertRaises(svc.BookingError) as caught:
            svc.book_appointment("patient-a", "Neurology", day, "09:00")
        self.assertEqual(caught.exception.code, "conflict")
        self.assertEqual(caught.exception.http_status, 409)

    def test_active_booking_cap(self):
        with patch.dict(os.environ, {"APPOINTMENT_MAX_ACTIVE_BOOKINGS": "2"}):
            self.assertEqual(self.book(time="09:00").status_code, 302)
            self.assertEqual(self.book(time="09:30").status_code, 302)
            third = self.book(time="10:00")
            self.assertEqual(third.status_code, 200)
            self.assertIn("maximum allowed is 2", third.get_data(as_text=True))
            # Cancelled bookings do not count against the cap.
            conn = self.appointments_conn()
            first_id = conn.execute("SELECT id FROM appointments ORDER BY id").fetchone()[0]
            conn.close()
            svc.cancel_appointment(first_id, enforce_notice=False)
            self.assertEqual(self.book(time="10:00").status_code, 302)

    def test_booking_horizon_and_sunday_and_past_rules(self):
        far = date.today() + timedelta(days=svc.booking_horizon_days() + 3)
        while far.weekday() == 6:
            far += timedelta(days=1)
        response = self.book(day=far.isoformat())
        self.assertIn("days in advance", response.get_data(as_text=True))
        with patch.dict(os.environ, {"APPOINTMENT_BOOKING_HORIZON_DAYS": "400"}):
            self.assertEqual(self.book(day=far.isoformat()).status_code, 302)
        sunday = self.book(day=sunday_ahead(), time="10:00")
        self.assertIn("not a Sunday", sunday.get_data(as_text=True))
        past = self.book(day="2000-01-03", time="11:00")
        self.assertIn("slot is unavailable", past.get_data(as_text=True))
        self.assertEqual(svc.get_available_slots("Cardiology", sunday_ahead()), [])
        with self.assertRaises(svc.BookingError):
            svc.book_appointment("patient-a", "Cardiology", future_weekday(), "08:15")

    def test_today_slots_exclude_past_times(self):
        now = datetime(2030, 1, 7, 12, 10)  # a Monday
        slots = svc.get_available_slots("Cardiology", "2030-01-07", now=now)
        self.assertNotIn("12:00", slots)
        self.assertIn("14:00", slots)


class CancellationTests(HospitalAppTestCase):
    def setUp(self):
        super().setUp()
        self.create_user("patient-a")
        self.set_patient(self.client, "patient-a")
        self.day = future_weekday(5)
        self.appointment_id = self.insert_appointment("patient-a", day=self.day, time="10:00")

    def test_get_shows_confirmation_and_post_sets_cancelled_status(self):
        confirm = self.client.get(f"/cancel_appointment/{self.appointment_id}")
        self.assertEqual(confirm.status_code, 200)
        self.assertIn('method="POST"', confirm.get_data(as_text=True))
        self.assertEqual(self.appointment_row(self.appointment_id)["status"], "booked")

        response = self.client.post(f"/cancel_appointment/{self.appointment_id}",
                                    data={"csrf_token": "test-csrf-token"},
                                    follow_redirects=True)
        self.assertIn("Appointment cancelled", response.get_data(as_text=True))
        row = self.appointment_row(self.appointment_id)
        self.assertEqual(row["status"], "cancelled")
        self.assertIsNone(row["appointment_time"])
        self.assertEqual(row["cancelled_time"], "10:00")
        self.assertTrue(row["cancelled_at"])
        # History keeps the row and shows it as cancelled; the slot is free again.
        history = self.client.get("/patient_history").get_data(as_text=True)
        self.assertIn("Cancelled", history)
        self.assertIn("10:00", history)
        self.assertIn("10:00", svc.get_available_slots("Cardiology", self.day))
        rebooked = svc.book_appointment("patient-a", "Cardiology", self.day, "10:00")
        self.assertEqual(rebooked["status"], "booked")
        self.assertTrue(self.audit_rows("appointment.cancel"))

    def test_cannot_cancel_within_24_hours_or_twice(self):
        soon = datetime.now() + timedelta(hours=3)
        ok, message, _ = svc.cancel_appointment(
            self.appointment_id, username="patient-a",
            now=datetime.strptime(f"{self.day} 10:00", "%Y-%m-%d %H:%M") - timedelta(hours=3),
        )
        self.assertFalse(ok)
        self.assertIn("24 hours", message)
        self.assertTrue(soon)
        ok, _, _ = svc.cancel_appointment(self.appointment_id, username="patient-a")
        self.assertTrue(ok)
        ok, message, _ = svc.cancel_appointment(self.appointment_id, username="patient-a")
        self.assertFalse(ok)
        self.assertIn("cancelled", message)

    def test_upcoming_list_contract_keys_and_excludes_cancelled(self):
        upcoming = svc.list_upcoming_appointments("patient-a")
        self.assertEqual(len(upcoming), 1)
        for key in ("id", "department", "date", "time", "token", "status"):
            self.assertIn(key, upcoming[0])
        svc.cancel_appointment(self.appointment_id, enforce_notice=False)
        self.assertEqual(svc.list_upcoming_appointments("patient-a"), [])
        dashboard = self.client.get("/dashboard").get_data(as_text=True)
        self.assertIn("No upcoming appointments", dashboard)


class QrAndVerificationTests(HospitalAppTestCase):
    def setUp(self):
        super().setUp()
        self.create_user("patient-a", fullname="Asha Patient")
        self.set_patient(self.client, "patient-a")
        self.appointment_id = self.insert_appointment(
            "patient-a", day=date.today().isoformat() if date.today().weekday() != 6
            else future_weekday(1), time="17:30", token="T-QR12")

    def test_signature_valid_and_tampered(self):
        payload = svc.build_qr_payload("T-QR12", "secret-one")
        parsed = svc.parse_verification_input(payload, "secret-one")
        self.assertTrue(parsed["signature_valid"])
        self.assertEqual(parsed["token"], "T-QR12")
        self.assertFalse(svc.parse_verification_input(payload, "other-secret")["signature_valid"])
        tampered_token = payload.replace("T-QR12", "T-QR13")
        self.assertFalse(svc.parse_verification_input(tampered_token, "secret-one")["signature_valid"])
        tampered_sig = payload[:-1] + ("0" if payload[-1] != "0" else "1")
        self.assertFalse(svc.parse_verification_input(tampered_sig, "secret-one")["signature_valid"])
        self.assertFalse(svc.parse_verification_input("SUNRISE-APPT|v1|T-QR12|ü", "s")["signature_valid"])
        appointment, _ = svc.verify_qr_payload(payload, "secret-one")
        self.assertEqual(appointment["id"], self.appointment_id)
        appointment, parsed = svc.verify_qr_payload(tampered_sig, "secret-one")
        self.assertIsNone(appointment)

    def test_verify_token_formats(self):
        self.assertEqual(svc.verify_token("t-qr12")["id"], self.appointment_id)
        self.assertEqual(svc.verify_token("#T-QR12")["id"], self.appointment_id)
        self.assertIsNone(svc.verify_token("T-ZZZZ"))
        self.assertIsNone(svc.verify_token("DROP TABLE"))
        self.assertIsNone(svc.verify_token(None))

    def test_slip_contains_qr_image(self):
        slip = self.client.get(f"/download_slip/{self.appointment_id}")
        self.assertEqual(slip.status_code, 200)
        page = PdfReader(io.BytesIO(slip.data)).pages[0]
        self.assertIn("Token Number: T-QR12", page.extract_text())
        xobjects = page["/Resources"]["/XObject"]
        self.assertTrue(any(xobjects[name]["/Subtype"] == "/Image" for name in xobjects))

    def test_admin_verify_page_checks_signature_and_marks_check_in(self):
        admin = hospital_app.app.test_client()
        self.set_admin(admin)
        payload = hospital_app.appointment_qr_payload("T-QR12")
        page = admin.post("/admin/verify", data={
            "code": payload, "csrf_token": "test-admin-csrf-token"}).get_data(as_text=True)
        self.assertIn("Signature valid", page)
        self.assertIn("Asha Patient", page)
        forged = admin.post("/admin/verify", data={
            "code": payload[:-4] + "abcd", "csrf_token": "test-admin-csrf-token"},
        ).get_data(as_text=True)
        self.assertIn("Not verified", forged)
        self.assertIn("signature is invalid", forged)
        manual = admin.get("/admin/verify?code=T-QR12").get_data(as_text=True)
        self.assertIn("Manual token lookup", manual)

        admin.post(f"/admin/appointments/{self.appointment_id}/status", data={
            "status": "checked_in", "csrf_token": "test-admin-csrf-token",
            "next": "/admin/verify?code=T-QR12"})
        self.assertEqual(self.appointment_row(self.appointment_id)["status"], "checked_in")
        self.assertTrue(self.audit_rows("admin.verify"))
        self.assertTrue(self.audit_rows("appointment.status"))


if __name__ == "__main__":
    unittest.main()
