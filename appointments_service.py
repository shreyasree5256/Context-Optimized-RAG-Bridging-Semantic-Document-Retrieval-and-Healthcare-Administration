"""Single source of truth for appointment booking, status and verification.

Used by the Flask app (app.py), the FastAPI layer (main.py) and the chat
assistant.  All functions take an optional ``db_path``; when omitted the path
configured on the running ``app`` module (``app.APPOINTMENTS_DB_PATH``) is used
so test patches of that attribute apply everywhere, falling back to the
APPOINTMENTS_DB_PATH / APPOINTMENTS_DATABASE_URL environment variables.

Cancellation keeps the row (status='cancelled').  The legacy table has
UNIQUE(doctor, appointment_date, appointment_time) and
UNIQUE(username, appointment_date, appointment_time) constraints that cannot be
dropped without rebuilding the table, so a cancelled row moves its time into
``cancelled_time`` and sets ``appointment_time`` to NULL (SQLite treats NULLs
as distinct in UNIQUE indexes), which releases the slot while keeping history.
Always read the display time as COALESCE(appointment_time, cancelled_time) —
the helpers below do that for you.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import sys
from datetime import date, datetime, timedelta

DEPARTMENTS = (
    "General Medicine",
    "Cardiology",
    "Orthopedics",
    "Neurology",
    "Pediatrics",
)
STATUSES = ("booked", "checked_in", "completed", "cancelled", "no_show")
ACTIVE_STATUSES = ("booked", "checked_in")
STATUS_LABELS = {
    "booked": "Booked",
    "checked_in": "Checked in",
    "completed": "Completed",
    "cancelled": "Cancelled",
    "no_show": "No-show",
}
TOKEN_PATTERN = re.compile(r"^(T-[A-Z0-9]{4}|SR-\d{4,})$")
TOKEN_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
QR_PREFIX = "SUNRISE-APPT"
QR_VERSION = "v1"
CANCEL_NOTICE_HOURS = 24
BUSY_TIMEOUT_MS = 5000


class BookingError(Exception):
    """A booking request that cannot be fulfilled; ``message`` is user-safe."""

    def __init__(self, code, message, http_status=422):
        super().__init__(message)
        self.code = code
        self.message = message
        self.http_status = http_status


# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------

def list_departments() -> list[str]:
    return list(DEPARTMENTS)


def booking_horizon_days() -> int:
    return _env_int("APPOINTMENT_BOOKING_HORIZON_DAYS", 60, minimum=1)


def max_active_bookings() -> int:
    return _env_int("APPOINTMENT_MAX_ACTIVE_BOOKINGS", 3, minimum=1)


def _env_int(name, default, minimum=0):
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return max(minimum, value)


def _configured_path():
    path = os.getenv("APPOINTMENTS_DB_PATH")
    if path:
        return path
    url = os.getenv("APPOINTMENTS_DATABASE_URL")
    if url and url.startswith("sqlite:///"):
        return url[len("sqlite:///"):]
    return "appointments.db"


def default_db_path():
    app_module = sys.modules.get("app")
    path = getattr(app_module, "APPOINTMENTS_DB_PATH", None) if app_module else None
    return path or _configured_path()


def connect(db_path=None):
    conn = sqlite3.connect(db_path or default_db_path(), timeout=BUSY_TIMEOUT_MS / 1000)
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
    return conn


# ----------------------------------------------------------------------
# Schema (additive, idempotent)
# ----------------------------------------------------------------------

def init_schema(db_path=None):
    conn = sqlite3.connect(db_path or default_db_path(), timeout=BUSY_TIMEOUT_MS / 1000)
    try:
        conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
        try:
            conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError:
            pass
        conn.execute("""
        CREATE TABLE IF NOT EXISTS appointments(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT,
            doctor TEXT,
            appointment_date TEXT,
            appointment_time TEXT,
            token_number TEXT,

            UNIQUE(doctor, appointment_date, appointment_time),
            UNIQUE(username, appointment_date, appointment_time),
            UNIQUE(token_number)
        )
        """)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(appointments)")}
        if "token_number" not in columns:
            conn.execute("ALTER TABLE appointments ADD COLUMN token_number TEXT")
        if "status" not in columns:
            conn.execute(
                "ALTER TABLE appointments ADD COLUMN status TEXT NOT NULL DEFAULT 'booked'"
            )
        if "created_at" not in columns:
            conn.execute("ALTER TABLE appointments ADD COLUMN created_at TEXT")
        if "cancelled_at" not in columns:
            conn.execute("ALTER TABLE appointments ADD COLUMN cancelled_at TEXT")
        if "cancelled_time" not in columns:
            conn.execute("ALTER TABLE appointments ADD COLUMN cancelled_time TEXT")
        if "status_updated_at" not in columns:
            conn.execute("ALTER TABLE appointments ADD COLUMN status_updated_at TEXT")
        conn.execute(
            "UPDATE appointments SET token_number='SR-' || printf('%04d', id) "
            "WHERE token_number IS NULL"
        )
        conn.execute(
            "UPDATE appointments SET status='booked' "
            "WHERE status IS NULL OR status NOT IN "
            "('booked','checked_in','completed','cancelled','no_show')"
        )
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_appointments_token "
            "ON appointments(token_number)"
        )
        conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_appointments_doctor_slot "
            "ON appointments(doctor, appointment_date, appointment_time)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_appointments_user_date "
            "ON appointments(username, appointment_date)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_appointments_status_date "
            "ON appointments(status, appointment_date)"
        )
        conn.commit()
    finally:
        conn.close()


# ----------------------------------------------------------------------
# Slots and validation
# ----------------------------------------------------------------------

def generate_slots() -> list[str]:
    slots = []
    for start, end in (("09:00", "13:00"), ("14:00", "18:00")):
        current = datetime.strptime(start, "%H:%M")
        stop = datetime.strptime(end, "%H:%M")
        while current < stop:
            slots.append(current.strftime("%H:%M"))
            current += timedelta(minutes=30)
    return slots


def max_booking_date(today=None) -> date:
    return (today or date.today()) + timedelta(days=booking_horizon_days())


def date_problem(date_str, today=None):
    """Return a user-facing reason the date cannot be booked, or None."""
    today = today or date.today()
    try:
        appointment_date = datetime.strptime(str(date_str or ""), "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return "Choose a future date that is not a Sunday."
    if appointment_date < today or appointment_date.weekday() == 6:
        return "Choose a future date that is not a Sunday."
    if appointment_date > max_booking_date(today):
        return (
            f"Appointments can be booked up to {booking_horizon_days()} days in advance."
        )
    return None


def is_valid_appointment_date(date_str, today=None) -> bool:
    return date_problem(date_str, today=today) is None


def get_available_slots(department, date_str, db_path=None, now=None) -> list[str]:
    now = now or datetime.now()
    if department not in DEPARTMENTS or date_problem(date_str, today=now.date()):
        return []
    conn = connect(db_path)
    try:
        booked = {
            row[0]
            for row in conn.execute(
                "SELECT appointment_time FROM appointments "
                "WHERE doctor=? AND appointment_date=? AND appointment_time IS NOT NULL",
                (department, date_str),
            )
        }
    finally:
        conn.close()
    today_str = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H:%M")
    return [
        slot
        for slot in generate_slots()
        if slot not in booked and (date_str > today_str or slot > current_time)
    ]


def generate_token() -> str:
    return "T-" + "".join(secrets.choice(TOKEN_ALPHABET) for _ in range(4))


def normalize_token(token):
    value = str(token or "").strip().upper().lstrip("#")
    return value if TOKEN_PATTERN.match(value) else None


# ----------------------------------------------------------------------
# Reads
# ----------------------------------------------------------------------

_SELECT = """
    SELECT id, username, doctor, appointment_date,
           COALESCE(appointment_time, cancelled_time) AS display_time,
           token_number, status, created_at, cancelled_at, status_updated_at
    FROM appointments
"""


def _row_to_dict(row):
    status = row["status"] or "booked"
    return {
        "id": row["id"],
        "username": row["username"],
        "department": row["doctor"],
        "date": row["appointment_date"],
        "time": row["display_time"],
        "token": row["token_number"],
        "status": status,
        "status_label": STATUS_LABELS.get(status, status),
        "created_at": row["created_at"],
        "cancelled_at": row["cancelled_at"],
        "status_updated_at": row["status_updated_at"],
    }


def get_appointment(appointment_id, username=None, db_path=None):
    conn = connect(db_path)
    try:
        if username is None:
            row = conn.execute(_SELECT + " WHERE id=?", (appointment_id,)).fetchone()
        else:
            row = conn.execute(
                _SELECT + " WHERE id=? AND username=?", (appointment_id, username)
            ).fetchone()
    finally:
        conn.close()
    return _row_to_dict(row) if row else None


def list_upcoming_appointments(username: str, db_path=None, now=None) -> list[dict]:
    """Active (booked / checked-in) appointments that have not started yet.

    Keys: id, department, date, time, token, status (plus status_label,
    username, created_at, cancelled_at, status_updated_at).
    """
    now = now or datetime.now()
    today = now.strftime("%Y-%m-%d")
    current_time = now.strftime("%H:%M")
    conn = connect(db_path)
    try:
        rows = conn.execute(
            _SELECT
            + """
            WHERE username=? AND status IN ('booked','checked_in')
              AND appointment_time IS NOT NULL
              AND (appointment_date > ? OR (appointment_date = ? AND appointment_time > ?))
            ORDER BY appointment_date ASC, appointment_time ASC, id ASC
            """,
            (username, today, today, current_time),
        ).fetchall()
    finally:
        conn.close()
    return [_row_to_dict(row) for row in rows]


def list_patient_appointments(username, db_path=None) -> list[dict]:
    conn = connect(db_path)
    try:
        rows = conn.execute(
            _SELECT
            + """
            WHERE username=?
            ORDER BY appointment_date DESC, display_time DESC, id DESC
            """,
            (username,),
        ).fetchall()
    finally:
        conn.close()
    return [_row_to_dict(row) for row in rows]


def list_appointments(
    date_value=None,
    department=None,
    status=None,
    username_query=None,
    page=1,
    per_page=25,
    db_path=None,
):
    clauses, params = [], []
    if date_value:
        clauses.append("appointment_date=?")
        params.append(date_value)
    if department:
        clauses.append("doctor=?")
        params.append(department)
    if status:
        clauses.append("status=?")
        params.append(status)
    if username_query:
        clauses.append("(username LIKE ? ESCAPE '\\' OR token_number LIKE ? ESCAPE '\\')")
        pattern = "%" + _escape_like(username_query) + "%"
        params.extend([pattern, pattern.upper()])
    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    page = max(1, int(page or 1))
    conn = connect(db_path)
    try:
        total = conn.execute(
            "SELECT COUNT(*) FROM appointments" + where, params
        ).fetchone()[0]
        rows = conn.execute(
            _SELECT
            + where
            + " ORDER BY appointment_date DESC, display_time DESC, id DESC LIMIT ? OFFSET ?",
            [*params, per_page, (page - 1) * per_page],
        ).fetchall()
    finally:
        conn.close()
    return [_row_to_dict(row) for row in rows], total


def count_for_date(date_value, db_path=None, active_only=True):
    conn = connect(db_path)
    try:
        if active_only:
            return conn.execute(
                "SELECT COUNT(*) FROM appointments WHERE appointment_date=? "
                "AND status != 'cancelled'",
                (date_value,),
            ).fetchone()[0]
        return conn.execute(
            "SELECT COUNT(*) FROM appointments WHERE appointment_date=?", (date_value,)
        ).fetchone()[0]
    finally:
        conn.close()


def _escape_like(value):
    return str(value).replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def verify_token(token: str, db_path=None) -> dict | None:
    """Look up an appointment by token (T-XXXX or legacy SR-####).

    Accepts a bare token or a QR payload (the token is extracted; the QR
    signature is NOT checked here — use ``verify_qr_payload`` for that).
    Returns the appointment dict (includes ``username``; callers must enforce
    ownership) or None when the token is malformed or unknown.
    """
    text = str(token or "").strip()
    if text.upper().startswith(QR_PREFIX + "|"):
        parts = text.split("|")
        text = parts[2] if len(parts) >= 3 else ""
    normalized = normalize_token(text)
    if not normalized:
        return None
    conn = connect(db_path)
    try:
        row = conn.execute(_SELECT + " WHERE token_number=?", (normalized,)).fetchone()
    finally:
        conn.close()
    return _row_to_dict(row) if row else None


# ----------------------------------------------------------------------
# Writes
# ----------------------------------------------------------------------

def _count_active_future(conn, username, today_str):
    return conn.execute(
        """
        SELECT COUNT(*) FROM appointments
        WHERE username=? AND status IN ('booked','checked_in')
          AND appointment_time IS NOT NULL AND appointment_date >= ?
        """,
        (username, today_str),
    ).fetchone()[0]


def book_appointment(username, department, date_value, time_value, db_path=None, now=None):
    """Book a slot.  Returns the appointment dict; raises BookingError."""
    now = now or datetime.now()
    department = str(department or "").strip()
    if department not in DEPARTMENTS:
        raise BookingError("department", "Please select a valid department.", 422)
    date_str = (
        date_value.isoformat() if isinstance(date_value, date) else str(date_value or "").strip()
    )
    problem = date_problem(date_str, today=now.date())
    if problem:
        code = "horizon" if "in advance" in problem else "date"
        raise BookingError(code, problem, 422)
    time_str = str(time_value or "").strip()
    if time_str not in generate_slots():
        raise BookingError("time", "Choose a valid appointment time.", 422)
    if date_str == now.strftime("%Y-%m-%d") and time_str <= now.strftime("%H:%M"):
        raise BookingError("time", "Choose a future appointment time.", 422)

    limit = max_active_bookings()
    today_str = now.strftime("%Y-%m-%d")
    created_at = now.strftime("%Y-%m-%d %H:%M:%S")
    conn = connect(db_path)
    conn.isolation_level = None
    try:
        for _attempt in range(5):
            token = generate_token()
            conn.execute("BEGIN IMMEDIATE")
            try:
                active = _count_active_future(conn, username, today_str)
                if active >= limit:
                    conn.execute("ROLLBACK")
                    raise BookingError(
                        "limit",
                        f"You already have {active} upcoming appointment(s), the maximum "
                        f"allowed is {limit}. Cancel one before booking another.",
                        409,
                    )
                cursor = conn.execute(
                    """
                    INSERT INTO appointments(
                        username, doctor, appointment_date, appointment_time,
                        token_number, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, 'booked', ?)
                    """,
                    (username, department, date_str, time_str, token, created_at),
                )
                conn.execute("COMMIT")
                return {
                    "id": cursor.lastrowid,
                    "username": username,
                    "department": department,
                    "date": date_str,
                    "time": time_str,
                    "token": token,
                    "status": "booked",
                    "status_label": STATUS_LABELS["booked"],
                    "created_at": created_at,
                }
            except sqlite3.IntegrityError:
                conn.execute("ROLLBACK")
                slot_taken = conn.execute(
                    "SELECT 1 FROM appointments WHERE doctor=? AND appointment_date=? "
                    "AND appointment_time=?",
                    (department, date_str, time_str),
                ).fetchone()
                if slot_taken:
                    raise BookingError(
                        "conflict", "That appointment slot is already booked.", 409
                    )
                own_slot = conn.execute(
                    "SELECT 1 FROM appointments WHERE username=? AND appointment_date=? "
                    "AND appointment_time=?",
                    (username, date_str, time_str),
                ).fetchone()
                if own_slot:
                    raise BookingError(
                        "conflict", "You already have an appointment at that time.", 409
                    )
                # Token collision: retry with a new token.
        raise BookingError(
            "token", "Could not allocate a unique appointment token. Please retry.", 503
        )
    finally:
        conn.close()


def cancel_appointment(
    appointment_id,
    username=None,
    enforce_notice=True,
    db_path=None,
    now=None,
):
    """Cancel (status='cancelled') and release the slot.

    ``username`` restricts the lookup to that patient (IDOR protection).
    Returns (ok, message, appointment_dict_or_None).
    """
    now = now or datetime.now()
    appointment = get_appointment(appointment_id, username=username, db_path=db_path)
    if not appointment:
        return False, "Appointment not found.", None
    allowed = ("booked",) if enforce_notice else ACTIVE_STATUSES
    if appointment["status"] not in allowed:
        return False, (
            f"This appointment is {appointment['status_label'].lower()} and cannot be cancelled."
        ), appointment
    if enforce_notice:
        try:
            starts_at = datetime.strptime(
                f"{appointment['date']} {appointment['time']}", "%Y-%m-%d %H:%M"
            )
        except (TypeError, ValueError):
            return False, "This appointment cannot be cancelled online.", appointment
        if starts_at - now <= timedelta(hours=CANCEL_NOTICE_HOURS):
            return False, (
                f"Appointments cannot be cancelled within {CANCEL_NOTICE_HOURS} hours "
                "of the visit. Please contact the hospital."
            ), appointment
    stamp = now.strftime("%Y-%m-%d %H:%M:%S")
    conn = connect(db_path)
    try:
        cursor = conn.execute(
            """
            UPDATE appointments
            SET status='cancelled', cancelled_at=?, status_updated_at=?,
                cancelled_time=COALESCE(appointment_time, cancelled_time),
                appointment_time=NULL
            WHERE id=? AND status=?
            """,
            (stamp, stamp, appointment["id"], appointment["status"]),
        )
        conn.commit()
    finally:
        conn.close()
    if cursor.rowcount != 1:
        return False, "The appointment changed while cancelling. Refresh and retry.", appointment
    appointment.update(status="cancelled", status_label=STATUS_LABELS["cancelled"], cancelled_at=stamp)
    return True, "Appointment cancelled and the slot was released.", appointment


def update_status(appointment_id, new_status, db_path=None, now=None):
    """Admin status change.  Returns (ok, message, appointment_or_None)."""
    if new_status not in STATUSES:
        return False, "Unknown appointment status.", None
    if new_status == "cancelled":
        return cancel_appointment(
            appointment_id, enforce_notice=False, db_path=db_path, now=now
        )
    appointment = get_appointment(appointment_id, db_path=db_path)
    if not appointment:
        return False, "Appointment not found.", None
    if appointment["status"] == "cancelled":
        return False, "Cancelled appointments cannot be changed; book a new one.", appointment
    if appointment["status"] == new_status:
        return True, f"Appointment is already {STATUS_LABELS[new_status].lower()}.", appointment
    stamp = (now or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    conn = connect(db_path)
    try:
        conn.execute(
            "UPDATE appointments SET status=?, status_updated_at=? WHERE id=? AND status != 'cancelled'",
            (new_status, stamp, appointment["id"]),
        )
        conn.commit()
    finally:
        conn.close()
    appointment.update(status=new_status, status_label=STATUS_LABELS[new_status], status_updated_at=stamp)
    return True, f"Appointment {appointment['token']} marked {STATUS_LABELS[new_status].lower()}.", appointment


# ----------------------------------------------------------------------
# QR signatures
# ----------------------------------------------------------------------

def _qr_key(secret):
    secret_bytes = secret.encode("utf-8") if isinstance(secret, str) else bytes(secret)
    return hmac.new(secret_bytes, b"sunrise-appointment-qr-v1", hashlib.sha256).digest()


def sign_token(token, secret) -> str:
    return hmac.new(
        _qr_key(secret), str(token).encode("utf-8"), hashlib.sha256
    ).hexdigest()[:32]


def build_qr_payload(token, secret) -> str:
    return f"{QR_PREFIX}|{QR_VERSION}|{token}|{sign_token(token, secret)}"


def parse_verification_input(text, secret):
    """Parse what the front desk typed or scanned.

    Returns dict(token, signed, signature_valid, error).  ``signed`` is True
    for a QR payload; ``signature_valid`` is None for a bare token.
    """
    value = str(text or "").strip()
    if value.upper().startswith(QR_PREFIX + "|"):
        parts = value.split("|")
        if len(parts) != 4 or parts[1] != QR_VERSION:
            return {"token": None, "signed": True, "signature_valid": False,
                    "error": "The QR code format is not recognised."}
        token = normalize_token(parts[2])
        if not token:
            return {"token": None, "signed": True, "signature_valid": False,
                    "error": "The QR code does not contain a valid token."}
        valid = hmac.compare_digest(
            sign_token(token, secret).encode("ascii"),
            parts[3].strip().lower().encode("utf-8", "replace"),
        )
        return {"token": token, "signed": True, "signature_valid": valid,
                "error": None if valid else "QR signature is invalid. The slip may be forged or altered."}
    token = normalize_token(value)
    if not token:
        return {"token": None, "signed": False, "signature_valid": None,
                "error": "Enter a token such as T-AB12 (or legacy SR-0001) or scan the QR code."}
    return {"token": token, "signed": False, "signature_valid": None, "error": None}


def verify_qr_payload(payload, secret, db_path=None):
    """Return (appointment_or_None, parsed) after checking the QR signature."""
    parsed = parse_verification_input(payload, secret)
    if not parsed["token"] or parsed["signature_valid"] is False:
        return None, parsed
    return verify_token(parsed["token"], db_path=db_path), parsed
