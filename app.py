import hashlib
import io
import math
import re
import json
import os
import secrets
import sqlite3
import threading
import uuid
from functools import lru_cache
from urllib.parse import quote
from werkzeug.utils import secure_filename
import bleach
from flask import (
    Flask,
    abort,
    flash,
    get_flashed_messages,
    jsonify,
    render_template,
    request,
    redirect,
    session,
    url_for,
    send_file,
)
import appointments_service
import security
from appointments_service import BookingError
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from markdown_it import MarkdownIt
from markupsafe import Markup
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
from medical_highlighting import (
    ALLOWED_HIGHLIGHT_CLASSES,
    MedicalHighlightingUnavailable,
    highlight_html_text_nodes,
    is_allowed_highlight_attribute,
    preload_models,
)
from llm_provider import classify_error, error_status_code, provider_health
import citations
from rag_engine import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    DOCUMENT_ANSWER_LABEL,
    HOSPITAL_UNAVAILABLE_LABEL,
    NO_PATIENT_HISTORY,
    PATIENT_HISTORY_UNAVAILABLE,
    answer_with_rag,
)
from upload_rag import (
    SUPPORTED_DOCUMENT_EXTENSIONS,
    SUPPORTED_IMAGE_EXTENSIONS,
    UploadProcessingError,
    UserScopedRetriever,
    extract_upload_documents,
    extract_upload_documents_and_text,
)

load_dotenv()

app = Flask(__name__)
os.makedirs(app.instance_path, exist_ok=True)
secret_key = os.getenv("FLASK_SECRET_KEY")
if not secret_key:
    secret_key_path = os.path.join(app.instance_path, "flask_secret_key")
    try:
        with open(secret_key_path, "x", encoding="utf-8") as secret_file:
            secret_file.write(secrets.token_hex(32))
    except FileExistsError:
        pass
    with open(secret_key_path, "r", encoding="utf-8") as secret_file:
        secret_key = secret_file.read().strip()
    if not secret_key:
        raise RuntimeError("The Flask session key file is empty.")
app.secret_key = secret_key
app.config["MAX_CONTENT_LENGTH"] = 150 * 1024 * 1024
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    # Off by default so the app keeps working over plain http on localhost.
    SESSION_COOKIE_SECURE=security.env_flag("SESSION_COOKIE_SECURE", False),
    PERMANENT_SESSION_LIFETIME=timedelta(
        minutes=max(5, int(os.getenv("SESSION_LIFETIME_MINUTES", "120") or 120))
    ),
)
LOGIN_LIMITER = security.LoginRateLimiter()
markdown_renderer = MarkdownIt(
    "commonmark",
    {"html": False, "breaks": True},
).enable("table")
markdown_tags = {
    "a", "blockquote", "br", "code", "em", "h1", "h2", "h3", "h4", "h5", "h6",
    "hr", "li", "ol", "p", "pre", "strong", "table", "tbody", "td", "th", "thead",
    "tr", "ul",
}


def render_chat_markdown(value):
    text = re.sub(r"<br\s*/?>", "  \n", str(value or ""), flags=re.IGNORECASE)
    rendered = markdown_renderer.render(text)
    safe_html = bleach.clean(
        rendered,
        tags=markdown_tags,
        attributes={"a": ["href", "title"]},
        protocols={"http", "https", "mailto"},
        strip=True,
    )
    try:
        highlighted_html = highlight_html_text_nodes(safe_html)
    except MedicalHighlightingUnavailable as exc:
        app.logger.warning("Medical entity highlighting is unavailable: %s", exc)
        highlighted_html = safe_html
    return Markup(
        bleach.clean(
            highlighted_html,
            tags=markdown_tags | {"mark"},
            attributes={
                "a": ["href", "title"],
                # Only the exact class/title/data-entity values the highlighter emits.
                "mark": is_allowed_highlight_attribute,
            },
            protocols={"http", "https", "mailto"},
            strip=True,
        )
    )


app.jinja_env.filters["render_chat_markdown"] = render_chat_markdown


def render_chat_answer(chat):
    """Answer Markdown with [Source: ...] labels turned into citation buttons.

    Only labels that match a citation stored with this message become clickable.
    """
    chat = chat or {}
    text, markers = citations.protect_citation_labels(
        chat.get("answer"), chat.get("citations") or []
    )
    return citations.citation_buttons(render_chat_markdown(text), markers, chat.get("id"))


app.jinja_env.filters["render_chat_answer"] = render_chat_answer

def configured_sqlite_path(path_variable, url_variable, default):
    database_path = os.getenv(path_variable)
    if database_path:
        return database_path
    database_url = os.getenv(url_variable)
    if not database_url:
        return default
    prefix = "sqlite:///"
    if not database_url.startswith(prefix):
        raise RuntimeError(f"{url_variable} must use a SQLite database URL.")
    return database_url[len(prefix):]


USERS_DB_PATH = configured_sqlite_path(
    "USERS_DB_PATH", "USERS_DATABASE_URL", "users.db"
)
APPOINTMENTS_DB_PATH = configured_sqlite_path(
    "APPOINTMENTS_DB_PATH", "APPOINTMENTS_DATABASE_URL", "appointments.db"
)
HOSPITAL_DOCUMENT_OWNER = "__hospital__"
# Kept for backward compatibility; appointments_service is the single source.
APPOINTMENT_DEPARTMENTS = set(appointments_service.list_departments())
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_UPLOAD_FILES = 10
UPLOAD_FOLDER = os.path.join(app.instance_path, "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
UPLOAD_LOCK = threading.RLock()
LEGACY_RECORDS_DIR = os.getenv(
    "LEGACY_RECORDS_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "patient_records"),
)
LEGACY_RECORD_EXTENSIONS = (".txt", ".pdf")
USER_ROLES = ("patient", "clinician")
GENERIC_UPLOAD_ERROR = "The file could not be processed. Check that it is valid and try again."


def users_db_connection():
    conn = sqlite3.connect(USERS_DB_PATH, timeout=5)
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


# ----------------------
# DATABASE SETUP
# ----------------------

CONVERSATION_GAP_MINUTES = 30
CONVERSATION_TITLE_LENGTH = 60
CONVERSATION_LIST_LIMIT = 100


@app.template_filter("conversation_time")
def conversation_time(value):
    """SQLite UTC timestamp -> local '07 Dec 2026, 01:35 PM' for the sidebar."""
    try:
        moment = datetime.strptime(str(value)[:19], "%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return ""
    local = moment.replace(tzinfo=timezone.utc).astimezone()
    return local.strftime("%d %b %Y, %I:%M %p")


def conversation_title(question):
    """Short sidebar title from the first question of a conversation."""
    text = " ".join(str(question or "").split()).strip("\"' ")
    if not text:
        return "New conversation"
    if len(text) <= CONVERSATION_TITLE_LENGTH:
        return text
    return text[: CONVERSATION_TITLE_LENGTH - 1].rstrip() + "\u2026"


def backfill_conversations(cursor):
    """Group chat messages saved before conversations existed.

    Messages of one user that are less than CONVERSATION_GAP_MINUTES apart are put
    in the same conversation. Only rows with conversation_id IS NULL are touched;
    no message is deleted or changed otherwise. Idempotent.
    """
    rows = cursor.execute(
        """
        SELECT id, username, question, timestamp FROM chat_history
        WHERE conversation_id IS NULL AND username IS NOT NULL
        ORDER BY username, timestamp, id
        """
    ).fetchall()
    current_user, current_id, last_time = None, None, None
    for message_id, username, question, timestamp in rows:
        try:
            moment = datetime.strptime(str(timestamp)[:19], "%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError):
            moment = None
        new_group = (
            username != current_user
            or current_id is None
            or moment is None
            or last_time is None
            or (moment - last_time).total_seconds() > CONVERSATION_GAP_MINUTES * 60
        )
        if new_group:
            cursor.execute(
                "INSERT INTO conversations (username, title, created_at, updated_at) "
                "VALUES (?, ?, ?, ?)",
                (username, conversation_title(question), timestamp, timestamp),
            )
            current_id = cursor.lastrowid
            current_user = username
        else:
            cursor.execute(
                "UPDATE conversations SET updated_at=? WHERE id=?", (timestamp, current_id)
            )
        cursor.execute(
            "UPDATE chat_history SET conversation_id=? WHERE id=?", (current_id, message_id)
        )
        last_time = moment


def init_db():
    conn = users_db_connection()
    cursor = conn.cursor()

    # Existing users table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        fullname TEXT,
        mobile TEXT,
        username TEXT UNIQUE,
        password TEXT
    )
    """)

    # NEW: Table to store chat messages permanently
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chat_history(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT,
        question TEXT,
        answer TEXT,
        res_type TEXT,
        sources TEXT NOT NULL DEFAULT '[]',
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)

    chat_columns = {
        row[1] for row in cursor.execute("PRAGMA table_info(chat_history)").fetchall()
    }
    if "sources" not in chat_columns:
        cursor.execute(
            "ALTER TABLE chat_history ADD COLUMN sources TEXT NOT NULL DEFAULT '[]'"
        )

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS uploaded_documents(
        id TEXT PRIMARY KEY,
        username TEXT NOT NULL,
        original_name TEXT NOT NULL,
        storage_name TEXT NOT NULL UNIQUE,
        extension TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('processing', 'ready', 'failed')),
        error TEXT,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)
    cursor.execute("""
    CREATE INDEX IF NOT EXISTS idx_uploaded_documents_owner_hash
    ON uploaded_documents(username, sha256, status)
    """)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS uploaded_chunks(
        id TEXT PRIMARY KEY,
        upload_id TEXT NOT NULL,
        faiss_id TEXT NOT NULL UNIQUE,
        page_number INTEGER,
        FOREIGN KEY(upload_id) REFERENCES uploaded_documents(id) ON DELETE CASCADE
    )
    """)
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_uploaded_chunks_upload ON uploaded_chunks(upload_id)"
    )
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS patient_medical_records(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT NOT NULL,
        upload_id TEXT NOT NULL UNIQUE,
        original_name TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(upload_id) REFERENCES uploaded_documents(id) ON DELETE CASCADE
    )
    """)
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_patient_medical_records_owner "
        "ON patient_medical_records(username, created_at)"
    )

    # --- 2026-12 security/admin upgrade: additive, idempotent migrations ---
    user_columns = {
        row[1] for row in cursor.execute("PRAGMA table_info(users)").fetchall()
    }
    if "role" not in user_columns:
        cursor.execute(
            "ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'patient'"
        )
    upload_columns = {
        row[1] for row in cursor.execute("PRAGMA table_info(uploaded_documents)").fetchall()
    }
    if "source" not in upload_columns:
        # patient_upload | admin_report | hospital_policy (NULL = legacy row, inferred).
        cursor.execute("ALTER TABLE uploaded_documents ADD COLUMN source TEXT")
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS audit_log(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT NOT NULL DEFAULT (strftime('%Y-%m-%d %H:%M:%S', 'now')),
        actor TEXT,
        role TEXT,
        action TEXT NOT NULL,
        target TEXT,
        ip TEXT,
        outcome TEXT NOT NULL,
        detail TEXT
    )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_audit_log_ts ON audit_log(ts)")
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS legacy_record_links(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT NOT NULL,
        filename TEXT NOT NULL UNIQUE,
        linked_by TEXT NOT NULL,
        linked_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_chat_history_username "
        "ON chat_history(username, id)"
    )
    # --- Chat History Sidebar: conversations (additive) ---
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS conversations(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT NOT NULL,
        title TEXT NOT NULL,
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
    )
    """)
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_conversations_owner "
        "ON conversations(username, updated_at)"
    )
    chat_columns = {
        row[1] for row in cursor.execute("PRAGMA table_info(chat_history)").fetchall()
    }
    if "conversation_id" not in chat_columns:
        cursor.execute("ALTER TABLE chat_history ADD COLUMN conversation_id INTEGER")
    cursor.execute(
        "CREATE INDEX IF NOT EXISTS idx_chat_history_conversation "
        "ON chat_history(conversation_id, id)"
    )
    backfill_conversations(cursor)
    # Commit the backfill before switching journal mode (not allowed mid-transaction).
    conn.commit()
    try:
        cursor.execute("PRAGMA journal_mode=WAL").fetchall()
    except sqlite3.DatabaseError:
        pass

    conn.commit()
    conn.close()

init_db()


def init_appointment_db():
    appointments_service.init_schema(APPOINTMENTS_DB_PATH)

init_appointment_db()


def generate_appointment_token():
    return appointments_service.generate_token()


# ----------------------
# SECURITY HELPERS
# ----------------------

def client_ip():
    return request.remote_addr or "unknown"


def current_role():
    """'admin' | 'clinician' | 'patient' | None for the current session."""
    if session.get("admin_logged_in"):
        return "admin"
    if session.get("user"):
        role = session.get("role")
        return role if role in USER_ROLES else "patient"
    return None


def get_user_role(username):
    """Fresh role from the database ('patient' when unknown)."""
    conn = users_db_connection()
    try:
        row = conn.execute(
            "SELECT role FROM users WHERE username=?", (username,)
        ).fetchone()
    finally:
        conn.close()
    role = row[0] if row else None
    return role if role in USER_ROLES else "patient"


def audit_event(action, outcome="success", target=None, actor=None, role=None,
                ip=None, detail=None):
    """Append to audit_log.  Never raises (audit must not break requests)."""
    try:
        from flask import has_request_context

        if has_request_context():
            if actor is None:
                actor = "admin" if session.get("admin_logged_in") else session.get("user")
            if role is None:
                role = current_role()
            if ip is None:
                ip = client_ip()
        conn = users_db_connection()
        try:
            conn.execute(
                """
                INSERT INTO audit_log(actor, role, action, target, ip, outcome, detail)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    (str(actor)[:128] if actor else None),
                    role,
                    action,
                    (str(target)[:256] if target is not None else None),
                    ip,
                    outcome,
                    (str(detail)[:500] if detail else None),
                ),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        app.logger.exception("Could not write audit log entry for %s", action)


def ensure_csrf_token(key="csrf_token"):
    token = session.get(key)
    if not token:
        token = secrets.token_urlsafe(32)
        session[key] = token
    return token


def csrf_ok(key="csrf_token"):
    supplied = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token", "")
    return security.secrets_equal(session.get(key, ""), supplied)


def admin_csrf_ok():
    return csrf_ok("admin_csrf_token")


@app.before_request
def refresh_session_role():
    if request.endpoint == "static" or not session.get("user"):
        return None
    try:
        role = get_user_role(session["user"])
    except sqlite3.Error:
        return None
    if session.get("role") != role:
        session["role"] = role
    return None


@app.after_request
def add_security_headers(response):
    response.headers.setdefault(
        "Content-Security-Policy", security.CONTENT_SECURITY_POLICY
    )
    for name, value in security.SECURITY_HEADERS.items():
        response.headers.setdefault(name, value)
    if request.endpoint != "static":
        response.headers.setdefault("Cache-Control", "no-store")
    return response


@app.context_processor
def inject_security_context():
    def _csrf():
        if session.get("admin_logged_in"):
            return ensure_csrf_token("admin_csrf_token")
        return ensure_csrf_token("csrf_token")

    return {"csrf_token": _csrf(), "current_role": current_role()}


# ----------------------
# LEGACY PATIENT RECORDS (patient_records/)
# ----------------------

def resolve_legacy_record_path(filename):
    """Absolute path of a legacy record file, or None if unsafe / missing.

    Only plain file names with an allowed extension that resolve inside
    LEGACY_RECORDS_DIR are accepted (no traversal, no symlink escape).
    """
    name = str(filename or "")
    if not name or os.path.basename(name) != name or name in (".", ".."):
        return None
    if os.path.splitext(name)[1].lower() not in LEGACY_RECORD_EXTENSIONS:
        return None
    base = os.path.realpath(LEGACY_RECORDS_DIR)
    candidate = os.path.realpath(os.path.join(base, name))
    try:
        if os.path.commonpath([base, candidate]) != base:
            return None
    except ValueError:
        return None
    return candidate if os.path.isfile(candidate) else None


def linked_legacy_files(username, extension=None):
    """Legacy files an administrator explicitly linked to this account."""
    conn = users_db_connection()
    try:
        rows = conn.execute(
            "SELECT filename FROM legacy_record_links WHERE username=? ORDER BY filename",
            (username,),
        ).fetchall()
    finally:
        conn.close()
    files = []
    for (filename,) in rows:
        if extension and not filename.lower().endswith(extension):
            continue
        path = resolve_legacy_record_path(filename)
        if path:
            files.append((filename, path))
    return files


def list_legacy_record_files():
    """[(filename, linked_username_or_None)] for files in LEGACY_RECORDS_DIR."""
    try:
        names = sorted(
            name for name in os.listdir(LEGACY_RECORDS_DIR)
            if resolve_legacy_record_path(name)
        )
    except OSError:
        names = []
    conn = users_db_connection()
    try:
        links = dict(conn.execute("SELECT filename, username FROM legacy_record_links"))
    finally:
        conn.close()
    return [(name, links.get(name)) for name in names]


# ----------------------
# HOSPITAL SECTION DATA
# ----------------------

sections = {

"policies": """Sunrise Multispecialty Hospital
Hospital Overview & Policies

Hospital Profile
Name: Sunrise Multispecialty Hospital
Location: Hyderabad, Telangana
Established: 2012
Type: Private Multispecialty Hospital
Capacity: 350 beds
Accreditations: NABH Certified

About the Hospital:
Sunrise Multispecialty Hospital is a patient-centric healthcare institution providing comprehensive medical services across multiple specialties. The hospital emphasizes ethical medical practices, patient safety, and advanced technology.

Vision:
To provide accessible, affordable, and world-class healthcare services.

Mission:
• Deliver quality healthcare with compassion
• Use evidence-based medical practices
• Maintain transparency in treatment & billing

Admission Policy
• Patients may be admitted through OPD, Emergency, or referral
• ID proof mandatory
• Minors must be accompanied by guardian

Discharge Policy
• Doctor approval required
• Bill must be cleared before discharge
• Summary issued within 2 hours
""",

"doctors": """Departments & Doctors

General Medicine
Dr. Ramesh Kumar – MD General Medicine (12 years experience)
Dr. Anitha Rao – Diabetes Specialist

Cardiology
Dr. Suresh Reddy – Senior Cardiologist
Dr. Kavitha Sharma – Preventive Cardiology

Orthopedics
Dr. Anita Sharma – Orthopedic Surgeon

Neurology
Dr. Vikram Rao – Neurologist

Pediatrics
Dr. Sneha Patel – Pediatrician
""",

"treatments": """Treatments & Medical Services

Diabetes Management
• Blood sugar monitoring
• Diet counseling
• Insulin therapy
• Long-term follow-ups

Cardiac Care
• ECG
• TMT
• Angioplasty
• Heart failure management

Surgical Services
• General surgery
• Laparoscopic surgery
• Emergency surgeries
• ICU monitoring
""",

"visiting": """Visiting Hours

OPD
9:00 AM – 6:00 PM

Inpatient Visiting Hours
4:00 PM – 6:00 PM

ICU Visiting
5:00 PM – 5:30 PM
Only one visitor allowed.

Emergency Services
24/7 Available
""",

"billing": """Billing & Insurance

Supported Insurance
• Star Health Insurance
• HDFC ERGO
• ICICI Lombard

Payment Modes
• Cash
• Debit/Credit Cards
• UPI
• Net Banking

Transparent itemized billing provided for all services.
""",

"guidelines": """Patient Guidelines

• Maintain silence in wards
• Masks mandatory in clinical areas
• Outside food not allowed
• Respect hospital staff
• Follow hygiene rules
""",

"emergency": """Emergency Services

24/7 Emergency Department

Facilities
• ICU
• NICU
• Ambulance Services
• In-house pharmacy

Emergency Helpline
XXX-XXX-XXXX
"""
}

# ----------------------
# LOAD VECTOR DATABASE
# ----------------------

DB_FAISS_PATH = "data/vectorstore/db_faiss"

embedding_model = HuggingFaceEmbeddings(
    model_name='sentence-transformers/all-MiniLM-L6-v2'
)

# Load the FAISS database globally
vectorstore = FAISS.load_local(
    DB_FAISS_PATH, 
    embedding_model, 
    allow_dangerous_deserialization=True
)


def _hospital_policy_passages(question):
    """Hospital-document passages (never patient uploads) for clinical summaries."""
    return UserScopedRetriever(
        vectorstore=vectorstore,
        username="__clinical_policy__",
        active_upload_ids=[],
        index_lock=UPLOAD_LOCK,
        scope="hospital",
    ).invoke(question)


# Research library (PubMed + admin PDFs, separate FAISS index) and the clinician
# evidence-review workflow. Registers the /research, /clinical and /admin/research
# routes and the RESEARCH_LITERATURE / CLINICAL_EVIDENCE chat route handlers.
import research_routes  # noqa: E402

_STARTUP_USERS_DB_PATH = os.path.abspath(USERS_DB_PATH)


def _research_index_dir():
    """The research index belongs with its users.db. While the configured database is
    in use, the usual data/vectorstore/research_faiss is used; if USERS_DB_PATH is
    swapped at runtime (tests, copies) the index lives next to that database instead,
    so it can never be mixed with, or overwritten from, a different database."""
    configured = os.getenv("RESEARCH_INDEX_DIR")
    if configured:
        return configured
    current = os.path.abspath(USERS_DB_PATH)
    if current == _STARTUP_USERS_DB_PATH:
        return os.path.join(app.root_path, "data", "vectorstore", "research_faiss")
    return os.path.join(os.path.dirname(current), "research_faiss")


research_routes.init_research(
    app,
    embeddings=embedding_model,
    llm_factory=research_routes.default_llm_factory,
    db_path=lambda: USERS_DB_PATH,
    index_dir=_research_index_dir,
    policy_retriever=_hospital_policy_passages,
    audit=audit_event,
)

def get_chat_sources(documents):
    sources = []
    seen = set()
    for document in documents:
        metadata = document.metadata
        name = metadata.get("source_name") or os.path.basename(
            str(metadata.get("source", "Hospital knowledge base"))
        )
        page_number = metadata.get("page_number")
        if page_number is None and isinstance(metadata.get("page"), int):
            page_number = metadata["page"] + 1
        key = (name, page_number)
        if key in seen:
            continue
        seen.add(key)
        source = {"name": name}
        if page_number is not None:
            source["page"] = page_number
        sources.append(source)
    return sources


def get_patient_history_text(username):
    conn = users_db_connection()
    rows = conn.execute(
        """
        SELECT original_name, content, created_at
        FROM patient_medical_records
        WHERE username=?
        ORDER BY created_at DESC, id DESC
        """,
        (username,),
    ).fetchall()
    conn.close()
    if rows:
        return "\n\n".join(
            f"Medical report: {name} ({created_at})\n{content}"
            for name, content, created_at in rows
        )

    # Legacy text records are used only when an administrator explicitly
    # linked the file to this account (never by matching the username).
    legacy_texts = []
    for filename, path in linked_legacy_files(username, extension=".txt"):
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as file:
                text = file.read().strip()
        except OSError:
            app.logger.exception("Could not read linked legacy record %s", filename)
            continue
        if text:
            legacy_texts.append(text)
    if legacy_texts:
        return "\n\n".join(legacy_texts)
    return "No past medical history recorded."


def serialize_chat_sources(sources, source_label, citation_records=None):
    data = {"items": sources, "label": source_label}
    if citation_records:
        # Exact passages + document identifiers behind each [Source: ...] label.
        data["citations"] = citation_records
    return json.dumps(data)


def get_conversation(username, conversation_id):
    """The conversation if it exists AND belongs to ``username``; otherwise None."""
    try:
        conversation_id = int(conversation_id)
    except (TypeError, ValueError):
        return None
    conn = users_db_connection()
    try:
        row = conn.execute(
            "SELECT id, title, created_at, updated_at FROM conversations "
            "WHERE id=? AND username=?",
            (conversation_id, username),
        ).fetchone()
    finally:
        conn.close()
    if not row:
        return None
    return {"id": row[0], "title": row[1], "created_at": row[2], "updated_at": row[3]}


def create_conversation(username, first_question):
    conn = users_db_connection()
    try:
        cursor = conn.execute(
            "INSERT INTO conversations (username, title) VALUES (?, ?)",
            (username, conversation_title(first_question)),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def resolve_conversation(username, requested_id, question):
    """The requested conversation if the user owns it, else a new one titled by ``question``."""
    existing = get_conversation(username, requested_id) if requested_id else None
    if existing:
        return existing["id"]
    return create_conversation(username, question)


def list_conversations(username, limit=CONVERSATION_LIST_LIMIT):
    """The user's conversations, most recently active first."""
    conn = users_db_connection()
    try:
        rows = conn.execute(
            """
            SELECT conversations.id, conversations.title, conversations.updated_at,
                   COUNT(chat_history.id)
            FROM conversations
            LEFT JOIN chat_history ON chat_history.conversation_id = conversations.id
            WHERE conversations.username=?
            GROUP BY conversations.id
            HAVING COUNT(chat_history.id) > 0
            ORDER BY MAX(chat_history.id) DESC
            LIMIT ?
            """,
            (username, int(limit)),
        ).fetchall()
    finally:
        conn.close()
    return [
        {"id": row[0], "title": row[1], "updated_at": row[2], "messages": row[3]}
        for row in rows
    ]


def latest_conversation_id(username):
    conversations = list_conversations(username, limit=1)
    return conversations[0]["id"] if conversations else None


def touch_conversation(conversation_id):
    if not conversation_id:
        return
    conn = users_db_connection()
    try:
        conn.execute(
            "UPDATE conversations SET updated_at=CURRENT_TIMESTAMP WHERE id=?",
            (conversation_id,),
        )
        conn.commit()
    finally:
        conn.close()


def save_chat_message(username, question, answer, res_type, sources, source_label,
                      conversation_id=None, citation_records=None):
    conn = users_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO chat_history (username, question, answer, res_type, sources, conversation_id)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (username, question, answer, res_type,
         serialize_chat_sources(sources, source_label, citation_records),
         conversation_id),
    )
    conn.commit()
    conn.close()
    touch_conversation(conversation_id)


CHAT_HISTORY_PAGE_LIMIT = 200


def load_chat_history(username, limit=None, conversation_id=None):
    """Chat history from the database, oldest first.

    ``limit`` keeps only the most recent N messages (None = all).
    ``conversation_id`` restricts to one conversation (always also filtered by
    ``username``, so another user's conversation id returns nothing).
    """
    where = "username=?"
    params = [username]
    if conversation_id is not None:
        where += " AND conversation_id=?"
        params.append(conversation_id)
    conn = users_db_connection()
    if limit:
        rows = conn.execute(
            f"""
            SELECT question, answer, res_type, sources, id FROM (
                SELECT question, answer, res_type, sources, timestamp, id
                FROM chat_history
                WHERE {where}
                ORDER BY timestamp DESC, id DESC
                LIMIT ?
            ) ORDER BY timestamp ASC, id ASC
            """,
            (*params, int(limit)),
        ).fetchall()
    else:
        rows = conn.execute(
            f"""
            SELECT question, answer, res_type, sources, id
            FROM chat_history
            WHERE {where}
            ORDER BY timestamp ASC, id ASC
            """,
            tuple(params),
        ).fetchall()
    conn.close()

    history = []
    for row in rows:
        try:
            source_data = json.loads(row[3] or "[]")
        except json.JSONDecodeError:
            source_data = []
        citation_records = None
        if isinstance(source_data, dict):
            sources = source_data.get("items", [])
            source_label = source_data.get("label", "")
            citation_records = source_data.get("citations")
            if not isinstance(sources, list):
                sources = []
            if not isinstance(source_label, str):
                source_label = ""
        else:
            sources = source_data if isinstance(source_data, list) else []
            source_label = DOCUMENT_ANSWER_LABEL if sources else ""
        if not isinstance(citation_records, list):
            citation_records = citations.citations_from_legacy_items(sources)
        sources = [dict(item) for item in sources if isinstance(item, dict)]
        for item in sources:
            label = (
                f"{item.get('name')}, p. {item['page']}" if item.get("page") is not None
                else str(item.get("name") or "")
            )
            item["citation_index"] = citations.citation_index(citation_records, label)
        history.append({
            "id": row[4],
            "question": row[0],
            "answer": row[1],
            "type": row[2],
            "sources": sources,
            "source_label": source_label,
            "citations": citation_records,
        })
    return history


# ----------------------
# LOGIN PAGE
# ----------------------

def _render_login(error=None, status=200, tab="patient"):
    # /login and /admin_login check the patient "csrf_token" key, so pass it
    # explicitly; the context processor hands out the admin token whenever an
    # admin session is open, which made every sign-in fail as "session expired".
    return render_template("login.html", error=error, active_tab=tab,
                           csrf_token=ensure_csrf_token()), status


def _lockout_message(seconds):
    minutes = max(1, math.ceil(seconds / 60))
    return f"Too many failed sign-in attempts. Try again in {minutes} minute(s)."


@app.route("/login", methods=["GET","POST"])
@app.route("/", methods=["GET","POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        ip = client_ip()

        if not csrf_ok():
            return _render_login("Your session expired. Please try again.", 400)

        wait = LOGIN_LIMITER.retry_after(ip, username)
        if wait:
            audit_event("login", "locked", target=username, actor=username, role="patient")
            return _render_login(_lockout_message(wait), 429)

        conn = users_db_connection()
        try:
            user = conn.execute(
                "SELECT id, fullname, password, role FROM users WHERE username=?",
                (username,),
            ).fetchone()
            matches, needs_rehash = security.verify_password(
                user[2] if user else None, password
            )
            if user and matches and needs_rehash:
                # Lazy migration: replace the legacy plaintext value once.
                conn.execute(
                    "UPDATE users SET password=? WHERE id=?",
                    (security.hash_password(password), user[0]),
                )
                conn.commit()
        finally:
            conn.close()

        if user and matches:
            LOGIN_LIMITER.record_success(ip, username)
            session.clear()
            session.permanent = True
            session["user"] = username
            session["name"] = user[1]
            session["role"] = user[3] if user[3] in USER_ROLES else "patient"
            session["csrf_token"] = secrets.token_urlsafe(32)
            audit_event("login", "success", target=username,
                        detail="password rehashed" if needs_rehash else None)
            return redirect(url_for("dashboard"))

        locked = LOGIN_LIMITER.record_failure(ip, username)
        audit_event("login", "failure", target=username, actor=username, role="patient",
                    detail="locked out" if locked else None)
        if locked:
            return _render_login(_lockout_message(LOGIN_LIMITER.lockout), 429)
        return _render_login("Invalid username or password", 401)

    return _render_login()


# ----------------------
# DEMO LOGIN (one-click patient account for demos; DEMO_LOGIN_ENABLED=0 disables it)
# ----------------------

DEMO_USERNAME = "demo.patient"
DEMO_FULLNAME = "Demo Patient"


def demo_login_enabled():
    return os.getenv("DEMO_LOGIN_ENABLED", "1").strip().lower() not in {"0", "false", "no", "off"}


@app.context_processor
def inject_demo_flag():
    return {"demo_login_enabled": demo_login_enabled()}


@app.route("/demo_login", methods=["POST"])
def demo_login():
    if not demo_login_enabled():
        return _render_login("Demo login is disabled.", 403)
    if not csrf_ok():
        return _render_login("Your session expired. Please try again.", 400)

    conn = users_db_connection()
    try:
        user = conn.execute(
            "SELECT fullname, role FROM users WHERE username=?", (DEMO_USERNAME,)
        ).fetchone()
        if not user:
            # Random password: the account is reachable only through this button.
            conn.execute(
                "INSERT INTO users(fullname,mobile,username,password,role) "
                "VALUES(?,?,?,?,'patient')",
                (DEMO_FULLNAME, "9000000000", DEMO_USERNAME,
                 security.hash_password(secrets.token_urlsafe(32))),
            )
            conn.commit()
            user = (DEMO_FULLNAME, "patient")
    finally:
        conn.close()

    session.clear()
    session.permanent = True
    session["user"] = DEMO_USERNAME
    session["name"] = user[0]
    session["role"] = "patient"  # never elevate the demo account
    session["csrf_token"] = secrets.token_urlsafe(32)
    audit_event("login", "success", target=DEMO_USERNAME, detail="demo login")
    return redirect(url_for("dashboard"))

# ----------------------
# SIGNUP PAGE
# ----------------------

@app.route("/signup", methods=["GET","POST"])
def signup():

    if request.method == "POST":

        fullname = request.form.get("fullname", "").strip()
        mobile = request.form.get("mobile", "").strip()
        username = request.form.get("username", "").strip().lower()
        password = request.form.get("password", "")

        def signup_error(message, status=400):
            return render_template("signup.html", error=message,
                                   csrf_token=ensure_csrf_token()), status

        if not csrf_ok():
            return signup_error("Your session expired. Please try again.")

        if not fullname or len(fullname) > 100:
            return signup_error("Enter your full name (up to 100 characters).")

        username_error = security.username_problem(username)
        if username_error:
            return signup_error(username_error)

        if not mobile.isdigit() or len(mobile) != 10:
            return signup_error("Enter valid 10 digit mobile number")

        if len(password) < 8 or len(password) > 128:
            return signup_error("Password must be 8-128 characters long.")

        conn = users_db_connection()
        try:
            conn.execute(
                "INSERT INTO users(fullname,mobile,username,password,role) "
                "VALUES(?,?,?,?,'patient')",
                (fullname, mobile, username, security.hash_password(password)),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            audit_event("signup", "failure", target=username, actor=username,
                        role="patient", detail="username unavailable")
            # Generic wording: do not confirm which usernames exist.
            return signup_error(
                "We couldn't create an account with those details. "
                "Try a different username, or sign in if you already have an account."
            )
        finally:
            conn.close()

        audit_event("signup", "success", target=username, actor=username, role="patient")
        flash("Account created. Please sign in.", "success")
        return redirect("/")

    return render_template("signup.html", csrf_token=ensure_csrf_token())

# ----------------------
# DASHBOARD
# ----------------------

def _can_patient_cancel(appointment, now=None):
    if appointment.get("status") != "booked":
        return False
    try:
        starts_at = datetime.strptime(
            f"{appointment['date']} {appointment['time']}", "%Y-%m-%d %H:%M"
        )
    except (TypeError, ValueError):
        return False
    return starts_at - (now or datetime.now()) > timedelta(
        hours=appointments_service.CANCEL_NOTICE_HOURS
    )


@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/")

    username = session["user"]
    upcoming = appointments_service.list_upcoming_appointments(
        username, db_path=APPOINTMENTS_DB_PATH
    )
    processed_appointments = []
    for apt in upcoming:
        apt = dict(apt)
        apt["doctor"] = apt["department"]  # backward-compatible template key
        apt["show_cancel"] = _can_patient_cancel(apt)
        processed_appointments.append(apt)

    # Only show a confirmation for a token that really belongs to this patient.
    booking_confirmation = None
    booked_token = request.args.get("booked_token")
    if booked_token:
        booked = appointments_service.verify_token(booked_token, db_path=APPOINTMENTS_DB_PATH)
        if booked and booked["username"] == username and booked["status"] != "cancelled":
            booking_confirmation = booked["token"]

    return render_template("dashboard.html",
                           patient_name=session["name"],
                           appointments=processed_appointments,
                           booking_confirmation=booking_confirmation,
                           max_active=appointments_service.max_active_bookings(),
                           user_role=current_role())

# ----------------------
# CHATBOT
# ----------------------

@app.route("/chat", methods=["GET","POST"])
def home():
    if "user" not in session:
        return redirect("/")

    patient_name = session["name"]
    username = session["user"]
    csrf_token = session.setdefault("csrf_token", secrets.token_urlsafe(32))
    
    # Active conversation: ?c=<id> (only if this user owns it), ?new=1 for an
    # empty new chat, otherwise the most recently active conversation.
    requested_conversation = request.form.get("conversation_id") or request.args.get("c")
    active_conversation = (
        get_conversation(username, requested_conversation) if requested_conversation else None
    )
    # Older clients post the form without a conversation_id field: keep their
    # previous behaviour and continue the latest conversation. An explicitly empty
    # field (the "+ New chat" page) starts a new conversation.
    legacy_post = request.method == "POST" and "conversation_id" not in request.form
    if (
        active_conversation is None
        and not requested_conversation
        and request.args.get("new") != "1"
        and (request.method == "GET" or legacy_post)
    ):
        active_conversation = get_conversation(username, latest_conversation_id(username))
    active_conversation_id = active_conversation["id"] if active_conversation else None

    def chat_page(status=200, **extra):
        history = (
            load_chat_history(username, limit=CHAT_HISTORY_PAGE_LIMIT,
                              conversation_id=active_conversation_id)
            if active_conversation_id else []
        )
        context = {
            "username": patient_name,
            "chat_history": history,
            "conversations": list_conversations(username),
            "active_conversation_id": active_conversation_id,
            "active_conversation": active_conversation,
            "csrf_token": csrf_token,
        }
        context.update(extra)
        return render_template("index.html", **context), status

    # 1. SIDEBAR CLICK LOGIC
    section_key = request.args.get('section')
    if section_key:
        section_content = sections.get(section_key, "Information not found.")
        return chat_page(section_content=section_content)

    # Chat history lives in the database only; the session cookie never
    # carries message contents.
    session.pop("chat_history", None)

    # 2. CHAT INPUT LOGIC
    if request.method == "POST":
        user_question = request.form.get("question", "").strip()

        if not csrf_ok():
            return chat_page(403, error="Your session expired. Refresh the page and try again.")

        if not user_question:
            return chat_page(error="Please enter a question.")

        gemini_api_key = os.getenv("GEMINI_API_KEY")
        groq_api_key = os.getenv("GROQ_API_KEY")
        sources = []
        source_label = ""
        citation_records = None
        if not gemini_api_key and not groq_api_key:
            answer = "AI chat is unavailable. Configure GEMINI_API_KEY or GROQ_API_KEY."
            res_type = "error"
        else:
            personal_history_text = get_patient_history_text(username)

            try:
                conn = users_db_connection()
                rows = conn.execute(
                    """
                    SELECT DISTINCT uploaded_documents.id
                    FROM uploaded_documents
                    JOIN uploaded_chunks ON uploaded_chunks.upload_id=uploaded_documents.id
                    WHERE uploaded_documents.username=? AND uploaded_documents.status='ready'
                    """,
                    (username,),
                ).fetchall()
                conn.close()
                active_upload_ids = [row[0] for row in rows]

                # Context only from the conversation being continued (none for a new chat).
                recent_history = (
                    load_chat_history(username, limit=4, conversation_id=active_conversation_id)
                    if active_conversation_id else []
                )
                conversation_history = "\n".join(
                    f"User: {item['question']}\nAssistant: {item['answer']}"
                    for item in recent_history
                )
                answer_details = {}
                raw_result, retrieved_documents, source_label = answer_with_rag(
                    question=user_question,
                    username=username,
                    vectorstore=vectorstore,
                    active_upload_ids=active_upload_ids,
                    patient_history=personal_history_text,
                    conversation_history=conversation_history or "No prior conversation.",
                    index_lock=UPLOAD_LOCK,
                    groq_api_key=groq_api_key,
                    gemini_api_key=gemini_api_key,
                    model_name=(
                        os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
                        if gemini_api_key
                        else os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
                    ),
                    role=current_role(),
                    details=answer_details,
                )
            except Exception as exc:
                app.logger.exception("Chat answer generation failed")
                error_kind = classify_error(exc)
                status_code = error_status_code(exc)
                provider_name = getattr(exc, "llm_provider", None)
                if provider_name not in ("Gemini", "Groq"):
                    provider_name = "Gemini" if gemini_api_key else "Groq"
                api_key_name = "GEMINI_API_KEY" if provider_name == "Gemini" else "GROQ_API_KEY"
                if error_kind == "model_unavailable" or status_code == 404:
                    if provider_name == "Gemini":
                        chat_error_message = (
                            "The configured Gemini model is unavailable. "
                            "Set GEMINI_MODEL to a supported model."
                        )
                    else:
                        chat_error_message = (
                            "The configured Groq model is unavailable to this account. "
                            "Set GROQ_MODEL to a model enabled for your API key."
                        )
                elif error_kind == "auth" or status_code in (401, 403):
                    chat_error_message = (
                        f"{provider_name} rejected the API key. Check that {api_key_name} is valid."
                    )
                elif error_kind == "rate_limit" or status_code == 429:
                    chat_error_message = (
                        f"{provider_name} is rate-limiting requests. Please wait and try again."
                    )
                elif error_kind == "timeout":
                    chat_error_message = (
                        f"{provider_name} took too long to respond. Please try again shortly."
                    )
                else:
                    chat_error_message = (
                        "The AI service is temporarily unavailable. Please try again shortly."
                    )
                raw_result = None
                retrieved_documents = []
                source_label = ""

            if raw_result == "INVALID_QUESTION":
                answer = "❌ Please enter a clear question."
                res_type = "error"
            elif raw_result == "CONTACT_SUPPORT":
                answer = "I couldn't find this information in the uploaded documents. For Sunrise-specific details, please contact hospital support."
                res_type = "info"
                source_label = HOSPITAL_UNAVAILABLE_LABEL
            elif raw_result == PATIENT_HISTORY_UNAVAILABLE:
                answer = "No uploaded medical history is available to answer this. Please upload your report or contact your care team."
                res_type = "info"
            elif raw_result is None:
                answer = chat_error_message
                res_type = "error"
            else:
                answer = raw_result
                res_type = (
                    "info" if answer_details.get("response_type") == "info" else "success"
                )
                sources = get_chat_sources(retrieved_documents)
                citation_records = citations.build_citations(retrieved_documents)

        conversation_id = resolve_conversation(
            username, active_conversation_id, user_question
        )
        save_chat_message(
            username, user_question, answer, res_type, sources, source_label,
            conversation_id=conversation_id,
            citation_records=citation_records,
        )
        active_conversation_id = conversation_id
        active_conversation = get_conversation(username, conversation_id)

    return chat_page()


def api_auth_error(require_csrf=False):
    if "user" not in session:
        return jsonify({"error": "Please sign in to manage uploads."}), 401
    if require_csrf:
        expected_token = session.get("csrf_token", "")
        supplied_token = request.headers.get("X-CSRF-Token", "")
        if not security.secrets_equal(expected_token, supplied_token):
            return jsonify({"error": "Your session expired. Refresh the page and try again."}), 403
    return None


def infer_upload_source(username, source, has_medical_record):
    if source:
        return source
    if username == HOSPITAL_DOCUMENT_OWNER:
        return "hospital_policy"
    return "admin_report" if has_medical_record else "patient_upload"


def upload_record_to_json(row):
    result = {
        "id": row["id"],
        "name": row["original_name"],
        "type": row["extension"],
        "status": row["status"],
        "error": row["error"],
        "created_at": row["created_at"],
    }
    keys = row.keys()
    if "source" in keys:
        source = infer_upload_source(
            row["username"] if "username" in keys else None,
            row["source"],
            bool(row["has_record"]) if "has_record" in keys else False,
        )
        result["source"] = source
        result["removable"] = source == "patient_upload"
    if "storage_name" in keys:
        storage_name = row["storage_name"] or ""
        size = None
        if storage_name and os.path.basename(storage_name) == storage_name:
            try:
                size = os.path.getsize(os.path.join(UPLOAD_FOLDER, storage_name))
            except OSError:
                size = None
        result["size"] = size
        result["available"] = size is not None
    return result


@app.route("/api/uploads", methods=["GET", "POST"])
@app.route("/api/documents", methods=["GET"])
@app.route("/api/upload", methods=["POST"])
def manage_uploads():
    auth_error = api_auth_error(require_csrf=request.method == "POST")
    if auth_error:
        return auth_error

    username = session["user"]
    if request.method == "GET":
        conn = users_db_connection()
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT d.id, d.username, d.original_name, d.extension, d.status, d.error,
                   d.created_at, d.source, d.storage_name,
                   EXISTS(SELECT 1 FROM patient_medical_records r WHERE r.upload_id=d.id)
                       AS has_record
            FROM uploaded_documents d
            WHERE d.username=?
            ORDER BY d.created_at DESC
            """,
            (username,),
        ).fetchall()
        conn.close()
        return jsonify({"uploads": [upload_record_to_json(row) for row in rows]})

    files = request.files.getlist("files") or request.files.getlist("file")
    if not files:
        return jsonify({"error": "Choose at least one file to upload."}), 400
    if len(files) > MAX_UPLOAD_FILES:
        return jsonify({"error": f"Upload no more than {MAX_UPLOAD_FILES} files at a time."}), 400

    results = []
    for uploaded_file in files:
        raw_name = uploaded_file.filename or ""
        display_name = secure_filename(raw_name)
        extension = os.path.splitext(display_name)[1].lower()
        if not display_name or extension not in (
            SUPPORTED_DOCUMENT_EXTENSIONS | SUPPORTED_IMAGE_EXTENSIONS
        ):
            results.append({
                "name": display_name or "Unnamed file",
                "status": "failed",
                "error": "Supported files are PDF, DOCX, TXT, CSV, JPG, JPEG, PNG, and WEBP.",
            })
            continue

        data = uploaded_file.stream.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            results.append({
                "name": display_name,
                "status": "failed",
                "error": "Each file must be 15 MB or smaller.",
            })
            continue
        if not data:
            results.append({
                "name": display_name,
                "status": "failed",
                "error": "The selected file is empty.",
            })
            continue

        file_hash = hashlib.sha256(data).hexdigest()
        upload_id = uuid.uuid4().hex
        storage_name = f"{upload_id}{extension}"
        storage_path = os.path.join(UPLOAD_FOLDER, storage_name)

        with UPLOAD_LOCK:
            conn = users_db_connection()
            conn.row_factory = sqlite3.Row
            duplicate = conn.execute(
                """
                SELECT id, original_name, extension, status, error, created_at
                FROM uploaded_documents
                WHERE username=? AND sha256=? AND status IN ('processing', 'ready')
                ORDER BY created_at DESC LIMIT 1
                """,
                (username, file_hash),
            ).fetchone()
            if duplicate:
                conn.close()
                existing = upload_record_to_json(duplicate)
                existing["duplicate"] = True
                results.append(existing)
                continue

            try:
                with open(storage_path, "xb") as stored_file:
                    stored_file.write(data)
                conn.execute(
                    """
                    INSERT INTO uploaded_documents
                        (id, username, original_name, storage_name, extension, sha256,
                         status, source)
                    VALUES (?, ?, ?, ?, ?, ?, 'processing', 'patient_upload')
                    """,
                    (upload_id, username, display_name, storage_name, extension, file_hash),
                )
                conn.commit()
            except OSError:
                conn.close()
                results.append({
                    "name": display_name,
                    "status": "failed",
                    "error": "The file could not be stored securely. Please try again.",
                })
                continue
            except sqlite3.Error:
                conn.close()
                if os.path.exists(storage_path):
                    os.remove(storage_path)
                app.logger.exception("Could not register uploaded file")
                results.append({
                    "name": display_name,
                    "status": "failed",
                    "error": "The upload could not be registered. Please try again.",
                })
                continue
            conn.close()

        faiss_ids = []
        try:
            chunks = extract_upload_documents(
                data, extension, display_name, doc_type="patient_upload"
            )
            for chunk in chunks:
                chunk.metadata.update({
                    "upload_id": upload_id,
                    "username": username,
                })
            faiss_ids = [uuid.uuid4().hex for _ in chunks]

            with UPLOAD_LOCK:
                vectorstore.add_documents(chunks, ids=faiss_ids)
                try:
                    vectorstore.save_local(DB_FAISS_PATH)
                    conn = users_db_connection()
                    conn.executemany(
                        """
                        INSERT INTO uploaded_chunks (id, upload_id, faiss_id, page_number)
                        VALUES (?, ?, ?, ?)
                        """,
                        [
                            (
                                uuid.uuid4().hex,
                                upload_id,
                                faiss_id,
                                chunk.metadata.get("page_number"),
                            )
                            for chunk, faiss_id in zip(chunks, faiss_ids)
                        ],
                    )
                    conn.execute(
                        "UPDATE uploaded_documents SET status='ready', error=NULL WHERE id=? AND username=?",
                        (upload_id, username),
                    )
                    conn.commit()
                    conn.close()
                except Exception:
                    present_ids = set(vectorstore.index_to_docstore_id.values())
                    ids_to_remove = [faiss_id for faiss_id in faiss_ids if faiss_id in present_ids]
                    if ids_to_remove:
                        vectorstore.delete(ids=ids_to_remove)
                        vectorstore.save_local(DB_FAISS_PATH)
                    raise

            results.append({
                "id": upload_id,
                "name": display_name,
                "type": extension,
                "status": "ready",
                "error": None,
            })
        except Exception as exc:
            app.logger.exception("Could not process uploaded file")
            with UPLOAD_LOCK:
                present_ids = set(vectorstore.index_to_docstore_id.values())
                ids_to_remove = [faiss_id for faiss_id in faiss_ids if faiss_id in present_ids]
                if ids_to_remove:
                    vectorstore.delete(ids=ids_to_remove)
                    vectorstore.save_local(DB_FAISS_PATH)
            # Store and return only user-safe text; details stay in the server log.
            message = str(exc) if isinstance(exc, UploadProcessingError) else (
                GENERIC_UPLOAD_ERROR
            )
            with UPLOAD_LOCK:
                conn = users_db_connection()
                conn.execute(
                    "UPDATE uploaded_documents SET status='failed', error=? WHERE id=? AND username=?",
                    (message[:500], upload_id, username),
                )
                conn.commit()
                conn.close()
            results.append({
                "id": upload_id,
                "name": display_name,
                "type": extension,
                "status": "failed",
                "error": message,
            })

    response_status = 207 if any(result["status"] == "failed" for result in results) else 201
    return jsonify({"results": results}), response_status


class UploadNotFound(Exception):
    pass


def delete_upload_record(upload_id, owner=None):
    """Remove an upload: FAISS vectors, DB rows (chunks/records cascade), file.

    ``owner`` restricts the delete to that username.  Returns the deleted row
    as a dict.  Raises UploadNotFound, or RuntimeError if FAISS removal fails.
    """
    with UPLOAD_LOCK:
        conn = users_db_connection()
        conn.row_factory = sqlite3.Row
        try:
            if owner is None:
                upload = conn.execute(
                    "SELECT id, username, original_name, storage_name, source "
                    "FROM uploaded_documents WHERE id=?",
                    (upload_id,),
                ).fetchone()
            else:
                upload = conn.execute(
                    "SELECT id, username, original_name, storage_name, source "
                    "FROM uploaded_documents WHERE id=? AND username=?",
                    (upload_id, owner),
                ).fetchone()
            if not upload:
                raise UploadNotFound(upload_id)

            faiss_ids = [
                row["faiss_id"]
                for row in conn.execute(
                    "SELECT faiss_id FROM uploaded_chunks WHERE upload_id=?",
                    (upload_id,),
                ).fetchall()
            ]
            present_ids = set(vectorstore.index_to_docstore_id.values())
            ids_to_remove = [faiss_id for faiss_id in faiss_ids if faiss_id in present_ids]
            try:
                if ids_to_remove:
                    vectorstore.delete(ids=ids_to_remove)
                    vectorstore.save_local(DB_FAISS_PATH)
            except Exception as exc:
                app.logger.exception("Could not remove FAISS records for upload %s", upload_id)
                raise RuntimeError("faiss removal failed") from exc

            conn.execute("DELETE FROM uploaded_documents WHERE id=?", (upload_id,))
            conn.commit()
        finally:
            conn.close()

        storage_name = upload["storage_name"]
        if os.path.basename(storage_name) == storage_name:
            try:
                os.remove(os.path.join(UPLOAD_FOLDER, storage_name))
            except FileNotFoundError:
                pass
            except OSError:
                app.logger.exception("Could not remove stored upload file %s", storage_name)
    return dict(upload)


def upload_source_for(upload_id):
    conn = users_db_connection()
    try:
        row = conn.execute(
            """
            SELECT d.username, d.source,
                   EXISTS(SELECT 1 FROM patient_medical_records r WHERE r.upload_id=d.id)
            FROM uploaded_documents d WHERE d.id=?
            """,
            (upload_id,),
        ).fetchone()
    finally:
        conn.close()
    if not row:
        return None
    return infer_upload_source(row[0], row[1], bool(row[2]))


@app.route("/api/uploads/<upload_id>", methods=["DELETE"])
@app.route("/api/documents/<upload_id>", methods=["DELETE"])
def remove_upload(upload_id):
    auth_error = api_auth_error(require_csrf=True)
    if auth_error:
        return auth_error

    username = session["user"]
    conn = users_db_connection()
    try:
        owned = conn.execute(
            "SELECT 1 FROM uploaded_documents WHERE id=? AND username=?",
            (upload_id, username),
        ).fetchone()
    finally:
        conn.close()
    if not owned:
        return jsonify({"error": "Uploaded file not found."}), 404
    if upload_source_for(upload_id) != "patient_upload":
        audit_event("upload.delete", "denied", target=upload_id,
                    detail="hospital-provided report")
        return jsonify({
            "error": "This report was added by the hospital. Ask hospital staff to remove it."
        }), 403
    try:
        delete_upload_record(upload_id, owner=username)
    except UploadNotFound:
        return jsonify({"error": "Uploaded file not found."}), 404
    except RuntimeError:
        return jsonify({"error": "The file could not be removed from search. Please try again."}), 500
    return jsonify({"removed": True})


# ----------------------
# DOCUMENT FILES + CLICKABLE CITATIONS
# ----------------------

HOSPITAL_DOCUMENTS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "documents"
)
# Served inline (preview); anything else is always a download.
INLINE_FILE_TYPES = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".txt": "text/plain",
    ".csv": "text/plain",
}
DOWNLOAD_FILE_TYPES = {
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".csv": "text/csv",
}


def hospital_document_path(filename):
    """Path of a hospital knowledge-base file in data/documents, or None."""
    name = str(filename or "")
    if not name or os.path.basename(name) != name or name.startswith("."):
        return None
    try:
        available = set(os.listdir(HOSPITAL_DOCUMENTS_DIR))
    except OSError:
        return None
    if name not in available:
        return None
    return os.path.join(HOSPITAL_DOCUMENTS_DIR, name)


def accessible_upload(upload_id, username):
    """An upload the signed-in user may open: their own files, or hospital documents."""
    conn = users_db_connection()
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            """
            SELECT d.id, d.username, d.original_name, d.storage_name, d.extension,
                   d.status, d.created_at, d.source,
                   EXISTS(SELECT 1 FROM patient_medical_records r WHERE r.upload_id=d.id)
                       AS has_record
            FROM uploaded_documents d WHERE d.id=?
            """,
            (str(upload_id),),
        ).fetchone()
    finally:
        conn.close()
    if not row:
        return None
    source = infer_upload_source(row["username"], row["source"], bool(row["has_record"]))
    if row["username"] != username and source != "hospital_policy":
        return None
    storage_name = row["storage_name"]
    path = None
    if storage_name and os.path.basename(storage_name) == storage_name:
        candidate = os.path.join(UPLOAD_FOLDER, storage_name)
        if os.path.isfile(candidate):
            path = candidate
    result = dict(row)
    result["source"] = source
    result["path"] = path
    return result


def document_file_response(path, download_name, extension, download=False):
    extension = (extension or os.path.splitext(path)[1]).lower()
    inline_type = INLINE_FILE_TYPES.get(extension)
    as_attachment = bool(download) or inline_type is None
    mimetype = (
        DOWNLOAD_FILE_TYPES.get(extension) or inline_type or "application/octet-stream"
        if as_attachment else inline_type
    )
    response = send_file(
        path, mimetype=mimetype, as_attachment=as_attachment,
        download_name=download_name, max_age=0,
    )
    # Same-origin framing so the evidence panel can preview the page; text is never
    # rendered as HTML (text/plain + nosniff) and gets no active content.
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    if extension in (".pdf", ".png", ".jpg", ".jpeg", ".webp"):
        response.headers["Content-Security-Policy"] = "frame-ancestors 'self'"
    else:
        response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'self'"
    return response


@app.route("/documents/hospital/<filename>")
def hospital_document_file(filename):
    if "user" not in session and not session.get("admin_logged_in"):
        return redirect("/")
    path = hospital_document_path(filename)
    if not path:
        abort(404)
    return document_file_response(
        path, filename, os.path.splitext(filename)[1], request.args.get("download") == "1"
    )


@app.route("/api/uploads/<upload_id>/file")
def uploaded_file(upload_id):
    """View (inline) or download (?download=1) one of the signed-in user's files."""
    auth_error = api_auth_error()
    if auth_error:
        return auth_error
    upload = accessible_upload(upload_id, session["user"])
    if not upload or not upload["path"]:
        return jsonify({"error": "File not found."}), 404
    download = request.args.get("download") == "1"
    audit_event("upload.download" if download else "upload.view", target=upload_id)
    return document_file_response(
        upload["path"], upload["original_name"], upload["extension"], download
    )


@app.route("/api/uploads/<upload_id>/text")
def uploaded_file_text(upload_id):
    """Extracted text of one of the user's files (used to preview DOCX files)."""
    auth_error = api_auth_error()
    if auth_error:
        return auth_error
    upload = accessible_upload(upload_id, session["user"])
    if not upload or not upload["path"]:
        return jsonify({"error": "File not found."}), 404
    try:
        text = _extracted_document_text(
            upload["path"], os.path.getmtime(upload["path"]),
            (upload["extension"] or "").lower(), upload["original_name"],
        )
    except Exception:
        app.logger.exception("Could not extract text for preview of %s", upload_id)
        return jsonify({"error": "This file's text could not be extracted for preview."}), 422
    return jsonify({"name": upload["original_name"], "text": text})


@lru_cache(maxsize=32)
def _extracted_document_text(path, mtime, extension, name):
    with open(path, "rb") as handle:
        data = handle.read()
    _documents, text = extract_upload_documents_and_text(data, extension, name)
    return text


def _message_citations(message_id, username):
    conn = users_db_connection()
    try:
        row = conn.execute(
            "SELECT answer, sources FROM chat_history WHERE id=? AND username=?",
            (message_id, username),
        ).fetchone()
    finally:
        conn.close()
    if not row:
        return None, None
    try:
        data = json.loads(row[1] or "[]")
    except json.JSONDecodeError:
        data = []
    records = data.get("citations") if isinstance(data, dict) else None
    if not isinstance(records, list):
        items = data.get("items", []) if isinstance(data, dict) else data
        records = citations.citations_from_legacy_items(items if isinstance(items, list) else [])
    return row[0] or "", records


@app.route("/api/citations/<int:message_id>/<int:index>")
def citation_detail(message_id, index):
    """Evidence for one citation of one of the signed-in user's answers."""
    auth_error = api_auth_error()
    if auth_error:
        return auth_error
    username = session["user"]
    answer, records = _message_citations(message_id, username)
    if records is None or not 0 <= index < len(records):
        return jsonify({"error": "Citation not found."}), 404
    record = records[index]
    passages = [p for p in record.get("passages") or [] if isinstance(p, str)]
    claims = citations.answer_sentences_citing(answer, record.get("label", ""))
    page = record.get("page") if isinstance(record.get("page"), int) else None
    payload = {
        "label": record.get("label"),
        "name": record.get("name"),
        "page": page,
        "doc_type": record.get("doc_type"),
        "section": record.get("section"),
        "passages": passages,
        "claims": claims,
        "page_text": None,
        "page_text_kind": None,
        "page_count": None,
        "file_url": None,
        "external_url": record.get("url"),
        "pmid": record.get("pmid"),
        "notes": [],
    }
    path, extension = None, None
    if record.get("upload_id"):
        upload = accessible_upload(record["upload_id"], username)
        if upload and upload["path"]:
            path, extension = upload["path"], (upload["extension"] or "").lower()
            payload["file_url"] = f"/api/uploads/{upload['id']}/file"
        else:
            payload["notes"].append(
                "The original file is no longer available (it may have been deleted)."
            )
    elif record.get("file") and record.get("doc_type") in ("hospital", "unknown"):
        path = hospital_document_path(record["file"])
        if path:
            extension = os.path.splitext(path)[1].lower()
            payload["file_url"] = "/documents/hospital/" + quote(record["file"])
    if path and extension == ".pdf":
        if page is not None:
            try:
                text, count = citations.pdf_page_text(path, page)
            except Exception:
                app.logger.exception("Could not read page %s of %s", page, path)
                text, count = None, None
            payload["page_count"] = count
            if text is not None:
                payload["page_text"] = text
                payload["page_text_kind"] = "page"
            else:
                payload["notes"].append("The cited page could not be read from the PDF.")
    elif path and extension:
        try:
            payload["page_text"] = _extracted_document_text(
                path, os.path.getmtime(path), extension, record.get("name") or "document"
            )
            payload["page_text_kind"] = "document"
        except Exception:
            app.logger.exception("Could not extract text from %s", path)
            payload["notes"].append("The document text could not be extracted.")
    if not passages:
        payload["notes"].append(
            "This answer was saved before retrieved passages were stored, so the exact "
            "passage is not available; the sentences most similar to the answer are "
            "highlighted instead."
        )
    support = citations.supporting_sentences(
        passages or ([payload["page_text"]] if payload["page_text"] else []), claims
    )
    payload["support"] = support
    payload["passage_highlights"] = [
        [list(span) for sentence in support for span in citations.locate_spans(passage, sentence)]
        for passage in passages
    ]
    if payload["page_text"]:
        payload["highlights"] = citations.highlight_payload(
            payload["page_text"], passages, support
        )
        if passages and not payload["highlights"]["passage"]:
            payload["notes"].append(
                "The retrieved passage could not be matched exactly to the extracted "
                "text; it is shown separately."
            )
    else:
        payload["highlights"] = {"passage": [], "support": []}
    return jsonify(payload)


# RAG evaluation dashboard + PDF report (admin only).
import evaluation_routes  # noqa: E402

evaluation_routes.init_evaluation(
    app, vectorstore_getter=lambda: vectorstore, index_lock=UPLOAD_LOCK, audit=audit_event
)


@app.errorhandler(413)
def request_entity_too_large(error):
    if request.path.startswith("/api/"):
        return jsonify({"error": "The upload request is too large. Upload fewer or smaller files."}), 413
    return error


# ----------------------
# PATIENT HISTORY
# ----------------------

def _patient_history_sort_datetime(date_value, time_value=None):
    if not date_value:
        return datetime.min
    if time_value:
        try:
            return datetime.strptime(
                f"{date_value} {time_value}", "%Y-%m-%d %H:%M"
            )
        except (TypeError, ValueError):
            pass
    try:
        parsed = datetime.fromisoformat(str(date_value))
    except (TypeError, ValueError):
        return datetime.min
    return parsed.replace(tzinfo=None) if parsed.tzinfo else parsed


PATIENT_HISTORY_STATUS_LABELS = {
    "booked": "Booked (visit outcome not tracked)",
    "checked_in": "Checked in",
    "completed": "Visit completed",
    "cancelled": "Cancelled",
    "no_show": "Missed (no-show)",
}


def load_patient_history_records(username):
    records = []
    conn = users_db_connection()
    try:
        report_rows = conn.execute(
            """
            SELECT original_name, content, created_at
            FROM patient_medical_records
            WHERE username=?
            ORDER BY created_at DESC, id DESC
            """,
            (username,),
        ).fetchall()
    finally:
        conn.close()

    appointment_rows = [
        (item["department"], item["date"], item["time"], item["token"], item["status"])
        for item in appointments_service.list_patient_appointments(
            username, db_path=APPOINTMENTS_DB_PATH
        )
    ]

    for original_name, content, created_at in report_rows:
        records.append({
            "record_type": "report",
            "date": created_at or "Date not recorded",
            "filename": original_name or "Medical report",
            "content": content or "",
            "_sort_at": _patient_history_sort_datetime(created_at),
        })

    for department, appointment_date, appointment_time, token_number, status in appointment_rows:
        records.append({
            "record_type": "appointment",
            "date": appointment_date or "Date not recorded",
            "time": appointment_time or "Time not recorded",
            "doctor_name": None,
            "department": department,
            "diagnosis": None,
            "prescription": None,
            "treatment_details": None,
            "status": PATIENT_HISTORY_STATUS_LABELS.get(
                status, appointments_service.STATUS_LABELS.get(status, status)
            ),
            "status_code": status,
            "token_number": token_number,
            "_sort_at": _patient_history_sort_datetime(
                appointment_date, appointment_time
            ),
        })

    return records, bool(report_rows)


@app.route("/patient_history")
def patient_history():
    if "user" not in session:
        return redirect("/")

    username = session["user"]
    try:
        records, has_reports = load_patient_history_records(username)
        if not has_reports:
            legacy_history = get_patient_history_text(username)
            if legacy_history != NO_PATIENT_HISTORY:
                records.append({
                    "record_type": "report",
                    "date": "Date not recorded",
                    "filename": "Medical history",
                    "content": legacy_history,
                    "_sort_at": datetime.min,
                })
                has_reports = True

        if not has_reports:
            # Only legacy PDFs an administrator explicitly linked to this account.
            for filename, _path in linked_legacy_files(username, extension=".pdf"):
                records.append({
                    "record_type": "legacy_pdf",
                    "date": "Date not recorded",
                    "filename": f"Legacy medical report (PDF): {filename}",
                    "_sort_at": datetime.min,
                })

        records.sort(key=lambda record: record["_sort_at"], reverse=True)
        for record in records:
            record.pop("_sort_at")
    except (sqlite3.Error, OSError):
        app.logger.exception("Could not load patient medical history.")
        return render_template(
            "patient_history.html",
            records=[],
            has_reports=False,
            error_message=(
                "We couldn't load your medical history right now. "
                "Please try again later."
            ),
        ), 500

    return render_template(
        "patient_history.html",
        records=records,
        has_reports=has_reports,
        error_message=None,
    )

# ----------------------
# BOOK APPOINTMENT
# ----------------------

def _appointment_page(slots=None, message="", department="", date_value="", status=200):
    today = datetime.now().date()
    return render_template(
        "appointment.html",
        slots=slots or [],
        message=message,
        departments=appointments_service.list_departments(),
        selected_department=department,
        selected_date=date_value,
        min_date=today.isoformat(),
        max_date=appointments_service.max_booking_date(today).isoformat(),
        horizon_days=appointments_service.booking_horizon_days(),
        max_active=appointments_service.max_active_bookings(),
    ), status


@app.route("/appointment", methods=["GET", "POST"])
def appointment():

    if "user" not in session:
        return redirect("/")

    slots = []
    message = ""
    doctor = request.form.get("doctor", "").strip()
    date = request.form.get("date", "").strip()

    if request.method == "POST":
        if not doctor or not date:
            message = "Please select a department and date."
        elif doctor not in appointments_service.list_departments():
            message = "Please select a valid department."
        else:
            problem = appointments_service.date_problem(date)
            if problem:
                message = problem
            else:
                slots = get_available_slots(doctor, date)
                if not slots:
                    message = "No slots are left for that day. Choose another date."

    return _appointment_page(slots, message, doctor, date)

@app.route("/book_slot", methods=["POST"])
def book_slot():

    if "user" not in session:
        return redirect("/")

    username = session["user"]
    doctor = request.form.get("doctor", "").strip()
    date = request.form.get("date", "").strip()
    time = request.form.get("time", "").strip()

    def remaining_slots():
        if doctor in APPOINTMENT_DEPARTMENTS and is_valid_appointment_date(date):
            return get_available_slots(doctor, date)
        return []

    if not csrf_ok():
        return _appointment_page(
            remaining_slots(),
            "Your session expired. Refresh the page and try again.",
            doctor, date, status=403,
        )

    try:
        booked = appointments_service.book_appointment(
            username, doctor, date, time, db_path=APPOINTMENTS_DB_PATH
        )
    except BookingError as exc:
        audit_event("appointment.book", "failure", target=f"{doctor} {date} {time}",
                    detail=exc.code)
        if exc.code == "conflict":
            message = "Slot already booked. Try another available time."
        elif exc.code in ("limit", "token"):
            message = exc.message
        else:
            message = f"That appointment slot is unavailable. {exc.message}"
        return _appointment_page(remaining_slots(), message, doctor, date)

    audit_event("appointment.book", "success", target=booked["token"],
                detail=f"{doctor} {date} {time}")
    return redirect(url_for("dashboard", booked_token=booked["token"]))


def is_valid_appointment_date(date_str):
    return appointments_service.is_valid_appointment_date(date_str)

#------------------------
# Generate Slots
#-----------------------

def generate_slots():
    return appointments_service.generate_slots()

#----------------------
# Available slots
#----------------------


def get_available_slots(doctor, date_str):
    return appointments_service.get_available_slots(
        doctor, date_str, db_path=APPOINTMENTS_DB_PATH
    )


# ----------------------
# CLEAR CHAT HISTORY
# ----------------------

@app.route("/api/conversations", methods=["GET"])
def api_conversations():
    """The signed-in user's conversations for the chat history sidebar."""
    auth_error = api_auth_error()
    if auth_error:
        return auth_error
    return jsonify({"conversations": list_conversations(session["user"])})


@app.route("/clear_chat", methods=["POST"])
def clear_chat():
    auth_error = api_auth_error(require_csrf=True)
    if auth_error:
        return auth_error

    username = session["user"]

    conn = users_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM chat_history WHERE username=?", (username,))
    cursor.execute("DELETE FROM conversations WHERE username=?", (username,))
    conn.commit()
    conn.close()

    session.pop("chat_history", None)

    return jsonify({"status": "ok"})


from fpdf import FPDF

@app.route("/download_summary")
def download_summary():
    if "user" not in session:
        return redirect("/")

    username = session["user"]
    content = get_patient_history_text(username)
    content = content.replace('–', '-').replace('—', '-')
    content = content.replace('‘', "'").replace('’', "'")
    content = content.replace('“', '"').replace('”', '"')
    safe_content = content.encode('latin-1', 'replace').decode('latin-1')

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', 16)
    
    pdf.cell(200, 10, txt="Sunrise Multispecialty Hospital", ln=True, align='C')
    pdf.set_font("Arial", 'B', 12)
    patient_name = str(session.get("name") or username).encode("latin-1", "replace").decode("latin-1")
    pdf.cell(200, 10, txt=f"Medical History Report: {patient_name}", ln=True, align='C')
    pdf.ln(10)
    
    pdf.set_font("Arial", size=11)
    pdf.multi_cell(0, 10, txt=safe_content)
    output = io.BytesIO(pdf.output())
    output.seek(0)
    return send_file(
        output,
        as_attachment=True,
        download_name="Medical_History.pdf",
        mimetype="application/pdf",
    )


@app.route("/cancel_appointment/<int:appt_id>", methods=["GET", "POST"])
def cancel_appointment(appt_id):
    if "user" not in session:
        return redirect("/")

    username = session["user"]
    if request.method == "GET":
        # Old links used GET; state changes now need a CSRF-protected POST,
        # so show a confirmation form instead of cancelling.
        appointment = appointments_service.get_appointment(
            appt_id, username=username, db_path=APPOINTMENTS_DB_PATH
        )
        if not appointment:
            flash("Error: Appointment not found.", "error")
            return redirect(url_for("dashboard"))
        return render_template(
            "confirm_action.html",
            title="Cancel appointment",
            message=(
                f"Cancel your {appointment['department']} appointment on "
                f"{appointment['date']} at {appointment['time']} "
                f"(token {appointment['token']})? The slot will be released."
            ),
            action_url=url_for("cancel_appointment", appt_id=appt_id),
            confirm_label="Yes, cancel appointment",
            back_url=url_for("dashboard"),
            danger=True,
        )

    if not csrf_ok():
        flash("Error: Your session expired. Refresh the page and try again.", "error")
        return redirect(url_for("dashboard"))

    ok, message, appointment = appointments_service.cancel_appointment(
        appt_id, username=username, enforce_notice=True, db_path=APPOINTMENTS_DB_PATH
    )
    audit_event(
        "appointment.cancel",
        "success" if ok else "failure",
        target=(appointment or {}).get("token") or f"id:{appt_id}",
        detail=None if ok else message,
    )
    flash(("Success: " if ok else "Error: ") + message, "success" if ok else "error")
    return redirect(url_for("dashboard"))


def appointment_qr_payload(token):
    return appointments_service.build_qr_payload(token, app.secret_key)


def _qr_image_reader(payload):
    import qrcode
    from reportlab.lib.utils import ImageReader

    qr = qrcode.QRCode(
        error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=6, border=2
    )
    qr.add_data(payload)
    qr.make(fit=True)
    image = qr.make_image(fill_color="black", back_color="white").get_image()
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return ImageReader(buffer)


@app.route("/download_slip/<int:appointment_id>")
def download_slip(appointment_id):
    if "user" not in session:
        return redirect("/")

    appt = appointments_service.get_appointment(
        appointment_id, username=session["user"], db_path=APPOINTMENTS_DB_PATH
    )
    if not appt:
        return "Appointment not found", 404

    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    output = io.BytesIO()
    pdf = canvas.Canvas(output, pagesize=A4)
    page_width, page_height = A4
    pdf.setFillColor(colors.HexColor("#1f6f8b"))
    pdf.rect(0, page_height - 105, page_width, 105, fill=1, stroke=0)
    pdf.setFillColor(colors.white)
    pdf.setFont("Helvetica-Bold", 22)
    pdf.drawCentredString(page_width / 2, page_height - 52, "SUNRISE AI HOSPITAL")
    pdf.setFont("Helvetica", 12)
    pdf.drawCentredString(page_width / 2, page_height - 76, "Digital Appointment Slip")

    pdf.setFillColor(colors.black)
    pdf.setFont("Helvetica-Bold", 18)
    pdf.drawString(55, page_height - 155, f"Token Number: {appt['token']}")
    pdf.setFont("Helvetica", 12)
    patient_name = str(session.get("name") or session["user"]).encode(
        "latin-1", "replace"
    ).decode("latin-1")
    pdf.drawString(55, page_height - 190, f"Patient Name: {patient_name}")
    pdf.drawString(55, page_height - 216, f"Doctor Name/Department: {appt['department']}")
    pdf.drawString(55, page_height - 242, f"Date: {appt['date']}")
    pdf.drawString(55, page_height - 268, f"Time: {appt['time']}")
    pdf.drawString(55, page_height - 294, f"Status: {appt['status_label']}")
    if appt["status"] in appointments_service.ACTIVE_STATUSES:
        pdf.drawString(55, page_height - 330, "Please arrive 15 minutes before your appointment.")
        pdf.drawString(55, page_height - 348, "Show the QR code at the front desk for check-in.")
        qr_size = 150
        pdf.drawImage(
            _qr_image_reader(appointment_qr_payload(appt["token"])),
            page_width - 55 - qr_size,
            page_height - 140 - qr_size,
            width=qr_size,
            height=qr_size,
        )
    else:
        pdf.setFillColor(colors.HexColor("#b42318"))
        pdf.setFont("Helvetica-Bold", 14)
        pdf.drawString(55, page_height - 330, "This appointment is no longer active.")

    pdf.save()
    output.seek(0)

    return send_file(
        output,
        as_attachment=True,
        download_name=f"Appointment_Slip_{appt['id']}.pdf",
        mimetype="application/pdf",
    )

@app.route('/admin_login', methods=['POST'])
def admin_login():
    username = request.form.get('admin_user', '')
    password = request.form.get('admin_pass', '')
    ip = client_ip()
    limiter_name = "admin:" + username

    if not csrf_ok():
        return _render_login("Your session expired. Please try again.", 400, tab="admin")

    wait = LOGIN_LIMITER.retry_after(ip, limiter_name)
    if wait:
        audit_event("admin_login", "locked", target=username, actor=username, role="admin")
        return _render_login(_lockout_message(wait), 429, tab="admin")

    admin_user = os.getenv("ADMIN_USERNAME")
    admin_password = os.getenv("ADMIN_PASSWORD")
    configured = bool(admin_user and admin_password)
    if not configured:
        # Logged for the operator; the response does not reveal configuration state.
        app.logger.warning(
            "Administrator sign-in attempted but ADMIN_USERNAME/ADMIN_PASSWORD are not set."
        )

    if (
        configured
        and username
        and password
        and security.secrets_equal(admin_user, username)
        and security.secrets_equal(admin_password, password)
    ):
        LOGIN_LIMITER.record_success(ip, limiter_name)
        session.clear()
        session.permanent = True
        session['admin_logged_in'] = True
        session["admin_csrf_token"] = secrets.token_urlsafe(32)
        audit_event("admin_login", "success", target=username, actor="admin", role="admin")
        return redirect('/admin_dashboard')

    locked = LOGIN_LIMITER.record_failure(ip, limiter_name)
    audit_event("admin_login", "failure", target=username, actor=username, role="admin",
                detail="locked out" if locked else None)
    if locked:
        return _render_login(_lockout_message(LOGIN_LIMITER.lockout), 429, tab="admin")
    return _render_login("Invalid Admin Credentials", 401, tab="admin")


# ----------------------
# ADMIN HELPERS
# ----------------------

ADMIN_PAGE_SIZE = 20
ADMIN_QUERY_KEYS = {
    "q", "patients_page", "apt_date", "apt_department", "apt_status", "apt_q",
    "apt_page", "audit_page",
}


def _page_number(name):
    try:
        return max(1, int(request.args.get(name, "1")))
    except ValueError:
        return 1


def _pagination(total, page, per_page=ADMIN_PAGE_SIZE):
    pages = max(1, math.ceil(total / per_page)) if total else 1
    page = min(page, pages)
    return {
        "page": page,
        "pages": pages,
        "total": total,
        "has_prev": page > 1,
        "has_next": page < pages,
    }


def _admin_url(anchor=None, **changes):
    """Current dashboard URL with some query parameters replaced."""
    args = {
        key: value
        for key, value in request.args.items()
        if value != "" and key in ADMIN_QUERY_KEYS
    }
    for key, value in changes.items():
        if value in (None, ""):
            args.pop(key, None)
        else:
            args[key] = value
    url = url_for("admin_dashboard", **args)
    return f"{url}#{anchor}" if anchor else url


def _safe_admin_next(default="/admin_dashboard"):
    target = request.form.get("next") or request.args.get("next") or ""
    if target.startswith("/admin") and not target.startswith("//") and "\\" not in target:
        return target
    return default


def _admin_post_guard():
    """None if the request is an authorised admin POST, else a response."""
    if not session.get("admin_logged_in"):
        return redirect('/')
    if not admin_csrf_ok():
        flash("Session expired. Refresh and try again.", "error")
        return redirect(_safe_admin_next())
    return None


def system_health():
    health = {}
    try:
        with UPLOAD_LOCK:
            index = getattr(vectorstore, "index", None)
            health["faiss_loaded"] = index is not None
            health["vector_count"] = int(index.ntotal) if index is not None else 0
    except Exception:
        app.logger.exception("Could not read FAISS index size")
        health["faiss_loaded"] = False
        health["vector_count"] = 0
    try:
        # Configuration + recent-call status only; live=False makes no network call.
        llm = provider_health(live=False)
        providers = {item["name"]: item for item in llm.get("providers", [])}
    except Exception:
        app.logger.exception("Could not read LLM provider health")
        llm, providers = {}, {}
    health["gemini_configured"] = bool(providers.get("gemini", {}).get("configured"))
    health["groq_configured"] = bool(providers.get("groq", {}).get("configured"))
    health["llm_configured"] = health["gemini_configured"] or health["groq_configured"]
    health["llm_primary"] = llm.get("primary")
    health["llm_fallback"] = llm.get("fallback_enabled")
    health["llm_cooldowns"] = [
        name for name, item in providers.items() if item.get("cooldown_remaining_s")
    ]
    try:
        conn = users_db_connection()
        try:
            conn.execute("SELECT 1 FROM users LIMIT 1").fetchall()
        finally:
            conn.close()
        health["users_db"] = True
    except sqlite3.Error:
        health["users_db"] = False
    try:
        conn = appointments_service.connect(APPOINTMENTS_DB_PATH)
        try:
            conn.execute("SELECT 1 FROM appointments LIMIT 1").fetchall()
        finally:
            conn.close()
        health["appointments_db"] = True
    except sqlite3.Error:
        health["appointments_db"] = False
    health["ok"] = all(
        health[key]
        for key in ("faiss_loaded", "llm_configured", "users_db", "appointments_db")
    )
    return health


def _like(value):
    return "%" + str(value).replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def list_patients(query="", page=1, per_page=ADMIN_PAGE_SIZE):
    where, params = "", []
    if query:
        where = " WHERE username LIKE ? ESCAPE '\\' OR fullname LIKE ? ESCAPE '\\'"
        params = [_like(query), _like(query)]
    conn = users_db_connection()
    conn.row_factory = sqlite3.Row
    try:
        total = conn.execute("SELECT COUNT(*) FROM users" + where, params).fetchone()[0]
        rows = conn.execute(
            "SELECT fullname, username, role FROM users" + where
            + " ORDER BY fullname COLLATE NOCASE, username LIMIT ? OFFSET ?",
            [*params, per_page, (page - 1) * per_page],
        ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows], total


def list_patient_documents(username):
    conn = users_db_connection()
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT d.id, d.username, d.original_name, d.extension, d.status, d.error,
                   d.created_at, d.source, d.storage_name,
                   EXISTS(SELECT 1 FROM patient_medical_records r WHERE r.upload_id=d.id)
                       AS has_record
            FROM uploaded_documents d
            WHERE d.username=?
            ORDER BY d.created_at DESC
            """,
            (username,),
        ).fetchall()
    finally:
        conn.close()
    return [upload_record_to_json(row) for row in rows]


def list_audit_entries(page=1, per_page=ADMIN_PAGE_SIZE, actor=None):
    where, params = "", []
    if actor:
        where = " WHERE actor=? OR target=?"
        params = [actor, actor]
    conn = users_db_connection()
    conn.row_factory = sqlite3.Row
    try:
        total = conn.execute("SELECT COUNT(*) FROM audit_log" + where, params).fetchone()[0]
        rows = conn.execute(
            "SELECT id, ts, actor, role, action, target, ip, outcome, detail FROM audit_log"
            + where + " ORDER BY id DESC LIMIT ? OFFSET ?",
            [*params, per_page, (page - 1) * per_page],
        ).fetchall()
    finally:
        conn.close()
    return [dict(row) for row in rows], total


@app.route('/admin_dashboard')
def admin_dashboard():
    if not session.get('admin_logged_in'):
        return redirect('/')

    today = datetime.now().date().isoformat()
    today_count = appointments_service.count_for_date(today, db_path=APPOINTMENTS_DB_PATH)

    # Appointments: filters + pagination
    apt_filters = {
        "date": request.args.get("apt_date", "").strip(),
        "department": request.args.get("apt_department", "").strip(),
        "status": request.args.get("apt_status", "").strip(),
        "q": request.args.get("apt_q", "").strip(),
    }
    if apt_filters["department"] not in appointments_service.list_departments():
        apt_filters["department"] = ""
    if apt_filters["status"] not in appointments_service.STATUSES:
        apt_filters["status"] = ""
    apt_page = _page_number("apt_page")
    all_appointments, apt_total = appointments_service.list_appointments(
        date_value=apt_filters["date"] or None,
        department=apt_filters["department"] or None,
        status=apt_filters["status"] or None,
        username_query=apt_filters["q"] or None,
        page=apt_page,
        per_page=ADMIN_PAGE_SIZE,
        db_path=APPOINTMENTS_DB_PATH,
    )
    apt_pagination = _pagination(apt_total, apt_page)

    # Patients: search + pagination
    patient_query = request.args.get("q", "").strip()
    patients_page = _page_number("patients_page")
    patients, patients_total = list_patients(patient_query, patients_page)
    patients_pagination = _pagination(patients_total, patients_page)

    conn_user = users_db_connection()
    cursor_user = conn_user.cursor()
    total_patients = cursor_user.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    chat_metrics = cursor_user.execute(
        """
        SELECT
            COUNT(*),
            COALESCE(SUM(CASE WHEN res_type='success' THEN 1 ELSE 0 END), 0),
            COALESCE(SUM(CASE WHEN res_type='info' THEN 1 ELSE 0 END), 0),
            COALESCE(SUM(CASE WHEN res_type='error' THEN 1 ELSE 0 END), 0)
        FROM chat_history
        """
    ).fetchone()
    patient_usernames = [
        row[0]
        for row in cursor_user.execute(
            "SELECT username FROM users ORDER BY username LIMIT 1000"
        ).fetchall()
    ]
    conn_user.row_factory = sqlite3.Row
    policy_documents = [
        dict(row)
        for row in conn_user.execute(
            """
            SELECT id, original_name, status, error, created_at
            FROM uploaded_documents
            WHERE username=?
            ORDER BY created_at DESC
            """,
            (HOSPITAL_DOCUMENT_OWNER,),
        ).fetchall()
    ]
    conn_user.close()

    audit_page = _page_number("audit_page")
    audit_entries, audit_total = list_audit_entries(audit_page)
    audit_pagination = _pagination(audit_total, audit_page)

    uploaded_id = request.args.get("uploaded")
    if uploaded_id:
        conn = users_db_connection()
        try:
            row = conn.execute(
                "SELECT original_name, status FROM uploaded_documents WHERE id=?",
                (uploaded_id,),
            ).fetchone()
        finally:
            conn.close()
        if row and row[1] == "ready":
            flash(f"{row[0]} indexed successfully.", "success")

    csrf_token = session.setdefault(
        "admin_csrf_token", secrets.token_urlsafe(32)
    )

    return render_template('admin_dashboard.html',
                           appointments=all_appointments,
                           apt_filters=apt_filters,
                           apt_pagination=apt_pagination,
                           total_patients=total_patients,
                           today_count=today_count,
                           patients=patients,
                           patient_query=patient_query,
                           patients_pagination=patients_pagination,
                           patient_usernames=patient_usernames,
                           chat_metrics=chat_metrics,
                           policy_documents=policy_documents,
                           legacy_files=list_legacy_record_files(),
                           audit_entries=audit_entries,
                           audit_pagination=audit_pagination,
                           health=system_health(),
                           departments=appointments_service.list_departments(),
                           statuses=appointments_service.STATUSES,
                           status_labels=appointments_service.STATUS_LABELS,
                           admin_url=_admin_url,
                           current_url=request.full_path.rstrip("?"),
                           csrf_token=csrf_token)


def index_admin_document(data, display_name, username, include_patient_record=False):
    extension = os.path.splitext(display_name)[1].lower()
    file_hash = hashlib.sha256(data).hexdigest()
    upload_id = uuid.uuid4().hex
    storage_name = f"{upload_id}{extension}"
    storage_path = os.path.join(UPLOAD_FOLDER, storage_name)

    with UPLOAD_LOCK:
        conn = users_db_connection()
        conn.row_factory = sqlite3.Row
        duplicate = conn.execute(
            """
            SELECT id, original_name, extension, status, error, created_at
            FROM uploaded_documents
            WHERE username=? AND sha256=? AND status IN ('processing', 'ready')
            ORDER BY created_at DESC LIMIT 1
            """,
            (username, file_hash),
        ).fetchone()
        if duplicate:
            result = upload_record_to_json(duplicate)
            result["duplicate"] = True
            conn.close()
            return result

        try:
            with open(storage_path, "xb") as stored_file:
                stored_file.write(data)
            conn.execute(
                """
                INSERT INTO uploaded_documents
                    (id, username, original_name, storage_name, extension, sha256,
                     status, source)
                VALUES (?, ?, ?, ?, ?, ?, 'processing', ?)
                """,
                (
                    upload_id, username, display_name, storage_name, extension, file_hash,
                    "admin_report" if include_patient_record else "hospital_policy",
                ),
            )
            conn.commit()
        except OSError as exc:
            conn.close()
            if os.path.exists(storage_path):
                os.remove(storage_path)
            raise UploadProcessingError(
                "The file could not be stored securely. Please try again."
            ) from exc
        except sqlite3.Error:
            conn.close()
            if os.path.exists(storage_path):
                os.remove(storage_path)
            app.logger.exception("Could not register administrator upload")
            raise UploadProcessingError(
                "The upload could not be registered. Please try again."
            )
        conn.close()

    faiss_ids = []
    try:
        chunks, extracted_text = extract_upload_documents_and_text(
            data, extension, display_name,
            doc_type="patient_report" if include_patient_record else "hospital",
        )
        for chunk in chunks:
            chunk.metadata["upload_id"] = upload_id
            if include_patient_record:
                chunk.metadata["username"] = username
        faiss_ids = [uuid.uuid4().hex for _ in chunks]

        with UPLOAD_LOCK:
            vectorstore.add_documents(chunks, ids=faiss_ids)
            conn = None
            try:
                vectorstore.save_local(DB_FAISS_PATH)
                conn = users_db_connection()
                conn.executemany(
                    """
                    INSERT INTO uploaded_chunks (id, upload_id, faiss_id, page_number)
                    VALUES (?, ?, ?, ?)
                    """,
                    [
                        (
                            uuid.uuid4().hex,
                            upload_id,
                            faiss_id,
                            chunk.metadata.get("page_number"),
                        )
                        for chunk, faiss_id in zip(chunks, faiss_ids)
                    ],
                )
                if include_patient_record:
                    conn.execute(
                        """
                        INSERT INTO patient_medical_records
                            (username, upload_id, original_name, content)
                        VALUES (?, ?, ?, ?)
                        """,
                        (username, upload_id, display_name, extracted_text),
                    )
                conn.execute(
                    """
                    UPDATE uploaded_documents
                    SET status='ready', error=NULL
                    WHERE id=? AND username=?
                    """,
                    (upload_id, username),
                )
                conn.commit()
                conn.close()
            except Exception:
                if conn is not None:
                    conn.rollback()
                    conn.close()
                present_ids = set(vectorstore.index_to_docstore_id.values())
                ids_to_remove = [item for item in faiss_ids if item in present_ids]
                if ids_to_remove:
                    vectorstore.delete(ids=ids_to_remove)
                    vectorstore.save_local(DB_FAISS_PATH)
                raise
    except Exception as exc:
        app.logger.exception("Could not process administrator upload")
        with UPLOAD_LOCK:
            present_ids = set(vectorstore.index_to_docstore_id.values())
            ids_to_remove = [item for item in faiss_ids if item in present_ids]
            if ids_to_remove:
                vectorstore.delete(ids=ids_to_remove)
                vectorstore.save_local(DB_FAISS_PATH)
            conn = users_db_connection()
            conn.execute(
                """
                UPDATE uploaded_documents SET status='failed', error=?
                WHERE id=? AND username=?
                """,
                (
                    (str(exc) if isinstance(exc, UploadProcessingError)
                     else GENERIC_UPLOAD_ERROR)[:500],
                    upload_id,
                    username,
                ),
            )
            conn.commit()
            conn.close()
        if isinstance(exc, UploadProcessingError):
            raise
        raise UploadProcessingError(GENERIC_UPLOAD_ERROR) from exc

    return {
        "id": upload_id,
        "name": display_name,
        "type": extension,
        "status": "ready",
        "error": None,
    }


@app.route('/admin_upload', methods=['POST'])
def admin_upload():
    guard = _admin_post_guard()
    if guard:
        return guard

    def done(message, category="info", anchor="dashboard"):
        flash(message, category)
        return redirect(url_for("admin_dashboard") + f"#{anchor}")

    policy_file = request.files.get("policy_file")
    report_file = request.files.get("report_file")
    is_policy = bool(policy_file and policy_file.filename)
    uploaded_file = policy_file if is_policy else report_file
    anchor = "dashboard" if is_policy else "patients"
    if not uploaded_file or not uploaded_file.filename:
        return done("Choose a policy or patient report to upload.", "error")

    display_name = secure_filename(uploaded_file.filename)
    extension = os.path.splitext(display_name)[1].lower()
    allowed_extensions = SUPPORTED_DOCUMENT_EXTENSIONS
    if not display_name or extension not in allowed_extensions:
        return done("Upload a PDF, DOCX, TXT, or CSV document.", "error", anchor)
    if is_policy and extension != ".pdf":
        return done("Hospital policy uploads must be PDF files.", "error", anchor)

    data = uploaded_file.stream.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        return done("Each upload must be 15 MB or smaller.", "error", anchor)
    if not data:
        return done("The selected file is empty.", "error", anchor)

    if is_policy:
        owner = HOSPITAL_DOCUMENT_OWNER
        include_patient_record = False
    else:
        owner = request.form.get("patient_username", "").strip()
        if not owner:
            return done("Select the patient's username.", "error", anchor)
        conn = users_db_connection()
        patient_exists = conn.execute(
            "SELECT 1 FROM users WHERE username=?", (owner,)
        ).fetchone()
        conn.close()
        if not patient_exists or owner == HOSPITAL_DOCUMENT_OWNER:
            return done("No patient account matches that username.", "error", anchor)
        include_patient_record = True

    try:
        result = index_admin_document(
            data, display_name, owner, include_patient_record=include_patient_record
        )
    except UploadProcessingError as exc:
        audit_event("admin.upload", "failure", target=f"{owner}:{display_name}",
                    detail=str(exc))
        return done(str(exc), "error", anchor)

    audit_event("admin.upload", "success", target=f"{owner}:{display_name}",
                detail="duplicate" if result.get("duplicate") else result.get("id"))
    if result.get("duplicate"):
        message = f"{display_name} is already indexed."
    else:
        message = f"{display_name} uploaded and indexed successfully."
    return done(message, "success", anchor)


# ----------------------
# ADMIN: USERS & PATIENT RECORDS
# ----------------------

@app.route("/admin/users/<username>/role", methods=["POST"])
def admin_set_role(username):
    guard = _admin_post_guard()
    if guard:
        return guard
    role = request.form.get("role", "")
    if role not in USER_ROLES:
        flash("Choose a valid role (patient or clinician).", "error")
        return redirect(_safe_admin_next())
    conn = users_db_connection()
    try:
        row = conn.execute("SELECT role FROM users WHERE username=?", (username,)).fetchone()
        if row:
            conn.execute("UPDATE users SET role=? WHERE username=?", (role, username))
            conn.commit()
    finally:
        conn.close()
    if not row:
        audit_event("role.change", "failure", target=username, detail="unknown user")
        flash("No patient account matches that username.", "error")
        return redirect(_safe_admin_next())
    audit_event("role.change", "success", target=username, detail=f"{row[0]} -> {role}")
    flash(f"{username} is now a {role}.", "success")
    return redirect(_safe_admin_next())


@app.route("/admin/patients/<username>")
def admin_patient_detail(username):
    if not session.get("admin_logged_in"):
        return redirect('/')
    conn = users_db_connection()
    conn.row_factory = sqlite3.Row
    try:
        patient = conn.execute(
            "SELECT fullname, mobile, username, role FROM users WHERE username=?",
            (username,),
        ).fetchone()
        chat_count = conn.execute(
            "SELECT COUNT(*) FROM chat_history WHERE username=?", (username,)
        ).fetchone()[0] if patient else 0
    finally:
        conn.close()
    if not patient:
        flash("No patient account matches that username.", "error")
        return redirect(url_for("admin_dashboard") + "#patients")
    audit_event("admin.record_view", "success", target=username)
    return render_template(
        "admin_patient.html",
        patient=dict(patient),
        documents=list_patient_documents(username),
        appointments=appointments_service.list_patient_appointments(
            username, db_path=APPOINTMENTS_DB_PATH
        ),
        legacy_links=[name for name, _ in linked_legacy_files(username)],
        legacy_files=list_legacy_record_files(),
        chat_count=chat_count,
        roles=USER_ROLES,
        statuses=appointments_service.STATUSES,
        status_labels=appointments_service.STATUS_LABELS,
        current_url=request.path,
        csrf_token=session.setdefault("admin_csrf_token", secrets.token_urlsafe(32)),
    )


@app.route("/admin/documents/<upload_id>/delete", methods=["POST"])
def admin_delete_document(upload_id):
    guard = _admin_post_guard()
    if guard:
        return guard
    try:
        deleted = delete_upload_record(upload_id)
    except UploadNotFound:
        flash("Document not found.", "error")
        return redirect(_safe_admin_next())
    except RuntimeError:
        audit_event("admin.document_delete", "failure", target=upload_id,
                    detail="FAISS removal failed")
        flash("The document could not be removed from search. Please try again.", "error")
        return redirect(_safe_admin_next())
    audit_event("admin.document_delete", "success",
                target=f"{deleted['username']}:{deleted['original_name']}",
                detail=upload_id)
    flash(f"{deleted['original_name']} was deleted and removed from search.", "success")
    return redirect(_safe_admin_next())


def reindex_upload(upload_id):
    """Re-extract a stored hospital policy / admin report and replace its vectors."""
    conn = users_db_connection()
    conn.row_factory = sqlite3.Row
    try:
        upload = conn.execute(
            """
            SELECT d.id, d.username, d.original_name, d.storage_name, d.extension, d.source,
                   EXISTS(SELECT 1 FROM patient_medical_records r WHERE r.upload_id=d.id)
                       AS has_record
            FROM uploaded_documents d WHERE d.id=?
            """,
            (upload_id,),
        ).fetchone()
    finally:
        conn.close()
    if not upload:
        raise UploadNotFound(upload_id)
    source = infer_upload_source(upload["username"], upload["source"], bool(upload["has_record"]))
    if source not in ("hospital_policy", "admin_report"):
        raise UploadProcessingError("Only hospital policies and staff-uploaded reports can be re-indexed.")
    storage_name = upload["storage_name"]
    if os.path.basename(storage_name) != storage_name:
        raise UploadProcessingError("The stored file name is invalid.")
    try:
        with open(os.path.join(UPLOAD_FOLDER, storage_name), "rb") as stored:
            data = stored.read()
    except OSError as exc:
        raise UploadProcessingError("The stored file is missing; delete and upload it again.") from exc

    try:
        chunks, extracted_text = extract_upload_documents_and_text(
            data, upload["extension"], upload["original_name"],
            doc_type="patient_report" if source == "admin_report" else "hospital",
        )
    except UploadProcessingError:
        raise
    except Exception as exc:
        app.logger.exception("Could not re-extract upload %s", upload_id)
        raise UploadProcessingError(GENERIC_UPLOAD_ERROR) from exc
    for chunk in chunks:
        chunk.metadata["upload_id"] = upload_id
        if source == "admin_report":
            chunk.metadata["username"] = upload["username"]
    new_ids = [uuid.uuid4().hex for _ in chunks]

    with UPLOAD_LOCK:
        conn = users_db_connection()
        try:
            old_ids = [
                row[0]
                for row in conn.execute(
                    "SELECT faiss_id FROM uploaded_chunks WHERE upload_id=?", (upload_id,)
                ).fetchall()
            ]
            vectorstore.add_documents(chunks, ids=new_ids)
            try:
                conn.execute("DELETE FROM uploaded_chunks WHERE upload_id=?", (upload_id,))
                conn.executemany(
                    "INSERT INTO uploaded_chunks (id, upload_id, faiss_id, page_number) "
                    "VALUES (?, ?, ?, ?)",
                    [
                        (uuid.uuid4().hex, upload_id, faiss_id, chunk.metadata.get("page_number"))
                        for chunk, faiss_id in zip(chunks, new_ids)
                    ],
                )
                if source == "admin_report":
                    conn.execute(
                        "UPDATE patient_medical_records SET content=? WHERE upload_id=?",
                        (extracted_text, upload_id),
                    )
                conn.execute(
                    "UPDATE uploaded_documents SET status='ready', error=NULL WHERE id=?",
                    (upload_id,),
                )
                conn.commit()
            except Exception:
                conn.rollback()
                vectorstore.delete(ids=new_ids)
                raise
            present = set(vectorstore.index_to_docstore_id.values())
            stale = [item for item in old_ids if item in present]
            if stale:
                vectorstore.delete(ids=stale)
            vectorstore.save_local(DB_FAISS_PATH)
        finally:
            conn.close()
    return {"id": upload_id, "name": upload["original_name"], "chunks": len(chunks)}


@app.route("/admin/documents/<upload_id>/reindex", methods=["POST"])
def admin_reindex_document(upload_id):
    guard = _admin_post_guard()
    if guard:
        return guard
    try:
        result = reindex_upload(upload_id)
    except UploadNotFound:
        flash("Document not found.", "error")
        return redirect(_safe_admin_next())
    except UploadProcessingError as exc:
        audit_event("admin.document_reindex", "failure", target=upload_id, detail=str(exc))
        flash(str(exc), "error")
        return redirect(_safe_admin_next())
    except Exception:
        app.logger.exception("Re-index failed for %s", upload_id)
        audit_event("admin.document_reindex", "failure", target=upload_id)
        flash("Re-indexing failed. Check the server log.", "error")
        return redirect(_safe_admin_next())
    audit_event("admin.document_reindex", "success", target=result["name"],
                detail=f"{result['chunks']} chunks")
    flash(f"{result['name']} re-indexed ({result['chunks']} passages).", "success")
    return redirect(_safe_admin_next())


@app.route("/admin/legacy/link", methods=["POST"])
def admin_link_legacy_record():
    guard = _admin_post_guard()
    if guard:
        return guard
    filename = request.form.get("filename", "")
    username = request.form.get("username", "").strip()
    if not resolve_legacy_record_path(filename):
        flash("That legacy record file was not found.", "error")
        return redirect(_safe_admin_next())
    conn = users_db_connection()
    try:
        if not conn.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
            flash("No patient account matches that username.", "error")
            return redirect(_safe_admin_next())
        try:
            conn.execute(
                "INSERT INTO legacy_record_links(username, filename, linked_by) VALUES (?, ?, ?)",
                (username, filename, "admin"),
            )
            conn.commit()
        except sqlite3.IntegrityError:
            flash("That file is already linked to an account. Unlink it first.", "error")
            return redirect(_safe_admin_next())
    finally:
        conn.close()
    audit_event("legacy.link", "success", target=username, detail=filename)
    flash(f"{filename} linked to {username}.", "success")
    return redirect(_safe_admin_next())


@app.route("/admin/legacy/unlink", methods=["POST"])
def admin_unlink_legacy_record():
    guard = _admin_post_guard()
    if guard:
        return guard
    filename = request.form.get("filename", "")
    conn = users_db_connection()
    try:
        row = conn.execute(
            "SELECT username FROM legacy_record_links WHERE filename=?", (filename,)
        ).fetchone()
        conn.execute("DELETE FROM legacy_record_links WHERE filename=?", (filename,))
        conn.commit()
    finally:
        conn.close()
    if row:
        audit_event("legacy.unlink", "success", target=row[0], detail=filename)
        flash(f"{filename} unlinked from {row[0]}.", "success")
    else:
        flash("That file was not linked.", "error")
    return redirect(_safe_admin_next())


# ----------------------
# ADMIN: APPOINTMENTS & VERIFICATION
# ----------------------

@app.route("/admin/appointments/<int:appointment_id>/status", methods=["POST"])
def admin_set_appointment_status(appointment_id):
    guard = _admin_post_guard()
    if guard:
        return guard
    new_status = request.form.get("status", "")
    ok, message, appointment = appointments_service.update_status(
        appointment_id, new_status, db_path=APPOINTMENTS_DB_PATH
    )
    audit_event(
        "appointment.cancel" if new_status == "cancelled" else "appointment.status",
        "success" if ok else "failure",
        target=(appointment or {}).get("token") or f"id:{appointment_id}",
        detail=new_status if ok else message,
    )
    flash(message, "success" if ok else "error")
    return redirect(_safe_admin_next(url_for("admin_dashboard") + "#appointments"))


@app.route("/admin/appointments/<int:appointment_id>/cancel", methods=["POST"])
def admin_cancel_appointment(appointment_id):
    guard = _admin_post_guard()
    if guard:
        return guard
    ok, message, appointment = appointments_service.cancel_appointment(
        appointment_id, enforce_notice=False, db_path=APPOINTMENTS_DB_PATH
    )
    audit_event("appointment.cancel", "success" if ok else "failure",
                target=(appointment or {}).get("token") or f"id:{appointment_id}",
                detail="by admin" if ok else message)
    flash(message, "success" if ok else "error")
    return redirect(_safe_admin_next(url_for("admin_dashboard") + "#appointments"))


@app.route("/admin/verify", methods=["GET", "POST"])
def admin_verify():
    if not session.get("admin_logged_in"):
        return redirect('/')
    code = ""
    result = None
    if request.method == "POST":
        if not admin_csrf_ok():
            flash("Session expired. Refresh and try again.", "error")
            return redirect(url_for("admin_verify"))
        code = request.form.get("code", "").strip()
    else:
        code = request.args.get("code", "").strip()

    if code:
        parsed = appointments_service.parse_verification_input(code, app.secret_key)
        appointment = None
        if parsed["token"] and parsed["signature_valid"] is not False:
            appointment = appointments_service.verify_token(
                parsed["token"], db_path=APPOINTMENTS_DB_PATH
            )
        patient_name = None
        if appointment:
            conn = users_db_connection()
            try:
                row = conn.execute(
                    "SELECT fullname FROM users WHERE username=?", (appointment["username"],)
                ).fetchone()
            finally:
                conn.close()
            patient_name = row[0] if row else None
        error = parsed["error"]
        if not error and not appointment:
            error = "No appointment matches that token."
        result = {
            "parsed": parsed,
            "appointment": appointment,
            "patient_name": patient_name,
            "error": error,
            "is_today": bool(
                appointment and appointment["date"] == datetime.now().date().isoformat()
            ),
        }
        audit_event(
            "admin.verify",
            "success" if appointment else "failure",
            target=parsed["token"] or "unparsed",
            detail=(
                "signed QR" if parsed["signed"] else "manual token"
            ) + ("" if appointment else f"; {error}"),
        )

    return render_template(
        "admin_verify.html",
        code=code,
        result=result,
        status_labels=appointments_service.STATUS_LABELS,
        csrf_token=session.setdefault("admin_csrf_token", secrets.token_urlsafe(32)),
    )


# ----------------------
# LOGOUT
# ----------------------

@app.route("/logout", methods=["GET", "POST"])
def logout():
    signed_in = bool(session.get("user") or session.get("admin_logged_in"))
    if request.method == "POST":
        if signed_in and not (csrf_ok("csrf_token") or csrf_ok("admin_csrf_token")):
            flash("Your session expired. Refresh the page and try again.", "error")
            return redirect(url_for("admin_dashboard") if session.get("admin_logged_in")
                            else url_for("dashboard"))
        if signed_in:
            audit_event("logout", "success")
        session.clear()
        return redirect("/")
    if not signed_in:
        return redirect("/")
    # Old GET links: render a small form that auto-submits a CSRF-protected POST.
    return render_template(
        "confirm_action.html",
        title="Sign out",
        message="Signing you out…",
        action_url=url_for("logout"),
        confirm_label="Sign out",
        back_url=(url_for("admin_dashboard") if session.get("admin_logged_in")
                  else url_for("dashboard")),
        danger=False,
        auto_submit=True,
    )
