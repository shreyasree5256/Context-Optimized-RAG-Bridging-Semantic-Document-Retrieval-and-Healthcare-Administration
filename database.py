import os
from datetime import datetime

from sqlalchemy import (
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    func,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


def _sqlite_url_from_path(path):
    normalized = path.replace("\\", "/")
    return f"sqlite:///{normalized}"


def _configured_url(url_variable, path_variable, default_path):
    database_path = os.getenv(path_variable)
    if database_path:
        return _sqlite_url_from_path(database_path)
    return os.getenv(url_variable, _sqlite_url_from_path(default_path))


def _create_engine(database_url):
    kwargs = {"future": True}
    is_sqlite = database_url.startswith("sqlite")
    if is_sqlite:
        kwargs["connect_args"] = {"check_same_thread": False, "timeout": 5}
    engine = create_engine(database_url, **kwargs)
    if is_sqlite:
        @event.listens_for(engine, "connect")
        def _sqlite_pragmas(dbapi_connection, _connection_record):
            # Enforce ON DELETE CASCADE for uploaded_chunks / patient_medical_records
            # and wait for writers instead of failing with "database is locked".
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=5000")
            cursor.close()
    return engine


USERS_DATABASE_URL = _configured_url(
    "USERS_DATABASE_URL", "USERS_DB_PATH", "users.db"
)
APPOINTMENTS_DATABASE_URL = _configured_url(
    "APPOINTMENTS_DATABASE_URL", "APPOINTMENTS_DB_PATH", "appointments.db"
)
users_engine = _create_engine(USERS_DATABASE_URL)
appointments_engine = _create_engine(APPOINTMENTS_DATABASE_URL)
UsersSession = sessionmaker(bind=users_engine, expire_on_commit=False)
AppointmentsSession = sessionmaker(bind=appointments_engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class AppointmentsBase(DeclarativeBase):
    pass


class Patient(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    fullname: Mapped[str | None] = mapped_column(String)
    mobile: Mapped[str | None] = mapped_column(String)
    username: Mapped[str] = mapped_column(String, unique=True)
    # Werkzeug hash (legacy plaintext values are re-hashed on next login).
    password: Mapped[str | None] = mapped_column(String)
    role: Mapped[str] = mapped_column(
        String, nullable=False, default="patient", server_default="patient"
    )


class ChatHistory(Base):
    __tablename__ = "chat_history"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str | None] = mapped_column(String)
    question: Mapped[str | None] = mapped_column(Text)
    answer: Mapped[str | None] = mapped_column(Text)
    res_type: Mapped[str | None] = mapped_column(String)
    sources: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    timestamp: Mapped[datetime | None] = mapped_column(
        DateTime, server_default=func.current_timestamp()
    )
    conversation_id: Mapped[int | None] = mapped_column(Integer, nullable=True)


class UploadedDocument(Base):
    __tablename__ = "uploaded_documents"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    username: Mapped[str] = mapped_column(String, nullable=False)
    original_name: Mapped[str] = mapped_column(String, nullable=False)
    storage_name: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    extension: Mapped[str] = mapped_column(String, nullable=False)
    sha256: Mapped[str] = mapped_column(String, nullable=False)
    status: Mapped[str] = mapped_column(String, nullable=False)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime | None] = mapped_column(
        DateTime, server_default=func.current_timestamp()
    )


class UploadedChunk(Base):
    __tablename__ = "uploaded_chunks"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    upload_id: Mapped[str] = mapped_column(
        ForeignKey("uploaded_documents.id", ondelete="CASCADE"), nullable=False
    )
    faiss_id: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    page_number: Mapped[int | None] = mapped_column(Integer)


class PatientMedicalRecord(Base):
    __tablename__ = "patient_medical_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String, nullable=False)
    upload_id: Mapped[str] = mapped_column(
        ForeignKey("uploaded_documents.id", ondelete="CASCADE"), unique=True, nullable=False
    )
    original_name: Mapped[str] = mapped_column(String, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime | None] = mapped_column(
        DateTime, server_default=func.current_timestamp()
    )


class Appointment(AppointmentsBase):
    __tablename__ = "appointments"
    __table_args__ = (
        UniqueConstraint(
            "doctor",
            "appointment_date",
            "appointment_time",
            name="uq_appointment_department_slot",
        ),
        UniqueConstraint(
            "username",
            "appointment_date",
            "appointment_time",
            name="uq_patient_appointment_slot",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str | None] = mapped_column(String)
    doctor: Mapped[str | None] = mapped_column(String)
    appointment_date: Mapped[str | None] = mapped_column(String)
    appointment_time: Mapped[str | None] = mapped_column(String)
    token_number: Mapped[str | None] = mapped_column(String, unique=True)
    # booked | checked_in | completed | cancelled | no_show.  Cancelled rows keep
    # their time in cancelled_time and NULL appointment_time (slot released).
    status: Mapped[str] = mapped_column(
        String, nullable=False, default="booked", server_default="booked"
    )
    created_at: Mapped[str | None] = mapped_column(String)
    cancelled_at: Mapped[str | None] = mapped_column(String)
    cancelled_time: Mapped[str | None] = mapped_column(String)
    status_updated_at: Mapped[str | None] = mapped_column(String)


def init_orm_database():
    Base.metadata.create_all(users_engine)
    AppointmentsBase.metadata.create_all(appointments_engine)


def configure_databases(users_url=None, appointments_url=None):
    global users_engine, appointments_engine
    if users_url:
        users_engine.dispose()
        users_engine = _create_engine(users_url)
        UsersSession.configure(bind=users_engine)
    if appointments_url:
        appointments_engine.dispose()
        appointments_engine = _create_engine(appointments_url)
        AppointmentsSession.configure(bind=appointments_engine)
