import asyncio
import json
import os
import secrets
from contextlib import asynccontextmanager
from datetime import date, datetime
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator, model_validator
from sqlalchemy.exc import IntegrityError
from werkzeug.utils import secure_filename
from a2wsgi import WSGIMiddleware

import app as hospital
import citations
import appointments_service
import security
from database import (
    Appointment,
    AppointmentsSession,
    ChatHistory,
    Patient,
    PatientMedicalRecord,
    UploadedChunk,
    UploadedDocument,
    UsersSession,
    init_orm_database,
)
from llm_provider import classify_error, error_status_code
from rag_engine import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    PATIENT_HISTORY_UNAVAILABLE,
    PROGRESS_STAGES,
    answer_with_rag,
)
from upload_rag import SUPPORTED_DOCUMENT_EXTENSIONS, UploadProcessingError


MAX_UPLOAD_BYTES = 15 * 1024 * 1024


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2_000)
    # Chat History Sidebar: continue this conversation (ignored unless the signed-in
    # user owns it). null starts a new conversation; omitting the field (older
    # clients) continues the user's latest conversation, as before.
    conversation_id: int | None = Field(default=None, ge=1)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Question cannot be blank.")
        return value


class AppointmentRequest(BaseModel):
    # Validated against appointments_service.list_departments() (single source).
    department: str
    appointment_date: date
    time_slot: str = Field(pattern=r"^\d{2}:\d{2}$")

    @field_validator("department")
    @classmethod
    def known_department(cls, value):
        value = value.strip()
        if value not in appointments_service.list_departments():
            raise ValueError(
                "Unknown department. Choose one of: "
                + ", ".join(appointments_service.list_departments())
            )
        return value


class AssistantRequest(BaseModel):
    intent: Literal["medical_question", "book_appointment"]
    question: str | None = Field(default=None, min_length=1, max_length=2_000)
    appointment: AppointmentRequest | None = None

    @model_validator(mode="after")
    def validate_intent_payload(self):
        if self.intent == "medical_question" and not self.question:
            raise ValueError("A question is required for medical_question intent.")
        if self.intent == "book_appointment" and self.appointment is None:
            raise ValueError("Appointment details are required for booking intent.")
        return self


class AskResponse(BaseModel):
    answer: str
    type: Literal["success", "info", "error"]
    sources: list[dict]
    source_label: str
    # Additive fields (A2): how the document context was built and a rule-based
    # evidence indicator computed from retrieval + validation (not by the LLM).
    context_mode: Literal["condensed", "raw", "none"] = "none"
    evidence: dict | None = None
    conversation_id: int | None = None
    message_id: int | None = None


class AppointmentResponse(BaseModel):
    appointment_id: int
    token_number: str
    slip_url: str


class UploadResponse(BaseModel):
    id: str
    name: str
    type: str
    status: str
    error: str | None = None


@asynccontextmanager
async def lifespan(_application):
    init_orm_database()
    # Warm the NER models in a background thread so the first highlighted page
    # does not pay the model-load delay. MEDICAL_NER_PRELOAD=0 disables this.
    if security.env_flag("MEDICAL_NER_PRELOAD", True):
        hospital.preload_models()
    yield


# Interactive API docs stay on by default for local development; set
# ENABLE_API_DOCS=0 in production to hide /docs, /redoc and /openapi.json.
_API_DOCS_ENABLED = security.env_flag("ENABLE_API_DOCS", True)

app = FastAPI(
    title="Sunrise Hospital RAG API",
    description="Async API for patient chat, uploads, and appointment booking.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if _API_DOCS_ENABLED else None,
    redoc_url="/redoc" if _API_DOCS_ENABLED else None,
    openapi_url="/openapi.json" if _API_DOCS_ENABLED else None,
)


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    for name, value in security.SECURITY_HEADERS.items():
        if name not in response.headers:
            response.headers[name] = value
    # Flask pages set their own CSP; the Swagger UI loads assets from a CDN,
    # so only JSON API responses get a strict policy here.
    if request.url.path.startswith("/api/") and "content-security-policy" not in response.headers:
        response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
    return response


def _read_flask_session(request: Request) -> dict:
    cookie_header = request.headers.get("cookie", "")
    with hospital.app.test_request_context(
        "/", headers={"Cookie": cookie_header}
    ):
        from flask import session

        return dict(session)


def _require_patient(request: Request, csrf_required=True) -> tuple[str, dict]:
    state = _read_flask_session(request)
    username = state.get("user")
    if not username:
        raise HTTPException(status_code=401, detail="Please sign in first.")
    if csrf_required:
        expected = state.get("csrf_token", "")
        supplied = request.headers.get("X-CSRF-Token", "")
        if not security.secrets_equal(expected, supplied):
            raise HTTPException(status_code=403, detail="Your session expired. Refresh and retry.")
    return username, state


def _require_admin(request: Request) -> dict:
    state = _read_flask_session(request)
    if not state.get("admin_logged_in"):
        raise HTTPException(status_code=401, detail="Administrator sign-in is required.")
    expected = state.get("admin_csrf_token", "")
    supplied = request.headers.get("X-CSRF-Token", "")
    if not security.secrets_equal(expected, supplied):
        raise HTTPException(status_code=403, detail="Your session expired. Refresh and retry.")
    return state


MAX_HISTORY_RECORDS = 50


def _ask_patient_sync(username: str, question: str, role: str | None = None,
                      conversation_id: int | None = None, progress=None) -> dict:
    gemini_api_key = os.getenv("GEMINI_API_KEY")
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not gemini_api_key and not groq_api_key:
        raise HTTPException(
            status_code=503,
            detail="AI chat is unavailable. Configure GEMINI_API_KEY or GROQ_API_KEY.",
        )

    # Only a conversation this user owns can be continued.
    existing_conversation = (
        hospital.get_conversation(username, conversation_id) if conversation_id else None
    )
    conversation_id = existing_conversation["id"] if existing_conversation else None

    with UsersSession() as db:
        active_upload_ids = [
            row[0]
            for row in (
                db.query(UploadedDocument.id)
                .join(UploadedChunk, UploadedChunk.upload_id == UploadedDocument.id)
                .filter(
                    UploadedDocument.username == username,
                    UploadedDocument.status == "ready",
                )
                .distinct()
                .all()
            )
        ]
        # Conversation context comes only from the conversation being continued.
        recent_messages = (
            db.query(ChatHistory)
            .filter(ChatHistory.username == username,
                    ChatHistory.conversation_id == conversation_id)
            .order_by(ChatHistory.timestamp.desc(), ChatHistory.id.desc())
            .limit(4)
            .all()
        ) if conversation_id else []
        medical_records = (
            db.query(PatientMedicalRecord)
            .filter(PatientMedicalRecord.username == username)
            .order_by(PatientMedicalRecord.created_at.desc(), PatientMedicalRecord.id.desc())
            .limit(MAX_HISTORY_RECORDS)
            .all()
        )
    recent_messages.reverse()
    # The signed-in patient's own records only. rag_engine forwards nothing of this to
    # the LLM for hospital/general questions, and only the question-relevant excerpt
    # (capped by PATIENT_HISTORY_MAX_CHARS) for personal questions.
    patient_history = (
        "\n\n".join(
            f"Medical report: {record.original_name} ({record.created_at})\n{record.content}"
            for record in medical_records
        )
        or hospital.get_patient_history_text(username)
    )
    conversation_history = "\n".join(
        f"User: {message.question}\nAssistant: {message.answer}"
        for message in recent_messages
    ) or "No prior conversation."

    details: dict = {}
    answer, documents, source_label = answer_with_rag(
        question=question,
        username=username,
        vectorstore=hospital.vectorstore,
        active_upload_ids=active_upload_ids,
        patient_history=patient_history,
        conversation_history=conversation_history,
        index_lock=hospital.UPLOAD_LOCK,
        groq_api_key=groq_api_key,
        gemini_api_key=gemini_api_key,
        model_name=(
            os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
            if gemini_api_key
            else os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        ),
        role=role,
        details=details,
        progress=progress,
    )
    if answer == "CONTACT_SUPPORT":
        answer = (
            "I couldn't find this information in the uploaded documents. "
            "For Sunrise-specific details, please contact hospital support."
        )
        response_type = "info"
    elif answer == PATIENT_HISTORY_UNAVAILABLE:
        answer = (
            "No uploaded medical history is available to answer this. "
            "Please upload your report or contact your care team."
        )
        response_type = "info"
        source_label = ""
    elif answer == "INVALID_QUESTION":
        answer = "Please enter a clear question."
        response_type = "error"
    elif details.get("response_type") == "info":
        response_type = "info"
    else:
        response_type = "success"
    # answer_with_rag returns only the documents the answer actually cites.
    sources = hospital.get_chat_sources(documents)
    context_mode = details.get("context_mode")
    if context_mode not in ("condensed", "raw", "none"):
        context_mode = "none"
    evidence = details.get("evidence")
    if not isinstance(evidence, dict):
        evidence = {
            "strength": "none",
            "sources": len(sources),
            "warnings": ["Evidence was not assessed for this answer."] if documents else [],
        }

    if conversation_id is None:
        conversation_id = hospital.create_conversation(username, question)
    with UsersSession() as db:
        message = ChatHistory(
            username=username,
            question=question,
            answer=answer,
            res_type=response_type,
            sources=hospital.serialize_chat_sources(
                sources, source_label, citations.build_citations(documents)
            ),
            conversation_id=conversation_id,
        )
        db.add(message)
        db.commit()
        message_id = message.id
    hospital.touch_conversation(conversation_id)
    return {
        "conversation_id": conversation_id,
        "message_id": message_id,
        "answer": answer,
        "type": response_type,
        "sources": sources,
        "source_label": source_label,
        "context_mode": context_mode,
        "evidence": evidence,
    }


def _provider_error_detail(exc) -> str:
    """User-facing message for an LLM provider failure (no raw provider text)."""
    kind = classify_error(exc)
    status_code = error_status_code(exc)
    provider_name = getattr(exc, "llm_provider", None)
    if provider_name not in ("Gemini", "Groq"):
        provider_name = "Gemini" if os.getenv("GEMINI_API_KEY") else "Groq"
    api_key_name = "GEMINI_API_KEY" if provider_name == "Gemini" else "GROQ_API_KEY"
    if kind == "model_unavailable" or status_code == 404:
        return f"The configured {provider_name} model is unavailable. Check its model setting."
    if kind == "auth" or status_code in (401, 403):
        return f"{provider_name} rejected the API key. Check that {api_key_name} is valid."
    if kind == "rate_limit" or status_code == 429:
        return f"{provider_name} is rate-limiting requests. Please wait and try again."
    if kind == "timeout":
        return f"{provider_name} took too long to respond. Please try again shortly."
    return "The assistant is temporarily unavailable. Please try again shortly."


def _book_appointment_sync(
    username: str, request_data: AppointmentRequest, client_ip: str | None = None
) -> dict:
    # Shared booking rules (date/Sunday/horizon/slot/cap/double-booking) live in
    # appointments_service so the Flask form and this API behave identically.
    try:
        booked = appointments_service.book_appointment(
            username,
            request_data.department,
            request_data.appointment_date,
            request_data.time_slot,
            db_path=hospital.APPOINTMENTS_DB_PATH,
        )
    except appointments_service.BookingError as exc:
        hospital.audit_event(
            "appointment.book", "failure", actor=username, role="patient", ip=client_ip,
            target=f"{request_data.department} {request_data.appointment_date} {request_data.time_slot}",
            detail=exc.code,
        )
        raise HTTPException(status_code=exc.http_status, detail=exc.message) from exc
    hospital.audit_event(
        "appointment.book", "success", actor=username, role="patient", ip=client_ip,
        target=booked["token"],
        detail=f"{booked['department']} {booked['date']} {booked['time']}",
    )
    return {
        "appointment_id": booked["id"],
        "token_number": booked["token"],
        "slip_url": f"/download_slip/{booked['id']}",
    }


@app.get("/api/health")
async def health():
    return {"status": "ok"}


@app.post("/api/chat", response_model=AskResponse)
@app.post("/api/ask", response_model=AskResponse)
async def ask(request: Request, payload: AskRequest):
    username, state = _require_patient(request)
    try:
        conversation_id = payload.conversation_id
        if "conversation_id" not in payload.model_fields_set:
            conversation_id = await asyncio.to_thread(
                hospital.latest_conversation_id, username
            )
        return await asyncio.to_thread(
            _ask_patient_sync, username, payload.question.strip(), state.get("role"),
            conversation_id,
        )
    except HTTPException:
        raise
    except Exception as exc:
        hospital.app.logger.exception("Async RAG query failed")
        raise HTTPException(status_code=503, detail=_provider_error_detail(exc)) from exc


ASK_STREAM_TIMEOUT_SECONDS = 150


def _sse(event: str, data: dict) -> str:
    return "event: " + event + "\n" + "data: " + json.dumps(data) + "\n\n"


@app.post("/api/ask/stream")
async def ask_stream(request: Request, payload: AskRequest):
    """Same as /api/ask, streamed as Server-Sent Events.

    Emits ``stage`` events only when the corresponding backend step starts
    (understanding -> searching -> evidence -> generating, skipping steps a route does
    not perform), then exactly one ``result`` or ``error`` event.
    """
    username, state = _require_patient(request)
    conversation_id = payload.conversation_id
    if "conversation_id" not in payload.model_fields_set:
        conversation_id = await asyncio.to_thread(hospital.latest_conversation_id, username)
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    def progress(stage):
        message = PROGRESS_STAGES.get(stage)
        if message:
            loop.call_soon_threadsafe(queue.put_nowait, ("stage", {"stage": stage, "message": message}))

    async def run():
        try:
            result = await asyncio.wait_for(
                asyncio.to_thread(
                    _ask_patient_sync, username, payload.question.strip(), state.get("role"),
                    conversation_id, progress,
                ),
                timeout=ASK_STREAM_TIMEOUT_SECONDS,
            )
            await queue.put(("result", result))
        except asyncio.TimeoutError:
            await queue.put(("error", {"status": 504, "detail": (
                "The assistant took too long to respond. Please try again shortly.")}))
        except HTTPException as exc:
            await queue.put(("error", {"status": exc.status_code, "detail": exc.detail}))
        except Exception as exc:
            hospital.app.logger.exception("Streamed RAG query failed")
            await queue.put(("error", {"status": 503, "detail": _provider_error_detail(exc)}))

    async def events():
        task = asyncio.create_task(run())
        try:
            while True:
                kind, data = await queue.get()
                yield _sse(kind, data)
                if kind in ("result", "error"):
                    break
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/chat/history")
async def chat_history(request: Request, conversation_id: int | None = None):
    username, _ = _require_patient(request, csrf_required=False)
    try:
        history = await asyncio.to_thread(
            hospital.load_chat_history, username, None, conversation_id
        )
    except Exception as exc:
        hospital.app.logger.exception("Could not load patient chat history")
        raise HTTPException(
            status_code=503,
            detail="Chat history is temporarily unavailable. Please try again.",
        ) from exc
    return {"history": history}


@app.post("/api/book_appointment", response_model=AppointmentResponse)
async def book_appointment(request: Request, payload: AppointmentRequest):
    username, _ = _require_patient(request)
    return await asyncio.to_thread(
        _book_appointment_sync,
        username,
        payload,
        request.client.host if request.client else None,
    )


@app.post("/api/upload_report", status_code=201, response_model=UploadResponse)
async def upload_report(
    request: Request,
    patient_username: str = Form(..., min_length=1, max_length=128),
    file: UploadFile = File(...),
):
    _require_admin(request)
    patient_username = patient_username.strip()
    filename = secure_filename(file.filename or "")
    extension = os.path.splitext(filename)[1].lower()
    if not filename or extension not in SUPPORTED_DOCUMENT_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Upload a PDF, DOCX, TXT, or CSV patient report.",
        )
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Each report must be 15 MB or smaller.")
    if not data:
        raise HTTPException(status_code=400, detail="The selected report is empty.")
    with UsersSession() as db:
        patient_exists = (
            db.query(Patient.id)
            .filter(Patient.username == patient_username)
            .first()
        )
    if not patient_exists:
        raise HTTPException(status_code=404, detail="Patient account was not found.")
    try:
        result = await asyncio.to_thread(
            hospital.index_admin_document,
            data,
            filename,
            patient_username,
            True,
        )
    except UploadProcessingError as exc:
        _audit_admin_upload(request, f"{patient_username}:{filename}", "failure", str(exc))
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _audit_admin_upload(request, f"{patient_username}:{filename}", "success", result.get("id"))
    return result


def _audit_admin_upload(request: Request, target: str, outcome: str, detail=None):
    hospital.audit_event(
        "admin.upload",
        outcome,
        target=target,
        actor="admin",
        role="admin",
        ip=request.client.host if request.client else None,
        detail=detail,
    )


@app.post("/api/upload_policy", status_code=201, response_model=UploadResponse)
async def upload_policy(request: Request, file: UploadFile = File(...)):
    _require_admin(request)
    filename = secure_filename(file.filename or "")
    if not filename or os.path.splitext(filename)[1].lower() != ".pdf":
        raise HTTPException(status_code=415, detail="Hospital policies must be PDF files.")
    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Each policy must be 15 MB or smaller.")
    if not data:
        raise HTTPException(status_code=400, detail="The selected policy is empty.")
    try:
        result = await asyncio.to_thread(
            hospital.index_admin_document,
            data,
            filename,
            hospital.HOSPITAL_DOCUMENT_OWNER,
            False,
        )
    except UploadProcessingError as exc:
        _audit_admin_upload(request, f"{hospital.HOSPITAL_DOCUMENT_OWNER}:{filename}", "failure", str(exc))
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    _audit_admin_upload(request, f"{hospital.HOSPITAL_DOCUMENT_OWNER}:{filename}", "success", result.get("id"))
    return result


@app.post("/api/assistant", response_model=AskResponse | AppointmentResponse)
async def assistant(request: Request, payload: AssistantRequest):
    if payload.intent == "medical_question":
        if not payload.question:
            raise HTTPException(status_code=422, detail="A question is required.")
        return await ask(request, AskRequest(question=payload.question))
    if payload.appointment is None:
        raise HTTPException(status_code=422, detail="Appointment details are required.")
    return await book_appointment(request, payload.appointment)


app.mount("/", WSGIMiddleware(hospital.app))
