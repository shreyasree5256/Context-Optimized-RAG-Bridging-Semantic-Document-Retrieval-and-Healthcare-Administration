"""Flask blueprint for the research library and clinician evidence summaries.

Wiring in app.py (after ``embedding_model`` and ``USERS_DB_PATH`` exist)::

    import research_routes
    research_routes.init_research(app, embeddings=embedding_model, llm_factory=research_routes.default_llm_factory, db_path=lambda: USERS_DB_PATH, audit=audit_event)

Routes
------
GET/POST /research                        patient, clinician or admin
GET      /admin/research                  admin: list / search / paginate
POST     /admin/research/<id>/remove      admin
POST     /admin/research/pubmed/search    admin: preview PubMed results
POST     /admin/research/pubmed/import    admin: import selected PMIDs (re-fetched)
POST     /admin/research/upload           admin: open-access PDF/DOCX/TXT + metadata
POST     /admin/research/<id>/approve     admin: publish a pending user submission
POST     /research/upload                 patient/clinician: submit a resource for review
GET/POST /clinical                        clinician: request an evidence summary
GET      /clinical/reviews                clinician: review queue
POST     /clinical/reviews/<id>           clinician: approve / reject with notes
"""

from __future__ import annotations

import hmac
import logging
import os
import re
from functools import wraps
from typing import Any, Callable

import bleach
from flask import (Blueprint, current_app, flash, redirect, render_template, request,
                   session, url_for)
from markdown_it import MarkdownIt
from markupsafe import Markup

import clinical_service
import research_service
from research_service import PubMedClient, ResearchError, ResearchStore

logger = logging.getLogger("research_routes")

research_bp = Blueprint("research", __name__)
EXTENSION_KEY = "research"
ADMIN_PAGE_SIZE = 20

_markdown = MarkdownIt("commonmark", {"html": False, "breaks": True})
_TAGS = {"a", "blockquote", "br", "code", "em", "h2", "h3", "h4", "li", "ol", "p", "strong", "ul"}


def render_markdown(value: str) -> Markup:
    html = _markdown.render(str(value or ""))
    clean = bleach.clean(html, tags=_TAGS, attributes={"a": ["href", "title"]},
                         protocols={"http", "https"}, strip=True)
    clean = clean.replace("<a href=", '<a target="_blank" rel="noopener noreferrer" href=')
    return Markup(clean)


def default_llm_factory():
    """LLM session from llm_provider (Gemini primary, Groq fallback; keys from the environment)."""
    from llm_provider import LLMSession

    return LLMSession(gemini_api_key=os.getenv("GEMINI_API_KEY"), groq_api_key=os.getenv("GROQ_API_KEY"))


def init_research(app, *, embeddings, llm_factory: Callable, db_path: str | Callable[[], str] | None = None,
                  index_dir: str | Callable[[], str] | None = None, pubmed_client: PubMedClient | None = None,
                  policy_retriever: Callable | None = None, audit: Callable | None = None,
                  register_handlers: bool = True) -> ResearchStore:
    """Create the research store, run additive migrations, register blueprint + chat handlers."""
    if db_path is None:
        db_path = os.getenv("USERS_DB_PATH") or os.path.join(app.root_path, "users.db")
    if index_dir is None:
        index_dir = os.getenv("RESEARCH_INDEX_DIR") or os.path.join(
            app.root_path, research_service.DEFAULT_INDEX_DIR)
    store = ResearchStore(db_path, index_dir, embeddings)
    research_service.init_schema(store.db_path)
    clinical_service.init_schema(store.db_path)
    client = pubmed_client or PubMedClient()
    research_service.configure(store, client)
    clinical_service.configure(policy_retriever)
    app.extensions[EXTENSION_KEY] = {
        "store": store, "client": client, "llm_factory": llm_factory,
        "policy_retriever": policy_retriever, "audit": audit,
    }
    app.jinja_env.filters.setdefault("research_markdown", render_markdown)
    if "research" not in app.blueprints:
        app.register_blueprint(research_bp)
    if register_handlers:
        import rag_engine

        rag_engine.register_route_handler(rag_engine.RESEARCH_LITERATURE, research_service.route_handler_research)
        rag_engine.register_route_handler(rag_engine.CLINICAL_EVIDENCE, clinical_service.route_handler_clinical)
    return store


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ext() -> dict:
    return current_app.extensions[EXTENSION_KEY]


def _store() -> ResearchStore:
    return _ext()["store"]


def _audit(action, outcome="success", target=None, detail=None):
    hook = _ext().get("audit")
    if hook is None:
        return
    try:
        hook(action, outcome, target=target, detail=detail)
    except Exception:  # audit must never break a request
        logger.exception("research audit hook failed")


def role() -> str | None:
    if session.get("admin_logged_in"):
        return "admin"
    if session.get("user"):
        return "clinician" if session.get("role") == "clinician" else "patient"
    return None


def _token_key() -> str:
    return "admin_csrf_token" if session.get("admin_logged_in") else "csrf_token"


def csrf_token() -> str:
    key = _token_key()
    token = session.get(key)
    if not token:
        import secrets

        token = secrets.token_urlsafe(32)
        session[key] = token
    return token


def csrf_valid() -> bool:
    expected = session.get(_token_key()) or ""
    supplied = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token") or ""
    if not expected or not supplied:
        return False
    return hmac.compare_digest(expected.encode("utf-8"), supplied.encode("utf-8"))


def _forbidden(message="You do not have access to this page.", status=403):
    return render_template("research.html", forbidden=True, error=message, csrf_token=csrf_token(),
                           role=role(), counts=None, result=None, question="",
                           home_link=_home_link()), status


def require_roles(*allowed):
    def decorator(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            current = role()
            if current is None:
                return redirect("/")
            if current not in allowed:
                _audit("access_denied", "denied", target=request.path)
                return _forbidden()
            if request.method == "POST" and not csrf_valid():
                return _forbidden("Your session expired. Refresh the page and try again.", 400)
            return view(*args, **kwargs)
        return wrapped
    return decorator


def _llm():
    return _ext()["llm_factory"]()


def _home_link():
    current = role()
    return "/admin_dashboard" if current == "admin" else "/dashboard"


def _llm_error_message(exc: Exception) -> str:
    logger.warning("research_llm_failed error_type=%s", type(exc).__name__)
    if isinstance(exc, ValueError) and "Configure" in str(exc):
        return "AI answers are unavailable: no language model key is configured."
    return "The AI service is temporarily unavailable. Please try again shortly."


# ---------------------------------------------------------------------------
# Research search (all signed-in roles)
# ---------------------------------------------------------------------------

@research_bp.route("/research", methods=["GET", "POST"])
@require_roles("patient", "clinician", "admin")
def research_page():
    result, error, question = None, None, ""
    if request.method == "POST":
        question = (request.form.get("question") or "").strip()
        try:
            result = research_service.answer_research_question(
                question, store=_store(), llm_factory=_ext()["llm_factory"])
            _audit("research_question", "success",
                   detail=f"retrieved={result['evidence']['retrieved']} cited={result['evidence']['cited']}")
        except ResearchError as exc:
            error = str(exc)
        except Exception as exc:  # LLM / provider failures
            error = _llm_error_message(exc)
    return _research_page(result=result, error=error, question=question)


LIBRARY_PAGE_SIZE = 10


def _research_page(*, result=None, error=None, question="", status=200):
    store = _store()
    try:
        counts = store.counts()
    except Exception:
        counts = None
    query = (request.args.get("q") or "").strip()[:200]
    try:
        page = max(1, int(request.args.get("page") or 1))
    except ValueError:
        page = 1
    try:
        library, library_total = store.list_documents(query=query, page=page, per_page=LIBRARY_PAGE_SIZE)
    except Exception:
        logger.exception("research library listing failed")
        library, library_total = [], 0
    my_uploads = store.list_by_user(session["user"]) if role() != "admin" and session.get("user") else []
    return render_template(
        "research.html", result=result, error=error, question=question, counts=counts,
        csrf_token=csrf_token(), role=role(), home_link=_home_link(), forbidden=False,
        library=library, library_total=library_total, library_query=query, library_page=page,
        library_pages=max(1, (library_total + LIBRARY_PAGE_SIZE - 1) // LIBRARY_PAGE_SIZE),
        my_uploads=my_uploads, max_pending=research_service.MAX_PENDING_PER_USER,
    ), status


def _read_upload(field: str):
    """Return (data, filename) or raise ResearchError with a user-facing message."""
    upload = request.files.get(field)
    if upload is None or not upload.filename:
        raise ResearchError("Choose a file to upload.")
    return upload.read(research_service.MAX_PDF_BYTES + 1), upload.filename


@research_bp.route("/research/upload", methods=["POST"])
@require_roles("patient", "clinician")
def research_user_upload():
    try:
        data, filename = _read_upload("research_file")
        research_id = _store().add_uploaded_file(
            data, filename, request.form.to_dict(), added_by=session["user"], source="user_upload")
    except ResearchError as exc:
        flash(str(exc), "error")
        return redirect(url_for("research.research_page") + "#contribute", 303)
    except Exception:
        logger.exception("research user upload failed")
        flash("The file could not be processed. Try a different file.", "error")
        return redirect(url_for("research.research_page") + "#contribute", 303)
    _audit("research_user_upload", target=research_id)
    flash("Thank you! Your resource was submitted. It will be used in answers once an "
          "administrator approves it.", "success")
    return redirect(url_for("research.research_page") + "#contribute", 303)


# ---------------------------------------------------------------------------
# Admin
# ---------------------------------------------------------------------------

def _admin_page(*, preview=None, preview_term="", preview_sort="relevance", preview_retmax=10,
                import_result=None, status=200):
    query = (request.args.get("q") or "").strip()
    try:
        page = max(1, int(request.args.get("page") or 1))
    except ValueError:
        page = 1
    documents, total = _store().list_documents(query=query, page=page, per_page=ADMIN_PAGE_SIZE)
    pages = max(1, (total + ADMIN_PAGE_SIZE - 1) // ADMIN_PAGE_SIZE)
    return render_template(
        "admin_research.html", documents=documents, total=total, page=page, pages=pages, query=query,
        pending=_store().list_pending(),
        counts=_store().counts(), vector_count=_store().vector_count(), preview=preview,
        preview_term=preview_term, preview_sort=preview_sort, preview_retmax=preview_retmax,
        import_result=import_result, csrf_token=csrf_token(),
    ), status


@research_bp.route("/admin/research", methods=["GET"])
@require_roles("admin")
def admin_research():
    return _admin_page()


@research_bp.route("/admin/research/<int:research_id>/remove", methods=["POST"])
@require_roles("admin")
def admin_research_remove(research_id):
    if _store().remove(research_id, removed_by="admin"):
        _audit("research_remove", target=research_id)
        flash("Record removed from the research library and search index.", "success")
    else:
        flash("Record not found or already removed.", "error")
    return redirect(url_for("research.admin_research"))


@research_bp.route("/admin/research/<int:research_id>/approve", methods=["POST"])
@require_roles("admin")
def admin_research_approve(research_id):
    if _store().approve(research_id, approved_by="admin"):
        _audit("research_approve", target=research_id)
        flash("Submission approved. It is now part of the research library.", "success")
    else:
        flash("Submission not found or already reviewed.", "error")
    return redirect(url_for("research.admin_research"))


@research_bp.route("/admin/research/pubmed/search", methods=["POST"])
@require_roles("admin")
def admin_pubmed_search():
    term = (request.form.get("term") or "").strip()
    sort = request.form.get("sort") if request.form.get("sort") in ("relevance", "date") else "relevance"
    try:
        retmax = max(1, min(int(request.form.get("retmax") or 10), research_service.MAX_PUBMED_RESULTS))
    except ValueError:
        retmax = 10
    try:
        records = _ext()["client"].search_records(term, retmax=retmax, sort=sort)
    except ResearchError as exc:
        flash(str(exc), "error")
        return _admin_page(preview_term=term, preview_sort=sort, preview_retmax=retmax, status=400)
    already = _store().approved_pmids([r["pmid"] for r in records])
    for record in records:
        record["already_imported"] = record["pmid"] in already
        record["short_authors"] = research_service.short_authors(record["authors"])
    _audit("research_pubmed_search", detail=f"results={len(records)}")
    return _admin_page(preview=records, preview_term=term, preview_sort=sort, preview_retmax=retmax)


@research_bp.route("/admin/research/pubmed/import", methods=["POST"])
@require_roles("admin")
def admin_pubmed_import():
    pmids = [p.strip() for p in request.form.getlist("pmids") if p.strip()]
    if not pmids:
        flash("Select at least one PubMed record to import.", "error")
        return redirect(url_for("research.admin_research"))
    if any(not research_service.PMID_PATTERN.match(p) for p in pmids):
        flash("Invalid PMID in the selection.", "error")
        return redirect(url_for("research.admin_research"))
    try:
        result = _store().import_pubmed(pmids, client=_ext()["client"], added_by="admin")
    except ResearchError as exc:
        flash(str(exc), "error")
        return redirect(url_for("research.admin_research"))
    except Exception:
        logger.exception("research import failed")
        flash("The records could not be indexed. Nothing was imported.", "error")
        return redirect(url_for("research.admin_research"))
    _audit("research_pubmed_import", detail=f"imported={len(result['imported'])} skipped={len(result['skipped'])}")
    flash(f"Imported {len(result['imported'])} record(s); skipped {len(result['skipped'])}.", "success")
    return _admin_page(import_result=result)


@research_bp.route("/admin/research/upload", methods=["POST"])
@require_roles("admin")
def admin_research_upload():
    try:
        data, filename = _read_upload("research_file")
        research_id = _store().add_uploaded_file(data, filename, request.form.to_dict(), added_by="admin")
    except ResearchError as exc:
        flash(str(exc), "error")
        return redirect(url_for("research.admin_research"))
    except Exception:
        logger.exception("research upload failed")
        flash("The file could not be processed.", "error")
        return redirect(url_for("research.admin_research"))
    _audit("research_upload", target=research_id)
    flash("Document added to the research library.", "success")
    return redirect(url_for("research.admin_research"))


# ---------------------------------------------------------------------------
# Clinician
# ---------------------------------------------------------------------------

def _clinical_page(*, summary=None, error=None, question="", reviews=None, view="request",
                   status_filter="pending_review", status=200):
    return render_template(
        "clinical.html", summary=summary, error=error, question=question, reviews=reviews, view=view,
        status_filter=status_filter, csrf_token=csrf_token(), username=session.get("user"),
    ), status


@research_bp.route("/clinical", methods=["GET", "POST"])
@require_roles("clinician")
def clinical_page():
    if request.method == "GET":
        return _clinical_page()
    question = (request.form.get("question") or "").strip()
    try:
        summary = clinical_service.build_evidence_summary(
            question, requested_by=session["user"], store=_store(), llm_factory=_ext()["llm_factory"],
            policy_retriever=_ext().get("policy_retriever"),
        )
    except ResearchError as exc:
        return _clinical_page(error=str(exc), question=question, status=400)
    except Exception as exc:
        return _clinical_page(error=_llm_error_message(exc), question=question, status=503)
    _audit("clinical_summary_create", target=summary["id"])
    return _clinical_page(summary=summary, question=question)


@research_bp.route("/clinical/reviews", methods=["GET"])
@require_roles("clinician")
def clinical_reviews():
    status_filter = request.args.get("status") or "pending_review"
    if status_filter not in clinical_service.REVIEW_STATUSES + ("all",):
        status_filter = "pending_review"
    reviews = clinical_service.list_reviews(
        _store().db_path, status=None if status_filter == "all" else status_filter)
    return _clinical_page(reviews=reviews, view="reviews", status_filter=status_filter)


@research_bp.route("/clinical/reviews/<int:review_id>", methods=["POST"])
@require_roles("clinician")
def clinical_review_decide(review_id):
    try:
        review = clinical_service.review_summary(
            _store().db_path, review_id, decision=request.form.get("decision", ""),
            reviewer=session.get("user", ""), notes=request.form.get("notes", ""),
        )
    except ResearchError as exc:
        flash(str(exc), "error")
        return redirect(url_for("research.clinical_reviews"), 303)
    _audit("clinical_summary_" + ("approve" if review["status"] == "approved" else "reject"), target=review_id)
    flash(f"Summary #{review_id} recorded as {review['status']}.", "success")
    return redirect(url_for("research.clinical_reviews", status="all"))
