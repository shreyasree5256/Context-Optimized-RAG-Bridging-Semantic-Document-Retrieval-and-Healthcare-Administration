"""Clinician evidence summaries with a mandatory clinician review workflow.

* ``build_evidence_summary`` retrieves literature + guideline chunks from the research
  index (and, optionally, hospital policy passages through a ``policy_retriever``
  callable), asks the LLM for per-source findings as JSON, drops findings whose
  source label is not in the retrieved set, and assembles a fixed-structure Markdown
  summary: question, key findings per source (citation + date), agreement /
  disagreement, evidence gaps, mandatory notice, red-flag escalation text.
* Requests for patient-specific dosing or diagnosis are not answered: the summary
  contains a gap statement instead (no LLM call).
* Every summary is stored in ``evidence_reviews`` as 'pending_review'. Only a
  clinician can approve or reject it; approval records reviewer and time.
"""

from __future__ import annotations

import json
import re
import sqlite3
from typing import Any, Callable

from langchain_core.documents import Document

import research_service
from rag_engine import CLINICAL_LABEL  # "Clinical evidence summary (clinician review required)"
from research_service import ResearchError, ResearchStore, call_llm, format_context

MANDATORY_NOTICE = (
    "Not a diagnosis or prescription; the clinician remains responsible for every clinical "
    "decision. Generated from retrieved abstracts/passages only - not a systematic review."
)
PATIENT_SPECIFIC_GAP = (
    "This tool does not give patient-specific diagnoses, prescriptions or doses. An "
    "individual decision needs the patient's full clinical assessment, the current local "
    "formulary/product information and the applicable guideline. The sources listed below "
    "were retrieved for your own reading; no findings were synthesised from them."
)
REVIEW_STATUSES = ("pending_review", "approved", "rejected")
MAX_NOTES_CHARS = 2000

RED_FLAGS = [
    ("chest pain", r"chest\s+(?:pain|tightness|pressure)"),
    ("breathing difficulty", r"(?:difficulty|trouble)\s+breathing|shortness\s+of\s+breath|can'?t\s+breathe|breathless(?:ness)?"),
    ("stroke signs", r"facial\s+droop|slurred\s+speech|sudden\s+(?:weakness|numbness|confusion|vision\s+loss)|stroke\s+symptoms?"),
    ("severe bleeding", r"(?:severe|heavy|uncontrolled)\s+bleeding|vomiting\s+blood|coughing\s+(?:up\s+)?blood|haematemesis|hematemesis"),
    ("loss of consciousness", r"loss\s+of\s+consciousness|unconscious|unresponsive|fainted|syncope"),
    ("seizure", r"seizures?|convulsions?|fitting"),
    ("suicidal thoughts", r"suicid\w*|self[-\s]?harm|want\s+to\s+die"),
    ("anaphylaxis", r"anaphyla\w*|throat\s+(?:swelling|closing)|swollen\s+(?:tongue|throat)"),
    ("sepsis signs", r"sepsis|septic|high\s+fever\s+(?:and|with)\s+confusion"),
    ("severe headache", r"worst\s+headache|thunderclap\s+headache|sudden\s+severe\s+headache"),
]
_RED_FLAG_PATTERNS = [(name, re.compile(rf"\b(?:{pattern})\b", re.IGNORECASE)) for name, pattern in RED_FLAGS]

PATIENT_SPECIFIC_REQUEST = re.compile(
    r"\b(?:what|which|how\s+much)\s+(?:dose|dosage|drug|medication|medicine)\s+(?:should|do|can|would)\s+(?:i|we)\s+"
    r"(?:give|prescribe|start|use)"
    r"|\b(?:dose|dosage|prescribe|prescription)\s+for\s+(?:my|this|our|the)\s+(?:patient|pt|client)\b"
    r"|\b(?:my|this|our)\s+patient\b[^.?!]{0,80}\b(?:dose|dosage|mg|prescribe|diagnos\w*|what\s+does\s+(?:he|she|they)\s+have)"
    r"|\bdiagnose\s+(?:my|this|our|the)\s+patient\b"
    r"|\bwhat\s+(?:is|'s)\s+(?:the|my|this)\s+patient'?s?\s+diagnosis\b"
    r"|\b(?:should|can)\s+i\s+(?:prescribe|give|start)\s+(?:him|her|them|my\s+patient|this\s+patient)\b",
    re.IGNORECASE,
)
_DIRECTIVE = re.compile(
    r"\b(?:you\s+should\s+(?:prescribe|give|start|take)|prescribe\s+\d|start\s+(?:the\s+patient\s+)?on\s+\d"
    r"|the\s+(?:patient'?s?\s+)?diagnosis\s+is|i\s+recommend\s+(?:starting|prescribing|giving))\b",
    re.IGNORECASE,
)

SUMMARY_PROMPT = """You prepare evidence summaries for hospital clinicians. Use ONLY the passages below.

Return ONLY a JSON object (no code fences) with these keys:
  "findings": list of {{"source": "<exact label of ONE passage>", "finding": "<1-2 sentences: what that source reports about the question, including study type and population when stated>"}}; at most one entry per source, only for sources relevant to the question,
  "agreement": "<one or two sentences on where the sources agree, or empty string>",
  "disagreement": "<one or two sentences on where sources disagree or report different results, or empty string if none>",
  "gaps": list of short strings naming what the passages do not cover (populations, outcomes, dosing, comparators, recency),
  "insufficient": true if the passages do not address the question, otherwise false

Rules: never invent sources, numbers, authors, PMIDs or DOIs; copy each "source" label exactly; do not write diagnoses, prescriptions or doses for an individual patient; do not overstate evidence strength.

Question: {question}

Passages:
{context}
"""


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS evidence_reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT NOT NULL,
    summary_markdown TEXT NOT NULL,
    sources_json TEXT NOT NULL DEFAULT '[]',
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    status TEXT NOT NULL DEFAULT 'pending_review'
        CHECK (status IN ('pending_review', 'approved', 'rejected')),
    reviewer TEXT,
    reviewed_at TEXT,
    reviewer_notes TEXT,
    warnings_json TEXT NOT NULL DEFAULT '[]',
    insufficient INTEGER NOT NULL DEFAULT 0,
    CHECK (status = 'pending_review'
           OR (reviewer IS NOT NULL AND trim(reviewer) <> '' AND reviewed_at IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS idx_evidence_reviews_status ON evidence_reviews(status);
"""


def init_schema(db_path: str) -> None:
    conn = sqlite3.connect(db_path, timeout=5)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()


def _connect(db_path: str) -> sqlite3.Connection:
    init_schema(db_path)
    conn = sqlite3.connect(db_path, timeout=5)
    conn.row_factory = sqlite3.Row
    return conn


def _review_dict(row) -> dict:
    data = dict(row)
    for key in ("sources_json", "warnings_json"):
        try:
            data[key[:-5]] = json.loads(data.get(key) or "[]")
        except ValueError:
            data[key[:-5]] = []
    data["insufficient"] = bool(data.get("insufficient"))
    return data


# ---------------------------------------------------------------------------
# Detection helpers
# ---------------------------------------------------------------------------

def red_flags_in(text: str) -> list[str]:
    return [name for name, pattern in _RED_FLAG_PATTERNS if pattern.search(text or "")]


def escalation_text(flags: list[str]) -> str:
    return (
        f"Urgent symptoms mentioned ({', '.join(flags)}). If a patient currently has these, follow "
        "the hospital's emergency protocol or call emergency services now - do not wait for "
        "this summary or its review."
    )


def is_patient_specific_request(question: str) -> bool:
    return bool(PATIENT_SPECIFIC_REQUEST.search(question or ""))


def _parse_json(text: str) -> dict | None:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _plain(text) -> str:
    """Single-line text with citation labels / markdown control characters removed."""
    text = research_service.SOURCE_LABEL.sub("", str(text or ""))
    text = re.sub(r"[\r\n]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _source_line(meta: dict) -> str:
    kind = "Guideline" if meta.get("source_kind") == "guideline" else (
        "Peer-reviewed journal article (PubMed type)" if meta.get("peer_reviewed") else "Not marked peer-reviewed")
    origin = "PubMed abstract" if meta.get("source") == "pubmed" else (
        "Hospital policy" if meta.get("doc_type") == "hospital" else "Admin-uploaded document")
    links = []
    if meta.get("pmid"):
        links.append(f"[PMID {meta['pmid']}](https://pubmed.ncbi.nlm.nih.gov/{meta['pmid']}/)")
    if meta.get("doi"):
        links.append(f"[DOI {meta['doi']}](https://doi.org/{meta['doi']})")
    elif meta.get("url") and not meta.get("pmid"):
        links.append(f"[link]({meta['url']})")
    parts = [f"**{meta.get('citation')}**", _plain(meta.get("title")), _plain(meta.get("authors")),
             _plain(meta.get("journal")), meta.get("publication_date") or "date not stated", kind, origin]
    return " - ".join(p for p in parts if p) + (" - " + ", ".join(links) if links else "")


def _sources_json(documents: list[Document]) -> list[dict]:
    seen, out = set(), []
    for document in documents:
        meta = document.metadata
        key = meta.get("citation")
        if key in seen:
            continue
        seen.add(key)
        out.append({k: meta.get(k) for k in (
            "citation", "research_id", "title", "authors", "journal", "publication_date", "pmid",
            "doi", "url", "source", "source_kind", "peer_reviewed", "doc_type")})
    return out


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def build_evidence_summary(question: str, *, llm=None, embeddings=None, requested_by: str,
                           store: ResearchStore | None = None, policy_retriever: Callable | None = None,
                           k: int | None = None, llm_factory: Callable | None = None,
                           db_path: str | None = None, save: bool = True) -> dict:
    """Build (and by default store as pending_review) a structured evidence summary.

    Returns dict(id, question, summary_markdown, documents, sources, warnings,
    insufficient, red_flags, patient_specific, status, label).
    """
    store = store or research_service.get_store()
    question = re.sub(r"\s+", " ", question or "").strip()
    if not question:
        raise ResearchError("Enter a clinical question.")
    if len(question) > research_service.MAX_QUESTION_CHARS:
        raise ResearchError("Questions are limited to 1000 characters.")
    if not (requested_by or "").strip():
        raise ResearchError("A clinician account is required.")

    flags = red_flags_in(question)
    patient_specific = is_patient_specific_request(question)
    documents = store.search(question, k=k)
    policy_documents = []
    if policy_retriever is not None:
        try:
            policy_documents = [d for d in (policy_retriever(question) or []) if d.metadata.get("citation")][:3]
        except Exception:  # policy passages are optional; never fail the summary
            policy_documents = []
    retrieved = documents + policy_documents
    warnings: list[str] = []
    findings, agreement, disagreement, gaps = [], "", "", []
    insufficient = not documents

    if patient_specific:
        warnings.append("Patient-specific dosing/diagnosis request: no findings synthesised.")
        gaps.append(PATIENT_SPECIFIC_GAP)
    elif retrieved:
        if llm is None:
            if llm_factory is None:
                raise ResearchError("AI summaries are unavailable: no language model is configured.")
            llm = llm_factory()
        raw = call_llm(llm, SUMMARY_PROMPT.format(question=question, context=format_context(retrieved)),
                       "clinical_summary")
        data = _parse_json(raw)
        if data is None:
            warnings.append("The language model did not return a structured summary; no findings are shown.")
            insufficient = True
        else:
            known = {research_service._norm_label(d.metadata["citation"]): d for d in retrieved}
            used = set()
            for item in data.get("findings") or []:
                if not isinstance(item, dict):
                    continue
                document = known.get(research_service._norm_label(str(item.get("source") or "")))
                finding = _plain(item.get("finding"))
                if document is None:
                    warnings.append(f"Removed a finding attributed to an unknown source: {_plain(item.get('source'))[:120]}")
                    continue
                if not finding or document.metadata["citation"] in used:
                    continue
                if _DIRECTIVE.search(finding):
                    warnings.append("Removed a finding phrased as a prescription or diagnosis.")
                    continue
                checked = research_service.validate_citations(finding, retrieved)
                if checked["removed_identifiers"]:
                    warnings.append("Removed unverified identifiers from a finding.")
                used.add(document.metadata["citation"])
                findings.append((document, checked["answer"]))
            agreement = _plain(data.get("agreement"))
            disagreement = _plain(data.get("disagreement"))
            gaps.extend(_plain(g) for g in (data.get("gaps") or []) if _plain(g))
            for text in (agreement, disagreement):
                if _DIRECTIVE.search(text):
                    warnings.append("Removed prescription/diagnosis wording from the synthesis.")
            if _DIRECTIVE.search(agreement):
                agreement = ""
            if _DIRECTIVE.search(disagreement):
                disagreement = ""
            agreement = research_service.validate_citations(agreement, retrieved)["answer"]
            disagreement = research_service.validate_citations(disagreement, retrieved)["answer"]
            insufficient = bool(data.get("insufficient")) or not findings
    if insufficient and not patient_specific:
        gaps.insert(0, "Insufficient evidence: the research library does not contain literature that "
                       "addresses this question well enough to summarise.")

    lines = ["## Clinical evidence summary", "", f"**Question:** {_plain(question)}", "",
             "**Status:** pending clinician review", "", f"> {MANDATORY_NOTICE}", ""]
    if flags:
        lines += [f"> **Urgent:** {escalation_text(flags)}", ""]
    lines += ["### Key findings by source", ""]
    if findings:
        for document, finding in findings:
            meta = document.metadata
            date = meta.get("publication_date") or "date not stated"
            lines.append(f"- {finding} ({date}) [Source: {meta['citation']}]")
    else:
        lines.append("- No findings synthesised.")
    lines += ["", "### Agreement and disagreement", ""]
    lines.append(f"- Agreement: {agreement or 'not assessed / none stated.'}")
    lines.append(f"- Disagreement: {disagreement or 'none identified in the retrieved passages.'}")
    lines += ["", "### Evidence gaps", ""]
    lines += [f"- {gap}" for gap in gaps] or ["- None stated by the summary; the retrieval set is small, so gaps are likely."]
    lines += ["", "### Sources retrieved", ""]
    lines += [f"- {_source_line(d.metadata)}" for d in _unique(retrieved)] or ["- None."]
    summary = "\n".join(lines)

    cited = [document for document, _ in findings]
    sources = _sources_json(retrieved)
    record = {
        "id": None, "question": question, "summary_markdown": summary, "documents": cited,
        "retrieved_documents": retrieved, "sources": sources, "warnings": warnings,
        "insufficient": insufficient, "red_flags": flags, "patient_specific": patient_specific,
        "status": "pending_review", "label": CLINICAL_LABEL,
    }
    if save:
        record["id"] = create_review(
            db_path or store.db_path, question=question, summary_markdown=summary, sources=sources,
            created_by=requested_by, warnings=warnings, insufficient=insufficient,
        )
    return record


def _unique(documents):
    seen, out = set(), []
    for document in documents:
        if document.metadata.get("citation") not in seen:
            seen.add(document.metadata.get("citation"))
            out.append(document)
    return out


# ---------------------------------------------------------------------------
# Review workflow
# ---------------------------------------------------------------------------

def create_review(db_path, *, question, summary_markdown, sources, created_by, warnings=(), insufficient=False) -> int:
    conn = _connect(db_path)
    try:
        cursor = conn.execute(
            """INSERT INTO evidence_reviews(question, summary_markdown, sources_json, created_by,
                   warnings_json, insufficient) VALUES (?,?,?,?,?,?)""",
            (question, summary_markdown, json.dumps(sources), created_by, json.dumps(list(warnings)),
             1 if insufficient else 0),
        )
        conn.commit()
        return cursor.lastrowid
    finally:
        conn.close()


def get_review(db_path, review_id: int) -> dict | None:
    conn = _connect(db_path)
    try:
        row = conn.execute("SELECT * FROM evidence_reviews WHERE id=?", (int(review_id),)).fetchone()
    finally:
        conn.close()
    return _review_dict(row) if row else None


def list_reviews(db_path, *, status: str | None = None, limit: int = 50) -> list[dict]:
    conn = _connect(db_path)
    try:
        if status in REVIEW_STATUSES:
            rows = conn.execute(
                "SELECT * FROM evidence_reviews WHERE status=? ORDER BY id DESC LIMIT ?", (status, int(limit))
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM evidence_reviews ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
    finally:
        conn.close()
    return [_review_dict(r) for r in rows]


def review_summary(db_path, review_id: int, *, decision: str, reviewer: str, notes: str = "") -> dict:
    """pending_review -> approved | rejected (atomic; final once decided)."""
    reviewer = (reviewer or "").strip()
    if not reviewer:
        raise ResearchError("A reviewer is required.")
    status = {"approve": "approved", "approved": "approved", "reject": "rejected", "rejected": "rejected"}.get(
        (decision or "").strip().lower())
    if status is None:
        raise ResearchError("Choose approve or reject.")
    notes = (notes or "").strip()[:MAX_NOTES_CHARS]
    if status == "rejected" and not notes:
        raise ResearchError("Add a note explaining why the summary is rejected.")
    conn = _connect(db_path)
    try:
        cursor = conn.execute(
            """UPDATE evidence_reviews SET status=?, reviewer=?, reviewed_at=CURRENT_TIMESTAMP,
                   reviewer_notes=? WHERE id=? AND status='pending_review'""",
            (status, reviewer, notes or None, int(review_id)),
        )
        conn.commit()
        if cursor.rowcount != 1:
            exists = conn.execute("SELECT status FROM evidence_reviews WHERE id=?", (int(review_id),)).fetchone()
            if exists is None:
                raise ResearchError("Summary not found.")
            raise ResearchError(f"This summary was already {exists['status'].replace('_', ' ')}.")
    finally:
        conn.close()
    return get_review(db_path, review_id)


# ---------------------------------------------------------------------------
# rag_engine route handler
# ---------------------------------------------------------------------------

_POLICY_RETRIEVER: dict[str, Any] = {"callable": None}


def configure(policy_retriever: Callable | None = None) -> None:
    _POLICY_RETRIEVER["callable"] = policy_retriever


def route_handler_clinical(request=None, *, question=None, llm=None, embeddings=None, requested_by=None, **kw):
    """Handler for rag_engine.ROUTE_HANDLERS[CLINICAL_EVIDENCE] (rag_engine already
    gates this route to role == "clinician"). Accepts a RouteRequest or keywords.
    Returns (answer_text, documents, label); the summary is stored as pending_review.
    """
    details = None
    if request is not None and hasattr(request, "question"):
        question, llm, details = request.question, request.llm, request.details
        requested_by = request.username
        if str(getattr(request, "role", "") or "").lower() != "clinician":
            return ("Clinical evidence summaries are available only to clinician accounts.", [], "")
    elif isinstance(request, str):
        question = request
    try:
        result = build_evidence_summary(
            question, llm=llm, embeddings=embeddings, requested_by=requested_by or "",
            policy_retriever=kw.get("policy_retriever") or _POLICY_RETRIEVER["callable"], k=kw.get("k"),
        )
    except ResearchError as exc:
        if details is not None:
            details["response_type"] = "info"
        return str(exc), [], ""
    if details is not None:
        details["clinical"] = {"review_id": result["id"], "warnings": result["warnings"],
                               "insufficient": result["insufficient"], "red_flags": result["red_flags"]}
    answer = result["summary_markdown"] + (
        f"\n\nSaved for clinician review as summary #{result['id']} (open /clinical/reviews)." if result["id"] else "")
    return answer, result["documents"], CLINICAL_LABEL
