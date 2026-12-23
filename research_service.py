"""Research literature library: PubMed import, admin PDF upload, retrieval and answers.

Storage
-------
* ``research_documents`` / ``research_chunks`` tables in users.db (created with
  CREATE TABLE IF NOT EXISTS - additive only).
* A separate FAISS index at ``data/vectorstore/research_faiss`` (created on the
  first add). It never shares vectors with the hospital / patient index, so a
  research search cannot return patient documents and vice versa.

Sources
-------
* PubMed E-utilities (esearch + efetch, urllib only). Only metadata and the
  abstract are stored; no full text is downloaded. Requests carry ``tool=sunrise_rag``
  and no e-mail address or other personal data. At most 3 requests per second.
* Open-access PDFs uploaded by an administrator, with metadata typed in by the
  administrator (title required, licence confirmation required).

"Peer reviewed" flag (honest heuristic, not a guarantee)
--------------------------------------------------------
PubMed record: True when its publication types include "Journal Article" and not
"Preprint". Admin upload: whatever the administrator entered. Records typed
"Retracted Publication" or "Retraction of Publication" are never imported.

Relevance threshold (RESEARCH_MAX_DISTANCE)
-------------------------------------------
FAISS returns squared L2 distances between unit-length all-MiniLM-L6-v2 vectors,
i.e. ``2 - 2 * cosine``. Calibrated 2026-12-07 with ``calibrate_threshold`` on a
TEMPORARY library of 23 real PubMed abstracts (143 chunks; four searches: salt
substitutes & blood pressure, metformin & cardiovascular outcomes, vitamin D &
fractures, statins & primary prevention):

* 12 on-topic questions: best-match distance 0.277 - 0.711 (largest: "statin side
  effects muscle pain" 0.711, "vitamin D and falls" 0.691).
* 10 off-topic questions (puppy training, cake, visiting hours, parking fee ...):
  1.558 - 1.886.
* Medical questions the library does not cover (aspirin & colorectal cancer,
  migraine, childhood asthma, knee osteoarthritis, eggs & cholesterol): 1.244 - 1.458.
* Partial near-misses: insulin pump vs injections 1.026, calcium & kidney stones
  1.074, blood-pressure targets in the elderly 0.948.

DEFAULT_MAX_DISTANCE = 1.0 keeps all on-topic questions and rejects every
off-topic and uncovered question; partially related questions near the boundary
are left to the LLM, which must say which part the passages do not cover. The
labelled set is small: re-run ``calibrate_threshold`` with your own questions
after the library grows; override with the RESEARCH_MAX_DISTANCE environment
variable.

Answers
-------
``answer_research_question`` synthesises only from retrieved abstracts/passages,
cites every claim with the exact citation label, then deterministically removes
citation labels, PMIDs and DOIs that are not in the retrieved set. With nothing
retrieved it returns an insufficient-evidence answer without calling the LLM.
It is not a systematic review.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import logging
import math
import os
import re
import sqlite3
import threading
import time
import urllib.parse
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime
from typing import Any, Callable, Iterable

from langchain_core.documents import Document

from rag_engine import RESEARCH_LABEL  # "Research literature answer" (single source of truth)

logger = logging.getLogger("research_service")

DEFAULT_INDEX_DIR = os.path.join("data", "vectorstore", "research_faiss")
SOURCES = ("pubmed", "admin_upload", "user_upload")
SOURCE_KINDS = ("literature", "guideline")
STATUSES = ("approved", "pending", "removed")
UPLOAD_EXTENSIONS = (".pdf", ".docx", ".txt")
MAX_PENDING_PER_USER = 5
PUBMED_URL = "https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
DOI_URL = "https://doi.org/{doi}"
PMC_URL = "https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/"
MAX_PUBMED_RESULTS = 20
MAX_TERM_CHARS = 300
MAX_QUESTION_CHARS = 1000
MAX_PDF_BYTES = 15 * 1024 * 1024
DEFAULT_TOP_K = 6
# Calibrated 2026-12-07 (see "Relevance threshold" in the module docstring).
DEFAULT_MAX_DISTANCE = 1.0
MAX_CHUNKS_PER_DOCUMENT = 2
INSUFFICIENT_TOKEN = "INSUFFICIENT_EVIDENCE"

NOT_SYSTEMATIC_NOTE = (
    "This summary is generated automatically from a small number of retrieved abstracts "
    "and passages in the hospital's research library. It is not a systematic review, it "
    "may miss relevant or newer studies, and it is not personal medical advice."
)
INSUFFICIENT_MESSAGE = (
    "The research library does not contain enough relevant literature to answer this "
    "question, so I won't summarise it. Ask an administrator to import relevant PubMed "
    "records, or discuss the question with your doctor."
)

DOI_PATTERN = re.compile(r"^10\.\d{4,9}/\S+$")
PMID_PATTERN = re.compile(r"^\d{1,9}$")
SOURCE_LABEL = re.compile(r"\[Source:\s*([^\]]+?)\s*\]", re.IGNORECASE)
_PMID_MENTION = re.compile(r"\bPMID:?\s*(\d{1,9})\b", re.IGNORECASE)
_DOI_MENTION = re.compile(r"\b(?:doi:\s*|https?://(?:dx\.)?doi\.org/)?(10\.\d{4,9}/[^\s\]\)\"'<>,;]+)", re.IGNORECASE)
_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from has have how i in is it its me my of on "
    "or should that the their there these this to was were what when which who why with "
    "you your about any study studies research evidence literature say says show shows".split()
)
_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}


class ResearchError(ValueError):
    """User-facing validation / processing error (message is safe to show)."""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _env_float(name, default, minimum=0.0):
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ResearchError(f"{name} must be a number.") from exc
    if not math.isfinite(value) or value < minimum:
        raise ResearchError(f"{name} must be a finite number >= {minimum}.")
    return value


def _env_int(name, default, minimum=1):
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ResearchError(f"{name} must be an integer.") from exc
    if value < minimum:
        raise ResearchError(f"{name} must be at least {minimum}.")
    return value


def configured_max_distance() -> float:
    return _env_float("RESEARCH_MAX_DISTANCE", DEFAULT_MAX_DISTANCE)


def configured_top_k() -> int:
    return _env_int("RESEARCH_TOP_K", DEFAULT_TOP_K)


def _clean(value) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _label_safe(value: str) -> str:
    """Citation labels must not contain characters that break [Source: ...] parsing."""
    return _clean(re.sub(r"[\[\];]", " ", value or ""))


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall((text or "").lower()) if t not in _STOPWORDS and len(t) > 1]


def year_from_date(value) -> int | None:
    match = re.search(r"\b(1[89]\d\d|20\d\d)\b", str(value or ""))
    return int(match.group(1)) if match else None


def normalise_doi(value: str) -> str:
    doi = _clean(value)
    doi = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", doi, flags=re.IGNORECASE)
    return doi


def short_authors(authors: list[str]) -> str:
    authors = [a for a in (authors or []) if a]
    if not authors:
        return ""
    if len(authors) <= 3:
        return ", ".join(authors)
    return ", ".join(authors[:3]) + " et al."


def _surname(author: str) -> str:
    # Stored as "Surname Initials" (PubMed) or free text (admin); collective names kept whole.
    author = _clean(author)
    if not author:
        return ""
    parts = author.split(" ")
    if len(parts) >= 2 and re.fullmatch(r"[A-Z]{1,4}", parts[-1]):
        return " ".join(parts[:-1])
    return author


def build_citation_label(*, authors, journal, year, pmid=None, doi=None, research_id=None,
                         title="") -> str:
    """e.g. "Smith et al., J Hypertens 2023 (PMID 12345678)"."""
    names = [_surname(a) for a in (authors or []) if _surname(a)]
    if not names:
        lead = _label_safe(title)[:60] or "Untitled"
    elif len(names) == 1:
        lead = names[0]
    elif len(names) == 2:
        lead = f"{names[0]} and {names[1]}"
    else:
        lead = f"{names[0]} et al."
    middle = " ".join(part for part in (_label_safe(journal), str(year) if year else "n.d.") if part)
    if pmid:
        ident = f"PMID {pmid}"
    elif doi:
        ident = f"DOI {_label_safe(doi)}"
    else:
        ident = f"Library ref R{research_id}"
    return _label_safe(f"{_label_safe(lead)}, {middle} ({ident})")


def peer_reviewed_from_types(publication_types: Iterable[str]) -> bool:
    types = {t.strip().lower() for t in publication_types or []}
    return "journal article" in types and "preprint" not in types


def source_kind_from_types(publication_types: Iterable[str]) -> str:
    types = {t.strip().lower() for t in publication_types or []}
    return "guideline" if types & {"practice guideline", "guideline"} else "literature"


RETRACTION_TYPES = {"retracted publication", "retraction of publication"}


# ---------------------------------------------------------------------------
# PubMed client
# ---------------------------------------------------------------------------

def _default_fetcher(url: str, timeout: float) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "sunrise-rag-research/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - fixed https host
        return response.read(8 * 1024 * 1024)


class PubMedClient:
    """Minimal NCBI E-utilities client (no API key, no e-mail, no personal data)."""

    BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    TOOL = "sunrise_rag"

    def __init__(self, fetcher: Callable[[str, float], bytes] | None = None, *,
                 timeout: float = 15.0, min_interval: float = 0.34,
                 sleep: Callable[[float], None] = time.sleep):
        self.fetcher = fetcher or _default_fetcher
        self.timeout = timeout
        self.min_interval = max(min_interval, 1 / 3)  # never more than 3 requests/second
        self._sleep = sleep
        self._lock = threading.Lock()
        self._last = 0.0
        self.requests: list[str] = []

    ATTEMPTS = 3  # transient network errors are retried with a short backoff

    def _get(self, endpoint: str, params: dict) -> bytes:
        query = dict(params)
        query["tool"] = self.TOOL
        url = self.BASE + endpoint + "?" + urllib.parse.urlencode(query)
        for attempt in range(1, self.ATTEMPTS + 1):
            with self._lock:
                wait = self.min_interval - (time.monotonic() - self._last)
                if wait > 0:
                    self._sleep(wait)
                self._last = time.monotonic()
            self.requests.append(url)
            try:
                return self.fetcher(url, self.timeout)
            except OSError as exc:  # URLError, timeouts, connection resets: transient
                logger.warning("pubmed_request_failed endpoint=%s error_type=%s attempt=%d",
                               endpoint, type(exc).__name__, attempt)
                if attempt == self.ATTEMPTS:
                    raise ResearchError("PubMed could not be reached. Try again in a minute.") from exc
                self._sleep(1.5 * attempt)
            except Exception as exc:
                logger.warning("pubmed_request_failed endpoint=%s error_type=%s", endpoint, type(exc).__name__)
                raise ResearchError("PubMed could not be reached. Try again in a minute.") from exc

    def search(self, term: str, *, retmax: int = 10, sort: str = "relevance") -> list[str]:
        term = _clean(term)
        if not term:
            raise ResearchError("Enter a PubMed search term.")
        if len(term) > MAX_TERM_CHARS:
            raise ResearchError(f"Search terms are limited to {MAX_TERM_CHARS} characters.")
        retmax = max(1, min(int(retmax or 10), MAX_PUBMED_RESULTS))
        sort_value = {"relevance": "relevance", "date": "pub_date"}.get(sort, "relevance")
        raw = self._get("esearch.fcgi", {
            "db": "pubmed", "term": term, "retmax": retmax, "retmode": "json", "sort": sort_value,
        })
        try:
            ids = json.loads(raw.decode("utf-8"))["esearchresult"]["idlist"]
        except (ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
            raise ResearchError("PubMed returned an unexpected search response.") from exc
        return [str(i) for i in ids if PMID_PATTERN.match(str(i))][:retmax]

    def fetch(self, pmids: Iterable[str]) -> list[dict]:
        ids = []
        for pmid in pmids:
            pmid = str(pmid).strip()
            if not PMID_PATTERN.match(pmid):
                raise ResearchError("Invalid PMID.")
            if pmid not in ids:
                ids.append(pmid)
        if not ids:
            return []
        if len(ids) > MAX_PUBMED_RESULTS:
            raise ResearchError(f"Import at most {MAX_PUBMED_RESULTS} records at a time.")
        raw = self._get("efetch.fcgi", {"db": "pubmed", "id": ",".join(ids), "retmode": "xml"})
        return parse_pubmed_xml(raw)

    def search_records(self, term: str, *, retmax: int = 10, sort: str = "relevance") -> list[dict]:
        ids = self.search(term, retmax=retmax, sort=sort)
        records = self.fetch(ids) if ids else []
        order = {pmid: i for i, pmid in enumerate(ids)}
        return sorted(records, key=lambda r: order.get(r["pmid"], len(order)))


def _text(element) -> str:
    return _clean("".join(element.itertext())) if element is not None else ""


def _pub_date(article) -> str:
    pub = article.find("Journal/JournalIssue/PubDate")
    candidates = []
    if pub is not None:
        year = _text(pub.find("Year"))
        if year:
            month_raw = _text(pub.find("Month"))
            day = _text(pub.find("Day"))
            month = None
            if month_raw.isdigit():
                month = int(month_raw)
            elif month_raw[:3].lower() in _MONTHS:
                month = _MONTHS[month_raw[:3].lower()]
            if month and day.isdigit():
                return f"{year}-{month:02d}-{int(day):02d}"
            if month:
                return f"{year}-{month:02d}"
            return year
        medline = _text(pub.find("MedlineDate"))
        if medline:
            candidates.append(medline)
    article_date = article.find("ArticleDate")
    if article_date is not None and _text(article_date.find("Year")):
        y, m, d = (_text(article_date.find(t)) for t in ("Year", "Month", "Day"))
        if m.isdigit() and d.isdigit():
            return f"{y}-{int(m):02d}-{int(d):02d}"
        return y
    for value in candidates:
        year = year_from_date(value)
        if year:
            return str(year)
    return ""


def parse_pubmed_xml(raw: bytes | str) -> list[dict]:
    """Parse efetch XML into plain dicts (title, abstract sections, authors, ...)."""
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        raise ResearchError("PubMed returned an unreadable record.") from exc
    records = []
    for item in root.findall("PubmedArticle"):
        citation = item.find("MedlineCitation")
        article = citation.find("Article") if citation is not None else None
        if citation is None or article is None:
            continue
        pmid = _text(citation.find("PMID"))
        if not PMID_PATTERN.match(pmid):
            continue
        sections = []
        for part in article.findall("Abstract/AbstractText"):
            text = _text(part)
            if not text:
                continue
            label = _clean(part.get("Label") or "")
            sections.append(f"{label.title()}: {text}" if label else text)
        authors = []
        for author in article.findall("AuthorList/Author"):
            collective = _text(author.find("CollectiveName"))
            if collective:
                authors.append(collective)
                continue
            last = _text(author.find("LastName"))
            initials = _text(author.find("Initials"))
            if last:
                authors.append(f"{last} {initials}".strip())
        types = [_text(t) for t in article.findall("PublicationTypeList/PublicationType") if _text(t)]
        doi = ""
        pmcid = ""
        for eloc in article.findall("ELocationID"):
            if (eloc.get("EIdType") or "").lower() == "doi" and _text(eloc):
                doi = _text(eloc)
        for aid in item.findall("PubmedData/ArticleIdList/ArticleId"):
            kind = (aid.get("IdType") or "").lower()
            if kind == "doi" and not doi:
                doi = _text(aid)
            elif kind == "pmc":
                pmcid = _text(aid)
        journal = _text(article.find("Journal/Title"))
        journal_abbrev = _text(article.find("Journal/ISOAbbreviation")) or _text(
            citation.find("MedlineJournalInfo/MedlineTA"))
        date = _pub_date(article)
        lowered = {t.lower() for t in types}
        records.append({
            "pmid": pmid,
            "pmcid": pmcid,
            "doi": normalise_doi(doi),
            "title": _text(article.find("ArticleTitle")) or _text(article.find("VernacularTitle")),
            "abstract": "\n".join(sections),
            "authors": authors,
            "journal": journal,
            "journal_abbrev": journal_abbrev,
            "publication_date": date,
            "publication_year": year_from_date(date),
            "publication_types": types,
            "peer_reviewed": peer_reviewed_from_types(types),
            "source_kind": source_kind_from_types(types),
            "retracted": bool(lowered & RETRACTION_TYPES),
            "url": PUBMED_URL.format(pmid=pmid),
        })
    return records


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS research_documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL CHECK (source IN ('pubmed', 'admin_upload', 'user_upload')),
    pmid TEXT,
    pmcid TEXT,
    doi TEXT,
    title TEXT NOT NULL,
    authors TEXT NOT NULL DEFAULT '[]',
    journal TEXT,
    journal_abbrev TEXT,
    publication_date TEXT,
    publication_year INTEGER,
    publication_types TEXT NOT NULL DEFAULT '[]',
    abstract TEXT,
    url TEXT,
    license_note TEXT,
    peer_reviewed INTEGER NOT NULL DEFAULT 0,
    source_kind TEXT NOT NULL DEFAULT 'literature' CHECK (source_kind IN ('literature', 'guideline')),
    citation_label TEXT,
    status TEXT NOT NULL DEFAULT 'approved' CHECK (status IN ('approved', 'pending', 'removed')),
    added_by TEXT,
    added_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    removed_by TEXT,
    removed_at TEXT,
    chunk_count INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_research_documents_status ON research_documents(status);
CREATE UNIQUE INDEX IF NOT EXISTS idx_research_documents_pmid_approved
    ON research_documents(pmid) WHERE pmid IS NOT NULL AND status = 'approved';
CREATE TABLE IF NOT EXISTS research_chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    research_id INTEGER NOT NULL REFERENCES research_documents(id),
    vector_id TEXT NOT NULL UNIQUE,
    chunk_index INTEGER NOT NULL,
    page_number INTEGER,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_research_chunks_research_id ON research_chunks(research_id);
"""


def _migrate_research_documents(conn: sqlite3.Connection) -> None:
    """Rebuild research_documents once if its CHECK constraints predate user uploads.

    SQLite cannot alter a CHECK constraint, so the table is copied into a new one
    with the current definition (all rows and ids are kept)."""
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='research_documents'"
    ).fetchone()
    if not row or "'user_upload'" in row[0]:
        return
    create = SCHEMA_SQL.split("CREATE TABLE IF NOT EXISTS research_documents", 1)[1].split(");", 1)[0] + ");"
    conn.execute("PRAGMA foreign_keys=OFF")
    conn.execute("BEGIN")
    try:
        conn.execute("DROP TABLE IF EXISTS research_documents_migrating")
        conn.execute("CREATE TABLE research_documents_migrating" + create)
        conn.execute("INSERT INTO research_documents_migrating SELECT * FROM research_documents")
        conn.execute("DROP TABLE research_documents")
        conn.execute("ALTER TABLE research_documents_migrating RENAME TO research_documents")
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise


def init_schema(db_path: str) -> None:
    conn = sqlite3.connect(db_path, timeout=5, isolation_level=None)
    try:
        _migrate_research_documents(conn)
        conn.executescript(SCHEMA_SQL)
    finally:
        conn.close()


def _row_to_dict(row: sqlite3.Row) -> dict:
    data = dict(row)
    for key in ("authors", "publication_types"):
        try:
            data[key] = json.loads(data.get(key) or "[]")
        except ValueError:
            data[key] = []
    data["peer_reviewed"] = bool(data.get("peer_reviewed"))
    data["short_authors"] = short_authors(data["authors"])
    if data.get("doi"):
        data["doi_url"] = DOI_URL.format(doi=urllib.parse.quote(data["doi"], safe="/:;()._-"))
    if data.get("pmid"):
        data["pubmed_url"] = PUBMED_URL.format(pmid=data["pmid"])
    if data.get("pmcid"):
        data["pmc_url"] = PMC_URL.format(pmcid=data["pmcid"])
    return data


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------

class ResearchStore:
    """research_documents table + separate FAISS index (own lock)."""

    def __init__(self, db_path: str | Callable[[], str], index_dir: str | Callable[[], str],
                 embeddings: Any, *, max_distance: float | None = None, top_k: int | None = None):
        self._db_path = db_path
        self._index_dir = index_dir
        self.embeddings = embeddings
        self.max_distance = max_distance
        self.top_k = top_k
        self.lock = threading.RLock()
        self._index = None
        self._index_loaded_from = None
        self._version = 0
        self._bm25_cache = None
        self._schema_ready_for = None

    # -- paths / connections --------------------------------------------------
    @property
    def db_path(self) -> str:
        return self._db_path() if callable(self._db_path) else self._db_path

    @property
    def index_dir(self) -> str:
        path = self._index_dir() if callable(self._index_dir) else self._index_dir
        if os.path.basename(os.path.normpath(path)).lower() == "db_faiss":
            raise ResearchError("The research index must not share the hospital index directory.")
        return path

    def connect(self) -> sqlite3.Connection:
        path = self.db_path
        if self._schema_ready_for != path:
            init_schema(path)
            self._schema_ready_for = path
        conn = sqlite3.connect(path, timeout=5)
        conn.row_factory = sqlite3.Row
        return conn

    # -- index ------------------------------------------------------------------
    def _load_index(self):
        from langchain_community.vectorstores import FAISS

        directory = self.index_dir
        if self._index is not None and self._index_loaded_from == directory:
            return self._index
        self._index = None
        self._index_loaded_from = directory
        if os.path.exists(os.path.join(directory, "index.faiss")):
            # The file is written only by this module, never uploaded by users.
            self._index = FAISS.load_local(directory, self.embeddings, allow_dangerous_deserialization=True)
        self._bump()
        return self._index

    def _save_index(self):
        os.makedirs(self.index_dir, exist_ok=True)
        self._index.save_local(self.index_dir)

    def _bump(self):
        self._version += 1
        self._bm25_cache = None

    def vector_count(self) -> int:
        with self.lock:
            index = self._load_index()
            return int(index.index.ntotal) if index is not None else 0

    def _add_vectors(self, documents: list[Document], ids: list[str]):
        from langchain_community.vectorstores import FAISS

        index = self._load_index()
        if index is None:
            self._index = FAISS.from_documents(documents, self.embeddings, ids=ids)
            self._index_loaded_from = self.index_dir
        else:
            index.add_documents(documents, ids=ids)
        self._bump()

    def _delete_vectors(self, ids: list[str]):
        index = self._load_index()
        if index is None:
            return
        present = [i for i in ids if i in index.docstore._dict]  # noqa: SLF001 - langchain FAISS API
        if present:
            index.delete(present)
        self._bump()

    # -- ingestion --------------------------------------------------------------
    def _chunks_for(self, meta: dict, segments: list[tuple[int | None, str]]) -> list[Document]:
        from upload_rag import make_splitter

        splitter = make_splitter()
        title = meta["title"]
        documents = []
        for page_number, text in segments:
            text = (text or "").strip()
            if not text:
                continue
            for piece in splitter.split_text(text):
                piece = piece.strip()
                if not piece:
                    continue
                metadata = dict(meta["chunk_metadata"])
                metadata["chunk_index"] = len(documents)
                if page_number is not None:
                    metadata["page_number"] = page_number
                documents.append(Document(page_content=f"{title}\n{piece}", metadata=metadata))
        return documents

    def _store(self, record: dict, segments: list[tuple[int | None, str]], *, added_by: str,
               status: str = "approved") -> int:
        """Insert DB row, embed chunks, write chunk rows. All-or-nothing."""
        with self.lock:
            conn = self.connect()
            vector_ids: list[str] = []
            try:
                cursor = conn.execute(
                    """INSERT INTO research_documents
                       (source, pmid, pmcid, doi, title, authors, journal, journal_abbrev,
                        publication_date, publication_year, publication_types, abstract, url,
                        license_note, peer_reviewed, source_kind, status, added_by)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        record["source"], record.get("pmid") or None, record.get("pmcid") or None,
                        record.get("doi") or None, record["title"], json.dumps(record.get("authors") or []),
                        record.get("journal") or None, record.get("journal_abbrev") or None,
                        record.get("publication_date") or None, record.get("publication_year"),
                        json.dumps(record.get("publication_types") or []), record.get("abstract") or None,
                        record.get("url") or None, record.get("license_note") or None,
                        1 if record.get("peer_reviewed") else 0, record.get("source_kind") or "literature",
                        status if status in ("approved", "pending") else "approved", added_by,
                    ),
                )
                research_id = cursor.lastrowid
                label = build_citation_label(
                    authors=record.get("authors"),
                    journal=record.get("journal_abbrev") or record.get("journal"),
                    year=record.get("publication_year"), pmid=record.get("pmid"), doi=record.get("doi"),
                    research_id=research_id, title=record["title"],
                )
                chunk_metadata = {
                    "research_id": research_id,
                    "title": record["title"],
                    "authors": short_authors(record.get("authors") or []),
                    "journal": record.get("journal_abbrev") or record.get("journal") or "",
                    "publication_date": record.get("publication_date") or "",
                    "publication_year": record.get("publication_year"),
                    "pmid": record.get("pmid") or "",
                    "doi": record.get("doi") or "",
                    "url": record.get("url") or "",
                    "source": record["source"],
                    "source_kind": record.get("source_kind") or "literature",
                    "peer_reviewed": bool(record.get("peer_reviewed")),
                    "citation": label,
                    "source_name": record["title"],
                    "doc_type": "research",
                }
                documents = self._chunks_for({"title": record["title"], "chunk_metadata": chunk_metadata}, segments)
                if not documents:
                    raise ResearchError("No readable text was found for this record.")
                vector_ids = [uuid.uuid4().hex for _ in documents]
                for document, vector_id in zip(documents, vector_ids):
                    document.metadata["vector_id"] = vector_id
                conn.executemany(
                    "INSERT INTO research_chunks(research_id, vector_id, chunk_index, page_number) VALUES (?,?,?,?)",
                    [(research_id, vid, d.metadata["chunk_index"], d.metadata.get("page_number"))
                     for d, vid in zip(documents, vector_ids)],
                )
                conn.execute(
                    "UPDATE research_documents SET citation_label=?, chunk_count=? WHERE id=?",
                    (label, len(documents), research_id),
                )
                self._add_vectors(documents, vector_ids)
                try:
                    self._save_index()
                    conn.commit()
                except Exception:
                    self._delete_vectors(vector_ids)
                    raise
                return research_id
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def approved_pmids(self, pmids: Iterable[str]) -> set[str]:
        pmids = [p for p in pmids if p]
        if not pmids:
            return set()
        conn = self.connect()
        try:
            marks = ",".join("?" for _ in pmids)
            rows = conn.execute(
                f"SELECT pmid FROM research_documents WHERE status='approved' AND pmid IN ({marks})",
                pmids,
            ).fetchall()
        finally:
            conn.close()
        return {row["pmid"] for row in rows}

    def import_pubmed_records(self, records: list[dict], *, added_by: str) -> dict:
        imported, skipped = [], []
        existing = self.approved_pmids([r.get("pmid") for r in records])
        for record in records:
            pmid = record.get("pmid")
            if pmid in existing:
                skipped.append({"pmid": pmid, "reason": "already in the library"})
                continue
            if record.get("retracted"):
                skipped.append({"pmid": pmid, "reason": "retracted publication"})
                continue
            if not record.get("title") or not record.get("abstract"):
                skipped.append({"pmid": pmid, "reason": "no abstract available"})
                continue
            stored = dict(record)
            stored["source"] = "pubmed"
            stored["license_note"] = "PubMed metadata and abstract only; full text not stored."
            try:
                research_id = self._store(stored, [(None, record["abstract"])], added_by=added_by)
            except (ResearchError, sqlite3.IntegrityError) as exc:
                skipped.append({"pmid": pmid, "reason": str(exc) if isinstance(exc, ResearchError) else "duplicate"})
                continue
            existing.add(pmid)
            imported.append({"pmid": pmid, "id": research_id, "title": record["title"]})
        return {"imported": imported, "skipped": skipped}

    def import_pubmed(self, pmids: Iterable[str], *, client: PubMedClient, added_by: str) -> dict:
        """Re-fetch the selected PMIDs from PubMed (never trust form-submitted metadata)."""
        requested = {str(p).strip() for p in pmids}
        records = [r for r in client.fetch(requested) if r["pmid"] in requested]
        result = self.import_pubmed_records(records, added_by=added_by)
        returned = {r["pmid"] for r in records}
        for pmid in sorted(requested - returned):
            result["skipped"].append({"pmid": pmid, "reason": "not returned by PubMed"})
        return result

    def add_uploaded_pdf(self, data: bytes, filename: str, metadata: dict, *, added_by: str) -> int:
        """Admin PDF upload (kept for compatibility): approved immediately."""
        return self.add_uploaded_file(data, filename or "upload.pdf", metadata, added_by=added_by,
                                      source="admin_upload", extensions=(".pdf",))

    def add_uploaded_file(self, data: bytes, filename: str, metadata: dict, *, added_by: str,
                          source: str = "admin_upload", extensions=UPLOAD_EXTENSIONS) -> int:
        """Index an uploaded PDF/DOCX/TXT. Admin uploads are approved at once; user
        uploads are stored as 'pending' and stay out of answers until an admin approves."""
        if source not in ("admin_upload", "user_upload"):
            raise ResearchError("Unknown upload source.")
        user_upload = source == "user_upload"
        record = validate_upload_metadata(metadata, uploader="user" if user_upload else "admin")
        extension = os.path.splitext(filename or "")[1].lower()
        if extension not in extensions:
            raise ResearchError("Upload a " + ", ".join(e.lstrip(".").upper() for e in extensions) + " file.")
        if not data:
            raise ResearchError("Choose a file to upload.")
        if len(data) > MAX_PDF_BYTES:
            raise ResearchError("Files are limited to 15 MB.")
        if extension == ".pdf" and not data.lstrip()[:5].startswith(b"%PDF"):
            raise ResearchError("This file is not a valid PDF.")
        if user_upload and self.pending_count(added_by) >= MAX_PENDING_PER_USER:
            raise ResearchError(f"You already have {MAX_PENDING_PER_USER} submissions waiting for review. "
                                "Please wait until an administrator reviews them.")
        from upload_rag import UploadProcessingError, _extract_upload_pages

        try:
            pages = _extract_upload_pages(data, extension)
        except UploadProcessingError as exc:
            raise ResearchError(str(exc)) from exc
        if not any((text or "").strip() for _, text in pages):
            raise ResearchError("No readable text was found in this file.")
        record["source"] = source
        record["abstract"] = None
        return self._store(record, pages, added_by=added_by,
                           status="pending" if user_upload else "approved")

    def pending_count(self, username: str | None = None) -> int:
        conn = self.connect()
        try:
            if username is None:
                return conn.execute("SELECT COUNT(*) FROM research_documents WHERE status='pending'").fetchone()[0]
            return conn.execute(
                "SELECT COUNT(*) FROM research_documents WHERE status='pending' AND added_by=?", (username,)
            ).fetchone()[0]
        finally:
            conn.close()

    def list_pending(self, limit: int = 100) -> list[dict]:
        conn = self.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM research_documents WHERE status='pending' ORDER BY id LIMIT ?", (int(limit),)
            ).fetchall()
        finally:
            conn.close()
        return [_row_to_dict(r) for r in rows]

    def list_by_user(self, username: str, limit: int = 50) -> list[dict]:
        conn = self.connect()
        try:
            rows = conn.execute(
                "SELECT * FROM research_documents WHERE source='user_upload' AND added_by=? "
                "ORDER BY id DESC LIMIT ?", (username, int(limit)),
            ).fetchall()
        finally:
            conn.close()
        return [_row_to_dict(r) for r in rows]

    def approve(self, research_id: int, *, approved_by: str) -> bool:
        """Publish a pending user upload (its vectors are already indexed)."""
        with self.lock:
            conn = self.connect()
            try:
                updated = conn.execute(
                    "UPDATE research_documents SET status='approved' WHERE id=? AND status='pending'",
                    (int(research_id),),
                ).rowcount
                conn.commit()
            finally:
                conn.close()
            if updated:
                self._bump()
                logger.info("research_approved id=%s by=%s", research_id, approved_by)
            return bool(updated)

    def prune_orphan_vectors(self) -> int:
        """Drop index vectors that no live record owns (e.g. after users.db was restored
        from an older backup). Returns the number removed."""
        with self.lock:
            index = self._load_index()
            if index is None:
                return 0
            conn = self.connect()
            try:
                live = {r[0] for r in conn.execute(
                    "SELECT c.vector_id FROM research_chunks c JOIN research_documents d "
                    "ON d.id = c.research_id WHERE d.status IN ('approved','pending')")}
            finally:
                conn.close()
            orphans = [vid for vid in list(index.docstore._dict) if vid not in live]  # noqa: SLF001
            if not orphans:
                return 0
            if len(orphans) == index.index.ntotal:
                # Nothing live: start a fresh index rather than leave an empty FAISS file.
                for name in ("index.faiss", "index.pkl"):
                    path = os.path.join(self.index_dir, name)
                    if os.path.exists(path):
                        os.remove(path)
                self._index = None
                self._bump()
            else:
                self._delete_vectors(orphans)
                self._save_index()
            logger.warning("research_index_pruned orphan_vectors=%d", len(orphans))
            return len(orphans)

    # -- removal / listing ---------------------------------------------------------
    def remove(self, research_id: int, *, removed_by: str) -> bool:
        with self.lock:
            conn = self.connect()
            try:
                row = conn.execute(
                    "SELECT status FROM research_documents WHERE id=?", (int(research_id),)
                ).fetchone()
                if row is None or row["status"] not in ("approved", "pending"):
                    return False
                vector_ids = [r["vector_id"] for r in conn.execute(
                    "SELECT vector_id FROM research_chunks WHERE research_id=?", (int(research_id),))]
                self._delete_vectors(vector_ids)
                self._save_index()
                conn.execute(
                    """UPDATE research_documents SET status='removed', removed_by=?,
                       removed_at=CURRENT_TIMESTAMP WHERE id=?""",
                    (removed_by, int(research_id)),
                )
                conn.execute("DELETE FROM research_chunks WHERE research_id=?", (int(research_id),))
                conn.commit()
                return True
            finally:
                conn.close()

    def get(self, research_id: int) -> dict | None:
        conn = self.connect()
        try:
            row = conn.execute("SELECT * FROM research_documents WHERE id=?", (int(research_id),)).fetchone()
        finally:
            conn.close()
        return _row_to_dict(row) if row else None

    def list_documents(self, *, query: str = "", page: int = 1, per_page: int = 20,
                       include_removed: bool = False) -> tuple[list[dict], int]:
        page = max(1, int(page or 1))
        per_page = max(1, min(int(per_page or 20), 100))
        where, params = [], []
        if not include_removed:
            where.append("status='approved'")
        query = _clean(query)[:200]
        if query:
            like = "%" + query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            where.append(
                "(title LIKE ? ESCAPE '\\' OR authors LIKE ? ESCAPE '\\' OR journal LIKE ? ESCAPE '\\'"
                " OR pmid LIKE ? ESCAPE '\\' OR doi LIKE ? ESCAPE '\\')"
            )
            params.extend([like] * 5)
        clause = ("WHERE " + " AND ".join(where)) if where else ""
        conn = self.connect()
        try:
            total = conn.execute(f"SELECT COUNT(*) FROM research_documents {clause}", params).fetchone()[0]
            rows = conn.execute(
                f"SELECT * FROM research_documents {clause} ORDER BY id DESC LIMIT ? OFFSET ?",
                params + [per_page, (page - 1) * per_page],
            ).fetchall()
        finally:
            conn.close()
        return [_row_to_dict(r) for r in rows], total

    def counts(self) -> dict:
        conn = self.connect()
        try:
            rows = conn.execute(
                "SELECT source_kind, COUNT(*) AS n FROM research_documents WHERE status='approved' GROUP BY source_kind"
            ).fetchall()
        finally:
            conn.close()
        counts = {kind: 0 for kind in SOURCE_KINDS}
        for row in rows:
            counts[row["source_kind"]] = row["n"]
        counts["total"] = sum(counts[k] for k in SOURCE_KINDS)
        counts["pending"] = self.pending_count()
        return counts

    def _approved_ids(self) -> set[int]:
        conn = self.connect()
        try:
            return {r[0] for r in conn.execute("SELECT id FROM research_documents WHERE status='approved'")}
        finally:
            conn.close()

    # -- retrieval ----------------------------------------------------------------
    def _bm25(self, index):
        if self._bm25_cache is not None and self._bm25_cache[0] == self._version:
            return self._bm25_cache[1]
        from rank_bm25 import BM25Okapi

        entries = []
        for position, doc_id in index.index_to_docstore_id.items():
            document = index.docstore.search(doc_id)
            if isinstance(document, Document):
                entries.append((doc_id, document, tokenize(document.page_content)))
        model = BM25Okapi([tokens or ["_"] for _, _, tokens in entries]) if entries else None
        self._bm25_cache = (self._version, (model, entries))
        return model, entries

    def search_with_scores(self, query: str, *, source_kinds: Iterable[str] | None = None,
                           max_distance: float | None = None) -> list[tuple[Document, float]]:
        """All approved chunks with dense distance (ascending). Used for calibration."""
        with self.lock:
            index = self._load_index()
            if index is None or index.index.ntotal == 0:
                return []
            n = int(index.index.ntotal)
            hits = index.similarity_search_with_score(query, k=min(n, 5000))
        approved = self._approved_ids()
        kinds = set(source_kinds or SOURCE_KINDS)
        results = []
        for document, distance in hits:
            meta = document.metadata or {}
            if meta.get("research_id") not in approved or meta.get("source_kind") not in kinds:
                continue
            results.append((document, float(distance)))
        return results

    def search(self, query: str, *, k: int | None = None, source_kinds: Iterable[str] | None = None,
               max_distance: float | None = None, hybrid: bool = True) -> list[Document]:
        """Hybrid (dense + BM25, reciprocal-rank fusion) search over approved research chunks.

        Dense distance gates relevance; BM25 can only rescue a chunk that has strong
        keyword coverage and is within a small margin of the threshold.
        """
        query = _clean(query)
        if not query:
            return []
        k = k or self.top_k or configured_top_k()
        if max_distance is None:
            max_distance = self.max_distance if self.max_distance is not None else configured_max_distance()
        dense = self.search_with_scores(query, source_kinds=source_kinds)
        if not dense:
            return []
        distance_by_id = {}
        dense_order = []
        documents_by_id = {}
        for document, distance in dense:
            vid = document.metadata.get("vector_id")
            if vid in distance_by_id:
                continue
            distance_by_id[vid] = distance
            documents_by_id[vid] = document
            dense_order.append(vid)

        bm25_scores, coverage, bm25_order = {}, {}, []
        q_tokens = tokenize(query)
        if hybrid and q_tokens:
            from rag_config import get_settings

            settings = get_settings()
            with self.lock:
                model, entries = self._bm25(self._load_index())
            if model is not None:
                scores = model.get_scores(q_tokens)
                ranked = sorted(range(len(entries)), key=lambda i: -scores[i])
                q_set = set(q_tokens)
                for i in ranked[: settings.bm25_top_k]:
                    if scores[i] <= 0:
                        break
                    vid = entries[i][1].metadata.get("vector_id")
                    if vid not in distance_by_id:
                        continue
                    bm25_scores[vid] = float(scores[i])
                    coverage[vid] = len(q_set & set(entries[i][2])) / len(q_set)
                    bm25_order.append(vid)
            min_cov, min_score, margin = settings.bm25_min_coverage, settings.bm25_min_score, settings.bm25_rescue_margin
            rrf_k = settings.rrf_k
        else:
            min_cov, min_score, margin, rrf_k = 1.0, math.inf, 0.0, 60

        fused: dict[str, float] = {}
        for ranking in (dense_order, bm25_order):
            for rank, vid in enumerate(ranking):
                fused[vid] = fused.get(vid, 0.0) + 1.0 / (rrf_k + rank + 1)

        def keep(vid):
            distance = distance_by_id[vid]
            if distance <= max_distance:
                return True
            return (vid in bm25_scores and bm25_scores[vid] >= min_score
                    and coverage.get(vid, 0) >= min_cov and distance <= max_distance + margin)

        ordered = sorted((vid for vid in fused if keep(vid)),
                         key=lambda vid: (-fused[vid], distance_by_id[vid]))
        results, per_doc, seen_text = [], {}, set()
        for vid in ordered:
            document = documents_by_id[vid]
            meta = document.metadata
            fingerprint = hashlib.sha1(_clean(document.page_content).lower().encode("utf-8")).hexdigest()
            if fingerprint in seen_text or per_doc.get(meta["research_id"], 0) >= MAX_CHUNKS_PER_DOCUMENT:
                continue
            seen_text.add(fingerprint)
            per_doc[meta["research_id"]] = per_doc.get(meta["research_id"], 0) + 1
            copy = Document(page_content=document.page_content, metadata=dict(meta))
            copy.metadata.update({
                "dense_distance": round(distance_by_id[vid], 4),
                "bm25_score": round(bm25_scores[vid], 4) if vid in bm25_scores else None,
                "rrf_score": round(fused[vid], 6),
                "retrieval_method": "hybrid" if vid in bm25_scores else "dense",
            })
            results.append(copy)
            if len(results) >= k:
                break
        return results


def validate_upload_metadata(form: dict, uploader: str = "admin") -> dict:
    """Validate uploader-entered metadata for an uploaded research document."""
    title = _clean(form.get("title"))
    if not title:
        raise ResearchError("Title is required.")
    if len(title) > 500:
        raise ResearchError("Title is too long (500 characters max).")
    if str(form.get("license_confirmed") or "").lower() not in {"1", "on", "true", "yes"}:
        raise ResearchError("Confirm that the document is open access or that the hospital may use it.")
    kind = _clean(form.get("source_kind") or "literature").lower()
    if kind not in SOURCE_KINDS:
        raise ResearchError("Choose literature or guideline.")
    authors = [a for a in (_clean(p) for p in re.split(r"[;\n]|,(?=\s*[A-Z][a-z])", form.get("authors") or "")) if a]
    if len(authors) > 100:
        raise ResearchError("Too many authors listed.")
    year_raw = _clean(form.get("year"))
    year = None
    if year_raw:
        if not re.fullmatch(r"\d{4}", year_raw) or not 1900 <= int(year_raw) <= datetime.now().year + 1:
            raise ResearchError("Year must be a four-digit year.")
        year = int(year_raw)
    doi = normalise_doi(form.get("doi") or "")
    if doi and not DOI_PATTERN.match(doi):
        raise ResearchError("DOI must look like 10.xxxx/....")
    url = _clean(form.get("url"))
    if url:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc or len(url) > 1000:
            raise ResearchError("URL must start with http:// or https://.")
    elif doi:
        url = DOI_URL.format(doi=doi)
    licence = _clean(form.get("license_note"))[:300] or (
        "Uploader confirmed open access / permitted use." if uploader == "user"
        else "Admin confirmed open access / permitted use.")
    return {
        "title": title,
        "authors": authors,
        "journal": _clean(form.get("journal"))[:300],
        "journal_abbrev": "",
        "publication_date": str(year) if year else "",
        "publication_year": year,
        "publication_types": ["Guideline"] if kind == "guideline" else [],
        "doi": doi,
        "url": url,
        "license_note": licence,
        "peer_reviewed": str(form.get("peer_reviewed") or "").lower() in {"1", "on", "true", "yes"},
        "source_kind": kind,
    }


# ---------------------------------------------------------------------------
# Default store registry (set by research_routes.init_research)
# ---------------------------------------------------------------------------

_DEFAULT: dict[str, Any] = {"store": None, "client": None}


def configure(store: ResearchStore, client: PubMedClient | None = None) -> None:
    _DEFAULT["store"] = store
    _DEFAULT["client"] = client


def get_store() -> ResearchStore:
    store = _DEFAULT["store"]
    if store is None:
        raise ResearchError("The research library is not configured.")
    return store


# ---------------------------------------------------------------------------
# LLM helpers and citation validation
# ---------------------------------------------------------------------------

def call_llm(llm, prompt: str, purpose: str) -> str:
    """Works with llm_provider.LLMSession, LangChain chat models and simple fakes."""
    invoke = llm.invoke
    try:
        accepts_purpose = "purpose" in inspect.signature(invoke).parameters
    except (TypeError, ValueError):
        accepts_purpose = False
    result = invoke(prompt, purpose=purpose) if accepts_purpose else invoke(prompt)
    content = getattr(result, "content", result)
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    return str(content or "").strip()


def _norm_label(label: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"^\s*source:\s*", "", label or "", flags=re.I)).strip().casefold()


_LABEL_ID_SUFFIX = re.compile(r"[\s,;]*\((?:pmid|doi|id|research)\b[^)]*\)\s*$", re.I)


def _short_label(label: str) -> str:
    """Label without its trailing "(PMID ...)" / "(DOI ...)" part, normalised.

    Models often cite "Neal et al., N Engl J Med 2021" for the stored label
    "Neal et al., N Engl J Med 2021 (PMID 34459569)"."""
    return _norm_label(_LABEL_ID_SUFFIX.sub("", label or "")).rstrip(" .,;")


def validate_citations(answer: str, documents: list[Document]) -> dict:
    """Keep only citation labels / PMIDs / DOIs present in the retrieved set.

    Returns dict(answer, cited_documents, removed_labels, removed_identifiers, uncited_sentences).
    """
    from answer_validation import normalise_citation_brackets

    answer = normalise_citation_brackets(answer)
    known = {}
    for document in documents:
        label = document.metadata.get("citation")
        if label:
            known.setdefault(_norm_label(label), (label, document))
    # Short-form index: only labels whose short form is unique among the retrieved
    # documents may be matched this way, so an ambiguous citation is still removed.
    short_counts, short_known = {}, {}
    for full_norm, (label, document) in known.items():
        short = _short_label(label)
        short_counts[short] = short_counts.get(short, 0) + 1
        short_known[short] = (label, document)
    short_known = {k: v for k, v in short_known.items() if short_counts[k] == 1}
    known_pmids = {str(d.metadata.get("pmid")) for d in documents if d.metadata.get("pmid")}
    known_dois = {str(d.metadata.get("doi")).lower() for d in documents if d.metadata.get("doi")}
    removed_labels, removed_ids, cited_order = [], [], []

    def replace_label(match):
        kept = []
        for part in re.split(r"\s*;\s*", match.group(1)):
            part = part.strip()
            if not part:
                continue
            hit = known.get(_norm_label(part)) or short_known.get(_short_label(part))
            if hit:
                kept.append(hit[0])
                if hit[0] not in cited_order:
                    cited_order.append(hit[0])
            else:
                removed_labels.append(part)
        return f"[Source: {'; '.join(kept)}]" if kept else ""

    text = SOURCE_LABEL.sub(replace_label, answer or "")

    # Mask valid labels so identifiers inside them are not inspected.
    placeholders = {}

    def mask(match):
        key = f"\u0000{len(placeholders)}\u0000"
        placeholders[key] = match.group(0)
        return key

    masked = SOURCE_LABEL.sub(mask, text)

    def strip_pmid(match):
        if match.group(1) in known_pmids:
            return match.group(0)
        removed_ids.append(f"PMID {match.group(1)}")
        return "[unverified reference removed]"

    def strip_doi(match):
        doi = match.group(1).rstrip(".").lower()
        if doi in known_dois:
            return match.group(0)
        removed_ids.append(f"DOI {match.group(1)}")
        return "[unverified reference removed]"

    masked = _PMID_MENTION.sub(strip_pmid, masked)
    masked = _DOI_MENTION.sub(strip_doi, masked)
    for key, value in placeholders.items():
        masked = masked.replace(key, value)
    text = re.sub(r"[ \t]+([.,;:])", r"\1", masked)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()

    uncited = 0
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.endswith(":") or len(stripped) < 40:
            continue
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", stripped):
            if len(sentence) >= 40 and not SOURCE_LABEL.search(sentence):
                uncited += 1
    by_label = {label: doc for label, doc in known.values()}
    return {
        "answer": text,
        "cited_documents": [by_label[label] for label in cited_order],
        "removed_labels": removed_labels,
        "removed_identifiers": removed_ids,
        "uncited_sentences": uncited,
    }


def describe_document(document: Document) -> str:
    meta = document.metadata
    kind = "clinical guideline" if meta.get("source_kind") == "guideline" else (
        "peer-reviewed journal article" if meta.get("peer_reviewed") else "not marked peer-reviewed")
    origin = "PubMed abstract" if meta.get("source") == "pubmed" else "admin-uploaded document"
    return f"{kind}; {origin}"


def format_context(documents: list[Document]) -> str:
    blocks = []
    for document in documents:
        meta = document.metadata
        blocks.append(
            f"[Source: {meta['citation']}]\n"
            f"Title: {meta.get('title', '')}\n"
            f"Published: {meta.get('publication_date') or 'date not stated'} | "
            f"Journal: {meta.get('journal') or 'not stated'} | Type: {describe_document(document)}\n"
            f"Passage: {document.page_content}"
        )
    return "\n\n".join(blocks)


RESEARCH_PROMPT = """You are a medical research assistant for Sunrise Hospital. Summarise what the retrieved research passages below say about the question.

Rules:
1. Use ONLY the passages below. Do not use outside knowledge. Never mention a study, author, journal, PMID or DOI that is not in the passages.
2. After every factual sentence, cite the supporting passage(s) with the exact label in the form [Source: <label>]. Copy labels exactly as written; separate several labels with "; ".
3. Mention the publication year when you describe a finding (for example "A 2023 randomised trial found ...").
4. Describe the study type only when the passage states it (trial, cohort, meta-analysis, guideline ...). Do not overstate the strength of the evidence.
5. If the sources disagree or report different results, say so explicitly in a short "Where sources disagree" part. If they do not disagree, do not invent disagreement.
6. If the passages answer only part of the question, say plainly which part is not covered. If they do not address the question at all, reply with exactly: INSUFFICIENT_EVIDENCE
7. Do not give diagnoses, prescriptions or doses for an individual person.
8. Be concise: at most about 250 words, short paragraphs or bullet points, no title.

Question: {question}

Retrieved passages:
{context}

Answer:"""


def _source_summary(documents: list[Document]) -> list[dict]:
    seen, sources = set(), []
    for document in documents:
        meta = document.metadata
        if meta.get("research_id") in seen:
            continue
        seen.add(meta.get("research_id"))
        sources.append({
            "research_id": meta.get("research_id"), "citation": meta.get("citation"),
            "title": meta.get("title"), "authors": meta.get("authors"), "journal": meta.get("journal"),
            "publication_date": meta.get("publication_date"), "pmid": meta.get("pmid"),
            "doi": meta.get("doi"), "url": meta.get("url"), "source": meta.get("source"),
            "source_kind": meta.get("source_kind"), "peer_reviewed": meta.get("peer_reviewed"),
        })
    return sources


def answer_research_question(question: str, *, llm=None, embeddings=None, k: int | None = None,
                             store: ResearchStore | None = None, llm_factory: Callable | None = None) -> dict:
    """Answer from the research library only.

    Returns dict(answer, documents, label, warnings, evidence, disclaimer, insufficient).
    ``documents`` are the documents the answer actually cites. The LLM is not called
    when nothing relevant is retrieved. ``embeddings`` is accepted for interface
    symmetry; the store already holds the app's embeddings object.
    """
    store = store or get_store()
    question = _clean(question)
    if not question:
        raise ResearchError("Enter a research question.")
    if len(question) > MAX_QUESTION_CHARS:
        raise ResearchError(f"Questions are limited to {MAX_QUESTION_CHARS} characters.")
    retrieved = store.search(question, k=k)
    max_distance = store.max_distance if store.max_distance is not None else configured_max_distance()
    evidence = {
        "basis": "research_literature", "retrieved": len(retrieved), "cited": 0,
        "best_distance": min((d.metadata["dense_distance"] for d in retrieved), default=None),
        "max_distance": max_distance, "llm_called": False,
    }
    result = {
        "label": RESEARCH_LABEL, "disclaimer": NOT_SYSTEMATIC_NOTE, "warnings": [],
        "evidence": evidence, "documents": [], "retrieved_documents": retrieved,
        "insufficient": True, "answer": INSUFFICIENT_MESSAGE,
    }
    if not retrieved:
        result["warnings"].append("No sufficiently relevant literature was found in the research library.")
        return result
    if llm is None:
        if llm_factory is None:
            raise ResearchError("AI answers are unavailable: no language model is configured.")
        llm = llm_factory()
    raw = call_llm(llm, RESEARCH_PROMPT.format(question=question, context=format_context(retrieved)),
                   "research_answer")
    evidence["llm_called"] = True
    if not raw or raw.strip().upper().startswith(INSUFFICIENT_TOKEN):
        result["warnings"].append("The retrieved passages do not address this question.")
        return result
    checked = validate_citations(raw, retrieved)
    warnings = result["warnings"]
    if checked["removed_labels"] or checked["removed_identifiers"]:
        warnings.append(
            "Removed references that were not in the retrieved literature: "
            + ", ".join(checked["removed_labels"] + checked["removed_identifiers"])
        )
    if not checked["cited_documents"]:
        warnings.append("The generated answer contained no verifiable citations, so it was withheld.")
        return result
    if checked["uncited_sentences"]:
        warnings.append(f"{checked['uncited_sentences']} sentence(s) carry no citation; treat them with caution.")
    evidence["cited"] = len({d.metadata["research_id"] for d in checked["cited_documents"]})
    result.update({
        "answer": checked["answer"].replace(INSUFFICIENT_TOKEN, "").strip(),
        "documents": checked["cited_documents"],
        "insufficient": False,
        "sources": _source_summary(checked["cited_documents"]),
    })
    return result


# ---------------------------------------------------------------------------
# rag_engine route handler
# ---------------------------------------------------------------------------

def route_handler_research(request=None, *, question=None, llm=None, embeddings=None, **kw):
    """Handler for rag_engine.ROUTE_HANDLERS[RESEARCH_LITERATURE].

    Accepts a rag_engine.RouteRequest (``handler(request)``) or keyword arguments
    (``question=..., llm=...``). Returns (answer_text, documents, label).
    """
    details = None
    if request is not None and hasattr(request, "question"):
        question, llm, details = request.question, request.llm, request.details
    elif isinstance(request, str):
        question = request
    try:
        result = answer_research_question(question, llm=llm, embeddings=embeddings, k=kw.get("k"))
    except ResearchError as exc:
        if details is not None:
            details["response_type"] = "info"
        return str(exc), [], ""
    if details is not None:
        details["research"] = {"warnings": result["warnings"], "evidence": result["evidence"]}
        if result["insufficient"]:
            details["response_type"] = "info"
    answer = result["answer"]
    if not result["insufficient"]:
        answer = f"{answer}\n\n_{NOT_SYSTEMATIC_NOTE}_"
    return answer, result["documents"], RESEARCH_LABEL if not result["insufficient"] else ""


# ---------------------------------------------------------------------------
# Threshold calibration helper
# ---------------------------------------------------------------------------

def calibrate_threshold(store: ResearchStore, relevant: list[str], off_topic: list[str]) -> dict:
    """Best-match dense distance for labelled queries; pick a threshold in the gap.

    The 2026-12-07 numbers behind DEFAULT_MAX_DISTANCE are in the module docstring.
    """
    def best(query):
        hits = store.search_with_scores(query)
        return round(hits[0][1], 4) if hits else None

    rel = {q: best(q) for q in relevant}
    off = {q: best(q) for q in off_topic}
    rel_values = [v for v in rel.values() if v is not None]
    off_values = [v for v in off.values() if v is not None]
    suggestion = None
    if rel_values and off_values and max(rel_values) < min(off_values):
        suggestion = round((max(rel_values) + min(off_values)) / 2, 3)
    return {"relevant": rel, "off_topic": off, "max_relevant": max(rel_values, default=None),
            "min_off_topic": min(off_values, default=None), "suggested": suggestion}
