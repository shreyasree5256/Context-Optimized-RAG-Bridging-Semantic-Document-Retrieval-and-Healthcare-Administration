"""RAG evaluation service: dataset validation, retrieval + answer evaluation, metrics, persistence.

Used by the admin dashboard (evaluation_routes.py) and the CLI
(evaluation/run_rag_evaluation.py) so both produce identical result files.

Nothing here is hardcoded: every number in a results file comes from running the
application's own retrieval code (``retrieval.scoped_hybrid_search``, the function
``upload_rag.UserScopedRetriever`` calls for hospital scope) and, for a full run, the
application's own answer pipeline (``rag_engine.answer_with_rag``).

Metric definitions (k = RAG_TOP_K, default 5; all page-level)
--------------------------------------------------------------
A retrieved chunk is *relevant* when its (document, page) is one of the question's
``expected_sources`` or ``alternative_sources`` (other pages stating the same fact).

* Hit rate@k     share of questions with >= 1 relevant chunk in the top k.
* Precision@k    relevant chunks in the top k / k (several chunks of one gold page
                 each count; fewer than k results still divide by k).
* Recall@k       distinct ``expected_sources`` pages found in the top k / number of
                 expected pages (alternative pages are not required).
* MRR            mean of 1 / rank of the first relevant chunk (0 when none).
* Full coverage  share of questions whose expected pages are *all* in the top k.

Answer metrics (full run only)
------------------------------
* Answer correct    every key fact is present in the answer (each fact is a list of
                    accepted alternatives; case-, whitespace-, dash- and quote-insensitive,
                    must start at a word boundary). Keyword matching, not semantic.
* Citation correct  the answer cites >= 1 relevant page AND answer_validation removed no
                    citation (a removed citation is one that named a passage that was not
                    retrieved for this answer, so the surviving citations are all retrieved).
* Faithful          applicable only when an answer was produced (no error, not a
                    decline); faithful = >= 1 cited retrieved document AND
                    answer_validation reported zero unsupported claims.
* Response time     wall-clock time of answer_with_rag. Retrieval time inside the answer
                    pipeline is measured as the time spent holding the index lock;
                    generation time = response time - that retrieval time (routing,
                    condensation, answer LLM call and validation).
Rates are reported over all questions (errors count as failures) and over the
completed questions (errors excluded); each field name says which.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import platform
import re
import statistics
import threading
import time
import unicodedata
import uuid
from collections import Counter, OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parent
PROJECT_TITLE = ("Context-Optimized RAG: Bridging Semantic Document Retrieval and "
                 "Healthcare Administration")
HOSPITAL_NAME = "Sunrise Multispecialty Hospital"
DEFAULT_DATASET = ROOT / "evaluation" / "datasets" / "rag_eval_dataset.json"
DEFAULT_RESULTS_DIR = ROOT / "evaluation" / "results"
DEFAULT_DOCUMENTS_DIR = ROOT / "data" / "documents"
LATEST_FILENAME = "rag_evaluation_latest.json"
REPORT_FILENAME = "rag_evaluation_report.pdf"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EVAL_USERNAME = "__evaluation__"
SCHEMA_VERSION = 1
MIN_QUESTIONS = 20
SNIPPET_CHARS = 320
MAX_ANSWER_CHARS = 4000

CATEGORIES = OrderedDict([
    ("hospital_information", "Hospital information"),
    ("department_details", "Department details"),
    ("hospital_policies", "Hospital policies"),
    ("contact_numbers", "Contact numbers"),
    ("fees_billing", "Fees & billing"),
    ("appointment_information", "Appointment information"),
    ("numerical_date", "Numerical / date"),
    ("multi_passage", "Multi-passage"),
])
MODES = ("dense", "hybrid")
RUN_TYPES = ("retrieval", "full")
DECLINE_SENTINELS = {"CONTACT_SUPPORT", "PATIENT_HISTORY_UNAVAILABLE", "INVALID_QUESTION"}
_REMOVED_CITATIONS = re.compile(r"Removed (\d+) citation")


class EvaluationError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def ratio(numerator: float, denominator: float) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return round(statistics.fmean(values), 4) if values else None


def percentile(values: Iterable[float], pct: float) -> float | None:
    """Nearest-rank percentile (pct in 0..100)."""
    values = sorted(values)
    if not values:
        return None
    rank = max(1, math.ceil(pct / 100 * len(values)))
    return round(values[rank - 1], 4)


def _scrub(text: str, secrets: Iterable[str]) -> str:
    for secret in secrets:
        if secret and len(secret) >= 6:
            text = text.replace(secret, "***")
    return text


def configured_secrets() -> list[str]:
    return [v for v in (os.getenv("GEMINI_API_KEY"), os.getenv("GROQ_API_KEY")) if v]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def dataset_sha256(path: str | os.PathLike) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _source_errors(where: str, source: Any) -> list[str]:
    if not isinstance(source, dict):
        return [f"{where}: must be an object"]
    errors = []
    if not isinstance(source.get("document"), str) or not source["document"].strip():
        errors.append(f"{where}: document missing")
    page = source.get("page")
    if not isinstance(page, int) or isinstance(page, bool) or page < 1:
        errors.append(f"{where}: page must be an integer >= 1")
    if not isinstance(source.get("passage"), str) or not source["passage"].strip():
        errors.append(f"{where}: passage missing")
    return errors


def validate_dataset(data: Any) -> list[str]:
    """Return a list of schema problems (empty when valid)."""
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        return ["dataset must be an object with a 'questions' list"]
    questions = data["questions"]
    errors = []
    if len(questions) < MIN_QUESTIONS:
        errors.append(f"dataset needs at least {MIN_QUESTIONS} questions (has {len(questions)})")
    seen = set()
    for index, item in enumerate(questions):
        if not isinstance(item, dict):
            errors.append(f"question #{index}: must be an object")
            continue
        qid = item.get("id")
        where = f"question {qid or '#' + str(index)}"
        if not isinstance(qid, str) or not qid.strip():
            errors.append(f"{where}: id missing")
        elif qid in seen:
            errors.append(f"{where}: duplicate id")
        seen.add(qid)
        if item.get("category") not in CATEGORIES:
            errors.append(f"{where}: unknown category {item.get('category')!r}")
        for key in ("question", "expected_answer", "expected_passage"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                errors.append(f"{where}: {key} missing")
        facts = item.get("key_facts")
        if (not isinstance(facts, list) or not facts or not all(
                isinstance(f, list) and f and all(isinstance(a, str) and a.strip() for a in f)
                for f in facts)):
            errors.append(f"{where}: key_facts must be a non-empty list of non-empty string lists")
        sources = item.get("expected_sources")
        if not isinstance(sources, list) or not sources:
            errors.append(f"{where}: expected_sources missing")
            sources = []
        for n, source in enumerate(sources):
            errors.extend(_source_errors(f"{where} expected_sources[{n}]", source))
        alternatives = item.get("alternative_sources", [])
        if not isinstance(alternatives, list):
            errors.append(f"{where}: alternative_sources must be a list")
            alternatives = []
        for n, source in enumerate(alternatives):
            errors.extend(_source_errors(f"{where} alternative_sources[{n}]", source))
        if not isinstance(item.get("multi_passage"), bool):
            errors.append(f"{where}: multi_passage must be true/false")
        elif sources and item["multi_passage"] != (len(sources) > 1):
            errors.append(f"{where}: multi_passage must be true exactly when >1 expected source")
        if sources and isinstance(sources[0], dict) and item.get("expected_passage") != sources[0].get("passage"):
            errors.append(f"{where}: expected_passage must equal expected_sources[0].passage")
    present = {item.get("category") for item in questions if isinstance(item, dict)}
    missing = [c for c in CATEGORIES if c not in present]
    if missing:
        errors.append("categories without questions: " + ", ".join(missing))
    return errors


def load_dataset(path: str | os.PathLike = DEFAULT_DATASET) -> dict:
    path = Path(path)
    if not path.exists():
        raise EvaluationError(f"Evaluation dataset not found: {path.name}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvaluationError(f"Evaluation dataset is not valid JSON: {exc}") from exc
    errors = validate_dataset(data)
    if errors:
        raise EvaluationError("Invalid evaluation dataset: " + "; ".join(errors[:10]))
    return data


_PAGE_CACHE: dict[tuple, dict] = {}


def read_page_texts(documents_dir: str | os.PathLike, documents: Iterable[str]) -> dict:
    """{(document, page): whitespace-normalised pypdf text} for the given PDFs."""
    from pypdf import PdfReader

    texts = {}
    for name in sorted(set(documents)):
        path = Path(documents_dir) / name
        if not path.exists():
            continue
        key = (str(path.resolve()), path.stat().st_mtime_ns)
        if key not in _PAGE_CACHE:
            reader = PdfReader(str(path))
            _PAGE_CACHE[key] = {
                number: normalize_whitespace(page.extract_text() or "")
                for number, page in enumerate(reader.pages, start=1)
            }
        for number, text in _PAGE_CACHE[key].items():
            texts[(name, number)] = text
    return texts


def verify_passages(data: dict, documents_dir: str | os.PathLike = DEFAULT_DOCUMENTS_DIR) -> dict:
    """Check every expected / alternative passage is a (whitespace-normalised) substring
    of its page's pypdf text."""
    sources = [
        (item["id"], source)
        for item in data["questions"]
        for source in list(item["expected_sources"]) + list(item.get("alternative_sources", []))
    ]
    pages = read_page_texts(documents_dir, (source["document"] for _, source in sources))
    failures = []
    for qid, source in sources:
        key = (source["document"], source["page"])
        if key not in pages:
            failures.append({"id": qid, "document": key[0], "page": key[1], "reason": "page not found"})
        elif normalize_whitespace(source["passage"]) not in pages[key]:
            failures.append({"id": qid, "document": key[0], "page": key[1], "reason": "passage not on page"})
    return {"checked": len(sources), "verified": len(sources) - len(failures), "failures": failures,
            "method": "pypdf extract_text per page; whitespace collapsed; exact substring"}


def dataset_overview(data: dict) -> dict:
    questions = data["questions"]
    counts = Counter(item["category"] for item in questions)
    return {
        "questions": len(questions),
        "per_category": {c: counts.get(c, 0) for c in CATEGORIES},
        "multi_passage": sum(1 for item in questions if item["multi_passage"]),
        "documents": sorted({s["document"] for item in questions for s in item["expected_sources"]}),
        "corpus_gaps": list(data.get("corpus_gaps", [])),
    }


# ---------------------------------------------------------------------------
# Answer matching
# ---------------------------------------------------------------------------

_CHAR_MAP = {ord(c): "-" for c in "‐‑‒–—―−"}
_CHAR_MAP.update({ord(c): "'" for c in "‘’‚′"})
_CHAR_MAP.update({ord(c): '"' for c in "“”„″"})
_CHAR_MAP.update({ord(c): " " for c in "*`_# "})


def normalize_answer_text(text: str) -> str:
    """Lower-case, NFKC, ASCII dashes/quotes, markdown removed, periods not followed by a
    digit removed ("a.m." -> "am", "4.5" kept), whitespace collapsed."""
    text = unicodedata.normalize("NFKC", text or "").translate(_CHAR_MAP).lower()
    text = re.sub(r"\.(?!\d)", "", text)
    return normalize_whitespace(text)


def fact_present(normalized_answer: str, alternatives: Iterable[str]) -> bool:
    for alternative in alternatives:
        needle = normalize_answer_text(alternative)
        if needle and re.search(r"(?<![a-z0-9])" + re.escape(needle), normalized_answer):
            return True
    return False


def check_key_facts(answer: str, key_facts: list[list[str]]) -> tuple[bool, list[str], list[str]]:
    normalized = normalize_answer_text(answer)
    found, missing = [], []
    for fact in key_facts:
        (found if fact_present(normalized, fact) else missing).append(fact[0])
    return not missing and bool(key_facts), found, missing


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def page_key(document) -> tuple[str | None, int | None]:
    meta = document.metadata or {}
    return meta.get("source_name"), meta.get("page_number")


def source_sets(item: dict) -> tuple[set, set]:
    required = {(s["document"], s["page"]) for s in item["expected_sources"]}
    relevant = required | {(s["document"], s["page"]) for s in item.get("alternative_sources", [])}
    return required, relevant


def score_ranking(keys: list[tuple], required: set, relevant: set, k: int) -> dict:
    top = list(keys)[:k]
    flags = [key in relevant for key in top]
    first = next((i + 1 for i, flag in enumerate(flags) if flag), None)
    found_required = {key for key in top if key in required}
    return {
        "hit": bool(first),
        "hit_at_1": bool(flags and flags[0]),
        "first_relevant_rank": first,
        "reciprocal_rank": round(1 / first, 4) if first else 0.0,
        "precision": round(sum(flags) / k, 4) if k else 0.0,
        "recall": round(len(found_required) / len(required), 4) if required else 0.0,
        "full_coverage": found_required == required,
        "relevant_in_top_k": sum(flags),
    }


def retrieve_hospital(store, question: str, *, k: int, hybrid: bool, index_lock, settings=None) -> list:
    """The application's hospital-scope retrieval with the hybrid flag set explicitly.

    Same call as ``UserScopedRetriever(scope="hospital")`` makes, but the settings object
    is passed in instead of flipping the process-wide RAG_HYBRID variable, so an
    evaluation inside the running app never changes live chat behaviour."""
    import rag_config
    import retrieval

    base = settings or rag_config.get_settings()
    mode_settings = dataclasses.replace(base, hybrid=bool(hybrid))
    with index_lock:
        found = retrieval.scoped_hybrid_search(
            store, question, retrieval.hospital_predicate, ("hospital",),
            k=k, max_distance=mode_settings.max_distance, settings=mode_settings,
        )
    documents = retrieval.merge_scoped_results(found)
    for document in documents:
        document.metadata.update(retrieval.normalize_metadata(document.metadata))
    return documents


def _float_or_none(value):
    try:
        return round(float(value), 4) if value is not None else None
    except (TypeError, ValueError):
        return None


def describe_document(document, rank: int, relevant: set) -> dict:
    meta = document.metadata or {}
    key = page_key(document)
    return {
        "rank": rank,
        "citation": meta.get("citation"),
        "document": key[0],
        "page": key[1],
        "relevant": key in relevant,
        "dense_distance": _float_or_none(meta.get("dense_distance")),
        "bm25_score": _float_or_none(meta.get("bm25_score")),
        "rrf_score": _float_or_none(meta.get("rrf_score")),
        "retrieval_method": meta.get("retrieval_method"),
        "snippet": normalize_whitespace(document.page_content)[:SNIPPET_CHARS],
    }


def _category_breakdown(rows: list[dict], fields: dict[str, Callable[[dict], Any]]) -> dict:
    out = {}
    for category in CATEGORIES:
        subset = [r for r in rows if r["category"] == category]
        entry = {"questions": len(subset)}
        for name, getter in fields.items():
            values = [getter(r) for r in subset]
            values = [v for v in values if v is not None]
            entry[name] = ratio(sum(1 for v in values if v), len(values)) if values else None
        out[category] = entry
    return out


def summarize_retrieval(rows: list[dict], k: int) -> dict:
    n = len(rows)
    latencies = [r["latency_ms"] for r in rows]
    hits = sum(1 for r in rows if r["hit"])
    multi = [r for r in rows if r["multi_passage"]]
    return {
        "questions": n,
        "k": k,
        "correct_retrievals": hits,
        "incorrect_retrievals": n - hits,
        "hit_rate": ratio(hits, n),
        "hit_rate_at_1": ratio(sum(1 for r in rows if r["hit_at_1"]), n),
        "precision": mean(r["precision"] for r in rows),
        "recall": mean(r["recall"] for r in rows),
        "mrr": mean(r["reciprocal_rank"] for r in rows),
        "full_coverage": ratio(sum(1 for r in rows if r["full_coverage"]), n),
        "multi_passage_full_coverage": ratio(sum(1 for r in multi if r["full_coverage"]), len(multi)),
        "empty_results": sum(1 for r in rows if not r["retrieved"]),
        "latency_ms_mean": mean(latencies),
        "latency_ms_median": round(statistics.median(latencies), 3) if latencies else None,
        "latency_ms_p95": percentile(latencies, 95),
    }


def evaluate_retrieval(store, items: list[dict], *, hybrid: bool, k: int, index_lock,
                       retrieve_fn: Callable | None = None,
                       progress: Callable | None = None) -> dict:
    retrieve_fn = retrieve_fn or retrieve_hospital
    mode = "hybrid" if hybrid else "dense"
    rows = []
    for index, item in enumerate(items):
        required, relevant = source_sets(item)
        started = time.perf_counter()
        error = None
        try:
            documents = list(retrieve_fn(store, item["question"], k=k, hybrid=hybrid, index_lock=index_lock))
        except Exception as exc:  # recorded per question, never hidden
            documents, error = [], f"{type(exc).__name__}: {str(exc)[:200]}"
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        documents = documents[:k]
        row = {"id": item["id"], "category": item["category"], "multi_passage": item["multi_passage"],
               "latency_ms": latency_ms, "error": error,
               "retrieved": [describe_document(d, rank, relevant) for rank, d in enumerate(documents, 1)]}
        row.update(score_ranking([page_key(d) for d in documents], required, relevant, k))
        rows.append(row)
        if progress:
            progress(f"retrieval ({mode})", index + 1, len(items))
    return {
        "mode": mode,
        "summary": summarize_retrieval(rows, k),
        "per_category": _category_breakdown(rows, {"hit_rate": lambda r: r["hit"],
                                                   "full_coverage": lambda r: r["full_coverage"]}),
        "rows": rows,
    }


def retriever_equivalence_check(store, items: list[dict], *, k: int, index_lock, hybrid: bool,
                                sample: int = 5) -> dict:
    """Compare retrieve_hospital with upload_rag.UserScopedRetriever (which reads the
    current environment) on the first few questions, for the app's configured mode."""
    from upload_rag import UserScopedRetriever

    checked = identical = 0
    for item in items[:sample]:
        ours = [d.metadata.get("citation") for d in
                retrieve_hospital(store, item["question"], k=k, hybrid=hybrid, index_lock=index_lock)]
        theirs = [d.metadata.get("citation") for d in UserScopedRetriever(
            vectorstore=store, username=EVAL_USERNAME, active_upload_ids=[], index_lock=index_lock,
            k=k, scope="hospital").invoke(item["question"])]
        checked += 1
        identical += int(ours == theirs)
    return {"checked": checked, "identical": identical,
            "note": "citation lists from retrieve_hospital vs UserScopedRetriever (app mode)"}


# ---------------------------------------------------------------------------
# Answers
# ---------------------------------------------------------------------------

class TimingLock:
    """Wraps the index lock and records how long retrieval held it."""

    def __init__(self, lock):
        self._lock = lock
        self._local = threading.local()
        self.held_seconds = 0.0

    def __enter__(self):
        self._lock.acquire()
        depth = getattr(self._local, "depth", 0)
        if depth == 0:
            self._local.started = time.perf_counter()
        self._local.depth = depth + 1
        return self

    def __exit__(self, *exc):
        self._local.depth -= 1
        if self._local.depth == 0:
            self.held_seconds += time.perf_counter() - self._local.started
        self._lock.release()
        return False

    def acquire(self, *args, **kwargs):
        return self._lock.acquire(*args, **kwargs)

    def release(self):
        return self._lock.release()


def default_answer_fn(question: str, *, store, index_lock):
    """One question through the app's answer pipeline (real LLM calls)."""
    import rag_engine

    details: dict = {}
    answer, documents, label = rag_engine.answer_with_rag(
        question=question, username=EVAL_USERNAME, vectorstore=store, active_upload_ids=[],
        patient_history=rag_engine.NO_PATIENT_HISTORY,
        conversation_history="No prior conversation.", index_lock=index_lock,
        gemini_api_key=os.getenv("GEMINI_API_KEY"), groq_api_key=os.getenv("GROQ_API_KEY"),
        model_name=os.getenv("GEMINI_MODEL"), role="patient", details=details,
    )
    return answer, documents, label, details


def _is_decline(answer: str, cited: list, label: str) -> bool:
    text = (answer or "").strip()
    if not text or text in DECLINE_SENTINELS:
        return True
    return label == "Hospital information unavailable" and not cited


def score_answer(item: dict, answer: str, documents: list, label: str, details: dict) -> dict:
    """Score one answer (no I/O; used by tests on synthetic inputs)."""
    _, relevant = source_sets(item)
    evidence = details.get("evidence") or {}
    warnings = list(evidence.get("warnings") or [])
    removed = sum(int(m.group(1)) for w in warnings for m in [_REMOVED_CITATIONS.search(str(w))] if m)
    unsupported = list(evidence.get("unsupported_claims") or [])
    cited_keys = []
    for document in documents or []:
        key = page_key(document)
        if key not in cited_keys:
            cited_keys.append(key)
    cited_relevant = [key for key in cited_keys if key in relevant]
    declined = _is_decline(answer, cited_keys, label)
    correct, found, missing = check_key_facts(answer or "", item["key_facts"])
    faithful = None if declined else bool(cited_keys) and not unsupported
    return {
        "status": "declined" if declined else "answered",
        "answer": (answer or "")[:MAX_ANSWER_CHARS],
        "label": label,
        "route": details.get("route"),
        "route_source": details.get("route_source"),
        "context_mode": details.get("context_mode"),
        "providers": list(details.get("providers") or []),
        "llm_calls": details.get("llm_calls"),
        "evidence_strength": evidence.get("strength"),
        "unsupported_claims": [str(u) for u in unsupported],
        "removed_citations": removed,
        "warnings": [str(w) for w in warnings],
        "cited": [f"{doc}, p. {page}" if page is not None else str(doc) for doc, page in cited_keys],
        "cited_relevant": len(cited_relevant),
        "answer_correct": correct,
        "facts_found": found,
        "facts_missing": missing,
        "citation_correct": bool(cited_relevant) and removed == 0,
        "citation_precision": round(len(cited_relevant) / len(cited_keys), 4) if cited_keys else None,
        "faithful": faithful,
    }


def summarize_answers(rows: list[dict]) -> dict:
    n = len(rows)
    completed = [r for r in rows if r["status"] != "error"]
    applicable = [r for r in completed if r["faithful"] is not None]
    correct = sum(1 for r in rows if r["answer_correct"])
    citations = sum(1 for r in rows if r["citation_correct"])
    faithful = sum(1 for r in applicable if r["faithful"])
    times = [r["response_seconds"] for r in completed]
    generation = [r["generation_seconds"] for r in completed if r["generation_seconds"] is not None]
    retrieval_times = [r["retrieval_seconds"] for r in completed if r["retrieval_seconds"] is not None]
    providers = Counter(p for r in rows for p in r.get("providers") or [])
    return {
        "questions": n,
        "completed": len(completed),
        "errors": n - len(completed),
        "declined": sum(1 for r in rows if r["status"] == "declined"),
        "answer_correct": correct,
        "answer_correctness_all": ratio(correct, n),
        "answer_correctness_completed": ratio(correct, len(completed)),
        "citation_correct": citations,
        "citation_accuracy_all": ratio(citations, n),
        "citation_accuracy_completed": ratio(citations, len(completed)),
        "citation_precision_mean": mean(r["citation_precision"] for r in completed
                                        if r["citation_precision"] is not None),
        "faithful": faithful,
        "faithfulness_applicable": len(applicable),
        "faithfulness_not_applicable": len(completed) - len(applicable),
        "faithfulness": ratio(faithful, len(applicable)),
        "response_seconds_mean": mean(times),
        "response_seconds_median": round(statistics.median(times), 3) if times else None,
        "response_seconds_p95": percentile(times, 95),
        "pipeline_retrieval_seconds_mean": mean(retrieval_times),
        "generation_seconds_mean": mean(generation),
        "generation_seconds_p95": percentile(generation, 95),
        "llm_calls_total": sum(r.get("llm_calls") or 0 for r in rows),
        "providers_used": dict(providers),
        "route_counts": dict(Counter(str(r.get("route")) for r in rows)),
        "evidence_strength": dict(Counter(str(r.get("evidence_strength")) for r in completed)),
    }


def evaluate_answers(store, items: list[dict], *, index_lock, answer_fn: Callable | None = None,
                     pace_seconds: float = 0.0, sleep: Callable = time.sleep,
                     progress: Callable | None = None, secrets: Iterable[str] = ()) -> dict:
    answer_fn = answer_fn or default_answer_fn
    secrets = list(secrets)
    rows = []
    for index, item in enumerate(items):
        if index and pace_seconds > 0:
            sleep(pace_seconds)
        timing = TimingLock(index_lock)
        started = time.perf_counter()
        try:
            answer, documents, label, details = answer_fn(item["question"], store=store, index_lock=timing)
            elapsed = time.perf_counter() - started
            row = score_answer(item, answer, list(documents or []), label, details or {})
            row["error"] = None
        except Exception as exc:  # provider / network failures are counted, not hidden
            elapsed = time.perf_counter() - started
            row = {"status": "error", "answer": "", "label": None, "route": None, "route_source": None,
                   "context_mode": None, "providers": [], "llm_calls": None, "evidence_strength": None,
                   "unsupported_claims": [], "removed_citations": 0, "warnings": [], "cited": [],
                   "cited_relevant": 0, "answer_correct": False, "facts_found": [],
                   "facts_missing": [f[0] for f in item["key_facts"]], "citation_correct": False,
                   "citation_precision": None, "faithful": None,
                   "error": _scrub(f"{type(exc).__name__}: {str(exc)[:240]}", secrets)}
        row.update({
            "id": item["id"], "category": item["category"],
            "response_seconds": round(elapsed, 3),
            "retrieval_seconds": round(timing.held_seconds, 4),
            "generation_seconds": round(max(0.0, elapsed - timing.held_seconds), 3),
        })
        rows.append(row)
        if progress:
            progress("answers (LLM)", index + 1, len(items))
    return {
        "summary": summarize_answers(rows),
        "per_category": _category_breakdown(rows, {
            "answer_correctness": lambda r: r["answer_correct"],
            "citation_accuracy": lambda r: r["citation_correct"],
            "faithfulness": lambda r: r["faithful"],
        }),
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Configuration snapshot
# ---------------------------------------------------------------------------

def _hospital_chunks(store) -> int | None:
    docstore = getattr(getattr(store, "docstore", None), "_dict", None)
    if not isinstance(docstore, dict):
        return None
    return sum(1 for d in docstore.values() if not (d.metadata or {}).get("username"))


def config_snapshot(store, settings) -> dict:
    try:
        import llm_provider

        gemini_default, groq_default = llm_provider.DEFAULT_GEMINI_MODEL, llm_provider.DEFAULT_GROQ_MODEL
    except Exception:
        gemini_default = groq_default = None
    embedding = getattr(store, "embedding_function", None) or getattr(store, "embeddings", None)
    return {
        "app_retrieval_mode": "hybrid" if settings.hybrid else "dense",
        "app_retrieval_mode_source": "RAG_HYBRID environment variable (default 1 = hybrid)",
        "embedding_model": getattr(embedding, "model_name", None) or EMBEDDING_MODEL,
        "vector_store": "FAISS (squared L2 on unit-length MiniLM vectors)",
        "index_vectors": getattr(getattr(store, "index", None), "ntotal", None),
        "hospital_chunks": _hospital_chunks(store),
        "scope": "hospital documents only (no patient uploads)",
        "top_k": settings.top_k,
        "fetch_k": settings.fetch_k,
        "max_distance": settings.max_distance,
        "rrf_k": settings.rrf_k,
        "bm25_top_k": settings.bm25_top_k,
        "bm25_min_coverage": settings.bm25_min_coverage,
        "bm25_min_score": settings.bm25_min_score,
        "bm25_rescue_margin": settings.bm25_rescue_margin,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "llm_primary": os.getenv("LLM_PRIMARY") or "gemini",
        "llm_fallback_enabled": (os.getenv("LLM_FALLBACK") or "1").strip() not in ("0", "false", "no", "off"),
        "gemini_model": os.getenv("GEMINI_MODEL") or gemini_default,
        "groq_model": os.getenv("GROQ_MODEL") or groq_default,
        "gemini_key_configured": bool(os.getenv("GEMINI_API_KEY")),
        "groq_key_configured": bool(os.getenv("GROQ_API_KEY")),
        "python": platform.python_version(),
    }


# ---------------------------------------------------------------------------
# Orchestration + persistence
# ---------------------------------------------------------------------------

def build_per_question(items: list[dict], retrieval_results: dict, answers: dict | None) -> list[dict]:
    by_mode = {mode: {r["id"]: r for r in retrieval_results[mode]["rows"]} for mode in retrieval_results}
    answer_rows = {r["id"]: r for r in (answers or {}).get("rows", [])}
    merged = []
    for item in items:
        merged.append({
            "id": item["id"], "category": item["category"], "question": item["question"],
            "expected_answer": item["expected_answer"], "key_facts": item["key_facts"],
            "expected_sources": [{"document": s["document"], "page": s["page"]} for s in item["expected_sources"]],
            "alternative_sources": [{"document": s["document"], "page": s["page"]}
                                    for s in item.get("alternative_sources", [])],
            "expected_passage": item["expected_passage"],
            "multi_passage": item["multi_passage"],
            "retrieval": {mode: by_mode[mode].get(item["id"]) for mode in by_mode},
            "answer": answer_rows.get(item["id"]),
        })
    return merged


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    os.replace(temp, path)


def write_bytes_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    temp.write_bytes(data)
    os.replace(temp, path)


def load_latest(results_dir: str | os.PathLike = DEFAULT_RESULTS_DIR) -> dict | None:
    path = Path(results_dir) / LATEST_FILENAME
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) and data.get("schema_version") == SCHEMA_VERSION else None


def run_evaluation(*, store, index_lock, run_type: str = "retrieval", limit: int | None = None,
                   dataset_path: str | os.PathLike = DEFAULT_DATASET,
                   results_dir: str | os.PathLike = DEFAULT_RESULTS_DIR,
                   documents_dir: str | os.PathLike = DEFAULT_DOCUMENTS_DIR,
                   answer_fn: Callable | None = None, retrieve_fn: Callable | None = None,
                   pace_seconds: float = 0.0, sleep: Callable = time.sleep,
                   progress: Callable | None = None, settings=None, write: bool = True,
                   equivalence_check: bool = True) -> dict:
    """Run the evaluation and (by default) persist it as the latest result.

    The latest file is replaced only after the run finishes (temp file + rename), so a
    failed or interrupted run never clobbers the last good result."""
    import rag_config

    if run_type not in RUN_TYPES:
        raise EvaluationError(f"Unknown run type {run_type!r}")
    started_at = utc_now()
    started = time.perf_counter()
    settings = settings or rag_config.get_settings()
    data = load_dataset(dataset_path)
    items = data["questions"][:limit] if limit else data["questions"]
    verification = verify_passages(data, documents_dir)
    if verification["failures"]:
        raise EvaluationError(f"{len(verification['failures'])} expected passage(s) are not on their "
                              "PDF page; fix the dataset before evaluating.")
    k = settings.top_k
    retrieval_results = {}
    for mode in MODES:
        retrieval_results[mode] = evaluate_retrieval(
            store, items, hybrid=(mode == "hybrid"), k=k, index_lock=index_lock,
            retrieve_fn=retrieve_fn, progress=progress)
    equivalence = None
    if equivalence_check and retrieve_fn is None:
        try:
            equivalence = retriever_equivalence_check(store, items, k=k, index_lock=index_lock,
                                                      hybrid=settings.hybrid)
        except Exception as exc:
            equivalence = {"error": f"{type(exc).__name__}"}

    answers, carried = None, False
    if run_type == "full":
        answers = evaluate_answers(store, items, index_lock=index_lock, answer_fn=answer_fn,
                                   pace_seconds=pace_seconds, sleep=sleep, progress=progress,
                                   secrets=configured_secrets())
        answers.update({"run_at": started_at, "pace_seconds": pace_seconds,
                        "dataset_sha256": dataset_sha256(dataset_path), "carried_over": False})
    else:
        previous = load_latest(results_dir) if write else None
        previous_answers = (previous or {}).get("answers")
        if previous_answers and previous_answers.get("dataset_sha256") == dataset_sha256(dataset_path):
            answers = dict(previous_answers, carried_over=True)
            carried = True

    app_mode = "hybrid" if settings.hybrid else "dense"
    result = {
        "schema_version": SCHEMA_VERSION,
        "project": PROJECT_TITLE,
        "hospital": HOSPITAL_NAME,
        "run_id": uuid.uuid4().hex[:12],
        "run_type": run_type,
        "started_at": started_at,
        "finished_at": utc_now(),
        "duration_seconds": round(time.perf_counter() - started, 2),
        "limit": limit,
        "dataset": dict(dataset_overview({"questions": items, "corpus_gaps": data.get("corpus_gaps")}),
                        path=str(Path(dataset_path).name), sha256=dataset_sha256(dataset_path),
                        total_in_file=len(data["questions"]), passage_verification=verification),
        "config": dict(config_snapshot(store, settings), pace_seconds=pace_seconds),
        "retriever_equivalence": equivalence,
        "app_mode": app_mode,
        "retrieval": retrieval_results,
        "answers": answers,
        "answers_carried_over": carried,
        "per_question": build_per_question(items, retrieval_results, answers),
    }
    if write:
        results_dir = Path(results_dir)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        write_json_atomic(results_dir / f"rag_evaluation_{run_type}_{stamp}.json", result)
        write_json_atomic(results_dir / LATEST_FILENAME, result)
    return result


def headline(result: dict) -> dict:
    """Numbers for the dashboard cards (app's retrieval mode)."""
    mode = result.get("app_mode", "hybrid")
    summary = result["retrieval"][mode]["summary"]
    answers = (result.get("answers") or {}).get("summary") or {}
    return {
        "mode": mode,
        "total_questions": summary["questions"],
        "correct_retrievals": summary["correct_retrievals"],
        "incorrect_retrievals": summary["incorrect_retrievals"],
        "retrieval_accuracy": summary["hit_rate"],
        "citation_accuracy": answers.get("citation_accuracy_all"),
        "faithfulness": answers.get("faithfulness"),
        "answer_correctness": answers.get("answer_correctness_all"),
        "avg_response_seconds": answers.get("response_seconds_mean"),
        "avg_retrieval_ms": summary["latency_ms_mean"],
    }
