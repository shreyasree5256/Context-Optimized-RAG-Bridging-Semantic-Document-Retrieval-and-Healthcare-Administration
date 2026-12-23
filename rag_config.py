"""Environment-driven settings for ingestion and retrieval.

Every value is read from the environment each time ``get_settings()`` is called,
so tests and operators can change behaviour without restarting imports.

RAG_MAX_DISTANCE calibration
----------------------------
FAISS returns *squared* L2 distances. all-MiniLM-L6-v2 vectors are unit length,
so distance = 2 - 2 * cosine_similarity (0 = identical, 2 = orthogonal). The old
default of 2.0 therefore never rejected anything.

The default below was chosen with ``scripts/calibrate_rag_threshold.py`` on the
live hospital corpus (91 chunks, 6 PDFs) plus a few synthetic patient-upload
chunks held in memory only. See README.md "Retrieval tuning" for the printed
numbers. 2026-12-07 run (20 relevant + 14 off-topic hospital queries, 5 relevant +
6 off-topic patient-upload queries): largest best-match distance of a relevant
query 1.436 ("why was I admitted to hospital", patient upload); smallest
best-match distance of an off-topic query 1.512 ("how do I train my puppy to
sit"); chocolate cake 1.762. At 1.45 the full hybrid retriever kept 25/25
relevant queries and returned nothing for 20/20 off-topic ones. The gap is
narrow and the labelled set is small: re-run the script after adding documents.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass


DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_TOP_K = 5
# 0 = rank every in-scope vector densely (exact, never starves scoped searches).
DEFAULT_FETCH_K = 0
DEFAULT_MAX_DISTANCE = 1.45
DEFAULT_HYBRID = True
DEFAULT_RRF_K = 60
DEFAULT_BM25_TOP_K = 20
# A passage whose dense distance is above RAG_MAX_DISTANCE is only kept when its
# BM25 match is strong: it must contain at least this share of the query's
# content words AND reach this BM25 score, AND be within the rescue margin.
DEFAULT_BM25_MIN_COVERAGE = 0.6
DEFAULT_BM25_MIN_SCORE = 2.0
DEFAULT_BM25_RESCUE_MARGIN = 0.15
DEFAULT_PDF_OCR_MAX_PAGES = 50
DEFAULT_OCR_MIN_CHARS = 20


class RagConfigError(RuntimeError):
    pass


@dataclass(frozen=True)
class RagSettings:
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    top_k: int = DEFAULT_TOP_K
    fetch_k: int = DEFAULT_FETCH_K
    max_distance: float = DEFAULT_MAX_DISTANCE
    hybrid: bool = DEFAULT_HYBRID
    rrf_k: int = DEFAULT_RRF_K
    bm25_top_k: int = DEFAULT_BM25_TOP_K
    bm25_min_coverage: float = DEFAULT_BM25_MIN_COVERAGE
    bm25_min_score: float = DEFAULT_BM25_MIN_SCORE
    bm25_rescue_margin: float = DEFAULT_BM25_RESCUE_MARGIN
    pdf_ocr_max_pages: int = DEFAULT_PDF_OCR_MAX_PAGES
    ocr_min_chars: int = DEFAULT_OCR_MIN_CHARS


def _env_int(name: str, default: int, minimum: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise RagConfigError(f"{name} must be an integer.") from exc
    if value < minimum:
        raise RagConfigError(f"{name} must be at least {minimum}.")
    return value


def _env_float(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise RagConfigError(f"{name} must be a number.") from exc
    if not math.isfinite(value) or value < minimum:
        raise RagConfigError(f"{name} must be a finite number >= {minimum}.")
    return value


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise RagConfigError(f"{name} must be 1/0, true/false, yes/no or on/off.")


def get_settings() -> RagSettings:
    chunk_size = _env_int("RAG_CHUNK_SIZE", DEFAULT_CHUNK_SIZE, 50)
    chunk_overlap = _env_int("RAG_CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP, 0)
    if chunk_overlap >= chunk_size:
        raise RagConfigError("RAG_CHUNK_OVERLAP must be smaller than RAG_CHUNK_SIZE.")
    return RagSettings(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=_env_int("RAG_TOP_K", DEFAULT_TOP_K, 1),
        fetch_k=_env_int("RAG_FETCH_K", DEFAULT_FETCH_K, 0),
        max_distance=_env_float("RAG_MAX_DISTANCE", DEFAULT_MAX_DISTANCE),
        hybrid=_env_bool("RAG_HYBRID", DEFAULT_HYBRID),
        rrf_k=_env_int("RAG_RRF_K", DEFAULT_RRF_K, 1),
        bm25_top_k=_env_int("RAG_BM25_TOP_K", DEFAULT_BM25_TOP_K, 1),
        bm25_min_coverage=min(
            1.0, _env_float("RAG_BM25_MIN_COVERAGE", DEFAULT_BM25_MIN_COVERAGE)
        ),
        bm25_min_score=_env_float("RAG_BM25_MIN_SCORE", DEFAULT_BM25_MIN_SCORE),
        bm25_rescue_margin=_env_float(
            "RAG_BM25_RESCUE_MARGIN", DEFAULT_BM25_RESCUE_MARGIN
        ),
        pdf_ocr_max_pages=_env_int("RAG_PDF_OCR_MAX_PAGES", DEFAULT_PDF_OCR_MAX_PAGES, 0),
        ocr_min_chars=_env_int("RAG_OCR_MIN_CHARS", DEFAULT_OCR_MIN_CHARS, 0),
    )


def configured_max_distance() -> float:
    """Calibrated distance threshold (honours RAG_MAX_DISTANCE)."""
    return get_settings().max_distance
