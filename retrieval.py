"""Scoped hybrid retrieval: dense FAISS + sparse BM25 fused with Reciprocal Rank Fusion.

Design notes
------------
* Scope first, rank second. The set of in-scope vectors (hospital documents, or
  one patient's active uploads) is computed from the docstore metadata before
  any ranking, and the dense search is restricted to exactly those vectors
  (FAISS ``IDSelectorBatch``; full scan fallback). A patient's chunks therefore
  can never be starved by other vectors, and out-of-scope chunks are never
  candidates at all.
* The BM25 corpus is built per scope from the docstore and cached. The cache key
  contains a fingerprint of the index (ntotal + the ordered docstore ids), so any
  add/delete through LangChain's FAISS wrapper invalidates it automatically.
* Relevance gate: a passage is kept when its dense distance is within
  ``max_distance``. A BM25 hit above the threshold is only "rescued" when it
  matches most of the query's content words, has a minimum BM25 score and is
  still within a small margin of the threshold, so off-topic queries cannot sneak
  passages back in through incidental keyword overlap.
* Results are copies; docstore objects are never mutated.
* Vector stores that are not LangChain FAISS objects (e.g. test doubles that
  only implement ``similarity_search_with_score``) use the original dense-only
  path with the same scope filters and threshold.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from langchain_core.documents import Document

from rag_config import RagSettings, get_settings


DOC_TYPES = ("hospital", "patient_upload", "patient_report")
SCOPES = ("all", "hospital", "user")

_STOPWORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been
    before being below between both but by can could did do does doing down during
    each few for from further had has have having he her here hers herself him
    himself his how i if in into is it its itself just me more most my myself no nor
    not now of off on once only or other our ours ourselves out over own same she
    should so some such than that the their theirs them themselves then there these
    they this those through to too under until up very was we were what when where
    which while who whom why will with would you your yours yourself yourselves
    please tell give get got know need want let lets also may might must shall
    """.split()
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


# ---------------------------------------------------------------------------
# Metadata normalisation (read time; never rewrites the stored index)
# ---------------------------------------------------------------------------

def _coerce_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def source_name_from(metadata: dict) -> str:
    name = metadata.get("source_name")
    if name:
        return str(name)
    source = str(metadata.get("source") or "Hospital knowledge base")
    # Stored hospital paths are Windows style (data\\documents\\X.pdf); split on
    # both separators so this is platform independent.
    return re.split(r"[\\/]", source)[-1] or source


def page_number_from(metadata: dict) -> int | None:
    """1-based page number for both metadata schemes.

    * ``page_number`` (uploads, new ingestion): already 1-based.
    * ``page`` (LangChain PyPDFLoader, the live hospital index, and the rebuilt
      index which stores both keys): 0-based, so +1.
    """
    page_number = _coerce_int(metadata.get("page_number"))
    if page_number is not None and page_number >= 1:
        return page_number
    page = _coerce_int(metadata.get("page"))
    if page is not None and page >= 0:
        return page + 1
    return None


def doc_type_from(metadata: dict) -> str:
    stored = metadata.get("doc_type")
    if stored in DOC_TYPES:
        # A stored "hospital" type can never override patient ownership.
        if stored == "hospital" and "username" in metadata:
            return "patient_upload"
        return stored
    return "patient_upload" if "username" in metadata else "hospital"


def build_citation(source_name: str, page_number: int | None) -> str:
    return f"{source_name}, p. {page_number}" if page_number is not None else source_name


def normalize_metadata(metadata: dict) -> dict:
    """Return a new metadata dict with the contract keys filled in."""
    normalized = dict(metadata)
    name = source_name_from(metadata)
    page_number = page_number_from(metadata)
    normalized["source_name"] = name
    normalized["page_number"] = page_number
    normalized["section"] = metadata.get("section") or None
    normalized["chunk_index"] = _coerce_int(metadata.get("chunk_index"))
    normalized["doc_type"] = doc_type_from(metadata)
    normalized["citation"] = build_citation(name, page_number)
    return normalized


# ---------------------------------------------------------------------------
# Text helpers
# ---------------------------------------------------------------------------

def _stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    return [
        _stem(token)
        for token in _TOKEN_RE.findall((text or "").lower())
        if token not in _STOPWORDS
    ]


def text_fingerprint(text: str) -> str:
    normalized = re.sub(r"\s+", " ", (text or "").strip().lower())
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[Any]], rrf_k: int = 60
) -> dict[Any, float]:
    """Standard RRF: score(d) = sum over rankings of 1 / (rrf_k + rank), rank from 1."""
    scores: dict[Any, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (rrf_k + rank)
    return scores


def dedupe_documents(documents: Iterable[Document]) -> list[Document]:
    """Keep the first (best ranked) document for each normalised text."""
    seen: set[str] = set()
    unique = []
    for document in documents:
        key = text_fingerprint(document.page_content)
        if key in seen:
            continue
        seen.add(key)
        unique.append(document)
    return unique


# ---------------------------------------------------------------------------
# Scope predicates (identical semantics to the original retriever)
# ---------------------------------------------------------------------------

def hospital_predicate(metadata: dict) -> bool:
    return "username" not in metadata


def user_predicate(username: str, active_upload_ids: Iterable[str]) -> Callable[[dict], bool]:
    active = frozenset(active_upload_ids)

    def predicate(metadata: dict) -> bool:
        return metadata.get("username") == username and metadata.get("upload_id") in active

    return predicate


# ---------------------------------------------------------------------------
# Index snapshot + per-scope BM25 cache
# ---------------------------------------------------------------------------

def is_faiss_store(vectorstore: Any) -> bool:
    index = getattr(vectorstore, "index", None)
    docstore = getattr(vectorstore, "docstore", None)
    mapping = getattr(vectorstore, "index_to_docstore_id", None)
    if index is None or docstore is None or not isinstance(mapping, dict):
        return False
    if not hasattr(index, "ntotal") or not hasattr(index, "search"):
        return False
    strategy = getattr(vectorstore, "distance_strategy", None)
    strategy_name = str(getattr(strategy, "name", strategy) or "EUCLIDEAN_DISTANCE")
    return "EUCLIDEAN" in strategy_name.upper()


def index_version(vectorstore: Any) -> tuple:
    mapping = vectorstore.index_to_docstore_id
    return (int(vectorstore.index.ntotal), hash(tuple(mapping.values())))


@dataclass
class _Snapshot:
    version: tuple
    ids: list[str]
    documents: list[Document | None]
    tokens: list[list[str]] = field(default_factory=list)


@dataclass
class _ScopeView:
    positions: np.ndarray
    bm25: Any
    token_sets: list[frozenset]


_CACHE_LOCK = threading.RLock()
_SNAPSHOTS: "OrderedDict[int, _Snapshot]" = OrderedDict()
_SCOPE_VIEWS: "OrderedDict[tuple, _ScopeView]" = OrderedDict()
_MAX_SNAPSHOTS = 8
_MAX_SCOPE_VIEWS = 256
_STATS = {"snapshot_builds": 0, "scope_builds": 0}


def invalidate_cache() -> None:
    with _CACHE_LOCK:
        _SNAPSHOTS.clear()
        _SCOPE_VIEWS.clear()


def cache_stats() -> dict:
    with _CACHE_LOCK:
        return dict(_STATS)


def _docstore_lookup(vectorstore: Any, doc_id: str) -> Document | None:
    docstore = vectorstore.docstore
    store = getattr(docstore, "_dict", None)
    if isinstance(store, dict):
        document = store.get(doc_id)
    else:
        document = docstore.search(doc_id)
    return document if isinstance(document, Document) else None


def _snapshot(vectorstore: Any) -> _Snapshot:
    version = index_version(vectorstore)
    key = id(vectorstore)
    with _CACHE_LOCK:
        cached = _SNAPSHOTS.get(key)
        if cached is not None and cached.version == version:
            _SNAPSHOTS.move_to_end(key)
            return cached
        mapping = vectorstore.index_to_docstore_id
        ids = [mapping[position] for position in range(len(mapping))]
        documents = [_docstore_lookup(vectorstore, doc_id) for doc_id in ids]
        tokens = [tokenize(doc.page_content) if doc else [] for doc in documents]
        snapshot = _Snapshot(version=version, ids=ids, documents=documents, tokens=tokens)
        _SNAPSHOTS[key] = snapshot
        _STATS["snapshot_builds"] += 1
        while len(_SNAPSHOTS) > _MAX_SNAPSHOTS:
            _SNAPSHOTS.popitem(last=False)
        return snapshot


def _scope_view(
    vectorstore: Any,
    snapshot: _Snapshot,
    scope_key: tuple,
    predicate: Callable[[dict], bool],
) -> _ScopeView:
    key = (id(vectorstore), snapshot.version, scope_key)
    with _CACHE_LOCK:
        cached = _SCOPE_VIEWS.get(key)
        if cached is not None:
            _SCOPE_VIEWS.move_to_end(key)
            return cached
        positions = [
            position
            for position, document in enumerate(snapshot.documents)
            if document is not None and predicate(document.metadata)
        ]
        corpus = [snapshot.tokens[position] for position in positions]
        bm25 = None
        if corpus and any(corpus):
            from rank_bm25 import BM25Okapi

            bm25 = BM25Okapi(corpus)
        view = _ScopeView(
            positions=np.asarray(positions, dtype=np.int64),
            bm25=bm25,
            token_sets=[frozenset(tokens) for tokens in corpus],
        )
        _SCOPE_VIEWS[key] = view
        _STATS["scope_builds"] += 1
        while len(_SCOPE_VIEWS) > _MAX_SCOPE_VIEWS:
            _SCOPE_VIEWS.popitem(last=False)
        return view


# ---------------------------------------------------------------------------
# Dense search restricted to in-scope positions
# ---------------------------------------------------------------------------

def _embed_query(vectorstore: Any, query: str) -> np.ndarray:
    if hasattr(vectorstore, "_embed_query"):
        embedding = vectorstore._embed_query(query)
    else:
        embedding = vectorstore.embedding_function.embed_query(query)
    vector = np.asarray([embedding], dtype=np.float32)
    if getattr(vectorstore, "_normalize_L2", False):
        import faiss

        faiss.normalize_L2(vector)
    return vector


def _restricted_search(
    index: Any, vector: np.ndarray, positions: np.ndarray, limit: int
) -> list[tuple[int, float]]:
    """Top-``limit`` (position, squared L2) among ``positions`` only."""
    if limit <= 0 or positions.size == 0:
        return []
    limit = min(limit, int(positions.size))
    try:
        import faiss

        selector = faiss.IDSelectorBatch(positions)
        params = faiss.SearchParameters(sel=selector)
        distances, indices = index.search(vector, limit, params=params)
        results = [
            (int(position), float(distance))
            for position, distance in zip(indices[0], distances[0])
            if position != -1
        ]
        if len(results) == limit:
            return results
    except Exception:
        pass
    # Fallback: exhaustive search, then keep in-scope positions only.
    allowed = set(int(position) for position in positions)
    distances, indices = index.search(vector, int(index.ntotal))
    results = [
        (int(position), float(distance))
        for position, distance in zip(indices[0], distances[0])
        if position != -1 and int(position) in allowed
    ]
    return results[:limit]


# ---------------------------------------------------------------------------
# Public search functions
# ---------------------------------------------------------------------------

def _result_document(
    document: Document,
    doc_id: str | None,
    *,
    dense_distance: float | None,
    bm25_score: float | None,
    rrf_score: float,
    method: str,
) -> Document:
    metadata = normalize_metadata(document.metadata)
    metadata.update(
        {
            "dense_distance": None if dense_distance is None else round(float(dense_distance), 6),
            "bm25_score": None if bm25_score is None else round(float(bm25_score), 6),
            "rrf_score": round(float(rrf_score), 8),
            "retrieval_method": method,
        }
    )
    return Document(page_content=document.page_content, metadata=metadata, id=doc_id)


def legacy_dense_search(
    vectorstore: Any,
    query: str,
    predicate: Callable[[dict], bool],
    *,
    k: int,
    max_distance: float,
    rrf_k: int = 60,
) -> list[Document]:
    """Dense-only path for stores without a FAISS docstore (e.g. test doubles)."""
    results = vectorstore.similarity_search_with_score(query, k=k, filter=predicate)
    documents = []
    for rank, (document, distance) in enumerate(results, start=1):
        if float(distance) > max_distance:
            continue
        documents.append(
            _result_document(
                document,
                getattr(document, "id", None),
                dense_distance=float(distance),
                bm25_score=None,
                rrf_score=1.0 / (rrf_k + rank),
                method="dense",
            )
        )
    return dedupe_documents(documents)


def scoped_hybrid_search(
    vectorstore: Any,
    query: str,
    predicate: Callable[[dict], bool],
    scope_key: tuple,
    *,
    k: int,
    max_distance: float,
    settings: RagSettings | None = None,
) -> list[Document]:
    settings = settings or get_settings()
    if not is_faiss_store(vectorstore):
        return legacy_dense_search(
            vectorstore, query, predicate, k=k, max_distance=max_distance, rrf_k=settings.rrf_k
        )

    snapshot = _snapshot(vectorstore)
    view = _scope_view(vectorstore, snapshot, scope_key, predicate)
    if view.positions.size == 0:
        return []

    vector = _embed_query(vectorstore, query)
    dense_limit = (
        int(view.positions.size)
        if settings.fetch_k <= 0
        else min(int(view.positions.size), max(settings.fetch_k, k))
    )
    dense_hits = _restricted_search(vectorstore.index, vector, view.positions, dense_limit)
    dense_distance = {position: distance for position, distance in dense_hits}
    dense_ranking = [position for position, _ in dense_hits]

    bm25_scores: dict[int, float] = {}
    bm25_ranking: list[int] = []
    coverage: dict[int, float] = {}
    query_tokens = tokenize(query)
    query_terms = frozenset(query_tokens)
    if settings.hybrid and view.bm25 is not None and query_terms:
        scores = view.bm25.get_scores(query_tokens)
        order = np.argsort(-scores, kind="stable")
        for local_index in order[: settings.bm25_top_k]:
            score = float(scores[local_index])
            if score <= 0:
                break
            position = int(view.positions[local_index])
            bm25_scores[position] = score
            bm25_ranking.append(position)
            coverage[position] = len(query_terms & view.token_sets[local_index]) / len(query_terms)

    missing = [position for position in bm25_ranking if position not in dense_distance]
    if missing:
        for position, distance in _restricted_search(
            vectorstore.index, vector, np.asarray(missing, dtype=np.int64), len(missing)
        ):
            dense_distance[position] = distance

    fused = reciprocal_rank_fusion([dense_ranking, bm25_ranking], settings.rrf_k)

    def passes_gate(position: int) -> bool:
        distance = dense_distance.get(position)
        if distance is None:
            return False
        if distance <= max_distance:
            return True
        return (
            position in bm25_scores
            and bm25_scores[position] >= settings.bm25_min_score
            and coverage.get(position, 0.0) >= settings.bm25_min_coverage
            and distance <= max_distance + settings.bm25_rescue_margin
        )

    ordered = sorted(
        (position for position in fused if passes_gate(position)),
        key=lambda position: (-fused[position], dense_distance.get(position, math.inf)),
    )

    dense_set = set(dense_ranking)
    documents = []
    for position in ordered:
        source = snapshot.documents[position]
        in_dense = position in dense_set
        in_bm25 = position in bm25_scores
        method = "hybrid" if in_dense and in_bm25 else ("bm25" if in_bm25 else "dense")
        documents.append(
            _result_document(
                source,
                snapshot.ids[position],
                dense_distance=dense_distance.get(position),
                bm25_score=bm25_scores.get(position),
                rrf_score=fused[position],
                method=method,
            )
        )
    return dedupe_documents(documents)[:k]


def merge_scoped_results(*result_lists: list[Document]) -> list[Document]:
    """Combine per-scope result lists by RRF score (stable), then dedupe."""
    combined = [document for results in result_lists for document in results]
    combined.sort(key=lambda document: -(document.metadata.get("rrf_score") or 0.0))
    return dedupe_documents(combined)
