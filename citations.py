"""Clickable source citations.

* ``build_citations(documents)`` turns the documents an answer actually cites (as returned
  by ``rag_engine.answer_with_rag`` after answer validation) into citation records that are
  stored with the chat message: label, document name, page, document type, the exact
  retrieved passage(s) given to the LLM, and identifiers needed to open the original file.
* ``protect_citation_labels`` / ``citation_buttons`` turn ``[Source: label]`` markers in an
  answer into buttons. A label is only made clickable when it matches a stored citation
  record; anything else is shown as plain text (never a guessed link).
* ``locate_spans`` / ``supporting_sentences`` find the retrieved passage and the sentences
  that support the answer inside the original page text, for highlighting.

Nothing here invents a page number: pages come from the indexed document metadata.
"""
from __future__ import annotations

import os
import re
import secrets
from functools import lru_cache

from markupsafe import Markup, escape

import answer_validation

MAX_PASSAGE_CHARS = 4000
MAX_PASSAGES_PER_CITATION = 4
SOURCE_LABEL = re.compile(r"\[Source:\s*([^\]]+?)\s*\]")


# ---------------------------------------------------------------------------
# Citation records
# ---------------------------------------------------------------------------

def _page_number(metadata):
    page = metadata.get("page_number")
    if isinstance(page, int):
        return page
    if isinstance(metadata.get("page"), int):
        return metadata["page"] + 1
    try:
        return int(page) if page not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _safe_url(value):
    value = str(value or "").strip()
    return value if value.startswith(("https://", "http://")) else None


def _doc_type(metadata):
    doc_type = metadata.get("doc_type")
    if doc_type:
        return str(doc_type)
    if metadata.get("research_id") or metadata.get("pmid"):
        return "research"
    if metadata.get("upload_id"):
        return "patient_upload" if metadata.get("username") else "hospital"
    return "hospital"


def build_citations(documents) -> list[dict]:
    """One record per distinct citation label, in first-cited order."""
    records: list[dict] = []
    by_label: dict[str, dict] = {}
    for document in documents or []:
        metadata = dict(getattr(document, "metadata", None) or {})
        label = str(metadata.get("citation") or "").strip()
        if not label:
            continue
        key = answer_validation.normalise_label(label)
        record = by_label.get(key)
        if record is None:
            source_path = str(metadata.get("source") or "")
            record = {
                "label": label,
                "name": metadata.get("source_name") or os.path.basename(source_path) or label,
                "page": _page_number(metadata),
                "doc_type": _doc_type(metadata),
                "passages": [],
            }
            if metadata.get("upload_id"):
                record["upload_id"] = str(metadata["upload_id"])
            elif record["doc_type"] == "hospital" and source_path:
                record["file"] = os.path.basename(source_path.replace("\\", "/"))
            if metadata.get("section"):
                record["section"] = str(metadata["section"])[:200]
            if record["doc_type"] == "research":
                for field in ("pmid", "doi", "journal", "publication_year"):
                    if metadata.get(field):
                        record[field] = str(metadata[field])
                url = _safe_url(metadata.get("url"))
                if url:
                    record["url"] = url
            by_label[key] = record
            records.append(record)
        text = (getattr(document, "page_content", "") or "").strip()
        if text and len(record["passages"]) < MAX_PASSAGES_PER_CITATION:
            text = text[:MAX_PASSAGE_CHARS]
            if text not in record["passages"]:
                record["passages"].append(text)
    return records


def citations_from_legacy_items(items) -> list[dict]:
    """Messages saved before citations were stored only have name/page items."""
    records = []
    for item in items or []:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        page = item.get("page")
        label = f"{item['name']}, p. {page}" if page is not None else str(item["name"])
        records.append({
            "label": label, "name": item["name"], "page": page,
            "doc_type": "unknown", "passages": [], "legacy": True,
            "file": os.path.basename(str(item["name"])),
        })
    return records


def citation_index(citations, label):
    key = answer_validation.normalise_label(label)
    for index, record in enumerate(citations or []):
        if answer_validation.normalise_label(record.get("label", "")) == key:
            return index
    return None


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def protect_citation_labels(answer: str, citations) -> tuple[str, dict]:
    """Replace [Source: ...] labels with inline-code placeholders.

    The placeholders survive Markdown rendering, sanitising and the medical-entity
    highlighter (which skips <code>), and are swapped for buttons afterwards.
    """
    nonce = secrets.token_hex(4)
    markers: dict[str, tuple[str, int | None]] = {}

    def replace(match):
        tokens = []
        for part in answer_validation._label_parts(match.group(1)):
            token = f"cite{nonce}x{len(markers)}"
            markers[token] = (part, citation_index(citations, part))
            tokens.append(f"`{token}`")
        return " ".join(tokens)

    text = answer_validation.normalise_citation_brackets(str(answer or ""))
    return SOURCE_LABEL.sub(replace, text), markers


def _button(message_id, index, label):
    safe_label = escape(label)
    return (
        f'<button type="button" class="citation-link" data-message-id="{int(message_id)}" '
        f'data-citation-index="{int(index)}" title="View source: {safe_label}" '
        f'aria-label="View source: {safe_label}">'
        f'<span class="citation-number">{int(index) + 1}</span>{safe_label}</button>'
    )


def citation_buttons(html: str, markers: dict, message_id) -> Markup:
    """Swap the placeholders in sanitised HTML for citation buttons / plain labels."""
    html = str(html)
    for token, (label, index) in markers.items():
        if index is not None and message_id is not None:
            replacement = _button(message_id, index, label)
        else:
            replacement = f'<span class="citation-unlinked">[Source: {escape(label)}]</span>'
        if f"<code>{token}</code>" in html:
            html = html.replace(f"<code>{token}</code>", replacement)
        else:  # e.g. inside a fenced code block: show the label as text only
            html = html.replace(token, f"[Source: {escape(label)}]")
    return Markup(html)


# ---------------------------------------------------------------------------
# Locating passages in page text
# ---------------------------------------------------------------------------

def _normalise_with_map(text):
    chars, positions = [], []
    previous_space = True
    for position, char in enumerate(text or ""):
        if char.isspace():
            if previous_space:
                continue
            chars.append(" ")
            positions.append(position)
            previous_space = True
        else:
            chars.append(char.lower())
            positions.append(position)
            previous_space = False
    while chars and chars[-1] == " ":
        chars.pop()
        positions.pop()
    return "".join(chars), positions


def _find(normalised_page, positions, needle):
    needle_norm, _ = _normalise_with_map(needle)
    if len(needle_norm) < 12:
        return None
    start = normalised_page.find(needle_norm)
    if start < 0:
        return None
    end = start + len(needle_norm) - 1
    return positions[start], positions[end] + 1


def _sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    return [part.strip() for part in parts if len(part.strip()) >= 12]


def locate_spans(page_text: str, passage: str) -> list[tuple[int, int]]:
    """Character spans of ``passage`` inside ``page_text`` (whitespace-insensitive).

    The whole passage is tried first; if extraction differs slightly, sentence by
    sentence. Returns [] when the passage cannot be found (it is then shown separately).
    """
    if not page_text or not passage:
        return []
    normalised_page, positions = _normalise_with_map(page_text)
    whole = _find(normalised_page, positions, passage)
    if whole:
        return [whole]
    spans = []
    for sentence in _sentences(passage):
        span = _find(normalised_page, positions, sentence)
        if span:
            spans.append(span)
    return _merge(spans)


def _merge(spans):
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


def answer_sentences_citing(answer: str, label: str) -> list[str]:
    """Sentences / bullet lines of the answer that cite ``label``."""
    key = answer_validation.normalise_label(label)
    text = answer_validation.normalise_citation_brackets(answer or "")
    result = []
    for line in re.split(r"\n+", text):
        for match in SOURCE_LABEL.finditer(line):
            parts = answer_validation._label_parts(match.group(1))
            if any(answer_validation.normalise_label(part) == key for part in parts):
                cleaned = re.sub(r"\s{2,}", " ", SOURCE_LABEL.sub(" ", line))
                cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
                result.append(cleaned.strip(" *-\t"))
                break
    return [sentence for sentence in result if sentence]


def _numbers(text):
    return set(re.findall(r"\d+(?:[.:]\d+)?", text or ""))


def supporting_sentences(passages, claims, limit_per_claim=2) -> list[str]:
    """Passage sentences that best support the answer's claims for this citation.

    Score = shared content words (+2 per shared number). Only sentences sharing at
    least two content words (or a number and a word) with a claim are returned.
    """
    candidates = []
    for passage in passages or []:
        candidates.extend(_sentences(passage))
    if not candidates or not claims:
        return []
    chosen = []
    for claim in claims:
        claim_words = answer_validation.content_words(claim)
        claim_numbers = _numbers(claim)
        scored = []
        for sentence in candidates:
            shared = len(claim_words & answer_validation.content_words(sentence))
            numbers = len(claim_numbers & _numbers(sentence))
            score = shared + 2 * numbers
            if shared >= 2 or (numbers and shared >= 1):
                scored.append((score, sentence))
        for _score, sentence in sorted(scored, key=lambda item: -item[0])[:limit_per_claim]:
            if sentence not in chosen:
                chosen.append(sentence)
    return chosen


# ---------------------------------------------------------------------------
# Original document text
# ---------------------------------------------------------------------------

@lru_cache(maxsize=64)
def _pdf_pages(path: str, mtime: float) -> tuple[str, ...]:
    from pypdf import PdfReader

    reader = PdfReader(path)
    return tuple((page.extract_text() or "") for page in reader.pages)


def pdf_page_text(path: str, page_number: int) -> tuple[str | None, int]:
    """(text of 1-based ``page_number``, total pages). Text is None if out of range."""
    pages = _pdf_pages(path, os.path.getmtime(path))
    if not isinstance(page_number, int) or not 1 <= page_number <= len(pages):
        return None, len(pages)
    return pages[page_number - 1], len(pages)


def highlight_payload(page_text, passages, support):
    """Span lists for the panel: retrieved passage (light) and support (strong)."""
    passage_spans = []
    for passage in passages or []:
        passage_spans.extend(locate_spans(page_text, passage))
    support_spans = []
    for sentence in support or []:
        support_spans.extend(locate_spans(page_text, sentence))
    return {
        "passage": [list(span) for span in _merge(passage_spans)],
        "support": [list(span) for span in _merge(support_spans)],
    }
