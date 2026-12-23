"""Deterministic grounding checks for condensed contexts and final answers.

No LLM is involved: every check compares text against the retrieved passages.

* ``check_condensed_context`` – per-line validation of the contextual summary.
  Every line must cite a known passage; each value (dates, times, phone numbers,
  money, quantities with units, plain numbers) must occur as a whole value in the
  passage(s) that line cites; key entities (capitalised names, drug / disease
  terms) must appear there; the line must not add or drop negations
  (not/no/never/except/unless/only/...) relative to its best supporting sentence,
  and must keep warning words (warning/avoid/must/contraindicated/...) that the
  supporting sentence carries.
* ``validate_answer`` – strips citation labels that match no retrieved document,
  reports which documents the answer actually cites, and flags sentences whose
  values or medical terms are not supported by the passages they cite.
* ``evidence_summary`` – rule-based evidence strength from retrieval distance,
  number of cited sources and the validation results (never an LLM-made number).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache


SOURCE_LABEL = re.compile(r"\[Source:\s*([^\]]+?)\s*\]")
_SOURCE_LABEL_WITH_SPACE = re.compile(r"([ \t]*)\[Source:\s*([^\]]+?)\s*\]")
NO_RELEVANT_CONTEXT = "NO_RELEVANT_CONTEXT"

# Some models (e.g. the Groq fallback) write citations with full-width or CJK
# brackets such as 【Source: x】; convert them to the canonical [Source: x] form.
_ALT_SOURCE_LABEL = re.compile(
    "[【〔〖［]\\s*(Source:\\s*[^】〕〗］\\]\\n]+?)\\s*"
    "[】〕〗］]",
    re.IGNORECASE,
)


def normalise_citation_brackets(text: str) -> str:
    """Rewrite 【Source: x】 / ［Source: x］ / 〔Source: x〕 / 〖Source: x〗 as [Source: x]."""
    if not text:
        return text
    return _ALT_SOURCE_LABEL.sub(lambda m: f"[{m.group(1)}]", text)


# ---------------------------------------------------------------------------
# Labels and passages
# ---------------------------------------------------------------------------

_PAGE_FORM = re.compile(r",?\s*\b(?:page|pg\.?|p\.)\s*(\d+)\b", re.IGNORECASE)


def normalise_label(label: str) -> str:
    text = re.sub(r"^\s*source:\s*", "", label or "", flags=re.IGNORECASE)
    text = _PAGE_FORM.sub(r", p. \1", text)
    return re.sub(r"\s+", " ", text).strip().casefold()


def _label_parts(inner: str) -> list[str]:
    return [part.strip() for part in re.split(r"\s*;\s*", inner) if part.strip()]


def labels_in(text: str) -> list[str]:
    labels = []
    for match in SOURCE_LABEL.finditer(text or ""):
        labels.extend(_label_parts(match.group(1)))
    return labels


def strip_labels(text: str) -> str:
    return SOURCE_LABEL.sub(" ", text or "")


def passages_from_context(raw_context: str) -> dict[str, str]:
    """Parse "[Source: X]\\npassage" blocks (the RAG context format) into a dict."""
    passages: dict[str, list[str]] = {}
    matches = list(re.finditer(r"^\[Source:\s*([^\]]+?)\s*\]\s*$", raw_context or "", re.MULTILINE))
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(raw_context)
        passages.setdefault(match.group(1).strip(), []).append(raw_context[match.end():end].strip())
    return {label: "\n".join(parts) for label, parts in passages.items()}


def passages_from_documents(documents) -> dict[str, str]:
    passages: dict[str, list[str]] = {}
    for document in documents or []:
        citation = (document.metadata or {}).get("citation")
        if citation:
            passages.setdefault(citation, []).append(document.page_content or "")
    return {label: "\n".join(parts) for label, parts in passages.items()}


class _LabelIndex:
    """Resolve labels written by a model to known citations (tolerates 'page 2' vs
    'p. 2' and a bare file name that matches the citation's source)."""

    def __init__(self, citations):
        self.exact = {}
        self.by_name: dict[str, set] = {}
        for citation in citations:
            key = normalise_label(citation)
            self.exact[key] = citation
            name = re.split(r",\s*p\.\s*\d+$", key)[0]
            self.by_name.setdefault(name, set()).add(citation)

    def resolve(self, label: str) -> set:
        key = normalise_label(label)
        if key in self.exact:
            return {self.exact[key]}
        return set(self.by_name.get(key, set()))


# ---------------------------------------------------------------------------
# Sentence splitting and tokens
# ---------------------------------------------------------------------------

_ABBREVIATION_END = re.compile(
    r"(?:\b(?:rs|dr|mr|mrs|ms|prof|st|no|nos|vs|etc|approx|dept|fig|ltd|inc|sr|jr|p|pp|"
    r"jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec)|e\.g|i\.e)\.$",
    re.IGNORECASE,
)
_BULLET_PREFIX = re.compile(r"^\s*(?:[-*•>]+|\d+[.)])\s*")


def split_sentences(text: str) -> list[str]:
    sentences = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(*])", line)
        merged: list[str] = []
        for piece in pieces:
            if merged and _ABBREVIATION_END.search(merged[-1]):
                merged[-1] = f"{merged[-1]} {piece}"
            else:
                merged.append(piece)
        sentences.extend(piece.strip() for piece in merged if piece.strip())
    return sentences


def _clean_markdown(text: str) -> str:
    text = _BULLET_PREFIX.sub("", text)
    return re.sub(r"[*_`#]+", "", text).strip()


_STOPWORDS = frozenset(
    "the and for are was were with that this from have has had will would can could "
    "should may might its their there here which who whom what when where why how "
    "your you our out all any each per via into onto than then also such these those "
    "been being about over under between during before after above below more most "
    "other some very just only not".split()
)
NEGATION_WORDS = frozenset({
    "not", "no", "never", "except", "unless", "only", "without", "none", "nor", "neither",
})
_WORD = re.compile(r"[a-z][a-z'-]*")


def _normalise_negations(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"\bcannot\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    return re.sub(r"n't\b", " not", text)


def negations(text: str) -> set:
    return {word for word in _WORD.findall(_normalise_negations(text)) if word in NEGATION_WORDS}


def _stem(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def content_words(text: str) -> set:
    return {
        _stem(word)
        for word in _WORD.findall(_normalise_negations(text))
        if len(word) >= 3 and word not in _STOPWORDS and word not in NEGATION_WORDS
    }


_WARNING_PATTERNS = {
    "warning": re.compile(r"\bwarn\w*", re.IGNORECASE),
    "caution": re.compile(r"\bcaution\w*", re.IGNORECASE),
    "contraindicated": re.compile(r"\bcontraindicat\w*", re.IGNORECASE),
    "avoid": re.compile(r"\bavoid\w*", re.IGNORECASE),
    "do not": re.compile(r"\b(?:do not|don't|must not|should not|shouldn't)\b", re.IGNORECASE),
    "must": re.compile(r"\bmust\b", re.IGNORECASE),
    "side effect": re.compile(r"\bside[- ]effects?\b", re.IGNORECASE),
    "allergy": re.compile(r"\ballerg\w*", re.IGNORECASE),
    "overdose": re.compile(r"\boverdos\w*", re.IGNORECASE),
    "fatal": re.compile(r"\b(?:fatal|life-threatening)\b", re.IGNORECASE),
    "prohibited": re.compile(r"\bprohibit\w*", re.IGNORECASE),
    "mandatory": re.compile(r"\b(?:mandatory|required|compulsory)\b", re.IGNORECASE),
    "risk": re.compile(r"\brisks?\b", re.IGNORECASE),
}


def warning_terms(text: str) -> set:
    return {name for name, pattern in _WARNING_PATTERNS.items() if pattern.search(text or "")}


# ---------------------------------------------------------------------------
# Value extraction (dates, times, phones, money, quantities, numbers)
# ---------------------------------------------------------------------------

_MONTHS = {
    name: index
    for index, names in enumerate(
        (("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"),
         ("may",), ("jun", "june"), ("jul", "july"), ("aug", "august"),
         ("sep", "sept", "september"), ("oct", "october"), ("nov", "november"),
         ("dec", "december")),
        start=1,
    )
    for name in names
}
_MONTH_RE = "(" + "|".join(sorted(_MONTHS, key=len, reverse=True)) + r")\.?"
_DATE_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_DATE_NUMERIC = re.compile(r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4}|\d{2})\b")
_DATE_DAY_MONTH = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+{_MONTH_RE},?\s+(\d{{4}})\b", re.IGNORECASE)
_DATE_MONTH_DAY = re.compile(rf"\b{_MONTH_RE}\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.IGNORECASE)
_TIME_AMPM = re.compile(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*([ap])\.?\s?m\b\.?", re.IGNORECASE)
_TIME_24H = re.compile(r"\b([01]?\d|2[0-3]):([0-5]\d)\b")
_PHONE = re.compile(r"(?<![\w.])\+?\d[\d \t().-]{5,}\d(?![\w])")
_MONEY_BEFORE = re.compile(r"(?:\brs\.?|\binr\b|₹|\$)\s*(\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)
_MONEY_AFTER = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(?:/-\s*)?(?:rupees|rs\b|inr\b)", re.IGNORECASE)
_STRICT_UNITS = {
    "mg": "mg", "mcg": "mcg", "µg": "mcg", "ug": "mcg", "g": "g", "gm": "g", "kg": "kg",
    "ml": "ml", "l": "l", "iu": "iu", "unit": "unit", "units": "unit", "%": "%",
    "mmhg": "mmhg", "bpm": "bpm", "mmol": "mmol", "mg/dl": "mg/dl",
}
_QUANTITY = re.compile(
    r"(\d+(?:\.\d+)?)\s*(mg/dl|mmhg|mmol|mcg|µg|ug|mg|gm|kg|ml|iu|units?|bpm|%|g|l)(?![A-Za-z])",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?:\.\d+)?(?![\d])|(?<![\d.])\d+(?:\.\d+)?(?![\d])")


def _norm_number(text: str) -> str:
    value = text.replace(",", "")
    if "." in value:
        value = value.rstrip("0").rstrip(".")
    value = value.lstrip("0") or "0"
    return "0" + value if value.startswith(".") else value


def _year(value: str) -> int:
    year = int(value)
    return year + 2000 if year < 100 else year


def _valid_date(year, month, day):
    return 1 <= month <= 12 and 1 <= day <= 31 and 1900 <= year <= 2200


@dataclass
class Values:
    dates: list = field(default_factory=list)        # list of frozensets of (y, m, d) candidates
    times: set = field(default_factory=set)          # minutes after midnight
    phones: set = field(default_factory=set)         # digit strings
    money: set = field(default_factory=set)          # normalised amounts
    quantities: set = field(default_factory=set)     # (amount, unit)
    numbers: set = field(default_factory=set)        # every standalone number (not in dates/phones)

    def is_empty(self):
        return not (self.dates or self.times or self.phones or self.money or self.quantities or self.numbers)


def _mask(text, match):
    start, end = match.span()
    return text[:start] + " " * (end - start) + text[end:]


def extract_values(text: str) -> Values:
    values = Values()
    work = strip_labels(text or "")

    def consume(pattern, handler):
        nonlocal work
        for match in list(pattern.finditer(work)):
            if handler(match):
                work = _mask(work, match)

    def iso(match):
        y, m, d = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if _valid_date(y, m, d):
            values.dates.append(frozenset({(y, m, d)}))
            return True
        return False

    def numeric(match):
        a, b, y = int(match.group(1)), int(match.group(2)), _year(match.group(3))
        candidates = {(y, m, d) for d, m in ((a, b), (b, a)) if _valid_date(y, m, d)}
        if candidates:
            values.dates.append(frozenset(candidates))
            return True
        return False

    def day_month(match):
        d, m, y = int(match.group(1)), _MONTHS[match.group(2).lower()], int(match.group(3))
        if _valid_date(y, m, d):
            values.dates.append(frozenset({(y, m, d)}))
            return True
        return False

    def month_day(match):
        m, d, y = _MONTHS[match.group(1).lower()], int(match.group(2)), int(match.group(3))
        if _valid_date(y, m, d):
            values.dates.append(frozenset({(y, m, d)}))
            return True
        return False

    consume(_DATE_ISO, iso)
    consume(_DATE_NUMERIC, numeric)
    consume(_DATE_DAY_MONTH, day_month)
    consume(_DATE_MONTH_DAY, month_day)

    def phone(match):
        digits = re.sub(r"\D", "", match.group(0))
        if len(digits) >= 7:
            values.phones.add(digits)
            return True
        return False

    consume(_PHONE, phone)
    values.numbers = {_norm_number(item) for item in _NUMBER.findall(work)}

    def ampm(match):
        hour, minute = int(match.group(1)), int(match.group(2) or 0)
        if not 1 <= hour <= 12 or minute > 59:
            return False
        hour = hour % 12 + (12 if match.group(3).lower() == "p" else 0)
        values.times.add(hour * 60 + minute)
        return True

    def clock(match):
        values.times.add(int(match.group(1)) * 60 + int(match.group(2)))
        return True

    consume(_TIME_AMPM, ampm)
    consume(_TIME_24H, clock)

    def money(match):
        values.money.add(_norm_number(match.group(1)))
        return True

    consume(_MONEY_BEFORE, money)
    consume(_MONEY_AFTER, money)

    def quantity(match):
        unit = match.group(2).lower()
        values.quantities.add((_norm_number(match.group(1)), _STRICT_UNITS.get(unit, unit)))
        return True

    consume(_QUANTITY, quantity)
    return values


def _value_problems(claim: Values, support: Values) -> list[str]:
    problems = []
    support_dates = set().union(*support.dates) if support.dates else set()
    for candidates in claim.dates:
        if not candidates & support_dates:
            problems.append("date")
    for minutes in claim.times:
        if minutes not in support.times:
            problems.append("time")
    for digits in claim.phones:
        if digits not in support.phones:
            problems.append("phone")
    for amount in claim.money:
        if amount not in support.money and amount not in support.numbers:
            problems.append("money")
    for quantity in claim.quantities:
        if quantity not in support.quantities:
            problems.append("quantity")
    # A plain number is accepted only as a whole number of the passage, never as a
    # fragment of a longer number, phone number or date.
    accepted_numbers = support.numbers | support.money | {amount for amount, _ in support.quantities}
    for number in claim.numbers - {amount for amount, _ in claim.quantities} - claim.money:
        if number not in accepted_numbers:
            problems.append("number")
    return problems


# ---------------------------------------------------------------------------
# Entities
# ---------------------------------------------------------------------------

_GENERIC_CAPITALISED = frozenset(
    "a an the this that these those it its i we you he she they for and or but if in on at "
    "to from with by of as is are be yes no not note source sources rs inr am pm dr mr mrs ms "
    "prof st please also however each all any per hospital".split()
)
_CAPITALISED = re.compile(r"\b(?:[A-Z][a-z][A-Za-z'’-]*|[A-Z]{2,}[a-z]?)\b")


@lru_cache(maxsize=1)
def _medical_term_patterns():
    try:
        import medical_highlighting as terms_module
    except Exception:  # optional dependency
        return None, None
    insensitive = [term for group in ("DRUG_TERMS", "DISEASE_TERMS", "SYMPTOM_TERMS", "PROCEDURE_TERMS", "TEST_TERMS")
                   for term in getattr(terms_module, group, ()) if isinstance(term, str)]
    sensitive = [term for group in ("DRUG_ABBREVIATIONS", "DISEASE_ABBREVIATIONS", "PROCEDURE_ABBREVIATIONS", "TEST_ABBREVIATIONS")
                 for term in getattr(terms_module, group, ()) if isinstance(term, str)]

    def build(items, flags):
        if not items:
            return None
        ordered = sorted({item for item in items if item.strip()}, key=len, reverse=True)
        return re.compile(r"(?<![A-Za-z])(?:" + "|".join(re.escape(item) for item in ordered) + r")(?![A-Za-z])", flags)

    return build(insensitive, re.IGNORECASE), build(sensitive, 0)


def medical_terms(text: str) -> set:
    insensitive, sensitive = _medical_term_patterns()
    found = set()
    if insensitive is not None:
        found |= {match.group(0).lower() for match in insensitive.finditer(text or "")}
    if sensitive is not None:
        found |= {match.group(0) for match in sensitive.finditer(text or "")}
    return found


def capitalised_entities(text: str) -> set:
    entities = set()
    for sentence in split_sentences(text):
        for clause in re.split(r"[:;]\s+", _clean_markdown(sentence)):
            tokens = list(_CAPITALISED.finditer(clause))
            for match in tokens:
                if match.start() == len(clause) - len(clause.lstrip()):
                    continue  # first word of a sentence / clause
                word = match.group(0)
                if word.lower().strip("'’") in _GENERIC_CAPITALISED:
                    continue
                entities.add(word)
    return entities


def _appears(term: str, support: str) -> bool:
    variants = {term, term.rstrip("s"), term + "s"}
    return any(
        re.search(r"(?<![A-Za-z])" + re.escape(variant) + r"(?![A-Za-z])", support, re.IGNORECASE)
        for variant in variants if variant
    )


# ---------------------------------------------------------------------------
# Claim checking
# ---------------------------------------------------------------------------

def _best_support_sentence(sentence: str, support_sentences: list[str]):
    words = content_words(sentence)
    best, best_score, overlapping = None, 0.0, []
    for candidate in support_sentences:
        shared = words & content_words(candidate)
        if not shared:
            continue
        if len(shared) >= 2 or len(words) <= 2:
            overlapping.append(candidate)
        score = len(shared) / max(1, len(words))
        if score > best_score:
            best, best_score = candidate, score
    return best, best_score, overlapping


def claim_problems(claim: str, support: str, *, check_entities=True, ignore_values=None,
                   ignore_terms=None) -> list[str]:
    """Problems (reason codes) of one claim against its supporting passage text."""
    text = _clean_markdown(strip_labels(claim))
    problems = []
    claim_values = extract_values(text)
    if ignore_values is not None:
        claim_values.numbers -= ignore_values.numbers
        claim_values.money -= ignore_values.money
        claim_values.times -= ignore_values.times
        claim_values.phones -= ignore_values.phones
        claim_values.quantities -= ignore_values.quantities
    problems.extend(f"value_{kind}" for kind in _value_problems(claim_values, extract_values(support)))
    for term in medical_terms(text) - set(ignore_terms or ()):
        if not _appears(term, support):
            problems.append("medical_term_missing")
    if check_entities:
        for entity in capitalised_entities(text):
            if not _appears(entity, support):
                problems.append("entity_missing")
    support_sentences = split_sentences(support)
    for sentence in split_sentences(text):
        best, score, overlapping = _best_support_sentence(sentence, support_sentences)
        if best is None:
            continue
        claim_negations = negations(sentence)
        if negations(best) - claim_negations:
            problems.append("negation_dropped")
        overlapping_negations = set().union(*(negations(item) for item in overlapping)) if overlapping else set()
        if claim_negations - overlapping_negations - negations(best):
            problems.append("negation_added")
        if warning_terms(best) - warning_terms(sentence):
            problems.append("warning_omitted")
    return sorted(set(problems))


@dataclass
class CondensedCheck:
    ok: bool
    reasons: list = field(default_factory=list)   # reason codes only (safe to log)


_HEADING = re.compile(r"^\s*(?:#+\s.*|\*\*[^*]+\*\*:?|[A-Z][A-Za-z /&-]{0,40}:)\s*$")


def check_condensed_context(condensed: str, passages: dict) -> CondensedCheck:
    condensed = normalise_citation_brackets(condensed)
    if not condensed or condensed.strip() == NO_RELEVANT_CONTEXT:
        return CondensedCheck(False, ["no_relevant_context"])
    index = _LabelIndex(passages)
    lines = [line for line in condensed.splitlines() if line.strip() and not _HEADING.match(line)]
    if not lines:
        return CondensedCheck(False, ["empty"])
    reasons = []
    for line in lines:
        labels = labels_in(line)
        if not labels:
            reasons.append("uncited_line")
            continue
        cited = set()
        for label in labels:
            resolved = index.resolve(label)
            if not resolved:
                reasons.append("unknown_citation")
            cited |= resolved
        if not cited:
            continue
        support = "\n".join(passages[citation] for citation in sorted(cited))
        reasons.extend(claim_problems(line, support))
    return CondensedCheck(not reasons, sorted(set(reasons)))


# ---------------------------------------------------------------------------
# Final answer validation
# ---------------------------------------------------------------------------

@dataclass
class AnswerCheck:
    answer: str
    cited_documents: list = field(default_factory=list)
    unknown_labels: list = field(default_factory=list)
    unsupported_claims: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def _snippet(text, limit=90):
    text = re.sub(r"\s+", " ", _clean_markdown(strip_labels(text))).strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def validate_answer(answer: str, documents, *, question: str = "", extra_support: str = "") -> AnswerCheck:
    """Clean and check a final answer against the documents it was generated from.

    ``extra_support`` is trusted non-document context (e.g. the patient's own record
    excerpt) that may support uncited sentences.
    """
    answer = normalise_citation_brackets(answer)
    documents = list(documents or [])
    passages = passages_from_documents(documents)
    index = _LabelIndex(passages)
    unknown = []

    def rewrite(match):
        kept = []
        for part in _label_parts(match.group(2)):
            if index.resolve(part):
                kept.append(part)
            else:
                unknown.append(part)
        if not kept:
            return ""
        if len(kept) == len(_label_parts(match.group(2))):
            return match.group(0)
        return f"{match.group(1)}[Source: {'; '.join(kept)}]"

    cleaned = _SOURCE_LABEL_WITH_SPACE.sub(rewrite, answer or "")

    cited_citations = set()
    for label in labels_in(cleaned):
        cited_citations |= index.resolve(label)
    cited_documents, seen = [], set()
    for document in documents:
        citation = document.metadata.get("citation")
        key = (citation, document.page_content)
        if citation in cited_citations and key not in seen:
            seen.add(key)
            cited_documents.append(document)

    question_values = extract_values(question)
    question_terms = medical_terms(question)
    all_cited_support = "\n".join(passages[c] for c in sorted(cited_citations))
    fallback_support = "\n".join(item for item in (all_cited_support, extra_support) if item)
    unsupported = []
    for line in cleaned.splitlines():
        line_labels = labels_in(line)
        for sentence in split_sentences(line):
            body = _clean_markdown(strip_labels(sentence))
            claim_values = extract_values(body)
            if claim_values.is_empty() and not medical_terms(body):
                continue
            own_labels = labels_in(sentence) or line_labels
            citations = set()
            for label in own_labels:
                citations |= index.resolve(label)
            support = (
                "\n".join(passages[c] for c in sorted(citations)) + ("\n" + extra_support if extra_support else "")
                if citations else fallback_support
            )
            problems = claim_problems(
                body, support, check_entities=False,
                ignore_values=question_values, ignore_terms=question_terms,
            )
            problems = [p for p in problems if p.startswith("value_") or p == "medical_term_missing"]
            if problems:
                unsupported.append(_snippet(sentence))

    warnings = []
    if unknown:
        warnings.append(f"Removed {len(unknown)} citation(s) that did not match a retrieved document.")
    if documents and not cited_documents:
        warnings.append("The answer did not cite any retrieved document.")
    if unsupported:
        warnings.append(
            f"{len(unsupported)} statement(s) contain values or medical terms not found in the cited sources."
        )
    return AnswerCheck(cleaned, cited_documents, unknown, unsupported, warnings)


# ---------------------------------------------------------------------------
# Evidence strength
# ---------------------------------------------------------------------------

def _source_name(document) -> str:
    metadata = document.metadata or {}
    return str(metadata.get("source_name") or re.split(r",\s*p\.\s*\d+$", str(metadata.get("citation", "")))[0])


def evidence_summary(check: AnswerCheck | None, *, basis: str, max_distance: float | None = None,
                     extra_warnings=(), extra_sources: int = 0) -> dict:
    """Rule-based evidence indicator.

    strength: "none" when nothing is cited; otherwise points are added for
    2+ distinct sources (+2) or one source (+1), a close best match
    (relevance = 1 - dense_distance / RAG_MAX_DISTANCE; >= 0.6: +1, <= 0.2: -1) and
    subtracted for unsupported statements (-2) or removed citations (-1).
    >= 3 points -> strong, 1-2 -> moderate, <= 0 -> weak.
    ``extra_sources`` counts trusted non-document sources (the patient's own record).
    """
    warnings = list(extra_warnings)
    if check is None:
        return {"strength": "none", "sources": 0, "passages": 0, "best_relevance": None,
                "basis": basis, "warnings": warnings, "unsupported_claims": []}
    warnings = check.warnings + warnings
    cited = check.cited_documents
    sources = len({_source_name(document) for document in cited}) + max(0, int(extra_sources))
    if extra_sources and not cited:
        warnings = [w for w in warnings if w != "The answer did not cite any retrieved document."]
    best_relevance = None
    if max_distance:
        distances = [
            float(document.metadata["dense_distance"])
            for document in cited
            if isinstance((document.metadata or {}).get("dense_distance"), (int, float))
        ]
        if distances:
            best_relevance = round(max(0.0, min(1.0, 1 - min(distances) / max_distance)), 3)
    if not sources:
        strength = "none"
    else:
        points = 2 if sources >= 2 else 1
        if best_relevance is not None:
            if best_relevance >= 0.6:
                points += 1
            elif best_relevance <= 0.2:
                points -= 1
        if check.unsupported_claims:
            points -= 2
        if check.unknown_labels:
            points -= 1
        strength = "strong" if points >= 3 else "moderate" if points >= 1 else "weak"
    return {
        "strength": strength,
        "sources": sources,
        "passages": len(cited),
        "best_relevance": best_relevance,
        "basis": basis,
        "warnings": warnings,
        "unsupported_claims": list(check.unsupported_claims),
    }
