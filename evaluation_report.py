"""PDF report for a RAG evaluation results file (fpdf2; charts drawn with PDF primitives).

``build_report_pdf(result)`` renders only what is in the results dict produced by
``evaluation_service.run_evaluation`` - no number is computed or invented here other
than formatting. Unicode text uses Arial from the Windows font folder when present;
otherwise the core Helvetica font is used and text is reduced to Latin-1.
"""

from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path

from fpdf import FPDF
from fpdf.enums import XPos, YPos
from fpdf.fonts import FontFace

import evaluation_service as es

HYBRID_RGB = (37, 125, 224)    # categorical slot 1 (blue)
DENSE_RGB = (244, 114, 48)     # categorical slot 2 (orange)
ANSWER_RGB = (0, 150, 120)     # categorical slot 3 (aqua, darkened for print)
TEXT_RGB = (25, 25, 25)
MUTED_RGB = (102, 102, 102)
GRID_RGB = (225, 228, 232)
HEAD_RGB = (20, 77, 94)        # admin sidebar teal

_FONT_CANDIDATES = [
    ("arial.ttf", "arialbd.ttf", "ariali.ttf"),
    ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf"),
]
_ASCII_MAP = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-",
    "\u2212": "-", "\u2022": "-", "\u2026": "...", "\u20b9": "Rs.", "\u2265": ">=", "\u2264": "<=",
    "\u00d7": "x", "\u2192": "->",
}


def pct(value) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def num(value, digits=3, unit="") -> str:
    return "n/a" if value is None else f"{value:.{digits}f}{unit}"


def _font_dirs():
    windir = os.environ.get("WINDIR") or os.environ.get("SystemRoot") or r"C:\Windows"
    return [Path(windir) / "Fonts", Path("/usr/share/fonts/truetype/dejavu")]


class ReportPDF(FPDF):
    def __init__(self, title_line: str):
        super().__init__(orientation="P", unit="mm", format="A4")
        self.title_line = title_line
        self.unicode = False
        self.family = "Helvetica"
        for regular, bold, italic in _FONT_CANDIDATES:
            for folder in _font_dirs():
                if (folder / regular).exists() and (folder / bold).exists():
                    self.add_font("Body", "", str(folder / regular))
                    self.add_font("Body", "B", str(folder / bold))
                    if (folder / italic).exists():
                        self.add_font("Body", "I", str(folder / italic))
                    else:
                        self.add_font("Body", "I", str(folder / regular))
                    self.family, self.unicode = "Body", True
                    break
            if self.unicode:
                break
        self.set_auto_page_break(True, margin=16)
        self.set_margins(15, 15, 15)
        self.alias_nb_pages()

    def clean(self, text) -> str:
        text = unicodedata.normalize("NFC", str(text if text is not None else ""))
        text = re.sub(r"[\ue000-\uf8ff]", "\u2022", text)          # PDF bullet glyphs (private use)
        text = "".join(ch for ch in text if ord(ch) <= 0xFFFF and (ch in "\n\t" or unicodedata.category(ch)[0] != "C"))
        if not self.unicode:
            for src, dst in _ASCII_MAP.items():
                text = text.replace(src, dst)
            text = text.encode("latin-1", "replace").decode("latin-1")
        return text

    def header(self):
        if self.page_no() == 1:
            return
        self.set_font(self.family, "", 7)
        self.set_text_color(*MUTED_RGB)
        self.cell(0, 5, self.clean(self.title_line), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(1)

    def footer(self):
        self.set_y(-12)
        self.set_font(self.family, "", 7)
        self.set_text_color(*MUTED_RGB)
        self.cell(0, 5, f"Page {self.page_no()}/{{nb}}", align="C")

    # -- text helpers -----------------------------------------------------
    def h1(self, text):
        self.set_font(self.family, "B", 15)
        self.set_text_color(*HEAD_RGB)
        self.multi_cell(0, 7, self.clean(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(1)

    def h2(self, text):
        if self.get_y() > 250:
            self.add_page()
        self.ln(3)
        self.set_font(self.family, "B", 12)
        self.set_text_color(*HEAD_RGB)
        self.cell(0, 7, self.clean(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_draw_color(*HEAD_RGB)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(2)

    def para(self, text, size=9, style=""):
        self.set_font(self.family, style, size)
        self.set_text_color(*TEXT_RGB)
        self.multi_cell(0, size * 0.5, self.clean(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(1)

    def bullets(self, lines, size=8.5):
        self.set_font(self.family, "", size)
        self.set_text_color(*TEXT_RGB)
        marker = "\u2022" if self.unicode else "-"
        for line in lines:
            self.set_x(self.l_margin + 2)
            self.multi_cell(0, size * 0.48, self.clean(f"{marker} {line}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(1)

    def grid(self, headings, rows, widths, size=7.5, align=None):
        self.set_font(self.family, "", size)
        self.set_text_color(*TEXT_RGB)
        self.set_draw_color(*GRID_RGB)
        heading_style = FontFace(emphasis="BOLD", color=(255, 255, 255), fill_color=HEAD_RGB)
        with self.table(col_widths=widths, headings_style=heading_style, line_height=size * 0.5,
                        text_align=align or "LEFT", borders_layout="HORIZONTAL_LINES",
                        width=sum(widths), align="LEFT", padding=1) as table:
            row = table.row()
            for heading in headings:
                row.cell(self.clean(heading))
            for values in rows:
                row = table.row()
                for value in values:
                    row.cell(self.clean(value))
        self.ln(2)

    # -- charts -------------------------------------------------------------
    def legend(self, series):
        x, y = self.l_margin, self.get_y()
        self.set_font(self.family, "", 7.5)
        for name, rgb in series:
            self.set_fill_color(*rgb)
            self.rect(x, y + 1, 3.5, 3.5, style="F")
            self.set_xy(x + 4.5, y)
            self.set_text_color(*TEXT_RGB)
            width = self.get_string_width(self.clean(name)) + 2
            self.cell(width, 5.5, self.clean(name))
            x += width + 8
        self.set_xy(self.l_margin, y + 7)

    def hbar_chart(self, title, groups, series, *, label_width=52, max_value=1.0, formatter=pct):
        """groups: [(label, [value per series])]; values None are drawn as 'n/a'."""
        bar_h, gap = 3.6, 0.6
        group_h = len(series) * (bar_h + gap) + 3
        needed = 14 + len(groups) * group_h
        if self.get_y() + needed > self.h - 18:
            self.add_page()
        self.set_font(self.family, "B", 9)
        self.set_text_color(*TEXT_RGB)
        self.cell(0, 6, self.clean(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.legend(series)
        x0 = self.l_margin + label_width
        plot_w = self.w - self.r_margin - x0 - 16
        top = self.get_y()
        self.set_draw_color(*GRID_RGB)
        for tick in range(0, 5):
            tx = x0 + plot_w * tick / 4
            self.line(tx, top, tx, top + len(groups) * group_h)
        y = top
        for label, values in groups:
            self.set_font(self.family, "", 7.5)
            self.set_text_color(*TEXT_RGB)
            self.set_xy(self.l_margin, y + (group_h - 3) / 2 - 2)
            self.cell(label_width - 2, 4, self.clean(label), align="R")
            for index, (name, rgb) in enumerate(series):
                value = values[index] if index < len(values) else None
                by = y + index * (bar_h + gap)
                if value is not None and max_value:
                    width = max(0.4, plot_w * min(value, max_value) / max_value)
                    self.set_fill_color(*rgb)
                    self.rect(x0, by, width, bar_h, style="F")
                else:
                    width = 0
                self.set_xy(x0 + width + 1, by - 0.3)
                self.set_font(self.family, "", 6.5)
                self.set_text_color(*MUTED_RGB)
                self.cell(14, bar_h + 0.6, formatter(value))
            y += group_h
        self.set_draw_color(*MUTED_RGB)
        self.line(x0, top, x0, y - 3)
        self.set_xy(self.l_margin, y + 1)

    def vbar_chart(self, title, items, *, unit="s", rgb=ANSWER_RGB, height=45):
        """items: [(label, value)] - one bar per item, single series."""
        if self.get_y() + height + 25 > self.h - 18:
            self.add_page()
        self.set_font(self.family, "B", 9)
        self.set_text_color(*TEXT_RGB)
        self.cell(0, 6, self.clean(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        values = [v for _, v in items if v is not None]
        top_value = max(values) if values else 1.0
        top_value = top_value if top_value > 0 else 1.0
        x0 = self.l_margin + 10
        plot_w = self.w - self.r_margin - x0
        top = self.get_y() + 2
        base = top + height
        self.set_draw_color(*GRID_RGB)
        self.set_font(self.family, "", 6)
        self.set_text_color(*MUTED_RGB)
        for tick in range(0, 5):
            value = top_value * tick / 4
            ty = base - height * tick / 4
            self.line(x0, ty, x0 + plot_w, ty)
            self.set_xy(self.l_margin - 2, ty - 2)
            self.cell(11, 4, f"{value:.1f}{unit}", align="R")
        slot = plot_w / max(1, len(items))
        bar_w = max(0.6, slot - 0.6)
        for index, (label, value) in enumerate(items):
            bx = x0 + index * slot + 0.3
            if value is not None:
                bh = height * value / top_value
                self.set_fill_color(*rgb)
                self.rect(bx, base - bh, bar_w, bh, style="F")
            with self.rotation(90, bx + bar_w / 2 + 1, base + 9):
                self.set_xy(bx + bar_w / 2 + 1 - 8, base + 9 - 1.2)
                self.set_font(self.family, "", 5)
                self.cell(8, 2.4, self.clean(label), align="R")
        self.set_xy(self.l_margin, base + 12)


# ---------------------------------------------------------------------------
# Report sections
# ---------------------------------------------------------------------------

def _limitations(result) -> list[str]:
    answers = result.get("answers")
    lines = [
        f"Small, self-labelled dataset ({result['dataset']['questions']} questions written by the project team "
        "from the same six PDFs that are indexed). It measures this corpus only and is not a benchmark; "
        "with this sample size one question changes a rate by about "
        f"{100 / max(1, result['dataset']['questions']):.1f} percentage points.",
        "Relevance is judged at page level: a chunk counts as relevant when its page is a labelled page, "
        "even if the chunk is a different part of that page.",
        "Answer correctness is keyword-based (all key facts present, with listed alternatives). It can "
        "reject a correct paraphrase or accept an answer that also contains wrong statements.",
        "Faithfulness uses the app's own rule-based validator (answer_validation): it checks numbers, "
        "dates and medical terms against cited passages, not full semantic entailment.",
        "LLM output is non-deterministic and provider-dependent (Gemini primary, Groq fallback); re-runs "
        "can give different answers. Free-tier rate limits force pacing and can cause errors or fallbacks.",
        "Timings depend on this machine's load and network; the retrieval timings include the query "
        "embedding on CPU, and the first queries of a run also pay one-off cache building (index snapshot, "
        "BM25 index), which inflates the mean and p95 - the median is the better typical value.",
        "The corpus has no fee amounts and only masked phone numbers, so those categories test policy "
        "text and the handling of masked values rather than real fee/contact data.",
    ]
    if not answers:
        lines.append("This run evaluated retrieval only; no answer-level metrics are reported.")
    elif answers.get("carried_over"):
        lines.append(f"Answer metrics are carried over from the full run at {answers.get('run_at')} "
                     "(same dataset hash); retrieval metrics are from this run.")
    return lines


def _conclusion(result) -> list[str]:
    app_mode = result["app_mode"]
    other = "dense" if app_mode == "hybrid" else "hybrid"
    a = result["retrieval"][app_mode]["summary"]
    b = result["retrieval"][other]["summary"]
    lines = [
        f"The application runs {app_mode} retrieval. On {a['questions']} questions it retrieved a relevant "
        f"page in the top {a['k']} for {a['correct_retrievals']} questions (hit rate {pct(a['hit_rate'])}, "
        f"MRR {num(a['mrr'])}, recall@{a['k']} {pct(a['recall'])}, precision@{a['k']} {pct(a['precision'])}).",
        f"{other.capitalize()} retrieval on the same questions: hit rate {pct(b['hit_rate'])}, MRR {num(b['mrr'])}, "
        f"recall@{b['k']} {pct(b['recall'])}, precision@{b['k']} {pct(b['precision'])}.",
    ]
    answers = (result.get("answers") or {}).get("summary")
    if answers:
        lines.append(
            f"Answers: {answers['answer_correct']}/{answers['questions']} correct "
            f"({pct(answers['answer_correctness_all'])} of all questions; "
            f"{pct(answers['answer_correctness_completed'])} of the {answers['completed']} completed), "
            f"citation accuracy {pct(answers['citation_accuracy_all'])} of all questions, faithfulness "
            f"{pct(answers['faithfulness'])} of {answers['faithfulness_applicable']} answers where it applies, "
            f"{answers['errors']} error(s), {answers['declined']} decline(s). Mean response time "
            f"{num(answers['response_seconds_mean'], 2, ' s')} (p95 {num(answers['response_seconds_p95'], 2, ' s')}).")
    else:
        lines.append("Answer accuracy was not measured in this run (retrieval-only).")
    lines.append("Retrieval accuracy (is the right page found?) and answer accuracy (does the final "
                 "answer state the facts?) are reported separately; a retrieval hit does not guarantee "
                 "a correct answer.")
    return lines


def build_report_pdf(result: dict) -> bytes:
    pdf = ReportPDF(f"{es.PROJECT_TITLE} - RAG evaluation report")
    pdf.add_page()
    cfg = result["config"]
    app_mode = result["app_mode"]
    dense = result["retrieval"]["dense"]["summary"]
    hybrid = result["retrieval"]["hybrid"]["summary"]
    answers = result.get("answers") or None
    asum = (answers or {}).get("summary")
    k = hybrid["k"]

    pdf.h1(es.PROJECT_TITLE)
    pdf.para(f"{es.HOSPITAL_NAME} assistant - RAG Evaluation Report", size=11, style="B")
    pdf.para(
        f"Run {result['run_id']} ({'retrieval + answers' if result['run_type'] == 'full' else 'retrieval only'}), "
        f"started {result['started_at']}, finished {result['finished_at']} (UTC). "
        f"Dataset {result['dataset']['path']} sha256 {result['dataset']['sha256'][:16]}..., "
        f"{result['dataset']['questions']} questions"
        + (f" (limited from {result['dataset']['total_in_file']})" if result.get("limit") else "") + ". "
        f"The application's configured retrieval mode is {app_mode.upper()} "
        f"({'BM25 + FAISS fused with Reciprocal Rank Fusion' if app_mode == 'hybrid' else 'FAISS dense only'}).",
        size=8.5)

    pdf.h2("1. Key results")
    pdf.bullets(_conclusion(result))

    pdf.h2("2. Evaluation methodology")
    pdf.bullets([
        f"Corpus: {cfg.get('hospital_chunks')} hospital chunks from six PDFs in data/documents "
        f"(index holds {cfg.get('index_vectors')} vectors in total; only hospital scope is evaluated). "
        f"Chunk size {cfg.get('chunk_size')} characters, overlap {cfg.get('chunk_overlap')}.",
        f"Embeddings: {cfg.get('embedding_model')} (384-d, unit length); vector store: {cfg.get('vector_store')}.",
        f"Dense mode: FAISS ranks every hospital chunk by squared L2 distance; chunks with distance above "
        f"RAG_MAX_DISTANCE = {cfg.get('max_distance')} are discarded; top k = {k}.",
        f"Hybrid mode (application default, RAG_HYBRID=1): BM25 top {cfg.get('bm25_top_k')} and the dense ranking are "
        f"fused with Reciprocal Rank Fusion (rrf_k = {cfg.get('rrf_k')}). The same distance gate applies, except "
        f"a BM25 match with coverage >= {cfg.get('bm25_min_coverage')} and score >= {cfg.get('bm25_min_score')} "
        f"may be kept up to {cfg.get('bm25_rescue_margin')} beyond the threshold.",
        "Both modes call the application's own retrieval.scoped_hybrid_search (what UserScopedRetriever uses "
        "for hospital scope) with the hybrid flag set explicitly, so evaluating dense mode never changes the "
        "running app's configuration.",
        f"Answers: rag_engine.answer_with_rag, the same function the chat uses (routing, retrieval, optional "
        f"context condensation, answer generation, citation validation). LLM: {cfg.get('llm_primary')} primary "
        f"(model {cfg.get('gemini_model')}), Groq fallback (model {cfg.get('groq_model')}). Questions were paced "
        f"{cfg.get('pace_seconds')} s apart for the free-tier rate limits.",
        f"Hit rate@{k}: share of questions with at least one relevant chunk in the top {k}. A chunk is relevant "
        "when its (document, page) is an expected or alternative source page.",
        f"Precision@{k}: relevant chunks in the top {k} divided by {k}. Recall@{k}: distinct expected pages found "
        f"divided by expected pages. MRR: mean of 1/rank of the first relevant chunk (0 if none).",
        "Answer correctness: every key fact (with listed alternatives) appears in the answer, ignoring case, "
        "whitespace, markdown, dash and quote style.",
        "Citation accuracy: the answer cites at least one relevant page and the validator removed no citation "
        "(so every remaining citation points to a passage retrieved for that answer).",
        "Faithfulness: only for produced answers (not errors or declines); faithful when the answer cites at least "
        "one retrieved document and answer_validation reports zero unsupported claims.",
        "Response time: wall-clock answer_with_rag time. Generation time = response time minus the time the "
        "pipeline held the index lock for retrieval. Rates are given over all questions (errors count as failures) "
        "and over completed questions.",
    ])

    pdf.h2("3. Dataset")
    ds = result["dataset"]
    ver = ds["passage_verification"]
    pdf.para(
        f"{ds['questions']} questions over {len(ds['documents'])} documents; {ds['multi_passage']} need more than one "
        f"page. Every expected passage ({ver['verified']}/{ver['checked']} passages, including alternative pages) "
        "was copied verbatim from the PDF page text and is re-checked at each run: "
        f"{ver['method']}.", size=8.5)
    pdf.grid(["Category", "Questions"],
             [[es.CATEGORIES[c], str(n)] for c, n in ds["per_category"].items()], [70, 25])
    if ds.get("corpus_gaps"):
        pdf.para("Corpus gaps (stated, not filled in):", size=8.5, style="B")
        pdf.bullets(ds["corpus_gaps"], size=8)

    pdf.h2("4. Metrics")
    pdf.para(f"Retrieval (page level, k = {k}). The application uses {app_mode.upper()}.", size=8.5)
    rows = [
        [f"Hit rate@{k}", pct(dense["hit_rate"]), pct(hybrid["hit_rate"])],
        ["Hit rate@1", pct(dense["hit_rate_at_1"]), pct(hybrid["hit_rate_at_1"])],
        [f"Precision@{k}", pct(dense["precision"]), pct(hybrid["precision"])],
        [f"Recall@{k}", pct(dense["recall"]), pct(hybrid["recall"])],
        ["MRR", num(dense["mrr"]), num(hybrid["mrr"])],
        [f"All expected pages in top {k}", pct(dense["full_coverage"]), pct(hybrid["full_coverage"])],
        ["  - multi-passage questions only", pct(dense["multi_passage_full_coverage"]),
         pct(hybrid["multi_passage_full_coverage"])],
        ["Correct / incorrect retrievals", f"{dense['correct_retrievals']} / {dense['incorrect_retrievals']}",
         f"{hybrid['correct_retrievals']} / {hybrid['incorrect_retrievals']}"],
        ["Queries returning nothing", str(dense["empty_results"]), str(hybrid["empty_results"])],
        ["Retrieval time mean / p95 (ms)", f"{num(dense['latency_ms_mean'], 1)} / {num(dense['latency_ms_p95'], 1)}",
         f"{num(hybrid['latency_ms_mean'], 1)} / {num(hybrid['latency_ms_p95'], 1)}"],
    ]
    pdf.grid(["Metric", "Dense (FAISS)", "Hybrid (BM25+FAISS, RRF)"], rows, [80, 45, 55])
    if asum:
        note = " (carried over from an earlier full run)" if answers.get("carried_over") else ""
        pdf.para(f"Answer pipeline ({app_mode} retrieval, live LLM, run at {answers.get('run_at')}){note}.", size=8.5)
        pdf.grid(["Answer metric", "Value"], [
            ["Questions / completed / errors / declined",
             f"{asum['questions']} / {asum['completed']} / {asum['errors']} / {asum['declined']}"],
            ["Answer correctness (all questions)", f"{pct(asum['answer_correctness_all'])} ({asum['answer_correct']}/{asum['questions']})"],
            ["Answer correctness (completed only)", f"{pct(asum['answer_correctness_completed'])} ({asum['answer_correct']}/{asum['completed']})"],
            ["Citation accuracy (all questions)", f"{pct(asum['citation_accuracy_all'])} ({asum['citation_correct']}/{asum['questions']})"],
            ["Citation accuracy (completed only)", pct(asum["citation_accuracy_completed"])],
            ["Mean citation precision", pct(asum["citation_precision_mean"])],
            ["Faithfulness (where applicable)", f"{pct(asum['faithfulness'])} ({asum['faithful']}/{asum['faithfulness_applicable']}; "
                                                f"{asum['faithfulness_not_applicable']} not applicable)"],
            ["Response time mean / median / p95", f"{num(asum['response_seconds_mean'], 2)} / "
                                                  f"{num(asum['response_seconds_median'], 2)} / {num(asum['response_seconds_p95'], 2)} s"],
            ["Generation time mean / p95", f"{num(asum['generation_seconds_mean'], 2)} / {num(asum['generation_seconds_p95'], 2)} s"],
            ["Retrieval inside pipeline (mean)", num(asum["pipeline_retrieval_seconds_mean"], 3, " s")],
            ["LLM calls (total)", str(asum["llm_calls_total"])],
            ["Providers used (calls by question)", ", ".join(f"{k_}: {v}" for k_, v in asum["providers_used"].items()) or "none"],
            ["Routes", ", ".join(f"{k_}: {v}" for k_, v in asum["route_counts"].items())],
        ], [80, 100])
    else:
        pdf.para("No answer-level results in this file (retrieval-only run).", size=8.5)

    pdf.h2("5. Charts")
    pdf.hbar_chart(
        f"Retrieval metrics, dense vs hybrid (k = {k})",
        [(f"Hit rate@{k}", [dense["hit_rate"], hybrid["hit_rate"]]),
         ("Hit rate@1", [dense["hit_rate_at_1"], hybrid["hit_rate_at_1"]]),
         (f"Precision@{k}", [dense["precision"], hybrid["precision"]]),
         (f"Recall@{k}", [dense["recall"], hybrid["recall"]]),
         ("MRR (0-1, as %)", [dense["mrr"], hybrid["mrr"]])],
        [("Dense (FAISS)", DENSE_RGB), ("Hybrid (BM25+FAISS)", HYBRID_RGB)])
    cat_groups = []
    dcat = result["retrieval"]["dense"]["per_category"]
    hcat = result["retrieval"]["hybrid"]["per_category"]
    acat = (answers or {}).get("per_category") or {}
    series = [("Dense hit rate", DENSE_RGB), ("Hybrid hit rate", HYBRID_RGB)]
    if acat:
        series.append(("Answer correctness", ANSWER_RGB))
    for cat, label in es.CATEGORIES.items():
        if not hcat.get(cat, {}).get("questions"):
            continue
        values = [dcat[cat]["hit_rate"], hcat[cat]["hit_rate"]]
        if acat:
            values.append((acat.get(cat) or {}).get("answer_correctness"))
        cat_groups.append((f"{label} (n={hcat[cat]['questions']})", values))
    pdf.hbar_chart("Per-category accuracy", cat_groups, series)
    if answers:
        pdf.vbar_chart("Response time per question (seconds, answer pipeline; errors shown as gaps)",
                       [(r["id"], r["response_seconds"] if r["status"] != "error" else None)
                        for r in answers["rows"]])
    else:
        pdf.vbar_chart(f"Retrieval time per question ({app_mode}, milliseconds)",
                       [(r["id"], r["latency_ms"]) for r in result["retrieval"][app_mode]["rows"]],
                       unit="", rgb=HYBRID_RGB)

    pdf.h2("6. Per-category breakdown")
    cat_rows = []
    for cat, label in es.CATEGORIES.items():
        if not hcat.get(cat, {}).get("questions"):
            continue
        a = acat.get(cat) or {}
        cat_rows.append([label, str(hcat[cat]["questions"]), pct(dcat[cat]["hit_rate"]), pct(hcat[cat]["hit_rate"]),
                         pct(a.get("answer_correctness")), pct(a.get("citation_accuracy")), pct(a.get("faithfulness"))])
    pdf.grid(["Category", "n", "Dense hit", "Hybrid hit", "Answer correct", "Citation acc.", "Faithful"],
             cat_rows, [48, 10, 22, 22, 26, 24, 22])

    pdf.h2("7. Individual test results")
    pdf.para(f"Hit = relevant page in top {k}; rank = first relevant rank ({app_mode}); "
             "Ans/Cit/Faith = answer correct / citation correct / faithful (n/a = not applicable); time = response seconds.",
             size=7.5)
    rows = []
    for q in result["per_question"]:
        rd, rh = q["retrieval"].get("dense") or {}, q["retrieval"].get("hybrid") or {}
        app_row = q["retrieval"].get(app_mode) or {}
        ans = q.get("answer") or {}

        def yn(value):
            return "n/a" if value is None else ("yes" if value else "no")
        rows.append([
            q["id"], es.CATEGORIES.get(q["category"], q["category"]), q["question"],
            yn(rd.get("hit")), yn(rh.get("hit")), str(app_row.get("first_relevant_rank") or "-"),
            (ans.get("status") == "error" and "ERR") or (yn(ans.get("answer_correct")) if ans else "-"),
            yn(ans.get("citation_correct")) if ans else "-",
            yn(ans.get("faithful")) if ans else "-",
            num(ans.get("response_seconds"), 1) if ans else "-",
        ])
    pdf.grid(["ID", "Category", "Question", "Dense hit", "Hybrid hit", "Rank", "Ans", "Cit", "Faith", "Time"],
             rows, [10, 22, 70, 12, 12, 9, 10, 9, 10, 11], size=6.5)

    pdf.h2("8. Sample retrieved passages")
    app_rows = {r["id"]: r for r in result["retrieval"][app_mode]["rows"]}
    misses = [q for q in result["per_question"] if not (app_rows.get(q["id"]) or {}).get("hit")]
    hits = [q for q in result["per_question"] if (app_rows.get(q["id"]) or {}).get("hit")]
    samples = misses[:3] + hits[:max(0, 4 - len(misses[:3]))]
    if not samples:
        pdf.para("No questions in this run.")
    for q in samples:
        row = app_rows[q["id"]]
        expected = "; ".join(f"{s['document']} p.{s['page']}" for s in q["expected_sources"])
        pdf.para(f"{q['id']} ({'HIT' if row['hit'] else 'MISS'}, {app_mode}): {q['question']}", size=8.5, style="B")
        pdf.para(f"Expected: {expected}. Expected passage: \"{q['expected_passage']}\"", size=7.5)
        if not row["retrieved"]:
            pdf.para("Nothing was retrieved (all chunks were beyond the distance threshold).", size=7.5)
        for doc in row["retrieved"][:3]:
            scores = f"dense {num(doc['dense_distance'])}, bm25 {num(doc['bm25_score'], 2)}, rrf {num(doc['rrf_score'], 4)}"
            pdf.para(f"#{doc['rank']} {doc['citation']} [{'relevant' if doc['relevant'] else 'not relevant'}; {scores}]: "
                     f"{doc['snippet'][:260]}", size=7)
        ans = q.get("answer")
        if ans:
            pdf.para(f"Answer ({ans['status']}): {(ans.get('answer') or ans.get('error') or '')[:400]}", size=7)

    failed = [q for q in result["per_question"] if q.get("answer") and not q["answer"]["answer_correct"]]
    if failed:
        pdf.h2("9. Questions answered incorrectly")
        pdf.grid(["ID", "Status", "Missing key facts", "Answer / error (excerpt)"],
                 [[q["id"], q["answer"]["status"], ", ".join(q["answer"]["facts_missing"]) or "-",
                   (q["answer"].get("error") or q["answer"].get("answer") or "")[:220]] for q in failed],
                 [10, 16, 40, 114], size=6.5)

    pdf.h2("10. Limitations")
    pdf.bullets(_limitations(result))
    pdf.h2("11. Conclusion")
    pdf.bullets(_conclusion(result))
    pdf.para(f"Reproduce: .venv\\Scripts\\python.exe evaluation\\run_rag_evaluation.py"
             f"{' --retrieval-only' if result['run_type'] == 'retrieval' else ''}"
             f"{' --limit ' + str(result['limit']) if result.get('limit') else ''} "
             f"(dataset sha256 {result['dataset']['sha256']}).", size=7.5)
    return bytes(pdf.output())
