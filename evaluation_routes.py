"""Admin-only RAG evaluation dashboard + PDF report.

Wiring in app.py (after ``vectorstore``, ``UPLOAD_LOCK`` and ``audit_event`` exist)::

    import evaluation_routes
    evaluation_routes.init_evaluation(app, vectorstore_getter=lambda: vectorstore, index_lock=UPLOAD_LOCK, audit=audit_event)

Routes (admin session only; signed-in non-admins get 403, anonymous users go to "/")
-------------------------------------------------------------------------------------
GET  /admin/evaluation               dashboard (empty state when no results file exists)
GET  /admin/evaluation/status        JSON status of the background run
POST /admin/evaluation/run           start a run: mode=retrieval (no LLM) | full (Gemini/Groq)
GET  /admin/evaluation/report.pdf    PDF report built from the latest results file
GET  /admin/evaluation/results.json  the latest results file

Runs execute in one background thread at a time and use the app's own vector store
and index lock. The results file is replaced only when a run completes.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import secrets
import threading
import traceback
from functools import wraps
from pathlib import Path
from typing import Any, Callable

from flask import (Blueprint, Response, current_app, flash, jsonify, redirect, render_template,
                   request, session, url_for)
from markupsafe import Markup, escape

import evaluation_report
import evaluation_service as es

logger = logging.getLogger("evaluation_routes")

evaluation_bp = Blueprint("evaluation", __name__)
EXTENSION_KEY = "evaluation"
DEFAULT_PACE_SECONDS = 8.0

HYBRID_COLOR = "#257de0"   # categorical slot 1
DENSE_COLOR = "#f47230"    # categorical slot 2
ANSWER_COLOR = "#00b894"   # categorical slot 3
TEXT_COLOR = "#2d3748"
MUTED_COLOR = "#718096"
GRID_COLOR = "#e2e8f0"


# ---------------------------------------------------------------------------
# Background runner
# ---------------------------------------------------------------------------

class EvaluationRunner:
    """At most one evaluation thread at a time; status is kept in memory."""

    def __init__(self):
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._status = {"state": "idle", "run_type": None, "started_at": None, "finished_at": None,
                        "phase": None, "done": 0, "total": 0, "message": None, "run_id": None}

    def snapshot(self) -> dict:
        with self._lock:
            return dict(self._status)

    def running(self) -> bool:
        with self._lock:
            return self._status["state"] == "running"

    def progress(self, phase, done, total):
        with self._lock:
            self._status.update(phase=phase, done=done, total=total)

    def start(self, run_type: str, target: Callable[[Callable], dict]) -> bool:
        with self._lock:
            if self._status["state"] == "running":
                return False
            self._status = {"state": "running", "run_type": run_type, "started_at": es.utc_now(),
                            "finished_at": None, "phase": "starting", "done": 0, "total": 0,
                            "message": None, "run_id": None}
            self._thread = threading.Thread(target=self._work, args=(target,), daemon=True,
                                            name="rag-evaluation")
            self._thread.start()
            return True

    def _work(self, target):
        try:
            result = target(self.progress)
            update = {"state": "succeeded", "run_id": result.get("run_id"),
                      "message": "Evaluation finished; results saved."}
        except es.EvaluationError as exc:
            update = {"state": "failed", "message": str(exc)}
        except Exception as exc:  # reported on the dashboard, details in the server log
            logger.error("evaluation run failed: %s", "".join(traceback.format_exception_only(type(exc), exc)).strip())
            update = {"state": "failed", "message": f"Evaluation failed ({type(exc).__name__}). "
                                                    "The previous results were kept."}
        with self._lock:
            self._status.update(update, finished_at=es.utc_now())

    def join(self, timeout=None):
        thread = self._thread
        if thread is not None:
            thread.join(timeout)


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def init_evaluation(app, *, vectorstore_getter: Callable[[], Any], index_lock, audit: Callable | None = None,
                    results_dir: str | os.PathLike | None = None, dataset_path: str | os.PathLike | None = None,
                    documents_dir: str | os.PathLike | None = None, answer_fn: Callable | None = None,
                    retrieve_fn: Callable | None = None, pace_seconds: float | None = None,
                    settings_getter: Callable | None = None) -> EvaluationRunner:
    if pace_seconds is None:
        try:
            pace_seconds = float(os.getenv("EVAL_PACE_SECONDS") or DEFAULT_PACE_SECONDS)
        except ValueError:
            pace_seconds = DEFAULT_PACE_SECONDS
    runner = EvaluationRunner()
    app.extensions[EXTENSION_KEY] = {
        "vectorstore_getter": vectorstore_getter, "index_lock": index_lock, "audit": audit,
        "results_dir": Path(results_dir or es.DEFAULT_RESULTS_DIR),
        "dataset_path": Path(dataset_path or es.DEFAULT_DATASET),
        "documents_dir": Path(documents_dir or es.DEFAULT_DOCUMENTS_DIR),
        "answer_fn": answer_fn, "retrieve_fn": retrieve_fn, "pace_seconds": pace_seconds,
        "settings_getter": settings_getter, "runner": runner,
    }
    if "evaluation" not in app.blueprints:
        app.register_blueprint(evaluation_bp)
    return runner


def _ext() -> dict:
    return current_app.extensions[EXTENSION_KEY]


def _audit(action, outcome="success", target=None, detail=None):
    hook = _ext().get("audit")
    if hook is None:
        return
    try:
        hook(action, outcome, target=target, detail=detail)
    except Exception:  # audit must never break a request
        logger.exception("evaluation audit hook failed")


def csrf_token() -> str:
    token = session.get("admin_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["admin_csrf_token"] = token
    return token


def csrf_valid() -> bool:
    expected = session.get("admin_csrf_token") or ""
    supplied = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token") or ""
    return bool(expected and supplied) and hmac.compare_digest(expected.encode(), supplied.encode())


def _forbidden(message, status):
    body = (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>Not allowed</title></head>"
            f"<body style=\"font-family:'Segoe UI',sans-serif;padding:40px;color:#2d3748\">"
            f"<h1 style='color:#144d5e'>Not allowed</h1><p>{escape(message)}</p>"
            f"<p><a href='/'>Return to the home page</a></p></body></html>")
    return Response(body, status=status, mimetype="text/html")


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("admin_logged_in"):
            if session.get("user"):
                _audit("access_denied", "denied", target=request.path)
                return _forbidden("The evaluation dashboard is available to administrators only.", 403)
            return redirect("/")
        if request.method == "POST" and not csrf_valid():
            return _forbidden("Your session expired. Refresh the page and try again.", 400)
        return view(*args, **kwargs)
    return wrapped


# ---------------------------------------------------------------------------
# Inline SVG charts (CSP allows no external scripts; these need none)
# ---------------------------------------------------------------------------

def _pct(value) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def svg_hbar_chart(groups, series, *, max_value=1.0, formatter=_pct, label_width=195, title="", width=480) -> Markup:
    """groups: [(label, [value per series])]; series: [(name, color)]. Values None = n/a."""
    bar_h, gap, group_gap = 12, 3, 12
    group_h = len(series) * (bar_h + gap) - gap + group_gap
    legend_h = 24
    plot_w = width - label_width - 52
    height = legend_h + len(groups) * group_h + 6
    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" '
             f'aria-label="{escape(title)}" xmlns="http://www.w3.org/2000/svg">']
    x = 0
    for name, color in series:
        parts.append(f'<rect x="{x}" y="4" width="12" height="12" rx="3" fill="{color}"/>'
                     f'<text x="{x + 18}" y="14" font-size="12" fill="{TEXT_COLOR}">{escape(name)}</text>')
        x += 30 + 6.5 * len(name)
    x0 = label_width
    for tick in range(5):
        tx = x0 + plot_w * tick / 4
        parts.append(f'<line x1="{tx:.1f}" y1="{legend_h}" x2="{tx:.1f}" y2="{height - 6}" '
                     f'stroke="{GRID_COLOR}" stroke-width="1"/>')
    y = legend_h
    for label, values in groups:
        parts.append(f'<text x="{x0 - 8}" y="{y + (group_h - group_gap) / 2 + 4:.1f}" font-size="12" '
                     f'text-anchor="end" fill="{TEXT_COLOR}">{escape(label)}</text>')
        for index, (name, color) in enumerate(series):
            value = values[index] if index < len(values) else None
            by = y + index * (bar_h + gap)
            w = 0.0
            if value is not None and max_value:
                w = max(2.0, plot_w * min(value, max_value) / max_value)
                parts.append(f'<rect class="bar" x="{x0}" y="{by}" width="{w:.1f}" height="{bar_h}" rx="3" '
                             f'fill="{color}"><title>{escape(label)} - {escape(name)}: {formatter(value)}</title></rect>')
            parts.append(f'<text x="{x0 + w + 6:.1f}" y="{by + bar_h - 2}" font-size="11" '
                         f'fill="{MUTED_COLOR}">{formatter(value)}</text>')
        y += group_h
    parts.append(f'<line x1="{x0}" y1="{legend_h}" x2="{x0}" y2="{height - 6}" stroke="{MUTED_COLOR}"/>')
    parts.append("</svg>")
    return Markup("".join(parts))


def svg_vbar_chart(items, *, unit="s", color=ANSWER_COLOR, title="") -> Markup:
    """items: [(label, value or None)] - single series, one bar per item."""
    width, height, left, bottom, top = 480, 220, 46, 40, 10
    plot_w, plot_h = width - left - 6, height - bottom - top
    values = [v for _, v in items if v is not None]
    top_value = max(values) if values and max(values) > 0 else 1.0
    parts = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}" '
             f'xmlns="http://www.w3.org/2000/svg">']
    for tick in range(5):
        value = top_value * tick / 4
        ty = top + plot_h - plot_h * tick / 4
        parts.append(f'<line x1="{left}" y1="{ty:.1f}" x2="{width - 6}" y2="{ty:.1f}" stroke="{GRID_COLOR}"/>'
                     f'<text x="{left - 6}" y="{ty + 4:.1f}" font-size="10" text-anchor="end" '
                     f'fill="{MUTED_COLOR}">{value:.1f}{escape(unit)}</text>')
    slot = plot_w / max(1, len(items))
    bar_w = max(2.0, slot - 3)
    base = top + plot_h
    for index, (label, value) in enumerate(items):
        bx = left + index * slot + 1.5
        if value is not None:
            bh = max(1.0, plot_h * value / top_value)
            parts.append(f'<rect class="bar" x="{bx:.1f}" y="{base - bh:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" '
                         f'rx="2" fill="{color}"><title>{escape(label)}: {value:.2f}{escape(unit)}</title></rect>')
        else:
            parts.append(f'<text x="{bx + bar_w / 2:.1f}" y="{base - 4}" font-size="9" text-anchor="middle" '
                         f'fill="#c53030">x<title>{escape(label)}: error (no time)</title></text>')
        lx, ly = bx + bar_w / 2, base + 8
        parts.append(f'<text x="{lx:.1f}" y="{ly}" font-size="9" text-anchor="end" fill="{MUTED_COLOR}" '
                     f'transform="rotate(-60 {lx:.1f} {ly})">{escape(label)}</text>')
    parts.append(f'<line x1="{left}" y1="{base}" x2="{width - 6}" y2="{base}" stroke="{MUTED_COLOR}"/></svg>')
    return Markup("".join(parts))


def build_charts(result: dict) -> dict:
    dense = result["retrieval"]["dense"]["summary"]
    hybrid = result["retrieval"]["hybrid"]["summary"]
    k = hybrid["k"]
    metric_chart = svg_hbar_chart(
        [(f"Hit rate@{k}", [dense["hit_rate"], hybrid["hit_rate"]]),
         ("Hit rate@1", [dense["hit_rate_at_1"], hybrid["hit_rate_at_1"]]),
         (f"Precision@{k}", [dense["precision"], hybrid["precision"]]),
         (f"Recall@{k}", [dense["recall"], hybrid["recall"]]),
         ("MRR (0-1 shown as %)", [dense["mrr"], hybrid["mrr"]])],
        [("Dense (FAISS)", DENSE_COLOR), ("Hybrid (BM25+FAISS, RRF)", HYBRID_COLOR)],
        title="Retrieval metrics, dense vs hybrid")
    answers = result.get("answers") or {}
    dcat = result["retrieval"]["dense"]["per_category"]
    hcat = result["retrieval"]["hybrid"]["per_category"]
    acat = answers.get("per_category") or {}
    series = [("Dense hit rate", DENSE_COLOR), ("Hybrid hit rate", HYBRID_COLOR)]
    if acat:
        series.append(("Answer correctness", ANSWER_COLOR))
    groups = []
    for cat, label in es.CATEGORIES.items():
        if not hcat.get(cat, {}).get("questions"):
            continue
        values = [dcat[cat]["hit_rate"], hcat[cat]["hit_rate"]]
        if acat:
            values.append((acat.get(cat) or {}).get("answer_correctness"))
        groups.append((f"{label} (n={hcat[cat]['questions']})", values))
    category_chart = svg_hbar_chart(groups, series, title="Per-category accuracy")
    answer_chart = None
    if answers.get("summary"):
        s = answers["summary"]
        answer_chart = svg_hbar_chart(
            [("Answer correctness (all)", [s["answer_correctness_all"]]),
             ("Answer correctness (completed)", [s["answer_correctness_completed"]]),
             ("Citation accuracy (all)", [s["citation_accuracy_all"]]),
             ("Faithfulness (applicable)", [s["faithfulness"]])],
            [("Answer pipeline", ANSWER_COLOR)], title="Answer metrics")
        time_chart = svg_vbar_chart(
            [(r["id"], r["response_seconds"] if r["status"] != "error" else None) for r in answers["rows"]],
            unit="s", title="Response time per question")
        time_title = "Response time per question (s, end-to-end answer pipeline; x = error)"
    else:
        mode = result["app_mode"]
        time_chart = svg_vbar_chart([(r["id"], r["latency_ms"]) for r in result["retrieval"][mode]["rows"]],
                                    unit="ms", color=HYBRID_COLOR, title="Retrieval time per question")
        time_title = f"Retrieval time per question (ms, {mode})"
    return {"metrics": metric_chart, "categories": category_chart, "answers": answer_chart,
            "times": time_chart, "times_title": time_title}


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------

def _keys_configured() -> bool:
    return bool(os.getenv("GEMINI_API_KEY") or os.getenv("GROQ_API_KEY"))


@evaluation_bp.route("/admin/evaluation", methods=["GET"])
@admin_required
def admin_evaluation():
    ext = _ext()
    result = es.load_latest(ext["results_dir"])
    context = {"result": result, "status": ext["runner"].snapshot(), "csrf_token": csrf_token(),
               "categories": es.CATEGORIES, "project_title": es.PROJECT_TITLE,
               "llm_available": bool(ext.get("answer_fn")) or _keys_configured(),
               "dataset_name": ext["dataset_path"].name, "pace_seconds": ext["pace_seconds"]}
    if result:
        try:
            context.update(head=es.headline(result), charts=build_charts(result),
                           other_mode="dense" if result["app_mode"] == "hybrid" else "hybrid")
        except (KeyError, TypeError):
            logger.exception("evaluation results file has an unexpected shape")
            context["result"] = None
            flash("The saved results file could not be read. Run the evaluation again.", "error")
    return render_template("admin_evaluation.html", **context)


@evaluation_bp.route("/admin/evaluation/status", methods=["GET"])
@admin_required
def admin_evaluation_status():
    response = jsonify(_ext()["runner"].snapshot())
    response.headers["Cache-Control"] = "no-store"
    return response


@evaluation_bp.route("/admin/evaluation/run", methods=["POST"])
@admin_required
def admin_evaluation_run():
    ext = _ext()
    run_type = request.form.get("mode", "retrieval")
    if run_type not in es.RUN_TYPES:
        flash("Unknown evaluation type.", "error")
        return redirect(url_for("evaluation.admin_evaluation"), 303)
    if run_type == "full" and not (ext.get("answer_fn") or _keys_configured()):
        flash("A full evaluation needs GEMINI_API_KEY or GROQ_API_KEY to be configured.", "error")
        return redirect(url_for("evaluation.admin_evaluation"), 303)
    store = ext["vectorstore_getter"]()
    if store is None:
        flash("The document index is not loaded, so the evaluation cannot run.", "error")
        return redirect(url_for("evaluation.admin_evaluation"), 303)
    settings = ext["settings_getter"]() if ext.get("settings_getter") else None
    params = dict(store=store, index_lock=ext["index_lock"], run_type=run_type,
                  dataset_path=ext["dataset_path"], results_dir=ext["results_dir"],
                  documents_dir=ext["documents_dir"], answer_fn=ext.get("answer_fn"),
                  retrieve_fn=ext.get("retrieve_fn"), settings=settings,
                  pace_seconds=ext["pace_seconds"] if run_type == "full" else 0.0)

    def target(progress):
        result = es.run_evaluation(progress=progress, **params)
        try:
            es.write_bytes_atomic(Path(params["results_dir"]) / es.REPORT_FILENAME,
                                  evaluation_report.build_report_pdf(result))
        except Exception:
            logger.exception("evaluation PDF could not be written (results JSON was saved)")
        return result

    if not ext["runner"].start(run_type, target):
        flash("An evaluation is already running. Wait for it to finish.", "error")
        return redirect(url_for("evaluation.admin_evaluation"), 303)
    _audit("evaluation_run_started", target=run_type)
    flash("Retrieval evaluation started (no LLM calls)." if run_type == "retrieval" else
          "Full evaluation started. It calls Gemini/Groq for every question and takes several minutes.",
          "success")
    return redirect(url_for("evaluation.admin_evaluation"), 303)


@evaluation_bp.route("/admin/evaluation/report.pdf", methods=["GET"])
@admin_required
def admin_evaluation_report():
    result = es.load_latest(_ext()["results_dir"])
    if not result:
        flash("No evaluation results yet. Run an evaluation first.", "error")
        return redirect(url_for("evaluation.admin_evaluation"))
    try:
        data = evaluation_report.build_report_pdf(result)
    except Exception:
        logger.exception("evaluation PDF generation failed")
        flash("The PDF report could not be generated.", "error")
        return redirect(url_for("evaluation.admin_evaluation"))
    _audit("evaluation_report_download", target=result.get("run_id"))
    filename = f"rag_evaluation_report_{result.get('run_id', 'latest')}.pdf"
    return Response(data, mimetype="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"',
                             "Cache-Control": "no-store"})


@evaluation_bp.route("/admin/evaluation/results.json", methods=["GET"])
@admin_required
def admin_evaluation_results():
    result = es.load_latest(_ext()["results_dir"])
    if not result:
        return jsonify({"error": "no results"}), 404
    return Response(json.dumps(result, indent=2, ensure_ascii=False), mimetype="application/json",
                    headers={"Content-Disposition": 'attachment; filename="rag_evaluation_latest.json"',
                             "Cache-Control": "no-store"})
