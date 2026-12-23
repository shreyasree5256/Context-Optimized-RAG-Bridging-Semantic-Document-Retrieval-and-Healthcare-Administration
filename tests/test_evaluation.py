"""Tests for the RAG evaluation service, PDF report and admin routes.

No network, no LLM, no MiniLM model: the retrieval tests use a FAISS store built with
deterministic hash embeddings in memory, and the route tests inject fake retrieve /
answer functions and a temporary results directory. The dataset tests read the real
dataset and the real hospital PDFs (read-only).
"""

import copy
import dataclasses
import json
import os
import threading
import unittest
from pathlib import Path

from flask import Flask
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

import evaluation_report
import evaluation_routes
import evaluation_service as es
import rag_config
from research_support import PROJECT_ROOT, HashEmbeddings, TempDirMixin, login
from upload_rag import UserScopedRetriever

DATASET = es.load_dataset(es.DEFAULT_DATASET)


def item(qid="T1", category="hospital_information", sources=(("A.pdf", 1),), alternatives=(),
         facts=(("350",),)):
    built = [{"document": d, "page": p, "passage": f"text {d} {p}"} for d, p in sources]
    return {"id": qid, "category": category, "question": f"question {qid}?", "expected_answer": "x",
            "key_facts": [list(f) for f in facts], "expected_sources": built,
            "alternative_sources": [{"document": d, "page": p, "passage": "alt"} for d, p in alternatives],
            "expected_passage": built[0]["passage"], "multi_passage": len(built) > 1}


def doc(source, page, text="chunk", **meta):
    return Document(page_content=text, metadata={"source_name": source, "page_number": page,
                                                 "citation": f"{source}, p. {page}", **meta})


def evidence(warnings=(), unsupported=()):
    return {"route": "HOSPITAL_SPECIFIC", "providers": ["gemini"], "llm_calls": 3,
            "evidence": {"strength": "moderate", "warnings": list(warnings), "unsupported_claims": list(unsupported)}}


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class DatasetTests(unittest.TestCase):
    def test_schema_is_valid_and_covers_every_category(self):
        self.assertEqual(es.validate_dataset(DATASET), [])
        questions = DATASET["questions"]
        self.assertGreaterEqual(len(questions), 20)
        self.assertEqual({q["category"] for q in questions}, set(es.CATEGORIES))
        self.assertEqual(len({q["id"] for q in questions}), len(questions))
        for q in questions:
            self.assertEqual(q["multi_passage"], len(q["expected_sources"]) > 1, q["id"])
            self.assertEqual(q["expected_passage"], q["expected_sources"][0]["passage"], q["id"])
            self.assertTrue(all(fact for fact in q["key_facts"]), q["id"])

    def test_every_expected_passage_is_on_its_real_pdf_page(self):
        pages = es.read_page_texts(es.DEFAULT_DOCUMENTS_DIR,
                                   (s["document"] for q in DATASET["questions"]
                                    for s in q["expected_sources"] + q["alternative_sources"]))
        checked = 0
        for q in DATASET["questions"]:
            for source in q["expected_sources"] + q["alternative_sources"]:
                key = (source["document"], source["page"])
                self.assertIn(key, pages, f"{q['id']}: {key} is not a page of the indexed PDFs")
                self.assertIn(es.normalize_whitespace(source["passage"]), pages[key],
                              f"{q['id']}: passage not found verbatim on {key}")
                checked += 1
        report = es.verify_passages(DATASET, es.DEFAULT_DOCUMENTS_DIR)
        self.assertEqual(report["checked"], checked)
        self.assertEqual(report["failures"], [])

    def test_key_facts_occur_in_the_expected_passages(self):
        # The labelled facts are grounded: each fact appears in some expected/alternative passage.
        for q in DATASET["questions"]:
            text = es.normalize_answer_text(" ".join(
                s["passage"] for s in q["expected_sources"] + q["alternative_sources"]))
            for fact in q["key_facts"]:
                self.assertTrue(es.fact_present(text, fact), f"{q['id']}: {fact} not in its passages")

    def test_tampered_passage_is_detected(self):
        data = copy.deepcopy(DATASET)
        data["questions"][0]["expected_sources"][0]["passage"] = "Capacity: 999 beds"
        data["questions"][1]["expected_sources"][0]["page"] = 99
        failures = es.verify_passages(data, es.DEFAULT_DOCUMENTS_DIR)["failures"]
        self.assertEqual({f["reason"] for f in failures}, {"passage not on page", "page not found"})

    def test_validation_reports_schema_problems(self):
        data = copy.deepcopy(DATASET)
        data["questions"][0]["category"] = "fees_amounts"
        data["questions"][1]["key_facts"] = []
        data["questions"][2]["multi_passage"] = True
        data["questions"][3]["id"] = data["questions"][4]["id"]
        errors = " | ".join(es.validate_dataset(data))
        for needle in ("unknown category", "key_facts", "multi_passage", "duplicate id"):
            self.assertIn(needle, errors)
        self.assertIn("at least 20", " ".join(es.validate_dataset({"questions": data["questions"][:3]})))


# ---------------------------------------------------------------------------
# Metric math on synthetic inputs
# ---------------------------------------------------------------------------

class MetricTests(unittest.TestCase):
    def test_score_ranking(self):
        required, relevant = {("A", 1), ("B", 2)}, {("A", 1), ("B", 2), ("C", 3)}
        keys = [("X", 1), ("C", 3), ("A", 1), ("A", 1), ("Y", 1)]
        s = es.score_ranking(keys, required, relevant, 5)
        self.assertTrue(s["hit"])
        self.assertFalse(s["hit_at_1"])
        self.assertEqual(s["first_relevant_rank"], 2)
        self.assertEqual(s["reciprocal_rank"], 0.5)
        self.assertEqual(s["precision"], 0.6)          # 3 relevant chunks / k
        self.assertEqual(s["recall"], 0.5)             # A found, B missing; C is not required
        self.assertFalse(s["full_coverage"])
        miss = es.score_ranking([("X", 1)], required, relevant, 5)
        self.assertEqual((miss["hit"], miss["reciprocal_rank"], miss["precision"], miss["recall"]),
                         (False, 0.0, 0.0, 0.0))
        self.assertEqual(es.score_ranking([], required, relevant, 5)["first_relevant_rank"], None)

    def test_summarize_retrieval(self):
        rows = []
        for i, (hit, rr, prec, rec, multi) in enumerate([(True, 1.0, 0.4, 1.0, False), (True, 0.5, 0.2, 0.5, True),
                                                          (False, 0.0, 0.0, 0.0, False), (True, 0.25, 0.2, 1.0, True)]):
            rows.append({"id": str(i), "category": "x", "hit": hit, "hit_at_1": rr == 1.0, "reciprocal_rank": rr,
                         "precision": prec, "recall": rec, "full_coverage": rec == 1.0, "multi_passage": multi,
                         "latency_ms": float(10 * (i + 1)), "retrieved": [1] if hit else []})
        s = es.summarize_retrieval(rows, 5)
        self.assertEqual((s["correct_retrievals"], s["incorrect_retrievals"]), (3, 1))
        self.assertEqual(s["hit_rate"], 0.75)
        self.assertEqual(s["hit_rate_at_1"], 0.25)
        self.assertEqual(s["mrr"], 0.4375)
        self.assertEqual(s["precision"], 0.2)
        self.assertEqual(s["recall"], 0.625)
        self.assertEqual(s["multi_passage_full_coverage"], 0.5)
        self.assertEqual(s["empty_results"], 1)
        self.assertEqual(s["latency_ms_mean"], 25.0)
        self.assertEqual(s["latency_ms_p95"], 40.0)

    def test_percentile_and_ratio(self):
        self.assertEqual(es.percentile(range(1, 21), 95), 19)
        self.assertEqual(es.percentile([], 95), None)
        self.assertEqual(es.ratio(1, 0), None)

    def test_key_fact_matching_is_robust_but_strict(self):
        ok, found, missing = es.check_key_facts("The OPD runs **9 a.m.** – 6:00 PM daily.",
                                                [["9:00 am", "9 am"], ["6:00 pm", "6 pm"]])
        self.assertTrue(ok)
        self.assertEqual(missing, [])
        self.assertTrue(es.check_key_facts("Thrombolysis within 4.5 hours.", [["4.5"]])[0])
        self.assertFalse(es.check_key_facts("Thrombolysis within 45 minutes.", [["4.5"]])[0])
        # word-boundary at the start: "ID" must not match inside "provide"
        self.assertFalse(es.check_key_facts("We provide care.", [["ID"]])[0])
        self.assertTrue(es.check_key_facts("Bring an ID proof.", [["ID proof"]])[0])
        self.assertTrue(es.check_key_facts("Email support@sunrisehospital.com.", [["support@sunrisehospital.com"]])[0])
        ok, _, missing = es.check_key_facts("Star Health and HDFC ERGO.", [["Star Health"], ["HDFC ERGO"], ["ICICI Lombard"]])
        self.assertFalse(ok)
        self.assertEqual(missing, ["ICICI Lombard"])

    def test_score_answer_correct_cited_faithful(self):
        q = item(alternatives=(("C.pdf", 3),))
        row = es.score_answer(q, "It has 350 beds [Source: A.pdf, p. 1].", [doc("A.pdf", 1)], "Hospital document answer",
                              evidence())
        self.assertEqual(row["status"], "answered")
        self.assertTrue(row["answer_correct"] and row["citation_correct"] and row["faithful"])
        self.assertEqual(row["citation_precision"], 1.0)
        # alternative page counts as a correct citation
        alt = es.score_answer(q, "350 beds.", [doc("C.pdf", 3), doc("Z.pdf", 9)], "x", evidence())
        self.assertTrue(alt["citation_correct"])
        self.assertEqual(alt["citation_precision"], 0.5)

    def test_score_answer_failures(self):
        q = item()
        removed = es.score_answer(q, "350 beds.", [doc("A.pdf", 1)], "x",
                                  evidence(warnings=["Removed 1 citation(s) that did not match a retrieved document."]))
        self.assertEqual(removed["removed_citations"], 1)
        self.assertFalse(removed["citation_correct"])
        self.assertTrue(removed["faithful"])
        unsupported = es.score_answer(q, "350 beds and 12 ICUs.", [doc("A.pdf", 1)], "x",
                                      evidence(unsupported=["12 ICUs"]))
        self.assertFalse(unsupported["faithful"])
        uncited = es.score_answer(q, "350 beds.", [], "General knowledge answer", evidence())
        self.assertFalse(uncited["faithful"])
        self.assertFalse(uncited["citation_correct"])
        wrong = es.score_answer(q, "It has 300 beds.", [doc("B.pdf", 2)], "x", evidence())
        self.assertFalse(wrong["answer_correct"] or wrong["citation_correct"])
        declined = es.score_answer(q, "CONTACT_SUPPORT", [], "Hospital information unavailable", evidence())
        self.assertEqual(declined["status"], "declined")
        self.assertIsNone(declined["faithful"])

    def test_answer_summary_distinguishes_all_and_completed(self):
        def row(status, correct, cited, faithful, seconds, gen):
            return {"status": status, "answer_correct": correct, "citation_correct": cited, "faithful": faithful,
                    "citation_precision": 1.0 if cited else None, "response_seconds": seconds,
                    "generation_seconds": gen, "retrieval_seconds": 0.01, "llm_calls": 3, "providers": ["gemini"],
                    "route": "HOSPITAL_SPECIFIC", "evidence_strength": "moderate"}
        rows = [row("answered", True, True, True, 2.0, 1.9), row("answered", False, True, False, 4.0, 3.9),
                row("declined", False, False, None, 1.0, 0.9), row("error", False, False, None, 0.5, 0.5)]
        s = es.summarize_answers(rows)
        self.assertEqual((s["questions"], s["completed"], s["errors"], s["declined"]), (4, 3, 1, 1))
        self.assertEqual(s["answer_correctness_all"], 0.25)
        self.assertEqual(s["answer_correctness_completed"], 0.3333)
        self.assertEqual(s["citation_accuracy_all"], 0.5)
        self.assertEqual((s["faithful"], s["faithfulness_applicable"], s["faithfulness"]), (1, 2, 0.5))
        self.assertEqual(s["faithfulness_not_applicable"], 1)
        self.assertEqual(s["response_seconds_mean"], 2.3333)   # errors excluded from timing
        self.assertEqual(s["response_seconds_p95"], 4.0)

    def test_evaluate_answers_counts_errors_and_scrubs_secrets(self):
        items = [item("T1"), item("T2")]
        sleeps = []

        def answer_fn(question, *, store, index_lock):
            if question.startswith("question T2"):
                raise RuntimeError("quota exceeded for key sk-SECRET-123456")
            with index_lock:
                pass
            return "350 beds [Source: A.pdf, p. 1]", [doc("A.pdf", 1)], "Hospital document answer", evidence()

        out = es.evaluate_answers(None, items, index_lock=threading.RLock(), answer_fn=answer_fn,
                                  pace_seconds=5, sleep=sleeps.append, secrets=["sk-SECRET-123456"])
        self.assertEqual(sleeps, [5])
        self.assertEqual(out["summary"]["errors"], 1)
        self.assertEqual(out["summary"]["answer_correct"], 1)
        error_row = out["rows"][1]
        self.assertEqual(error_row["status"], "error")
        self.assertNotIn("SECRET", error_row["error"])
        self.assertGreaterEqual(out["rows"][0]["retrieval_seconds"], 0.0)

    def test_timing_lock_is_reentrant_and_measures(self):
        lock = es.TimingLock(threading.RLock())
        with lock:
            with lock:
                pass
        self.assertGreaterEqual(lock.held_seconds, 0.0)


# ---------------------------------------------------------------------------
# Retrieval through the app's retriever code (in-memory FAISS, hash embeddings)
# ---------------------------------------------------------------------------

CORPUS = [
    ("Hospital_Overview.pdf", 1, "Capacity: 350 beds. Established 2012. Location: Hyderabad, Telangana."),
    ("Hospital_Overview.pdf", 7, "The Outpatient Department operates from 9:00 AM to 6:00 PM. ICU visiting time 5:00 PM."),
    ("cardiology.pdf", 1, "Door-to-ECG time: chest pain patients receive an ECG within 10 minutes of registration."),
    ("neurology.pdf", 1, "Door-to-CT time: stroke patients receive a CT scan within 25 minutes of arrival."),
    ("orthopedics.pdf", 2, "Patients fast for 8 hours before elective orthopedic surgery."),
]


def fake_store():
    docs = [Document(page_content=text, metadata={"source": f"data/documents/{name}", "page": page - 1})
            for name, page, text in CORPUS]
    return FAISS.from_documents(docs, HashEmbeddings())


def wide_settings(**overrides):
    return dataclasses.replace(rag_config.get_settings(), max_distance=2.0, **overrides)


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = fake_store()

    def test_retrieve_hospital_matches_user_scoped_retriever(self):
        lock = threading.RLock()
        settings = wide_settings()
        for question in ("How many beds does the hospital have?", "What is the door-to-CT time for stroke?"):
            ours = es.retrieve_hospital(self.store, question, k=3, hybrid=settings.hybrid, index_lock=lock,
                                        settings=settings)
            theirs = UserScopedRetriever(vectorstore=self.store, username=es.EVAL_USERNAME, active_upload_ids=[],
                                         index_lock=lock, k=3, max_distance=2.0, scope="hospital").invoke(question)
            self.assertEqual([d.metadata["citation"] for d in ours], [d.metadata["citation"] for d in theirs])
            self.assertTrue(ours)

    def test_modes_do_not_touch_the_environment(self):
        before = os.environ.get("RAG_HYBRID")
        lock = threading.RLock()
        dense = es.retrieve_hospital(self.store, "ECG within 10 minutes", k=3, hybrid=False, index_lock=lock,
                                     settings=wide_settings())
        hybrid = es.retrieve_hospital(self.store, "ECG within 10 minutes", k=3, hybrid=True, index_lock=lock,
                                      settings=wide_settings())
        self.assertEqual(os.environ.get("RAG_HYBRID"), before)
        self.assertEqual(hybrid[0].metadata["citation"], "cardiology.pdf, p. 1")
        self.assertIsNone(dense[0].metadata.get("bm25_score"))

    def test_evaluate_retrieval_rows(self):
        items = [item("R1", sources=(("Hospital_Overview.pdf", 1),)),
                 item("R2", category="multi_passage", sources=(("cardiology.pdf", 1), ("neurology.pdf", 1)))]
        items[0]["question"] = "How many beds and when was it established?"
        items[1]["question"] = "door-to-ECG time and door-to-CT time"
        progress = []

        def retrieve(store, question, **kw):
            return es.retrieve_hospital(store, question, settings=wide_settings(), **kw)

        out = es.evaluate_retrieval(self.store, items, hybrid=True, k=5, index_lock=threading.RLock(),
                                    retrieve_fn=retrieve, progress=lambda *a: progress.append(a))
        self.assertEqual(out["mode"], "hybrid")
        self.assertEqual(len(progress), 2)
        first = out["rows"][0]
        self.assertTrue(first["hit"])
        self.assertEqual(first["retrieved"][0]["citation"], "Hospital_Overview.pdf, p. 1")
        self.assertTrue(first["retrieved"][0]["relevant"])
        for key in ("dense_distance", "bm25_score", "rrf_score", "snippet", "rank"):
            self.assertIn(key, first["retrieved"][0])
        self.assertEqual(out["summary"]["questions"], 2)
        self.assertEqual(out["per_category"]["multi_passage"]["questions"], 1)


# ---------------------------------------------------------------------------
# Full run with fakes, persistence and PDF
# ---------------------------------------------------------------------------

def fake_retrieve(store, question, *, k, hybrid, index_lock):
    """Hybrid returns the expected page; dense misses every third question."""
    q = next(q for q in DATASET["questions"] if q["question"] == question)
    src = q["expected_sources"][0]
    index = DATASET["questions"].index(q)
    hit = doc(src["document"], src["page"], src["passage"], dense_distance=0.5, bm25_score=3.0,
              rrf_score=0.03, retrieval_method="hybrid" if hybrid else "dense")
    other = doc("general.pdf", 1, "unrelated text", dense_distance=1.2, rrf_score=0.01)
    if not hybrid and index % 3 == 0:
        return [other]
    return [other, hit] if index % 2 else [hit, other]


def fake_answer(question, *, store, index_lock):
    q = next(q for q in DATASET["questions"] if q["question"] == question)
    if q["id"] == "Q03":
        raise RuntimeError("simulated provider outage")
    src = q["expected_sources"][0]
    with index_lock:
        pass
    text = f"{q['expected_answer']} [Source: {src['document']}, p. {src['page']}]"
    return text, [doc(src["document"], src["page"])], "Hospital document answer", evidence()


class RunAndReportTests(TempDirMixin, unittest.TestCase):
    def run_eval(self, results_dir, run_type="full", limit=6):
        return es.run_evaluation(store=object(), index_lock=threading.RLock(), run_type=run_type, limit=limit,
                                 results_dir=results_dir, retrieve_fn=fake_retrieve, answer_fn=fake_answer,
                                 settings=rag_config.get_settings(), sleep=lambda s: None)

    def test_full_run_persists_and_report_renders(self):
        results_dir = Path(self.make_tempdir())
        result = self.run_eval(results_dir)
        latest = es.load_latest(results_dir)
        self.assertEqual(latest["run_id"], result["run_id"])
        self.assertEqual(sorted(p.name for p in results_dir.iterdir() if p.name.startswith(".")), [])
        self.assertEqual(len(list(results_dir.glob("rag_evaluation_full_*.json"))), 1)
        self.assertEqual(result["dataset"]["questions"], 6)
        self.assertEqual(result["dataset"]["sha256"], es.dataset_sha256(es.DEFAULT_DATASET))
        self.assertEqual(result["dataset"]["passage_verification"]["failures"], [])
        self.assertEqual(result["retrieval"]["hybrid"]["summary"]["hit_rate"], 1.0)
        self.assertEqual(result["retrieval"]["dense"]["summary"]["incorrect_retrievals"], 2)   # indexes 0 and 3
        answers = result["answers"]["summary"]
        self.assertEqual((answers["errors"], answers["completed"]), (1, 5))
        self.assertEqual(result["per_question"][2]["answer"]["status"], "error")
        self.assertIn(result["app_mode"], es.MODES)
        self.assertIn("max_distance", result["config"])
        pdf = evaluation_report.build_report_pdf(result)
        self.assertTrue(pdf.startswith(b"%PDF"))

    def test_retrieval_run_carries_answers_and_failed_run_keeps_previous(self):
        results_dir = Path(self.make_tempdir())
        full = self.run_eval(results_dir)
        retrieval_only = self.run_eval(results_dir, run_type="retrieval")
        self.assertTrue(retrieval_only["answers_carried_over"])
        self.assertEqual(retrieval_only["answers"]["run_at"], full["answers"]["run_at"])
        retrieval_pdf = evaluation_report.build_report_pdf(retrieval_only)
        self.assertTrue(retrieval_pdf.startswith(b"%PDF"))

        def interrupted(*args):
            raise RuntimeError("run interrupted")
        with self.assertRaises(RuntimeError):
            es.run_evaluation(store=object(), index_lock=threading.RLock(), run_type="full", limit=3,
                              results_dir=results_dir, retrieve_fn=fake_retrieve, answer_fn=fake_answer,
                              settings=rag_config.get_settings(), progress=interrupted)
        self.assertEqual(es.load_latest(results_dir)["run_id"], retrieval_only["run_id"])

    def test_retrieval_only_report_without_answers(self):
        result = es.run_evaluation(store=object(), index_lock=threading.RLock(), run_type="retrieval", limit=4,
                                   retrieve_fn=fake_retrieve, settings=rag_config.get_settings(), write=False)
        self.assertIsNone(result["answers"])
        self.assertTrue(evaluation_report.build_report_pdf(result).startswith(b"%PDF"))


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

def make_app(results_dir, retrieve_fn=fake_retrieve, audit=None):
    app = Flask(__name__, template_folder=str(PROJECT_ROOT / "templates"))
    app.secret_key = "test-secret"
    app.config["TESTING"] = True
    runner = evaluation_routes.init_evaluation(
        app, vectorstore_getter=lambda: object(), index_lock=threading.RLock(), audit=audit,
        results_dir=results_dir, retrieve_fn=retrieve_fn, answer_fn=fake_answer, pace_seconds=0)
    return app, runner


class RouteTests(TempDirMixin, unittest.TestCase):
    def setUp(self):
        self.results_dir = Path(self.make_tempdir())
        self.audits = []
        self.app, self.runner = make_app(self.results_dir, audit=lambda *a, **kw: self.audits.append(a[0]))
        self.client = self.app.test_client()

    def test_access_control(self):
        response = self.client.get("/admin/evaluation")
        self.assertEqual(response.status_code, 302)
        self.assertEqual(response.headers["Location"], "/")
        for role in ("patient", "clinician"):
            login(self.client, role)
            for path in ("/admin/evaluation", "/admin/evaluation/report.pdf", "/admin/evaluation/status",
                         "/admin/evaluation/results.json"):
                self.assertEqual(self.client.get(path).status_code, 403, (role, path))
            self.assertEqual(self.client.post("/admin/evaluation/run", data={"mode": "retrieval"}).status_code, 403)
        self.assertIn("access_denied", self.audits)

    def test_empty_state(self):
        login(self.client, "admin")
        response = self.client.get("/admin/evaluation")
        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        self.assertIn("No evaluation results yet", page)
        self.assertIn("Run retrieval evaluation", page)
        self.assertIn('name="csrf_token" value="admin-token"', page)
        report = self.client.get("/admin/evaluation/report.pdf")
        self.assertEqual(report.status_code, 302)
        self.assertEqual(self.client.get("/admin/evaluation/results.json").status_code, 404)

    def test_post_requires_csrf(self):
        login(self.client, "admin")
        self.assertEqual(self.client.post("/admin/evaluation/run", data={"mode": "retrieval"}).status_code, 400)
        self.assertEqual(self.client.post("/admin/evaluation/run",
                                          data={"mode": "retrieval", "csrf_token": "wrong"}).status_code, 400)
        self.assertFalse((self.results_dir / es.LATEST_FILENAME).exists())

    def test_run_dashboard_and_pdf(self):
        token = login(self.client, "admin")
        response = self.client.post("/admin/evaluation/run", data={"mode": "full", "csrf_token": token})
        self.assertEqual(response.status_code, 303)
        self.runner.join(60)
        status = self.client.get("/admin/evaluation/status").get_json()
        self.assertEqual(status["state"], "succeeded", status)
        self.assertIn("evaluation_run_started", self.audits)
        self.assertTrue((self.results_dir / es.REPORT_FILENAME).exists())

        page = self.client.get("/admin/evaluation").get_data(as_text=True)
        for text in ("Total questions", "Correct retrievals", "Incorrect retrievals", "Retrieval accuracy",
                     "Citation accuracy", "Answer faithfulness", "Avg response time", "<svg",
                     "Per-question results", "hybrid", "Download PDF report", "simulated provider outage"):
            self.assertIn(text, page)
        self.assertNotIn("http://cdn", page)
        self.assertNotIn("<script src", page)

        pdf = self.client.get("/admin/evaluation/report.pdf")
        self.assertEqual(pdf.status_code, 200)
        self.assertEqual(pdf.mimetype, "application/pdf")
        self.assertTrue(pdf.data.startswith(b"%PDF"))
        data = self.client.get("/admin/evaluation/results.json")
        self.assertEqual(json.loads(data.data)["run_type"], "full")

    def test_only_one_run_at_a_time(self):
        gate = threading.Event()

        def slow_retrieve(*args, **kwargs):
            gate.wait(30)
            return fake_retrieve(*args, **kwargs)

        app, runner = make_app(self.results_dir, retrieve_fn=slow_retrieve)
        client = app.test_client()
        token = login(client, "admin")
        try:
            client.post("/admin/evaluation/run", data={"mode": "retrieval", "csrf_token": token})
            self.assertEqual(client.get("/admin/evaluation/status").get_json()["state"], "running")
            second = client.post("/admin/evaluation/run", data={"mode": "retrieval", "csrf_token": token},
                                 follow_redirects=True)
            self.assertIn("already running", second.get_data(as_text=True))
            self.assertIn("disabled", client.get("/admin/evaluation").get_data(as_text=True))
        finally:
            gate.set()
            runner.join(60)
        self.assertEqual(runner.snapshot()["state"], "succeeded")

    def test_unknown_mode_rejected(self):
        token = login(self.client, "admin")
        response = self.client.post("/admin/evaluation/run", data={"mode": "everything", "csrf_token": token},
                                    follow_redirects=True)
        self.assertIn("Unknown evaluation type", response.get_data(as_text=True))
        self.assertEqual(self.runner.snapshot()["state"], "idle")


class ChartTests(unittest.TestCase):
    def test_svg_charts_escape_labels_and_handle_missing_values(self):
        svg = str(evaluation_routes.svg_hbar_chart([("<b>x</b>", [0.5, None])], [("A", "#000"), ("B", "#111")]))
        self.assertIn("&lt;b&gt;", svg)
        self.assertIn("n/a", svg)
        self.assertIn("50.0%", svg)
        bars = str(evaluation_routes.svg_vbar_chart([("Q1", 1.5), ("Q2", None)]))
        self.assertIn("Q2: error", bars)


if __name__ == "__main__":
    unittest.main()
