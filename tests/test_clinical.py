import json
import os
import sqlite3
import unittest
from types import SimpleNamespace

from langchain_core.documents import Document

import clinical_service as cs
import rag_engine
import research_service as rs
from research_support import FakeLLM, TempDirMixin, fake_client, login, make_app, make_store

ALL_PMIDS = ["11111111", "22222222", "33333333", "44444444"]
SMITH = "Smith et al., J Hypertens 2023 (PMID 11111111)"
LEE = "Lee, medRxiv 2024 (PMID 22222222)"
QUESTION = "What is the clinical evidence for salt substitute use and blood pressure in hypertension?"


def summary_json(**overrides):
    data = {
        "findings": [
            {"source": SMITH, "finding": "A randomized trial of 600 adults found the salt substitute lowered systolic blood pressure by 4.2 mm Hg."},
            {"source": LEE, "finding": "A preprint cohort of 2000 older adults found no association after adjustment."},
            {"source": "Ghost et al., BMJ 2020 (PMID 77777777)", "finding": "Invented finding."},
        ],
        "agreement": "Both sources study salt substitutes and blood pressure.",
        "disagreement": "The trial found a reduction while the preprint cohort found none.",
        "gaps": ["No data on patients with kidney disease."],
        "insufficient": False,
    }
    data.update(overrides)
    return json.dumps(data)


class SummaryTests(TempDirMixin, unittest.TestCase):
    def setUp(self):
        self.root = self.make_tempdir()
        self.store = make_store(self.root)
        self.store.import_pubmed(ALL_PMIDS, client=fake_client(), added_by="admin")

    def build(self, question=QUESTION, reply=None, **kw):
        llm = FakeLLM(reply if reply is not None else summary_json())
        result = cs.build_evidence_summary(question, llm=llm, requested_by="dr_a", store=self.store, **kw)
        return result, llm

    def test_structured_summary_is_stored_pending_review(self):
        result, llm = self.build()
        md = result["summary_markdown"]
        self.assertEqual(result["label"], rag_engine.CLINICAL_LABEL)
        self.assertEqual(result["status"], "pending_review")
        for heading in ("**Question:**", "### Key findings by source", "### Agreement and disagreement",
                        "### Evidence gaps", "### Sources retrieved"):
            self.assertIn(heading, md)
        self.assertIn(cs.MANDATORY_NOTICE, md)
        self.assertIn(f"(2023-05-14) [Source: {SMITH}]", md)
        self.assertIn(f"(2024) [Source: {LEE}]", md)
        self.assertIn("trial found a reduction while the preprint cohort found none", md)
        self.assertIn("No data on patients with kidney disease.", md)
        self.assertIn("https://pubmed.ncbi.nlm.nih.gov/11111111/", md)
        self.assertNotIn("Ghost", md.split("### Sources retrieved")[0])
        self.assertTrue(any("unknown source" in w for w in result["warnings"]))
        self.assertEqual({d.metadata["pmid"] for d in result["documents"]}, {"11111111", "22222222"})
        self.assertEqual(len(llm.prompts), 1)
        stored = cs.get_review(self.store.db_path, result["id"])
        self.assertEqual(stored["status"], "pending_review")
        self.assertEqual(stored["created_by"], "dr_a")
        self.assertIsNone(stored["reviewer"])
        self.assertEqual(stored["summary_markdown"], md)
        self.assertEqual({s["pmid"] for s in stored["sources"]} >= {"11111111", "22222222"}, True)

    def test_red_flag_question_gets_escalation_text(self):
        result, _ = self.build("Evidence on salt substitute blood pressure for a patient with chest pain and slurred speech")
        self.assertEqual(result["red_flags"], ["chest pain", "stroke signs"])
        self.assertIn("emergency protocol", result["summary_markdown"])

    def test_no_escalation_without_red_flags(self):
        result, _ = self.build()
        self.assertEqual(result["red_flags"], [])
        self.assertNotIn("**Urgent:**", result["summary_markdown"])

    def test_patient_specific_dosing_is_refused_with_gap_statement(self):
        result, llm = self.build("What dose of salt substitute should I give my patient with hypertension?")
        self.assertTrue(result["patient_specific"])
        self.assertEqual(llm.prompts, [])
        self.assertIn(cs.PATIENT_SPECIFIC_GAP, result["summary_markdown"])
        self.assertIn("No findings synthesised", result["summary_markdown"])
        self.assertIsNotNone(result["id"])

    def test_insufficient_evidence_without_llm_call(self):
        result, llm = self.build("How do I bake a chocolate cake?")
        self.assertTrue(result["insufficient"])
        self.assertEqual(llm.prompts, [])
        self.assertIn("Insufficient evidence", result["summary_markdown"])

    def test_insufficient_flag_from_llm(self):
        result, _ = self.build(reply=summary_json(findings=[], insufficient=True))
        self.assertTrue(result["insufficient"])
        self.assertIn("Insufficient evidence", result["summary_markdown"])

    def test_unparseable_llm_output(self):
        result, _ = self.build(reply="Sure! Here is a summary in prose.")
        self.assertTrue(result["insufficient"])
        self.assertTrue(any("structured summary" in w for w in result["warnings"]))

    def test_prescriptive_findings_are_removed(self):
        reply = summary_json(findings=[{"source": SMITH, "finding": "You should prescribe 5 g daily of salt substitute."}])
        result, _ = self.build(reply=reply)
        self.assertNotIn("prescribe 5 g", result["summary_markdown"])
        self.assertTrue(any("prescription" in w for w in result["warnings"]))

    def test_policy_passages_are_included(self):
        policy = Document(page_content="Ward policy: dietitian review for low-sodium diets.",
                          metadata={"citation": "Hospital diet policy, p. 2", "doc_type": "hospital",
                                    "title": "Diet policy"})
        result, llm = self.build(policy_retriever=lambda q: [policy])
        self.assertIn("[Source: Hospital diet policy, p. 2]", llm.prompts[0])
        self.assertIn("Hospital policy", result["summary_markdown"])

    def test_requires_requester(self):
        with self.assertRaises(rs.ResearchError):
            cs.build_evidence_summary(QUESTION, llm=FakeLLM("{}"), requested_by="", store=self.store)


class ReviewWorkflowTests(TempDirMixin, unittest.TestCase):
    def setUp(self):
        self.db = os.path.join(self.make_tempdir(), "users.db")
        self.review_id = cs.create_review(self.db, question="q", summary_markdown="s", sources=[], created_by="dr_a")

    def test_approve_records_reviewer_and_time(self):
        review = cs.review_summary(self.db, self.review_id, decision="approve", reviewer="dr_b", notes="ok")
        self.assertEqual(review["status"], "approved")
        self.assertEqual(review["reviewer"], "dr_b")
        self.assertIsNotNone(review["reviewed_at"])
        self.assertEqual(review["reviewer_notes"], "ok")

    def test_decisions_are_final(self):
        cs.review_summary(self.db, self.review_id, decision="approve", reviewer="dr_b")
        with self.assertRaises(rs.ResearchError):
            cs.review_summary(self.db, self.review_id, decision="reject", reviewer="dr_b", notes="late")
        self.assertEqual(cs.get_review(self.db, self.review_id)["status"], "approved")

    def test_reject_requires_notes_and_reviewer_required(self):
        with self.assertRaises(rs.ResearchError):
            cs.review_summary(self.db, self.review_id, decision="reject", reviewer="dr_b", notes="")
        with self.assertRaises(rs.ResearchError):
            cs.review_summary(self.db, self.review_id, decision="approve", reviewer="  ")
        with self.assertRaises(rs.ResearchError):
            cs.review_summary(self.db, self.review_id, decision="maybe", reviewer="dr_b")
        self.assertEqual(cs.get_review(self.db, self.review_id)["status"], "pending_review")
        review = cs.review_summary(self.db, self.review_id, decision="reject", reviewer="dr_b", notes="weak evidence")
        self.assertEqual(review["status"], "rejected")

    def test_database_constraint_blocks_approval_without_reviewer(self):
        conn = sqlite3.connect(self.db)
        with self.assertRaises(sqlite3.IntegrityError):
            conn.execute("UPDATE evidence_reviews SET status='approved' WHERE id=?", (self.review_id,))
        conn.close()

    def test_unknown_review(self):
        with self.assertRaises(rs.ResearchError):
            cs.review_summary(self.db, 999, decision="approve", reviewer="dr_b")

    def test_list_filters(self):
        other = cs.create_review(self.db, question="q2", summary_markdown="s", sources=[], created_by="dr_a")
        cs.review_summary(self.db, other, decision="approve", reviewer="dr_b")
        self.assertEqual([r["id"] for r in cs.list_reviews(self.db, status="pending_review")], [self.review_id])
        self.assertEqual(len(cs.list_reviews(self.db)), 2)


class ClinicalHandlerTests(TempDirMixin, unittest.TestCase):
    def setUp(self):
        self.store = make_store(self.make_tempdir())
        self.store.import_pubmed(ALL_PMIDS, client=fake_client(), added_by="admin")
        rs.configure(self.store)
        self.addCleanup(rs.configure, None)

    def test_route_request_adapter(self):
        request = SimpleNamespace(question=QUESTION, llm=FakeLLM(summary_json()), details={},
                                  username="dr_a", role="clinician")
        answer, documents, label = cs.route_handler_clinical(request)
        self.assertEqual(label, rag_engine.CLINICAL_LABEL)
        self.assertIn("Saved for clinician review as summary #", answer)
        self.assertTrue(all(d.metadata.get("citation") for d in documents))
        review = cs.get_review(self.store.db_path, request.details["clinical"]["review_id"])
        self.assertEqual(review["created_by"], "dr_a")
        self.assertEqual(review["status"], "pending_review")

    def test_non_clinician_refused(self):
        llm = FakeLLM(summary_json())
        request = SimpleNamespace(question=QUESTION, llm=llm, details={}, username="pat", role="patient")
        answer, documents, label = cs.route_handler_clinical(request)
        self.assertEqual((documents, label), ([], ""))
        self.assertEqual(llm.prompts, [])


class ClinicalRouteTests(TempDirMixin, unittest.TestCase):
    def setUp(self):
        root = self.make_tempdir()
        self.app, self.store, self.llm = make_app(root, llm=FakeLLM(summary_json()))
        self.store.import_pubmed(ALL_PMIDS, client=fake_client(), added_by="admin")
        self.client = self.app.test_client()

    def test_clinician_creates_and_approves(self):
        token = login(self.client, "clinician")
        response = self.client.post("/clinical", data={"csrf_token": token, "question": QUESTION})
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("Clinical evidence summary (clinician review required)", html)
        self.assertIn("pending review", html)
        self.assertIn("Not a diagnosis or prescription", html)
        review = cs.list_reviews(self.store.db_path)[0]
        self.assertEqual(review["created_by"], "clinician1")

        queue = self.client.get("/clinical/reviews").get_data(as_text=True)
        self.assertIn(f"/clinical/reviews/{review['id']}", queue)

        self.assertEqual(self.client.post(f"/clinical/reviews/{review['id']}",
                                          data={"decision": "approve"}).status_code, 400)  # no CSRF
        response = self.client.post(f"/clinical/reviews/{review['id']}",
                                    data={"csrf_token": token, "decision": "approve", "notes": "checked"})
        self.assertEqual(response.status_code, 302)
        stored = cs.get_review(self.store.db_path, review["id"])
        self.assertEqual((stored["status"], stored["reviewer"]), ("approved", "clinician1"))
        self.assertIsNotNone(stored["reviewed_at"])

    def test_patient_and_admin_cannot_view_or_review(self):
        review_id = cs.create_review(self.store.db_path, question="q", summary_markdown="secret summary",
                                     sources=[], created_by="dr_a")
        for role in ("patient", "admin"):
            token = login(self.client, role)
            response = self.client.get("/clinical/reviews")
            self.assertEqual(response.status_code, 403)
            self.assertNotIn("secret summary", response.get_data(as_text=True))
            response = self.client.post(f"/clinical/reviews/{review_id}",
                                        data={"csrf_token": token, "decision": "approve"})
            self.assertEqual(response.status_code, 403)
            self.assertEqual(self.client.post("/clinical", data={"csrf_token": token, "question": QUESTION}).status_code, 403)
        self.assertEqual(cs.get_review(self.store.db_path, review_id)["status"], "pending_review")
        self.assertEqual(self.llm.prompts, [])

    def test_empty_question_shows_error(self):
        token = login(self.client, "clinician")
        response = self.client.post("/clinical", data={"csrf_token": token, "question": ""})
        self.assertEqual(response.status_code, 400)
        self.assertIn("Enter a clinical question", response.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
