import io
import os
import sqlite3
import unittest
import urllib.parse
from types import SimpleNamespace

from fpdf import FPDF
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

import rag_engine
import research_routes
import research_service as rs
from research_support import (
    EFETCH_XML, FakeFetcher, FakeLLM, HashEmbeddings, TempDirMixin, fake_client, login, make_app,
    make_store,
)

ALL_PMIDS = ["11111111", "22222222", "33333333", "44444444"]
SMITH = "Smith et al., J Hypertens 2023 (PMID 11111111)"
LEE = "Lee, medRxiv 2024 (PMID 22222222)"


def pdf_bytes(text):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 8, text)
    return bytes(pdf.output())


class PubMedParsingTests(unittest.TestCase):
    def test_efetch_xml_fields(self):
        records = {r["pmid"]: r for r in rs.parse_pubmed_xml(EFETCH_XML)}
        trial = records["11111111"]
        self.assertEqual(trial["title"], "Potassium-enriched salt substitutes and blood pressure: a randomized trial.")
        self.assertIn("Background: Dietary sodium", trial["abstract"])
        self.assertIn("Results: The salt substitute lowered systolic blood pressure by 4.2 mm Hg", trial["abstract"])
        self.assertEqual(trial["abstract"].count("\n"), 3)
        self.assertEqual(trial["authors"], ["Smith J", "Kumar R", "SALT Trial Group"])
        self.assertEqual(trial["journal"], "Journal of hypertension")
        self.assertEqual(trial["journal_abbrev"], "J Hypertens")
        self.assertEqual(trial["publication_date"], "2023-05-14")
        self.assertEqual(trial["doi"], "10.1097/HJH.0000000000001234")
        self.assertEqual(trial["pmcid"], "PMC9999999")
        self.assertEqual(trial["url"], "https://pubmed.ncbi.nlm.nih.gov/11111111/")
        self.assertTrue(trial["peer_reviewed"])
        self.assertEqual(trial["source_kind"], "literature")
        self.assertFalse(trial["retracted"])

    def test_peer_review_heuristic_retraction_and_guideline(self):
        records = {r["pmid"]: r for r in rs.parse_pubmed_xml(EFETCH_XML)}
        self.assertFalse(records["22222222"]["peer_reviewed"])  # preprint
        self.assertEqual(records["22222222"]["publication_date"], "2024")  # MedlineDate
        self.assertTrue(records["33333333"]["retracted"])
        self.assertEqual(records["44444444"]["source_kind"], "guideline")
        self.assertEqual(records["44444444"]["publication_date"], "2022-11")

    def test_bad_xml_raises_research_error(self):
        with self.assertRaises(rs.ResearchError):
            rs.parse_pubmed_xml(b"<not-xml")


class PubMedClientTests(unittest.TestCase):
    def test_requests_carry_tool_and_no_personal_data(self):
        fetcher = FakeFetcher()
        client = rs.PubMedClient(fetcher, sleep=lambda s: None)
        records = client.search_records("salt substitute", retmax=50, sort="date")
        self.assertEqual([r["pmid"] for r in records], ALL_PMIDS)
        self.assertEqual(len(fetcher.urls), 2)
        for url in fetcher.urls:
            query = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
            self.assertTrue(url.startswith("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"))
            self.assertEqual(query["tool"], ["sunrise_rag"])
            self.assertNotIn("email", query)
            self.assertNotIn("api_key", query)
        search = urllib.parse.parse_qs(urllib.parse.urlparse(fetcher.urls[0]).query)
        self.assertEqual(search["retmax"], ["20"])  # capped
        self.assertEqual(search["sort"], ["pub_date"])

    def test_rate_limit_waits_between_requests(self):
        sleeps = []
        client = rs.PubMedClient(FakeFetcher(), sleep=sleeps.append)
        client.search("salt")
        client.search("salt")
        self.assertTrue(sleeps)
        self.assertLessEqual(max(sleeps), 0.34 + 1e-6)
        self.assertGreaterEqual(client.min_interval, 1 / 3)

    def test_network_error_and_invalid_input(self):
        client = rs.PubMedClient(FakeFetcher(fail=True), sleep=lambda s: None)
        with self.assertRaises(rs.ResearchError):
            client.search("salt")
        with self.assertRaises(rs.ResearchError):
            fake_client().fetch(["123; DROP"])
        with self.assertRaises(rs.ResearchError):
            fake_client().search("")


class StoreTests(TempDirMixin, unittest.TestCase):
    def setUp(self):
        self.root = self.make_tempdir()
        self.store = make_store(self.root)

    def import_all(self):
        return self.store.import_pubmed(ALL_PMIDS, client=fake_client(), added_by="admin")

    def test_import_stores_metadata_and_skips_retracted_and_duplicates(self):
        result = self.import_all()
        self.assertEqual([i["pmid"] for i in result["imported"]], ["11111111", "22222222", "44444444"])
        self.assertEqual(result["skipped"], [{"pmid": "33333333", "reason": "retracted publication"}])
        again = self.import_all()
        self.assertEqual(again["imported"], [])
        self.assertEqual(len(again["skipped"]), 4)
        docs, total = self.store.list_documents()
        self.assertEqual(total, 3)
        trial = next(d for d in docs if d["pmid"] == "11111111")
        self.assertEqual(trial["citation_label"], SMITH)
        self.assertEqual(trial["source"], "pubmed")
        self.assertTrue(trial["peer_reviewed"])
        self.assertEqual(trial["status"], "approved")
        self.assertGreater(trial["chunk_count"], 0)
        self.assertIn("full text not stored", trial["license_note"])
        conn = sqlite3.connect(os.path.join(self.root, "users.db"))
        chunks = conn.execute("SELECT COUNT(*) FROM research_chunks").fetchone()[0]
        conn.close()
        self.assertEqual(chunks, self.store.vector_count())

    def test_chunk_metadata(self):
        self.import_all()
        documents = self.store.search("salt substitute blood pressure hypertension")
        self.assertTrue(documents)
        meta = next(d.metadata for d in documents if d.metadata["pmid"] == "11111111")
        for key in ("research_id", "title", "authors", "journal", "publication_date", "pmid", "doi", "url",
                    "source_kind", "peer_reviewed", "citation", "dense_distance", "retrieval_method"):
            self.assertIn(key, meta)
        self.assertEqual(meta["citation"], SMITH)
        self.assertEqual(meta["authors"], "Smith J, Kumar R, SALT Trial Group")
        self.assertEqual(meta["source_kind"], "literature")

    def test_off_topic_query_returns_nothing(self):
        self.import_all()
        self.assertEqual(self.store.search("chocolate cake recipe"), [])

    def test_dedup_limits_chunks_per_document(self):
        self.import_all()
        documents = self.store.search("salt substitute blood pressure hypertension adults", k=20)
        per_doc = {}
        for d in documents:
            per_doc[d.metadata["research_id"]] = per_doc.get(d.metadata["research_id"], 0) + 1
        self.assertTrue(all(n <= rs.MAX_CHUNKS_PER_DOCUMENT for n in per_doc.values()))
        self.assertEqual(len({d.page_content for d in documents}), len(documents))

    def test_remove_deletes_vectors_and_hides_from_search(self):
        self.import_all()
        trial_id = next(d["id"] for d in self.store.list_documents()[0] if d["pmid"] == "11111111")
        before = self.store.vector_count()
        self.assertTrue(self.store.remove(trial_id, removed_by="admin"))
        self.assertFalse(self.store.remove(trial_id, removed_by="admin"))
        self.assertLess(self.store.vector_count(), before)
        self.assertNotIn("11111111", [d.metadata["pmid"] for d in self.store.search("salt substitute blood pressure", k=20)])
        record = self.store.get(trial_id)
        self.assertEqual(record["status"], "removed")
        self.assertEqual(record["removed_by"], "admin")
        # index persisted: a fresh store sees the deletion too
        fresh = make_store(self.root)
        self.assertEqual(fresh.vector_count(), self.store.vector_count())
        # re-import is allowed after removal
        again = self.store.import_pubmed(["11111111"], client=fake_client(), added_by="admin")
        self.assertEqual(len(again["imported"]), 1)

    def test_list_pagination_and_search(self):
        self.import_all()
        page1, total = self.store.list_documents(per_page=2, page=1)
        page2, _ = self.store.list_documents(per_page=2, page=2)
        self.assertEqual(total, 3)
        self.assertEqual(len(page1), 2)
        self.assertEqual(len(page2), 1)
        self.assertEqual(self.store.list_documents(query="Tanaka")[1], 1)
        self.assertEqual(self.store.list_documents(query="100%_")[1], 0)

    def test_admin_pdf_upload_requires_title_and_licence(self):
        data = pdf_bytes("Exercise training lowers blood pressure in adults with hypertension.")
        base = {"title": "Exercise and blood pressure", "license_confirmed": "1", "source_kind": "guideline",
                "authors": "Brown A; Green B", "year": "2021", "journal": "Open Heart", "doi": "10.1136/openhrt-2021-001",
                "peer_reviewed": "1"}
        with self.assertRaises(rs.ResearchError):
            self.store.add_uploaded_pdf(data, "x.pdf", dict(base, title=""), added_by="admin")
        with self.assertRaises(rs.ResearchError):
            self.store.add_uploaded_pdf(data, "x.pdf", dict(base, license_confirmed=""), added_by="admin")
        with self.assertRaises(rs.ResearchError):
            self.store.add_uploaded_pdf(data, "x.pdf", dict(base, url="javascript:alert(1)"), added_by="admin")
        with self.assertRaises(rs.ResearchError):
            self.store.add_uploaded_pdf(b"not a pdf", "x.pdf", base, added_by="admin")
        research_id = self.store.add_uploaded_pdf(data, "x.pdf", base, added_by="admin")
        record = self.store.get(research_id)
        self.assertEqual(record["source"], "admin_upload")
        self.assertEqual(record["source_kind"], "guideline")
        self.assertTrue(record["peer_reviewed"])
        self.assertEqual(record["authors"], ["Brown A", "Green B"])
        self.assertEqual(record["citation_label"], "Brown and Green, Open Heart 2021 (DOI 10.1136/openhrt-2021-001)")
        self.assertEqual(record["url"], "https://doi.org/10.1136/openhrt-2021-001")
        hits = self.store.search("exercise training blood pressure")
        self.assertEqual(hits[0].metadata["source"], "admin_upload")
        self.assertEqual(hits[0].metadata["page_number"], 1)

    def test_refuses_hospital_index_directory(self):
        store = rs.ResearchStore(os.path.join(self.root, "u.db"), os.path.join(self.root, "db_faiss"), HashEmbeddings())
        with self.assertRaises(rs.ResearchError):
            store.vector_count()


class IndexIsolationTests(TempDirMixin, unittest.TestCase):
    def test_research_and_hospital_indexes_never_mix(self):
        root = self.make_tempdir()
        embeddings = HashEmbeddings()
        hospital_dir = os.path.join(root, "db_faiss")
        hospital = FAISS.from_documents([
            Document(page_content="Salt substitute blood pressure ward policy for patients", metadata={"source": "policy.pdf"}),
            Document(page_content="My blood pressure salt substitute report", metadata={"username": "alice", "upload_id": "u1"}),
        ], embeddings)
        hospital.save_local(hospital_dir)
        store = make_store(root)
        store.import_pubmed(ALL_PMIDS, client=fake_client(), added_by="admin")

        research_hits = store.search("salt substitute blood pressure", k=20)
        self.assertTrue(research_hits)
        for document in research_hits:
            self.assertIn("research_id", document.metadata)
            self.assertNotIn("username", document.metadata)
            self.assertNotIn("policy", document.page_content.lower())

        reloaded = FAISS.load_local(hospital_dir, embeddings, allow_dangerous_deserialization=True)
        self.assertEqual(reloaded.index.ntotal, 2)
        for document, _ in reloaded.similarity_search_with_score("salt substitute blood pressure", k=10):
            self.assertNotIn("research_id", document.metadata)
        self.assertNotEqual(os.path.abspath(store.index_dir), os.path.abspath(hospital_dir))


class CitationValidationTests(unittest.TestCase):
    def docs(self):
        return [
            Document(page_content="trial", metadata={"citation": SMITH, "pmid": "11111111", "research_id": 1,
                                                       "doi": "10.1097/HJH.0000000000001234"}),
            Document(page_content="preprint", metadata={"citation": LEE, "pmid": "22222222", "research_id": 2}),
        ]

    def test_fabricated_label_pmid_and_doi_are_stripped(self):
        answer = (
            f"A 2023 trial found lower blood pressure [Source: {SMITH}]. "
            "A 2020 meta-analysis agreed [Source: Doe et al., BMJ 2020 (PMID 99999999)]. "
            f"Another study (PMID 98765432, doi:10.1000/fake.123) said so too [Source: {SMITH}; Made Up 2021]."
        )
        checked = rs.validate_citations(answer, self.docs())
        self.assertNotIn("Doe et al.", checked["answer"])
        self.assertNotIn("98765432", checked["answer"])
        self.assertNotIn("10.1000/fake.123", checked["answer"])
        self.assertIn(f"[Source: {SMITH}]", checked["answer"])
        self.assertIn("Made Up 2021", checked["removed_labels"])
        self.assertEqual([d.metadata["pmid"] for d in checked["cited_documents"]], ["11111111"])
        self.assertIn("PMID 98765432", checked["removed_identifiers"])

    def test_known_identifiers_are_kept(self):
        answer = f"PMID 11111111 reported lower pressure [Source: {SMITH}]."
        checked = rs.validate_citations(answer, self.docs())
        self.assertIn("PMID 11111111 reported", checked["answer"])
        self.assertEqual(checked["removed_identifiers"], [])


class AnswerTests(TempDirMixin, unittest.TestCase):
    def setUp(self):
        self.store = make_store(self.make_tempdir())
        self.store.import_pubmed(ALL_PMIDS, client=fake_client(), added_by="admin")

    def test_answer_cites_only_retrieved_sources(self):
        llm = FakeLLM(
            f"A 2023 randomised trial found salt substitutes lowered systolic blood pressure by 4.2 mm Hg [Source: {SMITH}].\n\n"
            f"Where sources disagree: a 2024 preprint cohort found no association [Source: {LEE}]. "
            "A 2018 review also agreed [Source: Fabricated et al., NEJM 2018 (PMID 12121212)]."
        )
        result = rs.answer_research_question("What does research say about salt substitutes and blood pressure?",
                                             llm=llm, store=self.store)
        self.assertEqual(result["label"], "Research literature answer")
        self.assertEqual(result["label"], rag_engine.RESEARCH_LABEL)
        self.assertFalse(result["insufficient"])
        self.assertNotIn("Fabricated", result["answer"])
        self.assertTrue(any("Fabricated" in w for w in result["warnings"]))
        self.assertEqual({d.metadata["pmid"] for d in result["documents"]}, {"11111111", "22222222"})
        self.assertIn("not a systematic review", result["disclaimer"])
        prompt = llm.prompts[0]
        self.assertIn(f"[Source: {SMITH}]", prompt)
        self.assertIn("Published: 2023-05-14", prompt)
        self.assertIn("Use ONLY the passages", prompt)
        self.assertTrue(result["evidence"]["llm_called"])

    def test_nothing_retrieved_does_not_call_llm(self):
        llm = FakeLLM("should not be used")
        result = rs.answer_research_question("How do I bake a chocolate cake?", llm=llm, store=self.store)
        self.assertTrue(result["insufficient"])
        self.assertEqual(result["answer"], rs.INSUFFICIENT_MESSAGE)
        self.assertEqual(llm.prompts, [])
        self.assertEqual(result["documents"], [])

    def test_answer_with_only_fabricated_citations_is_withheld(self):
        llm = FakeLLM("Salt is bad [Source: Invented et al., Lancet 2022 (PMID 55555555)].")
        result = rs.answer_research_question("salt substitute blood pressure", llm=llm, store=self.store)
        self.assertTrue(result["insufficient"])
        self.assertEqual(result["answer"], rs.INSUFFICIENT_MESSAGE)
        self.assertTrue(any("withheld" in w for w in result["warnings"]))

    def test_llm_insufficient_token(self):
        result = rs.answer_research_question("salt substitute blood pressure", llm=FakeLLM("INSUFFICIENT_EVIDENCE"),
                                             store=self.store)
        self.assertTrue(result["insufficient"])

    def test_route_handler_accepts_route_request(self):
        rs.configure(self.store)
        self.addCleanup(rs.configure, None)
        llm = FakeLLM(f"A 2023 trial found lower blood pressure with salt substitutes [Source: {SMITH}].")
        request = SimpleNamespace(question="research on salt substitutes and blood pressure", llm=llm,
                                  details={}, username="p", role="patient")
        answer, documents, label = rs.route_handler_research(request)
        self.assertEqual(label, rag_engine.RESEARCH_LABEL)
        self.assertIn("not a systematic review", answer)
        self.assertEqual(documents[0].metadata["citation"], SMITH)
        self.assertIn("research", request.details)
        # Through rag_engine's own registered-handler path (answer_validation + evidence).
        route_request = rag_engine.RouteRequest(
            question="research on salt substitutes and blood pressure", username="p", role="patient",
            vectorstore=None, active_upload_ids=[], index_lock=None, patient_history="",
            conversation_history="", llm=llm, details={})
        answer, documents, label = rag_engine._run_registered_handler(
            route_request, rag_engine.RESEARCH_LITERATURE, rs.route_handler_research)
        self.assertEqual(label, rag_engine.RESEARCH_LABEL)
        self.assertIn(f"[Source: {SMITH}]", answer)
        self.assertEqual([d.metadata["citation"] for d in documents], [SMITH])
        self.assertIsNotNone(route_request.details.get("evidence"))
        empty = SimpleNamespace(question="chocolate cake recipe", llm=llm, details={}, username="p", role="patient")
        answer, documents, label = rs.route_handler_research(empty)
        self.assertEqual((documents, label), ([], ""))
        self.assertEqual(empty.details["response_type"], "info")


class ResearchRouteTests(TempDirMixin, unittest.TestCase):
    def setUp(self):
        self.root = self.make_tempdir()
        self.audit = []
        self.llm = FakeLLM(f"A 2023 trial found lower blood pressure with salt substitutes [Source: {SMITH}].")
        self.fetcher = FakeFetcher()
        self.app, self.store, _ = make_app(self.root, llm=self.llm, client=fake_client(self.fetcher),
                                           audit=lambda *a, **k: self.audit.append((a, k)))
        self.client = self.app.test_client()

    def test_unauthenticated_redirects(self):
        for path in ("/research", "/admin/research", "/clinical", "/clinical/reviews"):
            self.assertEqual(self.client.get(path).status_code, 302, path)

    def test_role_gating_on_every_route(self):
        get_routes = {"/research": {"patient", "clinician", "admin"}, "/admin/research": {"admin"},
                      "/clinical": {"clinician"}, "/clinical/reviews": {"clinician"}}
        post_routes = {"/admin/research/pubmed/search": {"admin"}, "/admin/research/pubmed/import": {"admin"},
                       "/admin/research/upload": {"admin"}, "/admin/research/1/remove": {"admin"},
                       "/clinical": {"clinician"}, "/clinical/reviews/1": {"clinician"}}
        for role in ("patient", "clinician", "admin"):
            token = login(self.client, role)
            for path, allowed in get_routes.items():
                status = self.client.get(path).status_code
                self.assertEqual(status, 200 if role in allowed else 403, (role, path))
            for path, allowed in post_routes.items():
                if role in allowed:
                    continue
                response = self.client.post(path, data={"csrf_token": token})
                self.assertEqual(response.status_code, 403, (role, path))

    def test_csrf_required_on_posts(self):
        login(self.client, "patient")
        self.assertEqual(self.client.post("/research", data={"question": "salt"}).status_code, 400)
        self.assertEqual(self.client.post("/research", data={"question": "salt", "csrf_token": "wrong"}).status_code, 400)
        login(self.client, "admin")
        self.assertEqual(self.client.post("/admin/research/pubmed/search", data={"term": "salt"}).status_code, 400)
        # a patient token is not accepted for an admin session
        self.assertEqual(self.client.post("/admin/research/pubmed/search",
                                          data={"term": "salt", "csrf_token": "user-token"}).status_code, 400)
        self.assertEqual(self.fetcher.urls, [])

    def test_admin_preview_import_list_remove(self):
        token = login(self.client, "admin")
        page = self.client.post("/admin/research/pubmed/search",
                                data={"csrf_token": token, "term": "salt substitute", "retmax": "10"})
        self.assertEqual(page.status_code, 200)
        html = page.get_data(as_text=True)
        self.assertIn("Potassium-enriched salt substitutes", html)
        self.assertIn("retracted", html)
        self.assertIn('value="11111111"', html)
        self.assertNotIn('name="pmids" value="33333333"', html)
        self.assertEqual(self.store.counts()["total"], 0)  # preview does not import

        page = self.client.post("/admin/research/pubmed/import",
                                data={"csrf_token": token, "pmids": ["11111111", "44444444"]})
        self.assertEqual(page.status_code, 200)
        self.assertEqual(self.store.counts(), {"literature": 1, "guideline": 1, "total": 2, "pending": 0})
        html = self.client.get("/admin/research?q=Tanaka").get_data(as_text=True)
        self.assertIn("Guideline for the management of hypertension", html)
        self.assertNotIn("Potassium-enriched", html)

        trial_id = next(d["id"] for d in self.store.list_documents()[0] if d["pmid"] == "11111111")
        response = self.client.post(f"/admin/research/{trial_id}/remove", data={"csrf_token": token})
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self.store.get(trial_id)["status"], "removed")
        actions = [call[0][0] for call in self.audit]
        self.assertIn("research_pubmed_import", actions)
        self.assertIn("research_remove", actions)

    def test_admin_import_rejects_bad_pmids(self):
        token = login(self.client, "admin")
        self.client.post("/admin/research/pubmed/import", data={"csrf_token": token, "pmids": ["1 OR 1=1"]})
        self.assertEqual(self.store.counts()["total"], 0)

    def test_admin_upload_route(self):
        token = login(self.client, "admin")
        data = {"csrf_token": token, "title": "Exercise and blood pressure", "license_confirmed": "1",
                "source_kind": "literature",
                "research_file": (io.BytesIO(pdf_bytes("Exercise lowers blood pressure.")), "paper.pdf")}
        response = self.client.post("/admin/research/upload", data=data, content_type="multipart/form-data")
        self.assertEqual(response.status_code, 302)
        self.assertEqual(self.store.counts()["total"], 1)
        data = {"csrf_token": token, "title": "No licence",
                "research_file": (io.BytesIO(pdf_bytes("text")), "paper.pdf")}
        self.client.post("/admin/research/upload", data=data, content_type="multipart/form-data")
        self.assertEqual(self.store.counts()["total"], 1)

    def test_patient_research_answer_page(self):
        self.store.import_pubmed(ALL_PMIDS, client=fake_client(), added_by="admin")
        token = login(self.client, "patient")
        response = self.client.post("/research", data={"csrf_token": token,
                                                       "question": "salt substitute blood pressure"})
        self.assertEqual(response.status_code, 200)
        html = response.get_data(as_text=True)
        self.assertIn("Research literature answer", html)
        self.assertIn("peer-reviewed", html)
        self.assertIn("https://pubmed.ncbi.nlm.nih.gov/11111111/", html)
        self.assertIn("https://doi.org/10.1097/HJH.0000000000001234", html)
        self.assertIn("not a systematic review", html)
        self.assertIn('name="viewport"', html)

    def test_research_page_handles_llm_failure(self):
        def boom(prompt):
            raise RuntimeError("provider down")

        self.llm.reply = boom
        self.store.import_pubmed(["11111111"], client=fake_client(), added_by="admin")
        token = login(self.client, "clinician")
        response = self.client.post("/research", data={"csrf_token": token, "question": "salt substitute blood pressure"})
        self.assertEqual(response.status_code, 200)
        self.assertIn("temporarily unavailable", response.get_data(as_text=True))

    def test_empty_library_state(self):
        login(self.client, "patient")
        self.assertIn("research library is empty", self.client.get("/research").get_data(as_text=True))


class InitResearchTests(TempDirMixin, unittest.TestCase):
    def test_init_registers_blueprint_tables_and_route_handlers(self):
        from flask import Flask

        root = self.make_tempdir()
        saved = dict(rag_engine.ROUTE_HANDLERS)
        self.addCleanup(lambda: (rag_engine.ROUTE_HANDLERS.clear(), rag_engine.ROUTE_HANDLERS.update(saved)))
        app = Flask(__name__)
        research_routes.init_research(app, embeddings=HashEmbeddings(), llm_factory=lambda: None,
                                      db_path=os.path.join(root, "users.db"),
                                      index_dir=os.path.join(root, "research_faiss"))
        self.assertIn("research", app.blueprints)
        self.assertIn("research", app.extensions)
        self.assertIs(rag_engine.ROUTE_HANDLERS[rag_engine.RESEARCH_LITERATURE], rs.route_handler_research)
        import clinical_service

        self.assertIs(rag_engine.ROUTE_HANDLERS[rag_engine.CLINICAL_EVIDENCE], clinical_service.route_handler_clinical)
        conn = sqlite3.connect(os.path.join(root, "users.db"))
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        conn.close()
        self.assertTrue({"research_documents", "research_chunks", "evidence_reviews"} <= tables)
        self.assertFalse(os.path.exists(os.path.join(root, "research_faiss")))  # created on first add


if __name__ == "__main__":
    unittest.main()
