"""Clickable citations, uploaded-file management and chat progress streaming."""
import io
import json
import os
import re
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from pypdf import PdfReader

import app as hospital_app
import citations
import database
import main
import rag_engine
from tests.a4_support import HospitalAppTestCase, future_weekday
from tests.test_rag_engine_v2 import EngineTestCase, FakeLLM, ask as engine_ask

ROOT = Path(__file__).resolve().parents[1]
HOSPITAL_PDF = ROOT / "data" / "documents" / "Hospital_Overview.pdf"
PAGE_7 = PdfReader(str(HOSPITAL_PDF)).pages[6].extract_text()
ICU_START = PAGE_7.index("Intensive Care Unit (ICU) Visiting Policy")
ICU_PASSAGE = PAGE_7[ICU_START:ICU_START + 330]


def hospital_document(text=ICU_PASSAGE, page_index=6):
    return Document(page_content=text, metadata={
        "source": "data\\documents\\Hospital_Overview.pdf", "page": page_index,
        "citation": f"Hospital_Overview.pdf, p. {page_index + 1}",
        "source_name": "Hospital_Overview.pdf", "page_number": page_index + 1, "doc_type": "hospital",
    })


# ---------------------------------------------------------------------------
# Unit: citation records, rendering, passage location
# ---------------------------------------------------------------------------

class CitationUnitTests(unittest.TestCase):
    def test_build_citations_keeps_metadata_and_exact_passages(self):
        records = citations.build_citations([hospital_document(), hospital_document("Second chunk text here.")])
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["label"], "Hospital_Overview.pdf, p. 7")
        self.assertEqual(record["page"], 7)
        self.assertEqual(record["file"], "Hospital_Overview.pdf")
        self.assertEqual(record["passages"], [ICU_PASSAGE.strip(), "Second chunk text here."])

    def test_upload_and_research_records(self):
        upload = Document(page_content="HbA1c 7.2 %", metadata={
            "citation": "lab.pdf, p. 1", "source_name": "lab.pdf", "page_number": 1,
            "upload_id": "up-1", "username": "pat", "doc_type": "patient_upload"})
        research = Document(page_content="Salt substitution lowered BP.", metadata={
            "citation": "Neal et al., N Engl J Med 2021 (PMID 34459569)", "source_name": "Effect of Salt",
            "doc_type": "research", "pmid": "34459569", "url": "https://pubmed.ncbi.nlm.nih.gov/34459569/"})
        bad_url = Document(page_content="x", metadata={"citation": "r2", "doc_type": "research",
                                                       "url": "javascript:alert(1)"})
        records = citations.build_citations([upload, research, bad_url])
        self.assertEqual(records[0]["upload_id"], "up-1")
        self.assertNotIn("file", records[0])
        self.assertEqual(records[1]["url"], "https://pubmed.ncbi.nlm.nih.gov/34459569/")
        self.assertNotIn("url", records[2])

    def test_only_matching_labels_become_buttons_and_text_is_escaped(self):
        records = citations.build_citations([hospital_document()])
        chat = {"id": 42, "citations": records,
                "answer": "ICU visiting is 5:00 PM [Source: Hospital_Overview.pdf, p. 7]. "
                          "Parking [Source: invented<b>.pdf, p. 99]."}
        html = str(hospital_app.render_chat_answer(chat))
        self.assertIn('class="citation-link" data-message-id="42" data-citation-index="0"', html)
        self.assertIn('citation-unlinked', html)
        self.assertNotIn("<b>.pdf", html)
        self.assertIn("invented&lt;b&gt;.pdf", html)
        self.assertNotIn("<code>cite", html)

    def test_fullwidth_brackets_and_multiple_labels_are_linked(self):
        records = citations.build_citations([hospital_document(), hospital_document("Page 3 text", 2)])
        chat = {"id": 1, "citations": records,
                "answer": "A【Source: Hospital_Overview.pdf, p. 7】 B [Source: Hospital_Overview.pdf, p. 3; Hospital_Overview.pdf, p. 7]"}
        html = str(hospital_app.render_chat_answer(chat))
        self.assertEqual(html.count('class="citation-link"'), 3)
        self.assertIn('data-citation-index="1"', html)

    def test_locate_spans_tolerates_whitespace_differences(self):
        page = "Header\nICU visiting hours are   strictly\nregulated to maintain care.\nFooter"
        spans = citations.locate_spans(page, "ICU visiting hours are strictly regulated to maintain care.")
        self.assertEqual(len(spans), 1)
        start, end = spans[0]
        self.assertTrue(page[start:end].startswith("ICU visiting"))
        self.assertTrue(page[start:end].endswith("care."))
        self.assertEqual(citations.locate_spans(page, "text that is not on this page at all"), [])

    def test_supporting_sentences_match_the_answer_claim(self):
        passage = ("ICU visiting hours are strictly regulated. Visiting Time: 5:00 PM - 5:30 PM. "
                   "Only one visitor per patient is allowed during the visiting period.")
        support = citations.supporting_sentences([passage], ["ICU visiting time is 5:00 PM to 5:30 PM"])
        self.assertIn("Visiting Time: 5:00 PM - 5:30 PM.", support)
        self.assertNotIn("Only one visitor per patient is allowed during the visiting period.", support[:1])


# ---------------------------------------------------------------------------
# Integration through the API (FastAPI + mounted Flask)
# ---------------------------------------------------------------------------

class ApiTestBase(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        users_path, appointments_path = str(root / "users.db"), str(root / "appointments.db")
        self.patches = [
            patch.object(main.hospital, "USERS_DB_PATH", users_path),
            patch.object(main.hospital, "APPOINTMENTS_DB_PATH", appointments_path),
            patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}, clear=False),
        ]
        for item in self.patches:
            item.start()
        main.hospital.init_db()
        main.hospital.init_appointment_db()
        database.configure_databases(
            users_url=f"sqlite:///{Path(users_path).as_posix()}",
            appointments_url=f"sqlite:///{Path(appointments_path).as_posix()}",
        )
        database.init_orm_database()
        conn = main.hospital.users_db_connection()
        conn.executemany("INSERT INTO users(fullname, mobile, username, password) VALUES(?, ?, ?, ?)",
                         [("A", "1", "patient-a", "test-password"), ("B", "2", "patient-b", "test-password")])
        conn.commit()
        conn.close()
        main.hospital.LOGIN_LIMITER.reset()
        self.client = TestClient(main.app)
        self.client.__enter__()
        self.csrf = self.login(self.client, "patient-a")

    def tearDown(self):
        self.client.__exit__(None, None, None)
        database.users_engine.dispose()
        database.appointments_engine.dispose()
        for item in reversed(self.patches):
            item.stop()
        self.temp_dir.cleanup()

    @staticmethod
    def login(client, username):
        page = client.get("/login")
        token = re.search(r'name="csrf_token" value="([^"]+)"', page.text).group(1)
        client.post("/login", data={"username": username, "password": "test-password", "csrf_token": token})
        chat = client.get("/chat")
        return re.search(r'<meta name="csrf-token" content="([^"]+)"', chat.text).group(1)


class CitationApiTests(ApiTestBase):
    ANSWER = "ICU visiting time is 5:00 PM to 5:30 PM [Source: Hospital_Overview.pdf, p. 7]."

    def ask(self):
        with patch.object(main, "answer_with_rag",
                          return_value=(self.ANSWER, [hospital_document()], "Hospital document answer")):
            response = self.client.post("/api/ask", json={"question": "ICU visiting hours?"},
                                        headers={"X-CSRF-Token": self.csrf})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_answer_renders_clickable_citation_and_panel_data_is_genuine(self):
        data = self.ask()
        message_id = data["message_id"]
        page = self.client.get(f"/chat?c={data['conversation_id']}").text
        self.assertIn(f'data-message-id="{message_id}" data-citation-index="0"', page)
        self.assertIn('id="side-panel"', page)

        detail = self.client.get(f"/api/citations/{message_id}/0").json()
        self.assertEqual(detail["name"], "Hospital_Overview.pdf")
        self.assertEqual(detail["page"], 7)
        self.assertEqual(detail["page_count"], len(PdfReader(str(HOSPITAL_PDF)).pages))
        self.assertEqual(detail["page_text"], PAGE_7)  # real text of the cited page
        self.assertEqual(detail["passages"], [ICU_PASSAGE.strip()])
        self.assertEqual(detail["file_url"], "/documents/hospital/Hospital_Overview.pdf")
        passage_start, passage_end = detail["highlights"]["passage"][0]
        self.assertIn("Intensive Care Unit (ICU) Visiting Policy", PAGE_7[passage_start:passage_end])
        support_text = " ".join(PAGE_7[s:e] for s, e in detail["highlights"]["support"])
        self.assertIn("5:00 PM", support_text)
        self.assertEqual(detail["claims"], ["ICU visiting time is 5:00 PM to 5:30 PM."])

        pdf = self.client.get(detail["file_url"])
        self.assertEqual(pdf.status_code, 200)
        self.assertEqual(pdf.headers["content-type"], "application/pdf")
        self.assertTrue(pdf.content.startswith(b"%PDF"))
        self.assertEqual(pdf.headers["x-frame-options"], "SAMEORIGIN")

    def test_citations_are_private_and_bounded(self):
        data = self.ask()
        self.assertEqual(self.client.get(f"/api/citations/{data['message_id']}/5").status_code, 404)
        other = TestClient(main.app)
        self.login(other, "patient-b")
        self.assertEqual(other.get(f"/api/citations/{data['message_id']}/0").status_code, 404)
        other.close()
        self.assertEqual(TestClient(main.app).get(f"/api/citations/{data['message_id']}/0").status_code, 401)

    def test_hospital_file_route_rejects_unknown_and_traversal(self):
        self.assertEqual(self.client.get("/documents/hospital/not-there.pdf").status_code, 404)
        self.assertEqual(self.client.get("/documents/hospital/..%5Cusers.db").status_code, 404)
        self.assertIn(TestClient(main.app).get("/documents/hospital/Hospital_Overview.pdf",
                                               follow_redirects=False).status_code, (302, 303, 307))

    def test_legacy_message_without_passages_still_opens_real_page(self):
        conn = main.hospital.users_db_connection()
        cursor = conn.execute(
            "INSERT INTO chat_history(username, question, answer, res_type, sources) VALUES(?,?,?,?,?)",
            ("patient-a", "ICU?", self.ANSWER, "success",
             json.dumps({"items": [{"name": "Hospital_Overview.pdf", "page": 7}], "label": "Hospital document answer"})))
        conn.commit()
        message_id = cursor.lastrowid
        conn.close()
        detail = self.client.get(f"/api/citations/{message_id}/0").json()
        self.assertEqual(detail["page_text"], PAGE_7)
        self.assertEqual(detail["passages"], [])
        self.assertTrue(any("saved before" in note for note in detail["notes"]))


class ProgressStreamTests(ApiTestBase):
    @staticmethod
    def events(response):
        parsed = []
        for block in response.text.strip().split("\n\n"):
            name = re.search(r"^event: (.+)$", block, re.M).group(1)
            data = json.loads(re.search(r"^data: (.+)$", block, re.M).group(1))
            parsed.append((name, data))
        return parsed

    def test_stream_reports_real_stages_then_result(self):
        def fake_engine(**kwargs):
            kwargs["progress"]("understanding")
            kwargs["progress"]("searching")
            kwargs["progress"]("evidence")
            kwargs["progress"]("generating")
            return "Answer [Source: Hospital_Overview.pdf, p. 7]", [hospital_document()], "Hospital document answer"

        with patch.object(main, "answer_with_rag", side_effect=fake_engine):
            response = self.client.post("/api/ask/stream", json={"question": "ICU?", "conversation_id": None},
                                        headers={"X-CSRF-Token": self.csrf})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        events = self.events(response)
        self.assertEqual([e[1]["stage"] for e in events if e[0] == "stage"],
                         ["understanding", "searching", "evidence", "generating"])
        self.assertEqual(events[0][1]["message"], "Understanding your question...")
        self.assertEqual(events[-1][0], "result")
        self.assertIsInstance(events[-1][1]["message_id"], int)

    def test_stream_reports_provider_failure_as_error_event(self):
        error = RuntimeError("both providers failed")
        error.llm_provider = "Groq"
        with patch.object(main, "answer_with_rag", side_effect=error):
            response = self.client.post("/api/ask/stream", json={"question": "ICU?"},
                                        headers={"X-CSRF-Token": self.csrf})
        events = self.events(response)
        self.assertEqual(events[-1][0], "error")
        self.assertEqual(events[-1][1]["status"], 503)
        self.assertTrue(events[-1][1]["detail"])

    def test_stream_requires_session_and_csrf(self):
        self.assertEqual(TestClient(main.app).post("/api/ask/stream", json={"question": "x"}).status_code, 401)
        self.assertEqual(self.client.post("/api/ask/stream", json={"question": "x"},
                                          headers={"X-CSRF-Token": "wrong"}).status_code, 403)

    def test_chat_page_has_loading_indicator_and_uses_stream(self):
        page = self.client.get("/chat").text
        self.assertIn("/api/ask/stream", page)
        self.assertIn("typing-dots", page)
        self.assertIn("submissionInProgress", page)


class EngineProgressTests(EngineTestCase):
    def run_question(self, question, llm):
        stages = []
        with patch.object(rag_engine, "answer_with_rag", wraps=rag_engine.answer_with_rag):
            original = rag_engine.answer_with_rag

            def with_progress(**kwargs):
                kwargs["progress"] = stages.append
                return original(**kwargs)

            with patch.object(rag_engine, "answer_with_rag", side_effect=with_progress):
                engine_ask(question, llm)
        return stages

    def test_document_answer_reports_all_four_stages_in_order(self):
        llm = FakeLLM(route="HOSPITAL_SPECIFIC", answer="Visiting 4 PM [Source: Hospital_Overview.pdf, p. 3]")
        self.assertEqual(self.run_question("When is visiting time at the hospital?", llm),
                         ["understanding", "searching", "evidence", "generating"])

    def test_non_medical_question_is_refused_without_search_or_generation(self):
        llm = FakeLLM(route="GENERAL_TOPIC", answer="Paris.")
        self.assertEqual(self.run_question("What is the capital of France?", llm), ["understanding"])

    def test_failing_progress_callback_never_breaks_answering(self):
        def broken(_stage):
            raise RuntimeError("ui gone")
        request = rag_engine.RouteRequest(question="q", username="u", role=None, vectorstore=None,
                                          active_upload_ids=[], index_lock=threading.RLock(),
                                          patient_history="", conversation_history="", llm=None,
                                          progress=broken)
        rag_engine._report_progress(request, "searching")  # must not raise


# ---------------------------------------------------------------------------
# Uploaded file management (Flask client, isolated FAISS + folders)
# ---------------------------------------------------------------------------

class UploadedFileManagementTests(HospitalAppTestCase):
    def setUp(self):
        super().setUp()
        self.create_user("file-owner")
        self.create_user("someone-else")
        self.set_patient(self.client, "file-owner")

    def upload(self, client, name, data):
        return client.post("/api/uploads", data={"files": [(io.BytesIO(data), name)]},
                           headers={"X-CSRF-Token": "test-csrf-token"}, content_type="multipart/form-data")

    def uploads(self):
        return self.client.get("/api/uploads").get_json()["uploads"]

    def test_list_view_download_and_isolation(self):
        response = self.upload(self.client, "notes.txt", b"Blood pressure diary: 130/85 mmHg.")
        self.assertEqual(response.status_code, 201, response.get_data(as_text=True))
        item = self.uploads()[0]
        self.assertEqual(item["name"], "notes.txt")
        self.assertEqual(item["type"], ".txt")
        self.assertEqual(item["size"], len(b"Blood pressure diary: 130/85 mmHg."))
        self.assertEqual(item["status"], "ready")
        self.assertTrue(item["created_at"])
        self.assertTrue(item["available"])

        view = self.client.get(f"/api/uploads/{item['id']}/file")
        self.assertEqual(view.status_code, 200)
        self.assertTrue(view.headers["Content-Type"].startswith("text/plain"))
        self.assertNotIn("attachment", view.headers.get("Content-Disposition", ""))
        self.assertEqual(view.get_data(), b"Blood pressure diary: 130/85 mmHg.")
        download = self.client.get(f"/api/uploads/{item['id']}/file?download=1")
        self.assertIn("attachment", download.headers["Content-Disposition"])
        self.assertIn("notes.txt", download.headers["Content-Disposition"])

        other = hospital_app.app.test_client()
        self.set_patient(other, "someone-else")
        self.assertEqual(other.get(f"/api/uploads/{item['id']}/file").status_code, 404)
        self.assertEqual(other.get(f"/api/uploads/{item['id']}/text").status_code, 404)
        self.assertEqual(other.delete(f"/api/uploads/{item['id']}",
                                      headers={"X-CSRF-Token": "test-csrf-token"}).status_code, 404)

    def test_docx_preview_text_and_download_only(self):
        from docx import Document as DocxDocument

        buffer = io.BytesIO()
        document = DocxDocument()
        document.add_paragraph("Discharge advice: walk 20 minutes daily.")
        document.save(buffer)
        self.assertEqual(self.upload(self.client, "advice.docx", buffer.getvalue()).status_code, 201)
        item = self.uploads()[0]
        text = self.client.get(f"/api/uploads/{item['id']}/text").get_json()["text"]
        self.assertIn("walk 20 minutes daily", text)
        view = self.client.get(f"/api/uploads/{item['id']}/file")
        self.assertIn("attachment", view.headers["Content-Disposition"])  # DOCX is never rendered inline

    def test_delete_removes_file_vectors_and_search_but_nothing_else(self):
        self.upload(self.client, "keep.txt", b"Keep this unique zebra-allergy note.")
        self.upload(self.client, "remove.txt", b"Remove this unique quokka-fracture note.")
        others = hospital_app.app.test_client()
        self.set_patient(others, "someone-else")
        self.upload(others, "theirs.txt", b"Another patient's walrus note.")
        conn = sqlite3.connect(hospital_app.APPOINTMENTS_DB_PATH)
        conn.execute("INSERT INTO appointments(username, doctor, appointment_date, appointment_time, token_number)"
                     " VALUES(?,?,?,?,?)", ("file-owner", "Cardiology", future_weekday(), "10:00", "T-TEST1"))
        conn.commit()
        conn.close()

        items = {item["name"]: item for item in self.uploads()}
        target = items["remove.txt"]
        conn = hospital_app.users_db_connection()
        storage = conn.execute("SELECT storage_name FROM uploaded_documents WHERE id=?", (target["id"],)).fetchone()[0]
        faiss_ids = [r[0] for r in conn.execute("SELECT faiss_id FROM uploaded_chunks WHERE upload_id=?", (target["id"],))]
        conn.close()
        self.assertTrue(faiss_ids)
        self.assertTrue(os.path.exists(os.path.join(hospital_app.UPLOAD_FOLDER, storage)))
        vectors_before = hospital_app.vectorstore.index.ntotal

        response = self.client.delete(f"/api/uploads/{target['id']}", headers={"X-CSRF-Token": "test-csrf-token"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"removed": True})

        self.assertEqual([i["name"] for i in self.uploads()], ["keep.txt"])
        self.assertFalse(os.path.exists(os.path.join(hospital_app.UPLOAD_FOLDER, storage)))
        present = set(hospital_app.vectorstore.index_to_docstore_id.values())
        self.assertFalse(set(faiss_ids) & present)
        self.assertEqual(hospital_app.vectorstore.index.ntotal, vectors_before - len(faiss_ids))
        all_text = " ".join(d.page_content for d in hospital_app.vectorstore.docstore._dict.values())
        self.assertNotIn("quokka-fracture", all_text)
        self.assertIn("zebra-allergy", all_text)
        self.assertIn("walrus", all_text)
        self.assertEqual(self.client.get(f"/api/uploads/{target['id']}/file").status_code, 404)
        conn = sqlite3.connect(hospital_app.APPOINTMENTS_DB_PATH)
        self.assertEqual(conn.execute("SELECT count(*) FROM appointments WHERE username='file-owner'").fetchone()[0], 1)
        conn.close()
        self.assertEqual(len(others.get("/api/uploads").get_json()["uploads"]), 1)

    def test_chat_page_offers_file_actions(self):
        page = self.client.get("/chat").get_data(as_text=True)
        for text in ("formatBytes", "?download=1", "openFilePreview", "permanently removed"):
            self.assertIn(text, page)


if __name__ == "__main__":
    unittest.main()
