import io
import os
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

from docx import Document as WordDocument
from fpdf import FPDF
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from PIL import Image
from PyPDF2 import PdfReader
import pytesseract

import app as hospital_app
import rag_engine
from upload_rag import UserScopedRetriever


class FakeRag:
    last_request = None

    @classmethod
    def answer(cls, **kwargs):
        cls.last_request = kwargs
        retriever = UserScopedRetriever(
            vectorstore=kwargs["vectorstore"],
            username=kwargs["username"],
            active_upload_ids=kwargs["active_upload_ids"],
            index_lock=kwargs["index_lock"],
            max_distance=2.0,
        )
        documents = retriever.invoke(kwargs["question"])
        answer = "\n".join(document.page_content for document in documents)
        source_label = (
            rag_engine.DOCUMENT_ANSWER_LABEL
            if documents
            else rag_engine.HOSPITAL_UNAVAILABLE_LABEL
        )
        return answer or "CONTACT_SUPPORT", documents, source_label


class FakeModelNotFound(Exception):
    status_code = 404


class UploadFeatureTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.patches = [
            patch.object(hospital_app, "USERS_DB_PATH", str(root / "users.db")),
            patch.object(hospital_app, "UPLOAD_FOLDER", str(root / "uploads")),
            patch.object(hospital_app, "DB_FAISS_PATH", str(root / "faiss")),
            patch.object(hospital_app, "APPOINTMENTS_DB_PATH", str(root / "appointments.db")),
            patch.object(hospital_app, "UPLOAD_LOCK", threading.RLock()),
            patch.object(hospital_app, "vectorstore", FAISS.from_documents(
                [
                    Document(
                        page_content="Hospital visiting hours are from four to six PM.",
                        metadata={"source": "Hospital_Overview.pdf", "page": 0},
                    )
                ],
                hospital_app.embedding_model,
            )),
            patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}, clear=False),
            patch.dict(hospital_app.app.config, {"TESTING": True}),
        ]
        for item in self.patches:
            item.start()

        os.makedirs(hospital_app.UPLOAD_FOLDER, exist_ok=True)
        hospital_app.init_db()
        hospital_app.init_appointment_db()
        self.client = hospital_app.app.test_client()
        self._set_user(self.client, "patient-a")
        self._create_patient("patient-a")

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp_dir.cleanup()

    @staticmethod
    def _set_user(client, username):
        with client.session_transaction() as state:
            state["user"] = username
            state["name"] = username
            state["csrf_token"] = "test-csrf-token"
            state["chat_history"] = []

    @staticmethod
    def _set_admin(client):
        with client.session_transaction() as state:
            state.clear()
            state["admin_logged_in"] = True
            state["admin_csrf_token"] = "test-admin-csrf-token"

    @staticmethod
    def _create_patient(username):
        conn = hospital_app.users_db_connection()
        conn.execute(
            "INSERT INTO users(fullname, mobile, username, password) VALUES(?, ?, ?, ?)",
            (username, "1234567890", username, "test-password"),
        )
        conn.commit()
        conn.close()

    def _upload(self, client, files):
        data = {
            "files": [(io.BytesIO(contents), filename) for filename, contents in files]
        }
        return client.post(
            "/api/uploads",
            data=data,
            headers={"X-CSRF-Token": "test-csrf-token"},
            content_type="multipart/form-data",
        )

    @staticmethod
    def _pdf_bytes(text):
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        pdf.multi_cell(0, 10, text)
        return bytes(pdf.output())

    @staticmethod
    def _docx_bytes(text):
        document = WordDocument()
        document.add_paragraph(text)
        output = io.BytesIO()
        document.save(output)
        return output.getvalue()

    def _active_upload_ids(self, username):
        conn = hospital_app.users_db_connection()
        rows = conn.execute(
            """
            SELECT DISTINCT uploaded_documents.id
            FROM uploaded_documents
            JOIN uploaded_chunks ON uploaded_chunks.upload_id=uploaded_documents.id
            WHERE uploaded_documents.username=? AND uploaded_documents.status='ready'
            """,
            (username,),
        ).fetchall()
        conn.close()
        return [row[0] for row in rows]

    def _user_retriever(self, username):
        return UserScopedRetriever(
            vectorstore=hospital_app.vectorstore,
            username=username,
            active_upload_ids=self._active_upload_ids(username),
            index_lock=hospital_app.UPLOAD_LOCK,
            max_distance=2.0,
        )

    def test_multiple_pdf_docx_txt_and_csv_uploads_are_indexed(self):
        import csv

        csv_content = io.StringIO()
        writer = csv.writer(csv_content)
        writer.writerow(["policy", "admission"])
        writer.writerow(["requirement", "identity proof"])
        response = self._upload(
            self.client,
            [
                ("admission.pdf", self._pdf_bytes("Admission requires a government identity card.")),
                ("instructions.docx", self._docx_bytes("Bring the appointment confirmation.")),
                ("notes.txt", b"Keep the signed consent form with the patient file."),
                ("policy.csv", csv_content.getvalue().encode("utf-8")),
            ],
        )

        self.assertIn(response.status_code, (201, 207))
        results = response.get_json()["results"]
        self.assertEqual([item["status"] for item in results], ["ready"] * 4)

        restored_store = FAISS.load_local(
            hospital_app.DB_FAISS_PATH,
            hospital_app.embedding_model,
            allow_dangerous_deserialization=True,
        )
        retrieved = UserScopedRetriever(
            vectorstore=restored_store,
            username="patient-a",
            active_upload_ids=self._active_upload_ids("patient-a"),
            index_lock=hospital_app.UPLOAD_LOCK,
            max_distance=2.0,
        ).invoke("identity card admission")
        self.assertTrue(any("government identity card" in doc.page_content for doc in retrieved))
        admission_doc = next(doc for doc in retrieved if "government identity card" in doc.page_content)
        self.assertEqual(admission_doc.metadata["source_name"], "admission.pdf")
        self.assertEqual(admission_doc.metadata["page_number"], 1)
        indexed_text = "\n".join(
            document.page_content
            for document in restored_store.docstore._dict.values()
            if document.metadata.get("username") == "patient-a"
        )
        for expected in (
            "government identity card",
            "appointment confirmation",
            "signed consent form",
            "identity proof",
        ):
            self.assertIn(expected, indexed_text)

    def test_image_ocr_text_is_indexed_and_shown_as_a_source(self):
        image_bytes = io.BytesIO()
        Image.new("RGB", (240, 80), "white").save(image_bytes, format="PNG")
        with patch("pytesseract.image_to_string", return_value="Image says keep the discharge summary."):
            response = self._upload(self.client, [("notice.png", image_bytes.getvalue())])

        self.assertEqual(response.status_code, 201)
        retrieved = self._user_retriever("patient-a").invoke("discharge summary")
        image_doc = next(doc for doc in retrieved if "discharge summary" in doc.page_content)
        self.assertEqual(image_doc.metadata["source_name"], "notice.png")
        self.assertIsNone(image_doc.metadata.get("page_number"))

    def test_missing_tesseract_returns_a_clear_processing_error(self):
        image_bytes = io.BytesIO()
        Image.new("RGB", (240, 80), "white").save(image_bytes, format="PNG")
        with patch(
            "pytesseract.image_to_string",
            side_effect=pytesseract.TesseractNotFoundError(),
        ):
            response = self._upload(self.client, [("notice.png", image_bytes.getvalue())])

        result = response.get_json()["results"][0]
        self.assertEqual(result["status"], "failed")
        self.assertIn("Install Tesseract OCR", result["error"])

    def test_chat_uses_uploaded_and_hospital_content_and_keeps_followup_context(self):
        self._upload(
            self.client,
            [("admission.txt", b"Admission requires a government identity card.")],
        )
        with patch.object(hospital_app, "answer_with_rag", FakeRag.answer):
            first = self.client.post("/chat", data={"question": "What does admission require?", "csrf_token": "test-csrf-token"})
            self.assertEqual(first.status_code, 200)
            self.assertIn("government identity card", first.get_data(as_text=True))
            self.assertIn("admission.txt", first.get_data(as_text=True))
            self.assertIn(
                rag_engine.DOCUMENT_ANSWER_LABEL,
                first.get_data(as_text=True),
            )

            second = self.client.post("/chat", data={"question": "Can you repeat that?", "csrf_token": "test-csrf-token"})
            self.assertEqual(second.status_code, 200)
            self.assertIn(
                "What does admission require?",
                FakeRag.last_request["conversation_history"],
            )

    def test_removing_file_deletes_vectors_and_makes_content_unretrievable(self):
        uploaded = self._upload(
            self.client,
            [("temporary.txt", b"Unique phrase cobalt discharge instructions.")],
        ).get_json()["results"][0]
        self.assertTrue(any(
            "cobalt discharge" in document.page_content
            for document in self._user_retriever("patient-a").invoke("cobalt discharge")
        ))

        response = self.client.delete(
            f"/api/uploads/{uploaded['id']}",
            headers={"X-CSRF-Token": "test-csrf-token"},
        )
        self.assertEqual(response.status_code, 200)
        self.assertFalse(any(
            "cobalt discharge" in document.page_content
            for document in self._user_retriever("patient-a").invoke("cobalt discharge")
        ))
        self.assertEqual(
            self.client.get("/api/uploads").get_json()["uploads"],
            [],
        )

    def test_another_user_cannot_list_remove_or_retrieve_private_uploads(self):
        uploaded = self._upload(
            self.client,
            [("private.txt", b"Patient A private phrase amber appointment.")],
        ).get_json()["results"][0]
        another_client = hospital_app.app.test_client()
        self._set_user(another_client, "patient-b")

        self.assertEqual(another_client.get("/api/uploads").get_json()["uploads"], [])
        self.assertEqual(
            another_client.delete(
                f"/api/uploads/{uploaded['id']}",
                headers={"X-CSRF-Token": "test-csrf-token"},
            ).status_code,
            404,
        )
        other_user_docs = self._user_retriever("patient-b").invoke("amber appointment")
        self.assertFalse(any("private phrase amber" in doc.page_content for doc in other_user_docs))
        self.assertTrue(any(
            "private phrase amber" in doc.page_content
            for doc in self._user_retriever("patient-a").invoke("amber appointment")
        ))

    def test_hospital_chat_still_works_without_uploads(self):
        with patch.object(hospital_app, "answer_with_rag", FakeRag.answer):
            response = self.client.post("/chat", data={"question": "When are visiting hours?", "csrf_token": "test-csrf-token"})

        self.assertEqual(response.status_code, 200)
        self.assertIn("four to six PM", response.get_data(as_text=True))
        self.assertIn("Hospital_Overview.pdf", response.get_data(as_text=True))

    def test_missing_hospital_answer_has_clear_fallback_message(self):
        with patch.object(
            hospital_app,
            "answer_with_rag",
            return_value=(
                "CONTACT_SUPPORT",
                [],
                rag_engine.HOSPITAL_UNAVAILABLE_LABEL,
            ),
        ):
            response = self.client.post(
                "/chat",
                data={
                    "question": "What is Sunrise Hospital's visiting policy?",
                    "csrf_token": "test-csrf-token",
                },
            )

        self.assertIn(
            "I couldn't find this information in the uploaded documents.",
            response.get_data(as_text=True),
        )

    def test_clear_chat_requires_csrf_protected_post(self):
        hospital_app.save_chat_message(
            "patient-a",
            "Old question",
            "Old answer",
            "success",
            [],
            "",
        )

        self.assertEqual(self.client.get("/clear_chat").status_code, 405)
        self.assertEqual(
            self.client.post("/clear_chat").status_code,
            403,
        )
        cleared = self.client.post(
            "/clear_chat",
            headers={"X-CSRF-Token": "test-csrf-token"},
        )
        self.assertEqual(cleared.status_code, 200)
        self.assertEqual(cleared.get_json(), {"status": "ok"})
        self.assertEqual(hospital_app.load_chat_history("patient-a"), [])

    def test_unavailable_groq_model_shows_model_specific_help(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": ""}), patch.object(
            hospital_app, "answer_with_rag", side_effect=FakeModelNotFound("model unavailable")
        ):
            response = self.client.post("/chat", data={"question": "When are visiting hours?", "csrf_token": "test-csrf-token"})

        import re

        # Entity highlighting may wrap names such as "Groq" in <mark> tags.
        self.assertIn(
            "The configured Groq model is unavailable to this account.",
            re.sub(r"<[^>]+>", "", response.get_data(as_text=True)),
        )

    def test_upload_endpoints_require_login_and_csrf(self):
        anonymous = hospital_app.app.test_client()
        self.assertEqual(anonymous.get("/api/uploads").status_code, 401)
        self.assertEqual(
            self.client.post(
                "/api/uploads",
                data={"files": (io.BytesIO(b"text"), "file.txt")},
                content_type="multipart/form-data",
            ).status_code,
            403,
        )

    def test_document_api_aliases_reuse_private_upload_handlers(self):
        response = self.client.post(
            "/api/upload",
            data={"file": (io.BytesIO(b"Alias upload content."), "alias.txt")},
            headers={"X-CSRF-Token": "test-csrf-token"},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 201)
        upload_id = response.get_json()["results"][0]["id"]

        documents = self.client.get("/api/documents")
        self.assertEqual(documents.status_code, 200)
        self.assertEqual(documents.get_json()["uploads"][0]["name"], "alias.txt")

        another_client = hospital_app.app.test_client()
        self._set_user(another_client, "patient-b")
        self.assertEqual(
            another_client.get("/api/documents").get_json()["uploads"],
            [],
        )
        self.assertEqual(
            another_client.delete(
                f"/api/documents/{upload_id}",
                headers={"X-CSRF-Token": "test-csrf-token"},
            ).status_code,
            404,
        )

        removed = self.client.delete(
            f"/api/documents/{upload_id}",
            headers={"X-CSRF-Token": "test-csrf-token"},
        )
        self.assertEqual(removed.status_code, 200)
        self.assertEqual(self.client.get("/api/documents").get_json()["uploads"], [])

    def test_chat_page_shows_document_and_image_upload_controls(self):
        response = self.client.get("/chat")
        html = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("Add documents", html)
        self.assertIn("Add images", html)
        self.assertIn('id="pending-files"', html)
        self.assertIn('id="uploaded-files"', html)
        self.assertIn('id="upload-progress"', html)

    def test_chat_markdown_renders_readable_headings_lists_tables_and_breaks(self):
        rendered = hospital_app.render_chat_markdown(
            "## Admission steps\n\n- **Bring ID**\n- Confirm appointment\n\n"
            "| Item | Required |\n| --- | --- |\n| ID | Yes |\n\nNext<br>step"
        )

        self.assertIn("<h2>Admission steps</h2>", rendered)
        self.assertIn("<strong>Bring ID</strong>", rendered)
        self.assertIn("<ul>", rendered)
        self.assertIn("<table>", rendered)
        self.assertIn("<td>ID</td>", rendered)
        self.assertIn("Next<br>\nstep", rendered)
        self.assertNotIn("| Item |", rendered)

    def test_chat_markdown_escapes_html_and_blocks_unsafe_link_targets(self):
        rendered = hospital_app.render_chat_markdown(
            '<script>alert("x")</script> <img src=x onerror="alert(1)"> '
            '[unsafe](javascript:alert(1))'
        )

        self.assertNotIn("<script", rendered.lower())
        self.assertNotIn("<img", rendered.lower())
        self.assertNotIn("<a href=\"javascript:", rendered.lower())

    def test_duplicate_upload_is_not_processed_twice(self):
        content = b"Duplicate-safe private upload content."
        first = self._upload(self.client, [("duplicate.txt", content)])
        second = self._upload(self.client, [("renamed.txt", content)])

        self.assertEqual(first.status_code, 201)
        self.assertEqual(second.status_code, 201)
        self.assertTrue(second.get_json()["results"][0]["duplicate"])
        conn = hospital_app.users_db_connection()
        count = conn.execute("SELECT COUNT(*) FROM uploaded_documents").fetchone()[0]
        conn.close()
        self.assertEqual(count, 1)

    def test_retriever_discards_results_above_distance_threshold(self):
        class ScoredVectorStore:
            def similarity_search_with_score(self, query, k, filter):
                return [
                    (
                        Document(
                            page_content="within threshold",
                            metadata={"source_name": "near.pdf"},
                        ),
                        0.79,
                    ),
                    (
                        Document(
                            page_content="outside threshold",
                            metadata={"source_name": "far.pdf"},
                        ),
                        0.81,
                    ),
                ]

        retriever = UserScopedRetriever(
            vectorstore=ScoredVectorStore(),
            username="patient-a",
            active_upload_ids=[],
            index_lock=threading.RLock(),
            max_distance=0.8,
        )
        self.assertEqual(
            [doc.page_content for doc in retriever.invoke("question")],
            ["within threshold"],
        )

    def test_default_retriever_accepts_relevant_upload_above_old_cutoff(self):
        uploaded_document = Document(
            page_content="Emergency contact number: 555-0100.",
            metadata={"username": "patient-a", "upload_id": "upload-a"},
        )

        class ScoredVectorStore:
            @staticmethod
            def similarity_search_with_score(query, k, filter):
                return [(uploaded_document, 1.23)] if filter(uploaded_document.metadata) else []

        retriever = UserScopedRetriever(
            vectorstore=ScoredVectorStore(),
            username="patient-a",
            active_upload_ids=["upload-a"],
            index_lock=threading.RLock(),
        )

        results = retriever.invoke("give me the contact number from this")
        self.assertEqual(len(results), 1)
        self.assertIn("555-0100", results[0].page_content)

    def test_invalid_uploads_return_specific_errors(self):
        unsupported = self._upload(self.client, [("malware.exe", b"not executable")])
        self.assertEqual(unsupported.status_code, 207)
        self.assertIn("Supported files", unsupported.get_json()["results"][0]["error"])

        empty = self._upload(self.client, [("empty.txt", b"")])
        self.assertEqual(empty.status_code, 207)
        self.assertIn("empty", empty.get_json()["results"][0]["error"])

    def test_admin_policy_upload_is_shared_and_keeps_pdf_citations(self):
        self._set_admin(self.client)
        policy = self._pdf_bytes("OPD visiting hours are 9 AM to 6 PM.")
        response = self.client.post(
            "/admin_upload",
            data={
                "csrf_token": "test-admin-csrf-token",
                "policy_file": (io.BytesIO(policy), "Visitor Policy.pdf"),
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("uploaded and indexed successfully", response.get_data(as_text=True))
        conn = hospital_app.users_db_connection()
        row = conn.execute(
            """
            SELECT status FROM uploaded_documents
            WHERE username=? AND original_name=?
            """,
            (hospital_app.HOSPITAL_DOCUMENT_OWNER, "Visitor_Policy.pdf"),
        ).fetchone()
        conn.close()
        self.assertEqual(row[0], "ready")

        retrieved = self._user_retriever("patient-b").invoke("OPD visiting hours")
        policy_chunk = next(doc for doc in retrieved if "OPD visiting hours" in doc.page_content)
        self.assertEqual(policy_chunk.metadata["citation"], "Visitor_Policy.pdf, p. 1")
        self.assertNotIn("username", policy_chunk.metadata)

    def test_admin_patient_report_is_saved_in_sqlite_and_only_retrievable_by_owner(self):
        self._set_admin(self.client)
        report_text = b"Patient record has a unique test marker: emerald follow-up."
        response = self.client.post(
            "/admin_upload",
            data={
                "csrf_token": "test-admin-csrf-token",
                "patient_username": "patient-a",
                "report_file": (io.BytesIO(report_text), "report.txt"),
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn("uploaded and indexed successfully", response.get_data(as_text=True))
        conn = hospital_app.users_db_connection()
        record = conn.execute(
            """
            SELECT original_name, content
            FROM patient_medical_records WHERE username=?
            """,
            ("patient-a",),
        ).fetchone()
        conn.close()
        self.assertEqual(record, ("report.txt", report_text.decode()))
        self.assertIn("emerald follow-up", hospital_app.get_patient_history_text("patient-a"))
        self.assertTrue(any(
            "emerald follow-up" in doc.page_content
            for doc in self._user_retriever("patient-a").invoke("emerald follow-up")
        ))
        self.assertFalse(any(
            "emerald follow-up" in doc.page_content
            for doc in self._user_retriever("patient-b").invoke("emerald follow-up")
        ))
        self._set_user(self.client, "patient-a")
        history = self.client.get("/patient_history")
        self.assertEqual(history.status_code, 200)
        self.assertIn("report.txt", history.get_data(as_text=True))
        self.assertIn("emerald follow-up", history.get_data(as_text=True))
        with patch.object(hospital_app, "answer_with_rag", FakeRag.answer):
            chat = self.client.post(
                "/chat",
                data={"question": "What does my report say?", "csrf_token": "test-csrf-token"},
            )
        self.assertEqual(chat.status_code, 200)
        self.assertIn("emerald follow-up", FakeRag.last_request["patient_history"])

    def test_patient_history_shows_owned_appointments_newest_first(self):
        conn = sqlite3.connect(hospital_app.APPOINTMENTS_DB_PATH)
        conn.executemany(
            """
            INSERT INTO appointments(
                username, doctor, appointment_date, appointment_time, token_number
            ) VALUES (?, ?, ?, ?, ?)
            """,
            [
                ("patient-a", "Cardiology", "2026-10-10", "09:00", "T-A001"),
                ("patient-a", "Neurology", "2026-11-20", "10:00", "T-A002"),
                ("patient-b", "Pediatrics", "2026-11-25", "11:00", "T-B001"),
            ],
        )
        conn.commit()
        conn.close()

        response = self.client.get("/patient_history")
        page = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn("2026-11-20", page)
        self.assertIn("Neurology", page)
        self.assertIn("Booked (visit outcome not tracked)", page)
        self.assertIn("Not recorded in this system", page)
        self.assertNotIn("Pediatrics", page)
        self.assertNotIn("T-B001", page)
        self.assertLess(page.index("2026-11-20"), page.index("2026-10-10"))

    def test_patient_history_has_friendly_empty_state(self):
        response = self.client.get("/patient_history")
        self.assertEqual(response.status_code, 200)
        self.assertIn(
            "No appointments or medical reports are linked to your account yet.",
            response.get_data(as_text=True),
        )

    def test_patient_history_database_errors_are_reported(self):
        with patch.object(
            hospital_app,
            "users_db_connection",
            side_effect=sqlite3.OperationalError("database unavailable"),
        ), patch.object(hospital_app.app.logger, "exception"):
            response = self.client.get("/patient_history")

        self.assertEqual(response.status_code, 500)
        self.assertIn(
            "We couldn&#39;t load your medical history right now.",
            response.get_data(as_text=True),
        )

    def test_admin_report_upload_requires_existing_patient_and_csrf(self):
        self._set_admin(self.client)
        bad_csrf = self.client.post(
            "/admin_upload",
            data={
                "csrf_token": "wrong",
                "patient_username": "patient-a",
                "report_file": (io.BytesIO(b"private"), "report.txt"),
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        # Messages are now flashed (not passed in ?message=) to prevent spoofing.
        self.assertIn("Session expired", bad_csrf.get_data(as_text=True))

        unknown_patient = self.client.post(
            "/admin_upload",
            data={
                "csrf_token": "test-admin-csrf-token",
                "patient_username": "missing-patient",
                "report_file": (io.BytesIO(b"private"), "report.txt"),
            },
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertIn("No patient account matches", unknown_patient.get_data(as_text=True))

    def test_lcel_rag_chain_includes_retrieved_citation_context(self):
        uploaded = self._upload(
            self.client,
            [("lcel-policy.txt", b"Emerald clinic visiting ends at 6 PM.")],
        ).get_json()["results"][0]
        captured = {}

        def fake_chat(**kwargs):
            captured["model_name"] = kwargs["model_name"]

            def respond(prompt_value):
                prompt = prompt_value.to_string()
                captured.setdefault("prompts", []).append(prompt)
                if prompt.startswith("Classify the user's request"):
                    return AIMessage(content="HOSPITAL_SPECIFIC")
                if prompt.startswith("Condense retrieved hospital document passages"):
                    return AIMessage(content="The clinic closes at 6 PM.")
                return AIMessage(content="The clinic closes at 6 PM. [Source: lcel-policy.txt]")

            return RunnableLambda(respond)

        with patch.dict(os.environ, {"RAG_MAX_DISTANCE": "2.0"}), patch.object(
            rag_engine, "ChatGroq", side_effect=fake_chat
        ):
            answer, documents, source_label = rag_engine.answer_with_rag(
                question="When does the Emerald clinic close?",
                username="patient-a",
                vectorstore=hospital_app.vectorstore,
                active_upload_ids=[uploaded["id"]],
                patient_history="No past medical history recorded.",
                conversation_history="No prior conversation.",
                index_lock=hospital_app.UPLOAD_LOCK,
                groq_api_key="test-key",
            )

        self.assertEqual(answer, "The clinic closes at 6 PM. [Source: lcel-policy.txt]")
        self.assertEqual(source_label, rag_engine.DOCUMENT_ANSWER_LABEL)
        self.assertEqual(captured["model_name"], "openai/gpt-oss-120b")
        self.assertTrue(any("Emerald clinic" in doc.page_content for doc in documents))
        # Only cited documents are returned (source chips = cited only).
        self.assertEqual({doc.metadata["citation"] for doc in documents}, {"lcel-policy.txt"})
        prompts = captured["prompts"]
        if any(p.startswith("Condense retrieved hospital document passages") for p in prompts):
            # Contextual summarization runs between routing and answering.
            self.assertEqual(len(prompts), 3)
            self.assertTrue(
                prompts[1].startswith("Condense retrieved hospital document passages")
            )
            self.assertIn("Emerald clinic visiting ends at 6 PM.", prompts[1])
        else:
            self.assertEqual(len(prompts), 2)
        answer_prompt = prompts[-1]
        # The fake summary has no citation, so validation falls back to raw passages.
        self.assertIn("[Source: lcel-policy.txt]", answer_prompt)
        self.assertIn("Cite every factual statement", answer_prompt)
        # Hospital questions never receive patient history (privacy minimisation).
        self.assertIn(rag_engine.HISTORY_NOT_INCLUDED, answer_prompt)
        self.assertIn("Emerald clinic visiting ends at 6 PM.", answer_prompt)

    def test_hybrid_chat_answers_general_questions_without_relevant_documents(self):
        class EmptyVectorStore:
            @staticmethod
            def similarity_search_with_score(*_args, **_kwargs):
                return []

        for route, expected_answer, expected_label in (
            (
                "GENERAL_HEALTHCARE",
                "A fever is a temporary rise in body temperature.",
                rag_engine.GENERAL_ANSWER_LABEL,
            ),
            (
                "HOSPITAL_SPECIFIC",
                "CONTACT_SUPPORT",
                rag_engine.HOSPITAL_UNAVAILABLE_LABEL,
            ),
        ):
            with self.subTest(route=route):
                prompts = []

                def fake_chat(**_kwargs):
                    def respond(prompt_value):
                        prompt = prompt_value.to_string()
                        prompts.append(prompt)
                        if prompt.startswith("Classify the user's request"):
                            return AIMessage(content=route)
                        return AIMessage(content=expected_answer)

                    return RunnableLambda(respond)

                with patch.object(rag_engine, "ChatGroq", side_effect=fake_chat):
                    answer, documents, source_label = rag_engine.answer_with_rag(
                        question=(
                            "What is a fever?"
                            if route == "GENERAL_HEALTHCARE"
                            else "What are Sunrise Hospital's visiting hours?"
                        ),
                        username="patient-a",
                        vectorstore=EmptyVectorStore(),
                        active_upload_ids=[],
                        patient_history=rag_engine.NO_PATIENT_HISTORY,
                        conversation_history="No prior conversation.",
                        index_lock=threading.RLock(),
                        groq_api_key="test-key",
                    )

                self.assertEqual(answer, expected_answer)
                self.assertEqual(documents, [])
                self.assertEqual(source_label, expected_label)
                if route == "GENERAL_HEALTHCARE":
                    self.assertIn(
                        "Do not claim or imply that the answer comes from Sunrise",
                        prompts[-1],
                    )
                else:
                    self.assertEqual(len(prompts), 1)

    def test_explicit_document_question_prefers_global_over_user_upload(self):
        global_document = Document(
            page_content="Phone: 555-0111",
            metadata={"source_name": "Global_Contacts.txt", "page_number": 1},
        )
        uploaded_document = Document(
            page_content="Phone: 555-0100",
            metadata={
                "source_name": "private-contacts.txt",
                "page_number": 1,
                "username": "patient-a",
                "upload_id": "upload-a",
            },
        )
        captured_prompts = []

        class DocumentStore:
            @staticmethod
            def similarity_search_with_score(query, k, filter):
                return [
                    (document, 0.2)
                    for document in (global_document, uploaded_document)
                    if filter(document.metadata)
                ]

        def fake_chat(**_kwargs):
            def respond(prompt_value):
                prompt = prompt_value.to_string()
                captured_prompts.append(prompt)
                if prompt.startswith("Classify the user's request"):
                    return AIMessage(content="PATIENT_HISTORY")
                raise AssertionError("Contact details should be copied from the retrieved source.")

            return RunnableLambda(respond)

        with patch.object(rag_engine, "ChatGroq", side_effect=fake_chat):
            answer, documents, source_label = rag_engine.answer_with_rag(
                question="give me the contact number from this",
                username="patient-a",
                vectorstore=DocumentStore(),
                active_upload_ids=["upload-a"],
                patient_history=rag_engine.NO_PATIENT_HISTORY,
                conversation_history="No prior conversation.",
                index_lock=hospital_app.UPLOAD_LOCK,
                groq_api_key="test-key",
            )

        self.assertIn("555-0111", answer)
        self.assertNotIn("555-0100", answer)
        self.assertEqual(source_label, rag_engine.DOCUMENT_ANSWER_LABEL)
        self.assertTrue(
            any(doc.metadata.get("source_name") == "Global_Contacts.txt" for doc in documents),
            [sorted(doc.metadata.keys()) for doc in documents],
        )
        self.assertNotIn(
            "private-contacts.txt",
            " ".join(doc.metadata.get("source_name", "") for doc in documents),
        )
        self.assertIn("[Source: Global_Contacts.txt, p. 1]", answer)
        self.assertEqual(len(captured_prompts), 1)

    def test_contact_details_are_extracted_verbatim_and_masked_numbers_are_flagged(self):
        contact_page = Document(
            page_content=(
                "• Phone: +91-XXXXXXXXXX\n"
                "• Email: support@sunrisehospital.com\n"
                "• Address: Hyderabad, Telangana, India"
            ),
            metadata={"source_name": "Hospital_Overview.pdf", "page_number": 11},
        )
        emergency_page = Document(
            page_content="• Emergency Helpline: XXX-XXX-XXXX",
            metadata={"source_name": "Hospital_Overview.pdf", "page_number": 10},
        )
        unrelated_page = Document(
            page_content="Cardiology provides consultation for heart conditions.",
            metadata={
                "source_name": "cardiology.pdf",
                "page_number": 2,
                "username": "patient-a",
                "upload_id": "cardiology-upload",
            },
        )
        documents = [contact_page, emergency_page, unrelated_page]
        queries = []
        captured_prompts = []

        class DocumentStore:
            @staticmethod
            def similarity_search_with_score(query, k, filter):
                queries.append(query)
                if "emergency helpline" in query:
                    candidates = [emergency_page]
                elif "phone email address" in query:
                    candidates = [contact_page]
                else:
                    candidates = documents
                return [
                    (document, 0.2)
                    for document in candidates
                    if filter(document.metadata)
                ]

        def fake_chat(**_kwargs):
            def respond(prompt_value):
                prompt = prompt_value.to_string()
                captured_prompts.append(prompt)
                if prompt.startswith("Classify the user's request"):
                    return AIMessage(content="HOSPITAL_SPECIFIC")
                raise AssertionError("Exact contact details should be extracted from source text.")

            return RunnableLambda(respond)

        with patch.object(rag_engine, "ChatGroq", side_effect=fake_chat):
            answer, retrieved, label = rag_engine.answer_with_rag(
                question="what contact details does Sunrise Hospital provide?",
                username="patient-a",
                vectorstore=DocumentStore(),
                active_upload_ids=[],
                patient_history=rag_engine.NO_PATIENT_HISTORY,
                conversation_history="No prior conversation.",
                index_lock=threading.RLock(),
                groq_api_key="test-key",
            )

        self.assertIn("+91-XXXXXXXXXX", answer)
        self.assertIn("masked in the document; actual value is not provided", answer)
        self.assertIn("support@sunrisehospital.com", answer)
        self.assertIn("Hyderabad, Telangana, India", answer)
        self.assertIn("XXX-XXX-XXXX", answer)
        self.assertIn("[Source: Hospital_Overview.pdf, p. 11]", answer)
        self.assertIn("[Source: Hospital_Overview.pdf, p. 10]", answer)
        self.assertEqual(label, rag_engine.DOCUMENT_ANSWER_LABEL)
        self.assertEqual(
            {document.metadata["source_name"] for document in retrieved},
            {"Hospital_Overview.pdf"},
        )
        self.assertIn("emergency helpline ambulance contact phone", queries)
        self.assertIn("phone email address contact information", queries)
        self.assertEqual(len(captured_prompts), 1)

    def test_document_reference_uses_global_sources_without_user_uploads(self):
        hospital_document = Document(
            page_content="Phone: +91-XXXXXXXXXX",
            metadata={"source_name": "Hospital_Overview.pdf", "page_number": 11},
        )
        prompts = []

        class SharedOnlyDocumentStore:
            @staticmethod
            def similarity_search_with_score(query, k, filter):
                return [(hospital_document, 0.1)] if filter(hospital_document.metadata) else []

        def fake_chat(**_kwargs):
            def respond(prompt_value):
                prompt = prompt_value.to_string()
                prompts.append(prompt)
                return AIMessage(content="PATIENT_HISTORY")

            return RunnableLambda(respond)

        with patch.object(rag_engine, "ChatGroq", side_effect=fake_chat):
            answer, documents, label = rag_engine.answer_with_rag(
                question="give me the contact details from this document",
                username="patient-a",
                vectorstore=SharedOnlyDocumentStore(),
                active_upload_ids=[],
                patient_history=rag_engine.NO_PATIENT_HISTORY,
                conversation_history="No prior conversation.",
                index_lock=threading.RLock(),
                groq_api_key="test-key",
            )

        self.assertIn("+91-XXXXXXXXXX", answer)
        self.assertIn("masked in the document", answer)
        self.assertEqual(len(documents), 1)
        self.assertEqual(label, rag_engine.DOCUMENT_ANSWER_LABEL)
        self.assertEqual(len(prompts), 1)

    def test_booking_generates_a_token_and_rejects_invalid_slots(self):
        appointment_day = hospital_app.datetime.now().date() + hospital_app.timedelta(days=1)
        while appointment_day.weekday() == 6:
            appointment_day += hospital_app.timedelta(days=1)
        appointment_date = appointment_day.strftime("%Y-%m-%d")

        invalid = self.client.post(
            "/book_slot",
            data={
                "doctor": "Cardiology",
                "date": "2000-01-01",
                "time": "09:00",
                "csrf_token": "test-csrf-token",
            },
        )
        self.assertEqual(invalid.status_code, 200)
        self.assertIn("slot is unavailable", invalid.get_data(as_text=True))

        booked = self.client.post(
            "/book_slot",
            data={
                "doctor": "Cardiology",
                "date": appointment_date,
                "time": "09:00",
                "csrf_token": "test-csrf-token",
            },
        )
        self.assertEqual(booked.status_code, 302)
        self.assertRegex(booked.headers["Location"], r"booked_token=T-[A-Z0-9]{4}")
        dashboard = self.client.get("/dashboard")
        self.assertRegex(dashboard.get_data(as_text=True), r"Token:</strong> T-[A-Z0-9]{4}")
        self.assertIn("Slip", dashboard.get_data(as_text=True))

        conn = sqlite3.connect(hospital_app.APPOINTMENTS_DB_PATH)
        appointment = conn.execute(
            "SELECT id, token_number FROM appointments WHERE username=?",
            ("patient-a",),
        ).fetchone()
        conn.close()
        self.assertRegex(appointment[1], r"^T-[A-Z0-9]{4}$")
        slip = self.client.get(f"/download_slip/{appointment[0]}")
        self.assertEqual(slip.status_code, 200)
        self.assertTrue(slip.content_type.startswith("application/pdf"))
        self.assertTrue(slip.data.startswith(b"%PDF"))
        pdf_text = PdfReader(io.BytesIO(slip.data)).pages[0].extract_text()
        self.assertIn("Patient Name: patient-a", pdf_text)
        self.assertIn("Doctor Name/Department: Cardiology", pdf_text)
        self.assertIn(f"Date: {appointment_date}", pdf_text)
        self.assertIn("Time: 09:00", pdf_text)
        self.assertIn(f"Token Number: {appointment[1]}", pdf_text)

    def test_chat_markdown_keeps_safe_entity_highlight_markup(self):
        marked_html = (
            '<p><mark class="medical-highlight medical-highlight--disease">diabetes</mark>'
            '<mark class="medical-highlight">legacy</mark>'
            '<script>alert(1)</script></p>'
        )
        with patch.object(
            hospital_app,
            "highlight_html_text_nodes",
            return_value=marked_html,
        ):
            rendered = hospital_app.render_chat_markdown("diabetes")

        self.assertIn(
            '<mark class="medical-highlight medical-highlight--disease">diabetes</mark>',
            rendered,
        )
        # The bare base class is no longer an allowed value on its own.
        self.assertIn("<mark>legacy</mark>", rendered)
        self.assertNotIn("<script>", rendered)


if __name__ == "__main__":
    unittest.main()
