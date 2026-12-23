import contextlib
import importlib
import io
import os
import sqlite3
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

from docx import Document as WordDocument
from fpdf import FPDF
from langchain_core.embeddings import Embeddings
from PIL import Image, ImageDraw, ImageFont

warnings.filterwarnings("ignore", category=DeprecationWarning)

import rag_config  # noqa: E402
import upload_rag  # noqa: E402
from upload_rag import (  # noqa: E402
    UploadProcessingError,
    extract_upload_documents,
    extract_upload_documents_and_text,
    is_heading_line,
    resolve_tesseract_cmd,
)

CHUNK_ENV_KEYS = ("RAG_CHUNK_SIZE", "RAG_CHUNK_OVERLAP")


def pdf_bytes(pages):
    pdf = FPDF()
    for lines in pages:
        pdf.add_page()
        pdf.set_font("Helvetica", size=12)
        for line in lines:
            pdf.multi_cell(0, 8, line)
            pdf.ln(2)
    return bytes(pdf.output())


def text_image(text, size=(900, 160)):
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.load_default(size=42)
    except TypeError:  # very old Pillow
        font = ImageFont.load_default()
    draw.text((20, 50), text, fill="black", font=font)
    return image


def tesseract_available():
    command = resolve_tesseract_cmd()
    return bool(command) and (os.path.isfile(command) or command == "tesseract")


class CleanEnvMixin:
    def setUp(self):
        self._env = patch.dict(os.environ, {}, clear=False)
        self._env.start()
        for key in CHUNK_ENV_KEYS:
            os.environ.pop(key, None)

    def tearDown(self):
        self._env.stop()


class HeadingHeuristicTests(unittest.TestCase):
    def test_numbered_and_all_caps_lines_are_headings(self):
        for line in (
            "I. Departmental Overview & Clinical Philosophy",
            "III. Operational Metrics & Emergency Triage.",
            "2. Cardiology Department",
            "4.1 Visiting Rules",
            "DISCHARGE SUMMARY",
            "LAB RESULTS 2024",
        ):
            with self.subTest(line=line):
                self.assertTrue(is_heading_line(line))

    def test_sentences_and_list_items_are_not_headings(self):
        for line in (
            "1. Take one tablet twice daily after meals.",
            "1. bring your identity card",
            "The Cardiology Department offers echocardiography.",
            "Phone: +91-XXXXXXXXXX",
            "OK",
            "THIS LINE IS A VERY LONG SHOUTED SENTENCE THAT GOES ON FOR FAR TOO MANY WORDS",
            "NOTE.",
        ):
            with self.subTest(line=line):
                self.assertFalse(is_heading_line(line))


class PdfExtractionTests(CleanEnvMixin, unittest.TestCase):
    def test_pdf_pages_sections_and_chunk_metadata(self):
        data = pdf_bytes([
            ["I. Visiting Policy", "Visitors may stay from four to six PM in general wards."],
            ["II. Billing Desk", "The billing desk accepts cards, UPI and cash payments."],
            ["Continued billing notes: insurance pre-authorisation is required."],
        ])
        chunks, full_text = extract_upload_documents_and_text(
            data, ".pdf", "policy.pdf", doc_type="hospital"
        )
        by_text = {chunk.page_content: chunk.metadata for chunk in chunks}
        visiting = next(meta for text, meta in by_text.items() if "four to six" in text)
        billing = next(meta for text, meta in by_text.items() if "UPI" in text)
        continued = next(meta for text, meta in by_text.items() if "pre-authorisation" in text)
        self.assertEqual(visiting["page_number"], 1)
        self.assertEqual(visiting["section"], "I. Visiting Policy")
        self.assertEqual(billing["page_number"], 2)
        self.assertEqual(billing["section"], "II. Billing Desk")
        # A section continues onto the next page until a new heading appears.
        self.assertEqual(continued["page_number"], 3)
        self.assertEqual(continued["section"], "II. Billing Desk")
        self.assertEqual([chunk.metadata["chunk_index"] for chunk in chunks], list(range(len(chunks))))
        for chunk in chunks:
            self.assertEqual(chunk.metadata["source_name"], "policy.pdf")
            self.assertEqual(chunk.metadata["source_type"], "pdf")
            self.assertEqual(chunk.metadata["doc_type"], "hospital")
        self.assertIn("[Page 1]", full_text)
        self.assertIn("[Page 3]", full_text)

    def test_doc_type_is_optional_and_invalid_values_are_ignored(self):
        data = pdf_bytes([["Some readable text for the upload."]])
        self.assertNotIn("doc_type", extract_upload_documents(data, ".pdf", "a.pdf")[0].metadata)
        self.assertNotIn(
            "doc_type", extract_upload_documents(data, ".pdf", "a.pdf", doc_type="bogus")[0].metadata
        )

    def test_invalid_and_encrypted_pdfs_raise_clear_errors(self):
        with self.assertRaisesRegex(UploadProcessingError, "not a valid PDF"):
            extract_upload_documents(b"hello", ".pdf", "x.pdf")
        from pypdf import PdfReader, PdfWriter

        writer = PdfWriter()
        writer.append(PdfReader(io.BytesIO(pdf_bytes([["secret text"]]))))
        writer.encrypt("pw")
        output = io.BytesIO()
        writer.write(output)
        with self.assertRaisesRegex(UploadProcessingError, "Password-protected"):
            extract_upload_documents(output.getvalue(), ".pdf", "x.pdf")

    def _scanned_pdf(self, text):
        pdf = FPDF()
        pdf.add_page()
        pdf.image(text_image(text), x=10, y=10, w=180)
        return bytes(pdf.output())

    @unittest.skipUnless(tesseract_available(), "Tesseract OCR is not installed")
    def test_scanned_pdf_page_falls_back_to_ocr(self):
        chunks = extract_upload_documents(
            self._scanned_pdf("Discharge summary 2024"), ".pdf", "scan.pdf"
        )
        text = " ".join(chunk.page_content for chunk in chunks).lower()
        self.assertIn("discharge", text)
        self.assertEqual(chunks[0].metadata["page_number"], 1)
        self.assertEqual(chunks[0].metadata["extraction"], "ocr")

    def test_scanned_pdf_without_ocr_reports_why(self):
        import pytesseract

        with patch.object(upload_rag, "resolve_tesseract_cmd", return_value=None), patch(
            "pytesseract.image_to_string", side_effect=pytesseract.TesseractNotFoundError()
        ):
            with self.assertRaisesRegex(UploadProcessingError, "scanned.*OCR is unavailable"):
                extract_upload_documents(self._scanned_pdf("Hello"), ".pdf", "scan.pdf")

    def test_ocr_page_limit_is_configurable(self):
        with patch.dict(os.environ, {"RAG_PDF_OCR_MAX_PAGES": "0"}), patch.object(
            upload_rag, "_ocr_pdf_page", side_effect=AssertionError("OCR must not run")
        ):
            with self.assertRaisesRegex(UploadProcessingError, "No readable text"):
                extract_upload_documents(self._scanned_pdf("Hello"), ".pdf", "scan.pdf")


class DocxExtractionTests(CleanEnvMixin, unittest.TestCase):
    def test_docx_keeps_body_order_and_heading_sections(self):
        document = WordDocument()
        document.add_heading("Medications", level=1)
        document.add_paragraph("Patient takes metformin daily.")
        table = document.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Drug"
        table.cell(0, 1).text = "Dose"
        table.cell(1, 0).text = "Metformin"
        table.cell(1, 1).text = "500 mg"
        document.add_paragraph("Review dose in three months.")
        document.add_heading("Allergies", level=2)
        document.add_paragraph("Penicillin allergy reported.")
        output = io.BytesIO()
        document.save(output)

        chunks, full_text = extract_upload_documents_and_text(output.getvalue(), ".docx", "notes.docx")
        # Table text sits between the paragraphs that surround it in the file.
        self.assertLess(full_text.index("daily"), full_text.index("Metformin | 500 mg"))
        self.assertLess(full_text.index("Metformin | 500 mg"), full_text.index("three months"))
        sections = {chunk.metadata.get("section") for chunk in chunks}
        self.assertEqual(sections, {"Medications", "Allergies"})
        allergy = next(chunk for chunk in chunks if "Penicillin" in chunk.page_content)
        self.assertEqual(allergy.metadata["section"], "Allergies")
        self.assertNotIn("Penicillin", next(
            chunk.page_content for chunk in chunks if chunk.metadata["section"] == "Medications"
        ))
        self.assertNotIn("page_number", allergy.metadata)

    def test_corrupt_docx_is_rejected(self):
        with self.assertRaisesRegex(UploadProcessingError, "corrupted or invalid"):
            extract_upload_documents(b"not a zip", ".docx", "bad.docx")


class TextAndCsvExtractionTests(CleanEnvMixin, unittest.TestCase):
    def test_txt_encoding_fallbacks(self):
        utf8 = extract_upload_documents("Café menu".encode("utf-8"), ".txt", "a.txt")
        bom = extract_upload_documents("\ufeffBOM text".encode("utf-8"), ".txt", "b.txt")
        cp1252 = extract_upload_documents("Café “quoted”".encode("cp1252"), ".txt", "c.txt")
        self.assertEqual(utf8[0].page_content, "Café menu")
        self.assertEqual(bom[0].page_content, "BOM text")
        self.assertEqual(cp1252[0].page_content, "Café “quoted”")
        with self.assertRaisesRegex(UploadProcessingError, "UTF-8 or Windows-1252"):
            extract_upload_documents(b"\x81\x8d\x8f", ".txt", "d.txt")

    def test_txt_heading_lines_become_sections(self):
        text = "DISCHARGE SUMMARY\nStable on discharge.\n\nLAB RESULTS\nHbA1c 7.1 percent."
        chunks = extract_upload_documents(text.encode(), ".txt", "summary.txt")
        sections = {chunk.metadata["section"]: chunk.page_content for chunk in chunks}
        self.assertIn("HbA1c", sections["LAB RESULTS"])
        self.assertIn("Stable", sections["DISCHARGE SUMMARY"])

    def test_csv_header_is_repeated_in_every_chunk(self):
        rows = ["test,value,unit"] + [f"glucose reading {i},{100 + i},mg/dL" for i in range(40)]
        data = "\n".join(rows).encode("utf-8")
        with patch.dict(os.environ, {"RAG_CHUNK_SIZE": "160", "RAG_CHUNK_OVERLAP": "10"}):
            chunks, full_text = extract_upload_documents_and_text(data, ".csv", "labs.csv")
        self.assertGreater(len(chunks), 3)
        for chunk in chunks:
            self.assertTrue(chunk.page_content.startswith("test | value | unit\n"), chunk.page_content)
            self.assertLessEqual(len(chunk.page_content), 160)
            self.assertRegex(chunk.metadata["section"], r"^Rows? \d+(-\d+)?$")
        all_rows = "\n".join(chunk.page_content for chunk in chunks)
        for i in range(40):
            self.assertIn(f"glucose reading {i} | {100 + i} | mg/dL", all_rows)
        self.assertEqual(full_text.count("test | value | unit"), 1)

    def test_csv_long_row_is_split_with_header(self):
        data = ("name,notes\nalpha," + "word " * 80 + "\n").encode()
        with patch.dict(os.environ, {"RAG_CHUNK_SIZE": "120", "RAG_CHUNK_OVERLAP": "0"}):
            chunks = extract_upload_documents(data, ".csv", "long.csv")
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertTrue(chunk.page_content.startswith("name | notes\n"))
            self.assertEqual(chunk.metadata["section"], "Row 2")

    def test_csv_cp1252_fallback(self):
        chunks = extract_upload_documents("name,city\nJosé,Málaga\n".encode("cp1252"), ".csv", "x.csv")
        self.assertIn("José | Málaga", chunks[0].page_content)


class ChunkConfigTests(CleanEnvMixin, unittest.TestCase):
    TEXT = " ".join(f"Sentence number {i} about ward rounds and medication." for i in range(60))

    def test_defaults_match_previous_hard_coded_values(self):
        settings = rag_config.get_settings()
        self.assertEqual((settings.chunk_size, settings.chunk_overlap), (500, 50))
        self.assertEqual(settings.top_k, 5)
        self.assertTrue(settings.hybrid)
        self.assertEqual(settings.rrf_k, 60)

    def test_chunk_size_and_overlap_come_from_environment(self):
        default_chunks = extract_upload_documents(self.TEXT.encode(), ".txt", "a.txt")
        with patch.dict(os.environ, {"RAG_CHUNK_SIZE": "120", "RAG_CHUNK_OVERLAP": "20"}):
            small_chunks = extract_upload_documents(self.TEXT.encode(), ".txt", "a.txt")
        self.assertTrue(all(len(chunk.page_content) <= 500 for chunk in default_chunks))
        self.assertTrue(all(len(chunk.page_content) <= 120 for chunk in small_chunks))
        self.assertGreater(len(small_chunks), len(default_chunks))
        self.assertEqual(
            [chunk.metadata["chunk_index"] for chunk in small_chunks], list(range(len(small_chunks)))
        )

    def test_invalid_configuration_is_rejected(self):
        for env in (
            {"RAG_CHUNK_SIZE": "100", "RAG_CHUNK_OVERLAP": "100"},
            {"RAG_CHUNK_SIZE": "abc"},
            {"RAG_MAX_DISTANCE": "-1"},
            {"RAG_HYBRID": "maybe"},
        ):
            with self.subTest(env=env), patch.dict(os.environ, env):
                with self.assertRaises(rag_config.RagConfigError):
                    rag_config.get_settings()


class OcrTests(unittest.TestCase):
    def test_tesseract_command_resolution_order(self):
        standard = upload_rag.STANDARD_TESSERACT_PATHS[0]
        with patch.dict(os.environ, {"TESSERACT_CMD": r"D:\ocr\tesseract.exe"}):
            self.assertEqual(resolve_tesseract_cmd(), r"D:\ocr\tesseract.exe")
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("TESSERACT_CMD", None)
            with patch.object(upload_rag.shutil, "which", return_value="/usr/bin/tesseract"):
                self.assertEqual(resolve_tesseract_cmd(), "/usr/bin/tesseract")
            with patch.object(upload_rag.shutil, "which", return_value=None), patch.object(
                upload_rag.os.path, "isfile", side_effect=lambda path: path == standard
            ):
                self.assertEqual(resolve_tesseract_cmd(), standard)
            with patch.object(upload_rag.shutil, "which", return_value=None), patch.object(
                upload_rag.os.path, "isfile", return_value=False
            ):
                self.assertIsNone(resolve_tesseract_cmd())

    @unittest.skipUnless(tesseract_available(), "Tesseract OCR is not installed")
    def test_real_image_ocr(self):
        output = io.BytesIO()
        text_image("Blood pressure normal").save(output, format="PNG")
        chunks = extract_upload_documents(output.getvalue(), ".png", "scan.png")
        self.assertIn("blood", chunks[0].page_content.lower())
        self.assertEqual(chunks[0].metadata["extraction"], "ocr")


class FakeEmbeddings(Embeddings):
    def _vector(self, text):
        vector = [0.0] * 16
        for token in text.lower().split():
            vector[sum(map(ord, token)) % 16] += 1.0
        norm = sum(value * value for value in vector) ** 0.5 or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)


class RebuildTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "docs").mkdir()
        (self.root / "uploads").mkdir()
        (self.root / "docs" / "overview.pdf").write_bytes(pdf_bytes([
            ["1. Visiting Hours", "Visiting hours are four to six PM."],
            ["2. Pharmacy", "The pharmacy is open all day."],
        ]))
        self.db = str(self.root / "users.db")
        conn = sqlite3.connect(self.db)
        conn.executescript(
            """
            CREATE TABLE uploaded_documents(id TEXT PRIMARY KEY, username TEXT NOT NULL,
                original_name TEXT NOT NULL, storage_name TEXT NOT NULL UNIQUE,
                extension TEXT NOT NULL, sha256 TEXT NOT NULL, status TEXT NOT NULL,
                error TEXT, created_at DATETIME DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE uploaded_chunks(id TEXT PRIMARY KEY, upload_id TEXT NOT NULL,
                faiss_id TEXT NOT NULL UNIQUE, page_number INTEGER);
            CREATE TABLE patient_medical_records(id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL, upload_id TEXT NOT NULL UNIQUE,
                original_name TEXT NOT NULL, content TEXT NOT NULL);
            """
        )
        uploads = [
            ("up-a", "patient-a", "a.txt", "up-a.txt", ".txt", "ready", b"Patient A allergy: penicillin."),
            ("up-r", "patient-b", "report.txt", "up-r.txt", ".txt", "ready", b"Patient B report: HbA1c 7."),
            ("up-h", "__hospital__", "policy.txt", "up-h.txt", ".txt", "ready", b"Hospital policy: no smoking."),
            ("up-f", "patient-a", "old.txt", "up-f.txt", ".txt", "failed", b"Failed upload text."),
        ]
        for upload_id, user, name, storage, ext, status, content in uploads:
            conn.execute(
                "INSERT INTO uploaded_documents (id, username, original_name, storage_name, extension, sha256, status)"
                " VALUES (?, ?, ?, ?, ?, 'x', ?)",
                (upload_id, user, name, storage, ext, status),
            )
            (self.root / "uploads" / storage).write_bytes(content)
        conn.execute("INSERT INTO uploaded_chunks VALUES ('c1', 'up-a', 'faiss-a-1', NULL)")
        conn.execute(
            "INSERT INTO patient_medical_records (username, upload_id, original_name, content)"
            " VALUES ('patient-b', 'up-r', 'report.txt', 'x')"
        )
        conn.commit()
        conn.close()
        self.module = importlib.import_module("create_memory_with_llm")

    def tearDown(self):
        self.temp.cleanup()

    def _rebuild(self, **kwargs):
        return self.module.rebuild(
            data_path=str(self.root / "docs"),
            index_path=str(self.root / "index"),
            users_db_path=self.db,
            upload_folder=str(self.root / "uploads"),
            embedding_model=FakeEmbeddings(),
            **kwargs,
        )

    def test_import_has_no_side_effects(self):
        self.assertFalse(hasattr(self.module, "db"))
        self.assertFalse(hasattr(self.module, "text_chunks"))

    def test_rebuild_readds_ready_uploads_with_consistent_metadata(self):
        from langchain_community.vectorstores import FAISS

        summary = self._rebuild()
        self.assertTrue(summary["written"])
        self.assertEqual(summary["uploads"], 3)
        store = FAISS.load_local(
            str(self.root / "index"), FakeEmbeddings(), allow_dangerous_deserialization=True
        )
        documents = {doc_id: store.docstore.search(doc_id) for doc_id in store.index_to_docstore_id.values()}
        hospital_pdf = [doc for doc in documents.values() if doc.metadata.get("source_name") == "overview.pdf"]
        pharmacy = next(doc for doc in hospital_pdf if "pharmacy" in doc.page_content.lower())
        self.assertEqual(pharmacy.metadata["page_number"], 2)
        self.assertEqual(pharmacy.metadata["page"], 1)
        self.assertEqual(pharmacy.metadata["section"], "2. Pharmacy")
        self.assertEqual(pharmacy.metadata["doc_type"], "hospital")
        self.assertNotIn("username", pharmacy.metadata)

        by_upload = {doc.metadata.get("upload_id"): doc for doc in documents.values()}
        self.assertEqual(by_upload["up-a"].metadata["username"], "patient-a")
        self.assertEqual(by_upload["up-a"].metadata["doc_type"], "patient_upload")
        self.assertEqual(by_upload["up-r"].metadata["doc_type"], "patient_report")
        self.assertNotIn("username", by_upload["up-h"].metadata)
        self.assertEqual(by_upload["up-h"].metadata["doc_type"], "hospital")
        self.assertNotIn("up-f", by_upload)

        # Database chunk rows point at vectors that exist in the new index.
        conn = sqlite3.connect(self.db)
        rows = conn.execute("SELECT upload_id, faiss_id FROM uploaded_chunks").fetchall()
        conn.close()
        self.assertEqual({upload for upload, _ in rows}, {"up-a", "up-r", "up-h"})
        for upload_id, faiss_id in rows:
            self.assertEqual(documents[faiss_id].metadata["upload_id"], upload_id)
        # The single-chunk upload kept its existing vector id.
        self.assertIn(("up-a", "faiss-a-1"), rows)

    def test_existing_index_is_backed_up(self):
        self._rebuild()
        summary = self._rebuild()
        self.assertTrue(summary["backup"])
        self.assertTrue(Path(summary["backup"]).is_dir())
        self.assertTrue((self.root / "index" / "index.faiss").is_file())

    def test_missing_upload_file_refuses_unless_forced(self):
        (self.root / "uploads" / "up-a.txt").unlink()
        with self.assertRaises(self.module.RebuildRefused):
            self._rebuild()
        self.assertFalse((self.root / "index").exists())

        dry = self._rebuild(force=True, dry_run=True)
        self.assertFalse(dry["written"])
        self.assertEqual(len(dry["problems"]), 1)

        self._rebuild(force=True)
        conn = sqlite3.connect(self.db)
        status = conn.execute("SELECT status, error FROM uploaded_documents WHERE id='up-a'").fetchone()
        stale = conn.execute("SELECT COUNT(*) FROM uploaded_chunks WHERE upload_id='up-a'").fetchone()[0]
        conn.close()
        self.assertEqual(status[0], "failed")
        self.assertIn("file missing", status[1])
        self.assertEqual(stale, 0)

    def test_cli_dry_run_does_not_write(self):
        with contextlib.redirect_stdout(io.StringIO()):
            code = self.module.main([
                "--dry-run",
                "--data-path", str(self.root / "docs"),
                "--index-path", str(self.root / "index"),
                "--users-db", self.db,
                "--upload-folder", str(self.root / "uploads"),
            ])
        self.assertEqual(code, 0)
        self.assertFalse((self.root / "index").exists())


if __name__ == "__main__":
    unittest.main()
