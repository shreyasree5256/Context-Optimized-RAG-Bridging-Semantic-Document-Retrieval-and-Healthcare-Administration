"""User-contributed research resources: pending review, admin approval, migration, housekeeping."""
import io
import os
import sqlite3
import unittest

from fpdf import FPDF

import research_service as rs
from research_support import TempDirMixin, fake_client, login, make_app, make_store

OLD_SCHEMA = """
CREATE TABLE research_documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL CHECK (source IN ('pubmed', 'admin_upload')),
    pmid TEXT, pmcid TEXT, doi TEXT, title TEXT NOT NULL,
    authors TEXT NOT NULL DEFAULT '[]', journal TEXT, journal_abbrev TEXT,
    publication_date TEXT, publication_year INTEGER,
    publication_types TEXT NOT NULL DEFAULT '[]', abstract TEXT, url TEXT, license_note TEXT,
    peer_reviewed INTEGER NOT NULL DEFAULT 0,
    source_kind TEXT NOT NULL DEFAULT 'literature' CHECK (source_kind IN ('literature', 'guideline')),
    citation_label TEXT,
    status TEXT NOT NULL DEFAULT 'approved' CHECK (status IN ('approved', 'removed')),
    added_by TEXT, added_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    removed_by TEXT, removed_at TEXT, chunk_count INTEGER NOT NULL DEFAULT 0
);
INSERT INTO research_documents(source, title, status) VALUES ('pubmed', 'Old record', 'approved');
"""

META = {"title": "Walking and blood pressure", "license_confirmed": "1", "source_kind": "literature"}


def pdf_bytes(text):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    pdf.multi_cell(0, 8, text)
    return bytes(pdf.output())


class StoreUserUploadTests(TempDirMixin, unittest.TestCase):
    def setUp(self):
        self.root = self.make_tempdir()
        self.store = make_store(self.root)

    def add(self, text="Daily walking lowers systolic blood pressure in adults.", name="walk.txt", user="pat"):
        return self.store.add_uploaded_file(text.encode(), name, META, added_by=user, source="user_upload")

    def test_user_upload_is_pending_and_hidden_until_approved(self):
        rid = self.add()
        self.assertEqual(self.store.get(rid)["status"], "pending")
        self.assertEqual(self.store.counts()["total"], 0)
        self.assertEqual(self.store.counts()["pending"], 1)
        self.assertEqual(self.store.search("walking blood pressure"), [])
        self.assertTrue(self.store.approve(rid, approved_by="admin"))
        self.assertFalse(self.store.approve(rid, approved_by="admin"))
        hits = self.store.search("walking blood pressure")
        self.assertTrue(hits)
        self.assertEqual(hits[0].metadata["source"], "user_upload")

    def test_reject_removes_vectors(self):
        rid = self.add()
        before = self.store.vector_count()
        self.assertTrue(self.store.remove(rid, removed_by="admin"))
        self.assertEqual(self.store.get(rid)["status"], "removed")
        self.assertLess(self.store.vector_count(), before)

    def test_file_type_size_and_pending_limit(self):
        with self.assertRaises(rs.ResearchError):
            self.store.add_uploaded_file(b"x", "evil.exe", META, added_by="pat", source="user_upload")
        with self.assertRaises(rs.ResearchError):
            self.store.add_uploaded_file(b"not a pdf", "fake.pdf", META, added_by="pat", source="user_upload")
        with self.assertRaises(rs.ResearchError):
            self.store.add_uploaded_file(b"text", "a.txt", {"title": "No licence"}, added_by="pat",
                                         source="user_upload")
        self.assertTrue(self.store.add_uploaded_file(pdf_bytes("Walking helps."), "w.pdf", META,
                                                     added_by="pat", source="user_upload"))
        for i in range(rs.MAX_PENDING_PER_USER - 1):
            self.add(text=f"Resource number {i} about walking.", user="pat")
        with self.assertRaises(rs.ResearchError):
            self.add(user="pat")
        self.add(user="someone-else")  # the limit is per user

    def test_list_by_user_and_pending(self):
        mine = self.add(user="pat")
        self.add(user="other")
        self.assertEqual([d["id"] for d in self.store.list_by_user("pat")], [mine])
        self.assertEqual(len(self.store.list_pending()), 2)


class MigrationAndHousekeepingTests(TempDirMixin, unittest.TestCase):
    def test_old_schema_is_migrated_and_rows_kept(self):
        root = self.make_tempdir()
        db = os.path.join(root, "users.db")
        conn = sqlite3.connect(db)
        conn.executescript(OLD_SCHEMA)
        conn.close()
        rs.init_schema(db)
        rs.init_schema(db)  # idempotent
        conn = sqlite3.connect(db)
        sql = conn.execute("SELECT sql FROM sqlite_master WHERE name='research_documents'").fetchone()[0]
        self.assertIn("'user_upload'", sql)
        self.assertEqual(conn.execute("SELECT id, title FROM research_documents").fetchall(), [(1, "Old record")])
        conn.close()

    def test_orphan_vectors_are_pruned(self):
        root = self.make_tempdir()
        store = make_store(root)
        store.import_pubmed(["11111111", "44444444"], client=fake_client(), added_by="admin")
        live = store.vector_count()
        # Simulate users.db restored from an older backup: rows gone, vectors remain.
        conn = sqlite3.connect(store.db_path)
        conn.execute("DELETE FROM research_chunks WHERE research_id = (SELECT MIN(id) FROM research_documents)")
        conn.execute("DELETE FROM research_documents WHERE id = (SELECT MIN(id) FROM research_documents)")
        conn.commit()
        conn.close()
        removed = store.prune_orphan_vectors()
        self.assertGreater(removed, 0)
        self.assertEqual(store.vector_count(), live - removed)
        self.assertEqual(store.prune_orphan_vectors(), 0)


class UserUploadRouteTests(TempDirMixin, unittest.TestCase):
    def setUp(self):
        self.root = self.make_tempdir()
        self.app, self.store, _ = make_app(self.root)
        self.client = self.app.test_client()

    def post_upload(self, token, **extra):
        data = {"csrf_token": token, **META,
                "research_file": (io.BytesIO(b"Daily walking lowers blood pressure."), "walk.txt")}
        data.update(extra)
        return self.client.post("/research/upload", data=data, content_type="multipart/form-data")

    def test_patient_submits_admin_approves(self):
        token = login(self.client, "patient")
        self.assertEqual(self.post_upload(token).status_code, 303)
        page = self.client.get("/research").get_data(as_text=True)
        self.assertIn("waiting for review", page)
        self.assertIn("Contribute a resource", page)
        rid = self.store.list_pending()[0]["id"]

        admin = login(self.client, "admin")
        html = self.client.get("/admin/research").get_data(as_text=True)
        self.assertIn("awaiting review", html)
        self.assertIn(f"/admin/research/{rid}/approve", html)
        self.assertEqual(self.client.post(f"/admin/research/{rid}/approve",
                                          data={"csrf_token": admin}).status_code, 302)
        self.assertEqual(self.store.get(rid)["status"], "approved")

        login(self.client, "patient")
        page = self.client.get("/research?q=walking").get_data(as_text=True)
        self.assertIn("Walking and blood pressure", page)
        self.assertIn("user-contributed", page)

    def test_upload_requires_csrf_and_role(self):
        login(self.client, "patient")
        self.assertEqual(self.post_upload("wrong").status_code, 400)
        admin = login(self.client, "admin")
        self.assertEqual(self.client.post("/research/upload", data={"csrf_token": admin}).status_code, 403)
        token = login(self.client, "patient")
        self.assertEqual(self.client.post("/admin/research/1/approve",
                                          data={"csrf_token": token}).status_code, 403)
        self.assertEqual(self.store.counts()["pending"], 0)


if __name__ == "__main__":
    unittest.main()


class ShortCitationTests(unittest.TestCase):
    def doc(self, label, pmid):
        from langchain_core.documents import Document
        return Document(page_content="x", metadata={"citation": label, "pmid": pmid})

    def test_label_without_pmid_suffix_is_accepted_and_expanded(self):
        docs = [self.doc("Neal et al., N Engl J Med 2021 (PMID 34459569)", "34459569"),
                self.doc("Ding et al., JAMA Cardiol 2025 (PMID 39908026)", "39908026")]
        result = rs.validate_citations(
            "Salt substitution reduced stroke risk in a large trial [Source: Neal et al., N Engl J Med 2021].", docs)
        self.assertIn("[Source: Neal et al., N Engl J Med 2021 (PMID 34459569)]", result["answer"])
        self.assertEqual(result["removed_labels"], [])
        self.assertEqual(len(result["cited_documents"]), 1)

    def test_ambiguous_or_unknown_short_label_is_removed(self):
        docs = [self.doc("Crouch et al., Trials 2025 (PMID 1)", "1"),
                self.doc("Crouch et al., Trials 2025 (PMID 2)", "2")]
        result = rs.validate_citations("Statement about trials here [Source: Crouch et al., Trials 2025].", docs)
        self.assertEqual(result["cited_documents"], [])
        result = rs.validate_citations("Invented statement here [Source: Fake et al., Lancet 2020].", docs)
        self.assertEqual(result["removed_labels"], ["Fake et al., Lancet 2020"])
