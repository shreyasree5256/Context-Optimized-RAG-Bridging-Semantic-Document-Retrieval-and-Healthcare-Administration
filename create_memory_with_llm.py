"""Rebuild the FAISS knowledge base safely.

    python create_memory_with_llm.py --dry-run      # show what would be indexed
    python create_memory_with_llm.py                # rebuild
    python create_memory_with_llm.py --force        # rebuild even if some uploads
                                                    # cannot be re-indexed

A rebuild indexes the hospital PDFs in data/documents AND re-adds every upload
whose database status is 'ready' (patient uploads, admin patient reports and
admin hospital policies) from instance/uploads, so patients do not silently lose
their documents. If any ready upload cannot be re-indexed (file missing or
unreadable) the rebuild is refused unless --force is given; with --force those
uploads are marked 'failed' in the database so the UI does not claim they are
searchable.

Metadata scheme (same as app uploads + read-time normalisation in retrieval.py):
source, source_name, source_type, page (0-based, LangChain convention),
page_number (1-based), section, chunk_index, doc_type.

The new index is written to a temporary folder first; the previous index is kept
as <index>.bak-<timestamp> and restored if anything fails.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

DATA_PATH = "data/documents"
DB_FAISS_PATH = "data/vectorstore/db_faiss"
USERS_DB_PATH = os.getenv("USERS_DB_PATH", "users.db")
UPLOAD_FOLDER = os.path.join("instance", "uploads")
HOSPITAL_DOCUMENT_OWNER = "__hospital__"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class RebuildRefused(RuntimeError):
    pass


@dataclass
class UploadPlan:
    upload_id: str
    username: str
    original_name: str
    chunks: list = field(default_factory=list)
    faiss_ids: list = field(default_factory=list)
    rewrite_chunk_rows: bool = False
    problem: str | None = None


def load_pdf_files(data_path: str = DATA_PATH, settings=None):
    """Chunk every hospital PDF with the shared ingestion pipeline."""
    from upload_rag import UploadProcessingError, _pdf_segments, chunk_segments
    from rag_config import get_settings

    settings = settings or get_settings()
    chunks = []
    for pdf_path in sorted(Path(data_path).glob("*.pdf")):
        try:
            segments, _ = _pdf_segments(pdf_path.read_bytes(), settings)
        except UploadProcessingError as exc:
            print(f"Skipping {pdf_path.name}: {exc}", file=sys.stderr)
            continue
        for chunk in chunk_segments(
            segments,
            source_name=pdf_path.name,
            source_type="pdf",
            settings=settings,
            doc_type="hospital",
            extra_metadata={"source": str(pdf_path)},
        ):
            if chunk.metadata.get("page_number") is not None:
                chunk.metadata["page"] = chunk.metadata["page_number"] - 1
            chunk.metadata["chunk_index"] = len(chunks)
            chunks.append(chunk)
    return chunks


def plan_uploads(users_db_path: str = USERS_DB_PATH, upload_folder: str = UPLOAD_FOLDER):
    """Re-extract every 'ready' upload. Never writes to the database."""
    from upload_rag import extract_upload_documents

    if not os.path.exists(users_db_path):
        return []
    conn = sqlite3.connect(users_db_path)
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        if "uploaded_documents" not in tables:
            return []
        report_ids = set()
        if "patient_medical_records" in tables:
            report_ids = {
                row[0] for row in conn.execute("SELECT upload_id FROM patient_medical_records")
            }
        uploads = conn.execute(
            """
            SELECT id, username, original_name, storage_name, extension
            FROM uploaded_documents WHERE status='ready' ORDER BY created_at, id
            """
        ).fetchall()
        existing_ids = {}
        if "uploaded_chunks" in tables:
            for row in conn.execute(
                "SELECT upload_id, faiss_id FROM uploaded_chunks ORDER BY rowid"
            ):
                existing_ids.setdefault(row["upload_id"], []).append(row["faiss_id"])
    finally:
        conn.close()

    plans = []
    for upload in uploads:
        plan = UploadPlan(upload["id"], upload["username"], upload["original_name"])
        plans.append(plan)
        path = os.path.join(upload_folder, upload["storage_name"])
        if not os.path.isfile(path):
            plan.problem = f"file missing: {path}"
            continue
        is_hospital = upload["username"] == HOSPITAL_DOCUMENT_OWNER
        doc_type = (
            "hospital" if is_hospital
            else "patient_report" if upload["id"] in report_ids
            else "patient_upload"
        )
        try:
            with open(path, "rb") as handle:
                chunks = extract_upload_documents(
                    handle.read(), upload["extension"], upload["original_name"], doc_type=doc_type
                )
        except Exception as exc:  # noqa: BLE001 - reported, rebuild refused
            plan.problem = f"could not be re-extracted: {exc}"
            continue
        for chunk in chunks:
            chunk.metadata["upload_id"] = upload["id"]
            if not is_hospital:
                chunk.metadata["username"] = upload["username"]
        previous = existing_ids.get(upload["id"], [])
        if len(previous) == len(chunks) and len(set(previous)) == len(previous):
            plan.faiss_ids = list(previous)
        else:
            plan.faiss_ids = [uuid.uuid4().hex for _ in chunks]
            plan.rewrite_chunk_rows = True
        plan.chunks = chunks
    return plans


def get_embedding_model():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)


def _apply_db_changes(conn, plans):
    for plan in plans:
        if plan.problem:
            conn.execute(
                "UPDATE uploaded_documents SET status='failed', error=? WHERE id=?",
                (f"Not re-indexed during knowledge-base rebuild ({plan.problem})"[:500], plan.upload_id),
            )
            conn.execute("DELETE FROM uploaded_chunks WHERE upload_id=?", (plan.upload_id,))
        elif plan.rewrite_chunk_rows:
            conn.execute("DELETE FROM uploaded_chunks WHERE upload_id=?", (plan.upload_id,))
            conn.executemany(
                "INSERT INTO uploaded_chunks (id, upload_id, faiss_id, page_number) VALUES (?, ?, ?, ?)",
                [
                    (uuid.uuid4().hex, plan.upload_id, faiss_id, chunk.metadata.get("page_number"))
                    for chunk, faiss_id in zip(plan.chunks, plan.faiss_ids)
                ],
            )


def rebuild(
    *,
    data_path: str = DATA_PATH,
    index_path: str = DB_FAISS_PATH,
    users_db_path: str = USERS_DB_PATH,
    upload_folder: str = UPLOAD_FOLDER,
    force: bool = False,
    dry_run: bool = False,
    embedding_model=None,
) -> dict:
    hospital_chunks = load_pdf_files(data_path)
    plans = plan_uploads(users_db_path, upload_folder)
    problems = [plan for plan in plans if plan.problem]
    summary = {
        "hospital_chunks": len(hospital_chunks),
        "uploads": len(plans),
        "upload_chunks": sum(len(plan.chunks) for plan in plans),
        "problems": [f"{plan.upload_id} ({plan.original_name}): {plan.problem}" for plan in problems],
        "written": False,
    }
    if problems and not force:
        raise RebuildRefused(
            "Refusing to rebuild: these ready uploads cannot be re-indexed and would "
            "silently disappear from search:\n  " + "\n  ".join(summary["problems"])
            + "\nFix them or re-run with --force (they will be marked 'failed')."
        )
    if not hospital_chunks and not summary["upload_chunks"]:
        raise RebuildRefused("Nothing to index: no hospital PDFs or ready uploads found.")
    if dry_run:
        return summary

    from langchain_community.vectorstores import FAISS

    embedding_model = embedding_model or get_embedding_model()
    documents = list(hospital_chunks)
    ids = [uuid.uuid4().hex for _ in hospital_chunks]
    for plan in plans:
        if not plan.problem:
            documents.extend(plan.chunks)
            ids.extend(plan.faiss_ids)
    store = FAISS.from_documents(documents, embedding_model, ids=ids)

    index_dir = Path(index_path)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    temp_dir = index_dir.with_name(f"{index_dir.name}.tmp-{stamp}")
    backup_dir = index_dir.with_name(f"{index_dir.name}.bak-{stamp}")
    store.save_local(str(temp_dir))

    conn = sqlite3.connect(users_db_path) if os.path.exists(users_db_path) and plans else None
    moved_old = False
    try:
        if conn is not None:
            conn.execute("BEGIN")
            _apply_db_changes(conn, plans)
        if index_dir.exists():
            index_dir.rename(backup_dir)
            moved_old = True
        temp_dir.rename(index_dir)
        if conn is not None:
            conn.commit()
    except Exception:
        if conn is not None:
            conn.rollback()
        if index_dir.exists() and moved_old:
            shutil.rmtree(index_dir, ignore_errors=True)
        if moved_old and backup_dir.exists():
            backup_dir.rename(index_dir)
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    finally:
        if conn is not None:
            conn.close()
    summary.update({"written": True, "backup": str(backup_dir) if moved_old else None,
                    "vectors": int(store.index.ntotal)})
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="only report what would be indexed")
    parser.add_argument("--force", action="store_true",
                        help="rebuild even if some ready uploads cannot be re-indexed")
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--index-path", default=DB_FAISS_PATH)
    parser.add_argument("--users-db", default=USERS_DB_PATH)
    parser.add_argument("--upload-folder", default=UPLOAD_FOLDER)
    args = parser.parse_args(argv)
    try:
        summary = rebuild(
            data_path=args.data_path,
            index_path=args.index_path,
            users_db_path=args.users_db,
            upload_folder=args.upload_folder,
            force=args.force,
            dry_run=args.dry_run,
        )
    except RebuildRefused as exc:
        print(str(exc), file=sys.stderr)
        return 2
    for key, value in summary.items():
        print(f"{key}: {value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
