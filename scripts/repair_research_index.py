"""Remove research-index vectors that no research record owns.

Use this after restoring users.db from an older backup: the old index may still
contain vectors for papers that no longer exist in the database. Those vectors are
never shown in answers, but they waste space and inflate the "index vectors" count.

    .venv\\Scripts\\python.exe scripts\\repair_research_index.py            # report only
    .venv\\Scripts\\python.exe scripts\\repair_research_index.py --apply    # remove them

Make sure --users-db and --index-dir point at the SAME pair (the defaults are the
live users.db and data/vectorstore/research_faiss). Pointing at a different
database would make every vector look orphaned.
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import research_service as rs  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--users-db", default=str(ROOT / "users.db"))
    parser.add_argument("--index-dir", default=str(ROOT / rs.DEFAULT_INDEX_DIR))
    parser.add_argument("--apply", action="store_true", help="actually remove orphaned vectors")
    args = parser.parse_args()

    if not os.path.exists(args.users_db):
        sys.exit(f"users.db not found: {args.users_db}")
    if not os.path.exists(os.path.join(args.index_dir, "index.faiss")):
        sys.exit(f"No research index at {args.index_dir}; nothing to repair.")

    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    store = rs.ResearchStore(args.users_db, args.index_dir, embeddings)
    counts = store.counts()
    index = store._load_index()  # noqa: SLF001
    conn = store.connect()
    try:
        live = {r[0] for r in conn.execute(
            "SELECT c.vector_id FROM research_chunks c JOIN research_documents d ON d.id = c.research_id "
            "WHERE d.status IN ('approved','pending')")}
    finally:
        conn.close()
    orphans = [vid for vid in index.docstore._dict if vid not in live]  # noqa: SLF001
    print(f"Records: {counts['total']} approved, {counts['pending']} pending")
    print(f"Index vectors: {index.index.ntotal}  (live: {len(live)}, orphaned: {len(orphans)})")
    if not orphans:
        print("Nothing to repair.")
        return
    if counts["total"] + counts["pending"] == 0:
        print("WARNING: the database has no research records at all. Check that --users-db is the "
              "database this index belongs to before using --apply.")
    if not args.apply:
        print("Run again with --apply to remove the orphaned vectors (a backup is made first).")
        return
    backup = f"{args.index_dir}.bak-{time.strftime('%Y%m%d-%H%M%S')}"
    shutil.copytree(args.index_dir, backup)
    print(f"Backup: {backup}")
    print(f"Removed {store.prune_orphan_vectors()} orphaned vectors.")


if __name__ == "__main__":
    main()
