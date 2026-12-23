"""Performance and load test (Phase 10). Reports measured numbers only.

Usage (from the project root, with the app running on --base, default http://127.0.0.1:8150):
    .venv\\Scripts\\python.exe evaluation\\perf_test.py --user demo.patient --password ... [--pid N]

Measures
  1. Embedding throughput (batch vs one-by-one) with the app's MiniLM model.
  2. Document ingestion time for each hospital PDF (extract + chunk + embed into a
     throw-away in-memory FAISS index; the live index is never written).
  3. In-process retrieval latency under 1/4/8/16 concurrent threads.
  4. SQLite read latency for the queries the app runs on every page.
  5. HTTP load against the running server: page and API endpoints that do not call
     the LLM, at several concurrency levels; then a small number of concurrent
     /api/ask calls (real LLM).
  6. Server process memory (working set) before/after, when --pid is given (Windows).
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import sqlite3
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")


def pct(values, p):
    values = sorted(values)
    return round(values[int(p * (len(values) - 1))], 2) if values else None


def stats(values):
    return {"n": len(values), "median_ms": pct(values, 0.5), "p95_ms": pct(values, 0.95),
            "max_ms": round(max(values), 2) if values else None}


def working_set_mb(pid):
    if not pid:
        return None
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command", f"(Get-Process -Id {pid}).WorkingSet64"],
        capture_output=True, text=True, timeout=30)
    try:
        return round(int(out.stdout.strip()) / 1e6, 1)
    except ValueError:
        return None


def embedding_and_ingestion():
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings

    import upload_rag

    started = time.perf_counter()
    emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    load_s = time.perf_counter() - started
    store = FAISS.load_local(str(ROOT / "data/vectorstore/db_faiss"), emb,
                             allow_dangerous_deserialization=True)
    texts = [d.page_content for d in store.docstore._dict.values()]
    t = time.perf_counter(); emb.embed_documents(texts); batch_s = time.perf_counter() - t
    t = time.perf_counter()
    for text in texts[:30]:
        emb.embed_query(text)
    single_ms = (time.perf_counter() - t) / 30 * 1000
    ingestion = []
    for pdf in sorted((ROOT / "data/documents").glob("*.pdf")):
        data = pdf.read_bytes()
        t = time.perf_counter()
        docs = upload_rag.extract_upload_documents(data, ".pdf", pdf.name, doc_type="hospital")
        extract_s = time.perf_counter() - t
        t = time.perf_counter()
        FAISS.from_documents(docs, emb)
        embed_s = time.perf_counter() - t
        ingestion.append({"file": pdf.name, "kb": round(len(data) / 1024, 1), "chunks": len(docs),
                          "extract_chunk_s": round(extract_s, 3), "embed_index_s": round(embed_s, 3)})
    return store, {
        "model_load_s": round(load_s, 2),
        "batch_embedding": {"chunks": len(texts), "seconds": round(batch_s, 3),
                            "chunks_per_s": round(len(texts) / batch_s, 1)},
        "single_query_embedding_ms": round(single_ms, 2),
        "ingestion_per_pdf": ingestion,
    }


def retrieval_concurrency(store):
    from upload_rag import UserScopedRetriever

    data = json.loads((ROOT / "evaluation/datasets/hospital_qa.json").read_text(encoding="utf-8"))
    questions = [q["question"] for q in data["hospital_questions"]]
    lock = threading.RLock()

    def one(question):
        retriever = UserScopedRetriever(vectorstore=store, username="__perf__", active_upload_ids=[],
                                        index_lock=lock, scope="hospital")
        t = time.perf_counter(); retriever.invoke(question)
        return (time.perf_counter() - t) * 1000

    results = {}
    for workers in (1, 4, 8, 16):
        work = questions * 2
        t = time.perf_counter()
        with cf.ThreadPoolExecutor(workers) as pool:
            lat = list(pool.map(one, work))
        wall = time.perf_counter() - t
        results[f"threads_{workers}"] = {**stats(lat), "queries": len(work),
                                         "throughput_qps": round(len(work) / wall, 1)}
    return results


def sqlite_latency(username):
    out = {}
    queries = {
        "chat_history_for_user": ("users.db", "SELECT * FROM chat_history WHERE username=? ORDER BY id DESC LIMIT 50", (username,)),
        "user_lookup": ("users.db", "SELECT username, role FROM users WHERE username=?", (username,)),
        "upcoming_appointments": ("appointments.db", "SELECT * FROM appointments WHERE username=? AND appointment_date>=date('now')", (username,)),
        "slot_check": ("appointments.db", "SELECT appointment_time FROM appointments WHERE doctor=? AND appointment_date=?", ("Cardiology", "2026-12-10")),
    }
    for name, (db, sql, params) in queries.items():
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        lat = []
        for _ in range(200):
            t = time.perf_counter(); conn.execute(sql, params).fetchall(); lat.append((time.perf_counter() - t) * 1000)
        conn.close()
        out[name] = {"median_ms": pct(lat, 0.5), "p95_ms": pct(lat, 0.95)}
    return out


def http_session(base, user, password):
    import requests

    s = requests.Session()
    page = s.get(f"{base}/login", timeout=30).text
    token = re.search(r'name="csrf_token" value="([^"]+)"', page).group(1)
    r = s.post(f"{base}/login", data={"username": user, "password": password, "csrf_token": token},
               timeout=30, allow_redirects=True)
    r.raise_for_status()
    chat = s.get(f"{base}/chat", timeout=60).text
    s.headers["X-CSRF-Token"] = re.search(r'name="csrf-token" content="([^"]+)"', chat).group(1)
    return s


def http_load(base, sessions, endpoints, levels, per_level):
    results = {}
    for workers in levels:
        for name, path in endpoints.items():
            def hit(i):
                s = sessions[i % len(sessions)]
                t = time.perf_counter(); r = s.get(base + path, timeout=120)
                return (time.perf_counter() - t) * 1000, r.status_code
            t = time.perf_counter()
            with cf.ThreadPoolExecutor(workers) as pool:
                rows = list(pool.map(hit, range(per_level)))
            wall = time.perf_counter() - t
            lat = [r[0] for r in rows]
            errors = sum(1 for r in rows if r[1] >= 400)
            results[f"{name}@{workers}"] = {**stats(lat), "rps": round(len(rows) / wall, 1), "errors": errors}
    return results


def llm_concurrency(base, sessions, questions):
    def ask(i):
        s = sessions[i % len(sessions)]
        t = time.perf_counter()
        r = s.post(f"{base}/api/ask", json={"question": questions[i % len(questions)]}, timeout=180)
        return (time.perf_counter() - t) * 1000, r.status_code
    out = {}
    for workers in (1, 5):
        with cf.ThreadPoolExecutor(workers) as pool:
            rows = list(pool.map(ask, range(workers * 2)))
        out[f"concurrency_{workers}"] = {**stats([r[0] for r in rows]),
                                         "statuses": [r[1] for r in rows]}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8150")
    p.add_argument("--user", required=True)
    p.add_argument("--password", required=True)
    p.add_argument("--pid", type=int)
    p.add_argument("--skip-llm", action="store_true")
    p.add_argument("--out", default=str(ROOT / "evaluation/results/performance.json"))
    a = p.parse_args()
    result = {"machine": {"cpu_count": os.cpu_count(), "python": sys.version.split()[0]}}
    result["server_memory_mb_start"] = working_set_mb(a.pid)
    store, result["embedding_ingestion"] = embedding_and_ingestion()
    result["retrieval_concurrency"] = retrieval_concurrency(store)
    result["sqlite"] = sqlite_latency(a.user)
    sessions = [http_session(a.base, a.user, a.password) for _ in range(2)]
    result["http_no_llm"] = http_load(a.base, sessions, {
        "dashboard": "/dashboard", "chat_page": "/chat", "chat_history_api": "/api/chat/history",
        "appointment_page": "/appointment"}, levels=(1, 10, 25), per_level=50)
    result["server_memory_mb_after_http"] = working_set_mb(a.pid)
    if not a.skip_llm:
        result["http_llm_ask"] = llm_concurrency(a.base, sessions, [
            "What are the ICU visiting hours?", "What is hypertension?",
            "How long must I fast before an angiography?", "Can I pay the bill using UPI?",
            "Which doctor handles interventional cardiology?"])
        result["server_memory_mb_after_llm"] = working_set_mb(a.pid)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
