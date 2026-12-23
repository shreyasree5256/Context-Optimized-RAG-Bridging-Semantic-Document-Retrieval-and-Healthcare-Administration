"""Retrieval evaluation on the live hospital index (read-only, no LLM calls).

Usage (from the project root):
    .venv\\Scripts\\python.exe evaluation\\eval_retrieval.py [--out evaluation\\results\\retrieval.json]

Measures, for dense-only and hybrid (dense + BM25 with RRF) retrieval through the
application's own UserScopedRetriever:
  hit@k, precision@k, recall@k (page level), MRR, answer-keyword recall in the
  retrieved text, off-topic rejection rate, and per-query latency.
Gold labels: evaluation/datasets/hospital_qa.json (hand-labelled, 40 questions).
"""
import argparse
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from langchain_community.vectorstores import FAISS  # noqa: E402
from langchain_huggingface import HuggingFaceEmbeddings  # noqa: E402

import rag_config  # noqa: E402
from upload_rag import UserScopedRetriever  # noqa: E402

KS = (1, 3, 5)


def load_store():
    started = time.perf_counter()
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    store = FAISS.load_local(
        str(ROOT / "data" / "vectorstore" / "db_faiss"),
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return store, time.perf_counter() - started


def retrieve(store, question, k):
    retriever = UserScopedRetriever(
        vectorstore=store,
        username="__evaluation__",
        active_upload_ids=[],
        index_lock=threading.RLock(),
        k=k,
        scope="hospital",
    )
    started = time.perf_counter()
    docs = retriever.invoke(question)
    return docs, (time.perf_counter() - started) * 1000


def key_of(doc):
    meta = doc.metadata
    return (meta.get("source_name"), meta.get("page_number"))


def evaluate_mode(store, data, hybrid):
    os.environ["RAG_HYBRID"] = "1" if hybrid else "0"
    k_max = max(KS)
    rows, latencies = [], []
    for item in data["hospital_questions"]:
        gold = {(g["source"], g["page"]) for g in item["gold_pages"]}
        docs, ms = retrieve(store, item["question"], k_max)
        latencies.append(ms)
        keys = [key_of(d) for d in docs]
        first = next((i + 1 for i, key in enumerate(keys) if key in gold), None)
        row = {"id": item["id"], "question": item["question"], "retrieved": [
            d.metadata.get("citation") for d in docs], "first_relevant_rank": first}
        for k in KS:
            top = keys[:k]
            relevant = [key for key in top if key in gold]
            row[f"hit@{k}"] = int(bool(relevant))
            row[f"precision@{k}"] = len(relevant) / k
            row[f"recall@{k}"] = len(set(relevant)) / len(gold)
        text = " ".join(d.page_content for d in docs).lower()
        row["keyword_in_context"] = int(item["answer_keyword"].lower() in text)
        row["rr"] = 1 / first if first else 0.0
        rows.append(row)

    rejection = []
    for question in data["non_medical_off_topic"]:
        docs, ms = retrieve(store, question, k_max)
        latencies.append(ms)
        rejection.append({"question": question, "returned": len(docs)})
    general = []
    for question in data["general_health_off_corpus"]:
        docs, _ = retrieve(store, question, k_max)
        general.append({"question": question, "returned": len(docs),
                        "top": docs[0].metadata.get("citation") if docs else None})

    n = len(rows)
    summary = {f"{m}@{k}": round(sum(r[f"{m}@{k}"] for r in rows) / n, 4)
               for m in ("hit", "precision", "recall") for k in KS}
    summary["MRR"] = round(sum(r["rr"] for r in rows) / n, 4)
    summary["answer_keyword_in_retrieved_context"] = round(
        sum(r["keyword_in_context"] for r in rows) / n, 4)
    summary["off_topic_rejected"] = f"{sum(1 for r in rejection if r['returned'] == 0)}/{len(rejection)}"
    summary["latency_ms_median"] = round(statistics.median(latencies), 2)
    summary["latency_ms_p95"] = round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 2)
    return {"summary": summary, "per_question": rows, "off_topic": rejection,
            "general_health_off_corpus": general}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "evaluation" / "results" / "retrieval.json"))
    args = parser.parse_args()
    data = json.loads((ROOT / "evaluation" / "datasets" / "hospital_qa.json").read_text(encoding="utf-8"))
    store, load_s = load_store()
    settings = rag_config.get_settings()
    result = {
        "config": {
            "index_vectors": store.index.ntotal,
            "top_k_evaluated": max(KS),
            "max_distance": settings.max_distance,
            "rrf_k": settings.rrf_k,
            "questions": len(data["hospital_questions"]),
            "index_load_seconds": round(load_s, 2),
        },
        "dense": evaluate_mode(store, data, hybrid=False),
        "hybrid": evaluate_mode(store, data, hybrid=True),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["config"], indent=2))
    for mode in ("dense", "hybrid"):
        print(mode, json.dumps(result[mode]["summary"], indent=2))
    misses = [r for r in result["hybrid"]["per_question"] if not r["hit@5"]]
    for row in misses:
        print("MISS (hybrid):", row["id"], row["question"], row["retrieved"])


if __name__ == "__main__":
    main()
