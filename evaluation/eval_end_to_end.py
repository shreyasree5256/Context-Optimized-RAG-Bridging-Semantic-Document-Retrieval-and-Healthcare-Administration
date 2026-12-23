"""End-to-end evaluation with the real LLM provider (Gemini primary, Groq fallback).

Usage (from the project root):
    .venv\\Scripts\\python.exe evaluation\\eval_end_to_end.py [--routing-only] [--limit N]

Measures through rag_engine.answer_with_rag (the same function the app uses):
  * routing accuracy per label on a labelled routing set,
  * answer correctness (gold answer keyword present in the answer),
  * citation correctness (a cited document is one of the gold pages),
  * faithfulness proxy (share of answers with no unsupported-claim flags from
    answer_validation), and evidence-strength distribution,
  * contextual summarization usage (condensed vs raw) and its effect on correctness,
  * LLM calls and latency per question.
This makes real API calls. Patient-history questions use an in-memory synthetic record
(never written to the database).
"""
import argparse
import json
import os
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from langchain_community.vectorstores import FAISS  # noqa: E402
from langchain_huggingface import HuggingFaceEmbeddings  # noqa: E402

import rag_engine  # noqa: E402

SYNTHETIC_RECORD = (
    "Medical report: synthetic_eval_report.txt\n"
    "Blood Group: B+\nAllergies: No known drug allergies\n"
    "Blood Pressure: 145/90 mmHg (Slightly Elevated)\nBlood Sugar: 130 mg/dL\n"
    "Cholesterol: 210 mg/dL\nWeight/BMI: 68 kg / 26.5 (Overweight category)\n"
    "Cardiovascular Risk: Moderate\nMedical History: Hypertension diagnosed in 2022\n"
    "Current Medications: Amlodipine 5mg daily; Metformin 500mg daily"
)


def load_store():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    return FAISS.load_local(str(ROOT / "data" / "vectorstore" / "db_faiss"), embeddings,
                            allow_dangerous_deserialization=True)


def ask(store, question, *, history=rag_engine.NO_PATIENT_HISTORY, role="patient"):
    details = {}
    started = time.perf_counter()
    try:
        answer, docs, label = rag_engine.answer_with_rag(
            question=question, username="__evaluation__", vectorstore=store,
            active_upload_ids=[], patient_history=history,
            conversation_history="No prior conversation.", index_lock=threading.RLock(),
            gemini_api_key=os.getenv("GEMINI_API_KEY"), groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name=os.getenv("GEMINI_MODEL"), role=role, details=details,
        )
        error = None
    except Exception as exc:  # recorded, not hidden
        answer, docs, label, error = "", [], "", f"{type(exc).__name__}"
    return {
        "answer": answer, "docs": docs, "label": label, "details": details, "error": error,
        "seconds": time.perf_counter() - started,
    }


def run_routing(store, data, limit):
    rows = []
    for label, questions in data["routing"].items():
        for question in questions[:limit]:
            history = SYNTHETIC_RECORD if label == "PATIENT_HISTORY" else rag_engine.NO_PATIENT_HISTORY
            role = "clinician" if label == "CLINICAL_EVIDENCE" else "patient"
            result = ask(store, question, history=history, role=role)
            rows.append({"expected": label, "question": question,
                         "predicted": result["details"].get("route"),
                         "route_source": result["details"].get("route_source"),
                         "error": result["error"]})
    per_label = defaultdict(lambda: [0, 0])
    for row in rows:
        per_label[row["expected"]][1] += 1
        per_label[row["expected"]][0] += int(row["predicted"] == row["expected"])
    correct = sum(v[0] for v in per_label.values())
    return {
        "accuracy": f"{correct}/{len(rows)}",
        "accuracy_ratio": round(correct / len(rows), 4) if rows else None,
        "per_label": {k: f"{v[0]}/{v[1]}" for k, v in per_label.items()},
        "route_source_counts": dict(Counter(r["route_source"] for r in rows)),
        "errors": sum(1 for r in rows if r["error"]),
        "rows": rows,
    }


def run_answers(store, data, limit):
    rows = []
    for item in data["hospital_questions"][:limit]:
        gold = {(g["source"], g["page"]) for g in item["gold_pages"]}
        result = ask(store, item["question"])
        details = result["details"]
        evidence = details.get("evidence") or {}
        cited = {(d.metadata.get("source_name"), d.metadata.get("page_number")) for d in result["docs"]}
        rows.append({
            "id": item["id"], "question": item["question"],
            "route": details.get("route"), "label": result["label"],
            "correct": int(item["answer_keyword"].lower() in result["answer"].lower()),
            "cited_gold": int(bool(cited & gold)),
            "cited_any": int(bool(cited)),
            "context_mode": details.get("context_mode"),
            "context_reason": details.get("context_reason"),
            "evidence_strength": evidence.get("strength"),
            "unsupported_claims": len(evidence.get("unsupported_claims") or []),
            "warnings": len(evidence.get("warnings") or []),
            "llm_calls": details.get("llm_calls"), "providers": details.get("providers"),
            "seconds": round(result["seconds"], 2), "error": result["error"],
            "answer": result["answer"][:400],
        })
    n = len(rows) or 1
    answered = [r for r in rows if r["route"] == "HOSPITAL_SPECIFIC" or r["cited_any"]]
    by_mode = defaultdict(list)
    for r in rows:
        by_mode[r["context_mode"]].append(r["correct"])
    return {
        "questions": len(rows),
        "answer_correct": f"{sum(r['correct'] for r in rows)}/{len(rows)}",
        "citation_correct": f"{sum(r['cited_gold'] for r in rows)}/{len(rows)}",
        "answers_with_citations": f"{sum(r['cited_any'] for r in rows)}/{len(rows)}",
        "faithful_no_unsupported_flags": f"{sum(1 for r in answered if r['unsupported_claims'] == 0)}/{len(answered)}",
        "evidence_strength": dict(Counter(r["evidence_strength"] for r in rows)),
        "context_mode": {k: f"{len(v)} (correct {sum(v)})" for k, v in by_mode.items()},
        "route_counts": dict(Counter(r["route"] for r in rows)),
        "seconds_median": round(statistics.median(r["seconds"] for r in rows), 2) if rows else None,
        "seconds_p95": round(sorted(r["seconds"] for r in rows)[int(0.95 * (n - 1))], 2) if rows else None,
        "llm_calls_total": sum(r["llm_calls"] or 0 for r in rows),
        "errors": sum(1 for r in rows if r["error"]),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--routing-only", action="store_true")
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--out", default=str(ROOT / "evaluation" / "results" / "end_to_end.json"))
    args = parser.parse_args()
    data = json.loads((ROOT / "evaluation" / "datasets" / "hospital_qa.json").read_text(encoding="utf-8"))
    data["routing"] = json.loads((ROOT / "evaluation" / "datasets" / "routing.json").read_text(encoding="utf-8"))
    store = load_store()
    result = {"routing": run_routing(store, data, args.limit)}
    if not args.routing_only:
        result["answers"] = run_answers(store, data, args.limit)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    for section, values in result.items():
        print(section, json.dumps({k: v for k, v in values.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
