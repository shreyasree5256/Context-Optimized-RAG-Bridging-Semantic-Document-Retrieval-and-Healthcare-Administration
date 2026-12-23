"""Regenerate the RAG evaluation results and PDF report (same code as the admin dashboard).

Usage (from the project root):
    .venv\\Scripts\\python.exe evaluation\\run_rag_evaluation.py [--retrieval-only] [--limit N] [--pace SECONDS]

Writes:
    evaluation/results/rag_evaluation_latest.json          (what /admin/evaluation shows)
    evaluation/results/rag_evaluation_<type>_<stamp>.json  (archived copy of this run)
    evaluation/results/rag_evaluation_report.pdf           (unless --no-pdf)

Retrieval-only runs need no API key. A full run makes real Gemini/Groq calls through
rag_engine.answer_with_rag (about 2-4 calls per question); --pace spaces questions out
for free-tier rate limits. The FAISS index is opened read-only (nothing is saved).
"""
import argparse
import json
import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

import evaluation_report  # noqa: E402
import evaluation_service as es  # noqa: E402


def load_store():
    from langchain_community.vectorstores import FAISS
    from langchain_huggingface import HuggingFaceEmbeddings

    embeddings = HuggingFaceEmbeddings(model_name=es.EMBEDDING_MODEL)
    return FAISS.load_local(str(ROOT / "data" / "vectorstore" / "db_faiss"), embeddings,
                            allow_dangerous_deserialization=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieval-only", action="store_true", help="skip the LLM answer evaluation")
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N questions")
    parser.add_argument("--pace", type=float, default=8.0, help="seconds between LLM questions (full run)")
    parser.add_argument("--dataset", default=str(es.DEFAULT_DATASET))
    parser.add_argument("--results-dir", default=str(es.DEFAULT_RESULTS_DIR))
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args(argv)

    run_type = "retrieval" if args.retrieval_only else "full"
    if run_type == "full" and not (os.getenv("GEMINI_API_KEY") or os.getenv("GROQ_API_KEY")):
        parser.error("a full run needs GEMINI_API_KEY or GROQ_API_KEY in .env (use --retrieval-only otherwise)")

    def progress(phase, done, total):
        if done == total or done % 10 == 0 or phase.startswith("answers"):
            print(f"[{phase}] {done}/{total}", flush=True)

    store = load_store()
    result = es.run_evaluation(
        store=store, index_lock=threading.RLock(), run_type=run_type, limit=args.limit,
        dataset_path=args.dataset, results_dir=args.results_dir, pace_seconds=args.pace if run_type == "full" else 0.0,
        progress=progress,
    )
    results_dir = Path(args.results_dir)
    if not args.no_pdf:
        es.write_bytes_atomic(results_dir / es.REPORT_FILENAME, evaluation_report.build_report_pdf(result))
        print("PDF:", results_dir / es.REPORT_FILENAME)
    print("JSON:", results_dir / es.LATEST_FILENAME)
    print("app retrieval mode:", result["app_mode"], "| equivalence check:", result["retriever_equivalence"])
    print("passages verified:", result["dataset"]["passage_verification"]["verified"], "/",
          result["dataset"]["passage_verification"]["checked"])
    for mode in es.MODES:
        print(mode, json.dumps(result["retrieval"][mode]["summary"]))
    if result["answers"]:
        tag = " (carried over)" if result["answers"].get("carried_over") else ""
        print("answers" + tag, json.dumps(result["answers"]["summary"]))
    for mode in es.MODES:
        misses = [r["id"] for r in result["retrieval"][mode]["rows"] if not r["hit"]]
        print(f"{mode} misses:", misses or "none")


if __name__ == "__main__":
    main()
