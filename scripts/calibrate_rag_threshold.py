"""Calibrate RAG_MAX_DISTANCE on the live hospital corpus (read-only).

Usage:  .venv\\Scripts\\python.exe scripts\\calibrate_rag_threshold.py

* Loads data/vectorstore/db_faiss read-only (never calls save_local).
* Synthetic patient-upload chunks live in a separate in-memory FAISS index.
* For every labelled query prints the best (smallest) squared-L2 distance in
  scope, then sweeps thresholds through the full hybrid retriever and reports
  how many relevant queries keep >= 1 passage and how many off-topic queries
  return nothing, plus hit@k for the expected source file.
"""

from __future__ import annotations

import os
import sys
import warnings
from dataclasses import replace
from pathlib import Path

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from langchain_community.vectorstores import FAISS  # noqa: E402
from langchain_core.documents import Document  # noqa: E402
from langchain_huggingface import HuggingFaceEmbeddings  # noqa: E402

import retrieval  # noqa: E402
from rag_config import get_settings  # noqa: E402

HOSPITAL_RELEVANT = [
    ("What are the inpatient visiting hours?", {"Hospital_Overview.pdf"}),
    ("Which insurance companies support cashless treatment?", None),
    ("How long should I fast before a lipid profile test?", {"general.pdf"}),
    ("What is the door to balloon time for heart attack patients?", {"cardiology.pdf"}),
    ("What should I wear for a treadmill stress test?", {"cardiology.pdf"}),
    ("What is the thrombolysis window for an ischemic stroke?", {"neurology.pdf"}),
    ("Do I need screening for metal implants before an MRI?", {"neurology.pdf"}),
    ("What does a DEXA scan measure?", {"orthopedics.pdf"}),
    ("When do patients start walking after knee replacement surgery?", {"orthopedics.pdf"}),
    ("Does the NICU have incubators and ventilators?", {"pediatric.pdf", "Hospital_Overview.pdf"}),
    ("Is outside food allowed in the patient wards?", {"Hospital_Overview.pdf"}),
    ("What is the hospital email address?", {"Hospital_Overview.pdf"}),
    ("Who is the pediatrician at Sunrise hospital?", {"Hospital_Overview.pdf"}),
    ("What payment modes does the hospital accept?", {"Hospital_Overview.pdf"}),
    ("Is the pathology laboratory open 24/7?", {"Hospital_Overview.pdf"}),
    ("What documents are required for admission?", {"Hospital_Overview.pdf"}),
    ("Which doctor treats epilepsy and seizures?", {"Hospital_Overview.pdf", "neurology.pdf"}),
    ("How are medication doses for children verified?", {"pediatric.pdf"}),
    ("cardiology department services", {"cardiology.pdf", "Hospital_Overview.pdf"}),
    ("ambulance and emergency services", {"Hospital_Overview.pdf"}),
]
OFF_TOPIC = [
    "how do I bake a chocolate cake",
    "who won the football world cup",
    "what is the capital of France",
    "write a python function to sort a list",
    "which stock should I invest in this year",
    "how do I change the engine oil in my car",
    "recommend a good movie to watch tonight",
    "what will the weather be in Paris tomorrow",
    "how do I train my puppy to sit",
    "explain quantum entanglement simply",
    "how to grow tomatoes on a balcony",
    "how many planets are in the solar system",
    "translate good morning into Spanish",
    "what is the best pizza topping",
]
PATIENT_DOCS = [
    "Emergency contact number: 555-0100.",
    "Discharge summary: patient admitted with community acquired pneumonia, "
    "treated with IV ceftriaxone for five days and discharged in stable condition.",
    "Lab report: HbA1c 8.2 percent, fasting blood glucose 162 mg/dL, LDL cholesterol 131 mg/dL.",
    "Prescription: Metformin 500 mg twice daily after meals; Atorvastatin 10 mg at night.",
]
PATIENT_RELEVANT = [
    "give me the contact number from this",
    "what was my HbA1c",
    "what medicines were prescribed to me",
    "why was I admitted to hospital",
    "which antibiotic did I receive",
]
THRESHOLDS = [round(1.0 + 0.05 * step, 2) for step in range(17)]  # 1.00 .. 1.80


def best_distance(store, query, predicate, scope_key):
    settings = replace(get_settings(), hybrid=False)
    results = retrieval.scoped_hybrid_search(
        store, query, predicate, scope_key, k=1, max_distance=99.0, settings=settings
    )
    if not results:
        return None, None
    return results[0].metadata["dense_distance"], results[0].metadata["source_name"]


def main():
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    hospital = FAISS.load_local(
        "data/vectorstore/db_faiss", embeddings, allow_dangerous_deserialization=True
    )
    patient = FAISS.from_documents(
        [
            Document(page_content=text, metadata={
                "username": "calib-patient", "upload_id": "calib", "source_name": f"report{i}.txt",
            })
            for i, text in enumerate(PATIENT_DOCS, start=1)
        ],
        embeddings,
    )
    user_pred = retrieval.user_predicate("calib-patient", ["calib"])
    user_key = ("user", "calib-patient", frozenset(["calib"]))
    print(f"hospital index vectors: {hospital.index.ntotal}")

    rows = []  # (label, store, predicate, key, query, relevant, expected)
    for query, expected in HOSPITAL_RELEVANT:
        rows.append(("hospital", hospital, retrieval.hospital_predicate, ("hospital",), query, True, expected))
    for query in OFF_TOPIC:
        rows.append(("hospital", hospital, retrieval.hospital_predicate, ("hospital",), query, False, None))
    for query in PATIENT_RELEVANT:
        rows.append(("patient", patient, user_pred, user_key, query, True, None))
    for query in OFF_TOPIC[:6]:
        rows.append(("patient", patient, user_pred, user_key, query, False, None))

    print("\nbest in-scope squared-L2 distance per query")
    relevant_best, offtopic_best = [], []
    for label, store, predicate, key, query, relevant, _expected in rows:
        distance, source = best_distance(store, query, predicate, key)
        (relevant_best if relevant else offtopic_best).append((distance, label, query))
        tag = "REL" if relevant else "OFF"
        print(f"  {tag} {label:8s} {distance:6.3f}  {source:24s} {query}")

    worst_relevant = max(relevant_best)
    closest_offtopic = min(offtopic_best)
    print(f"\nlargest best-match distance among relevant queries : {worst_relevant[0]:.3f} ({worst_relevant[1]}: {worst_relevant[2]})")
    print(f"smallest best-match distance among off-topic queries: {closest_offtopic[0]:.3f} ({closest_offtopic[1]}: {closest_offtopic[2]})")
    cake = [d for d, label, q in offtopic_best if "chocolate cake" in q and label == "hospital"][0]
    print(f"'how do I bake a chocolate cake' best distance (hospital): {cake:.3f}")
    if worst_relevant[0] < closest_offtopic[0]:
        print(f"separating gap: ({worst_relevant[0]:.3f}, {closest_offtopic[0]:.3f}) midpoint {(worst_relevant[0] + closest_offtopic[0]) / 2:.3f}")
    else:
        print("no clean gap: relevant and off-topic distances overlap")

    print("\nthreshold sweep through the full hybrid retriever (k=5)")
    print("  thr   relevant_kept  offtopic_rejected  hit@5(expected source)")
    settings = get_settings()
    expected_rows = [row for row in rows if row[6]]
    for threshold in THRESHOLDS:
        kept = rejected = hits = 0
        for label, store, predicate, key, query, relevant, expected in rows:
            results = retrieval.scoped_hybrid_search(
                store, query, predicate, key, k=5, max_distance=threshold, settings=settings
            )
            if relevant and results:
                kept += 1
            if not relevant and not results:
                rejected += 1
            if expected and any(doc.metadata["source_name"] in expected for doc in results):
                hits += 1
        n_rel = sum(1 for row in rows if row[5])
        n_off = len(rows) - n_rel
        print(f"  {threshold:.2f}  {kept:3d}/{n_rel:<3d}        {rejected:3d}/{n_off:<3d}           {hits:3d}/{len(expected_rows)}")

    print("\nhit@5 dense-only vs hybrid at the configured threshold "
          f"(RAG_MAX_DISTANCE={settings.max_distance})")
    for name, hybrid in (("dense", False), ("hybrid", True)):
        run_settings = replace(settings, hybrid=hybrid)
        hits = 0
        for label, store, predicate, key, query, relevant, expected in expected_rows:
            results = retrieval.scoped_hybrid_search(
                store, query, predicate, key, k=5, max_distance=settings.max_distance,
                settings=run_settings,
            )
            hits += any(doc.metadata["source_name"] in expected for doc in results)
        print(f"  {name:6s} {hits}/{len(expected_rows)}")


if __name__ == "__main__":
    main()
