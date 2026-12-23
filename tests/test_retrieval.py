import os
import threading
import unittest
import warnings
from dataclasses import replace
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

warnings.filterwarnings("ignore", category=DeprecationWarning)

from langchain_community.vectorstores import FAISS  # noqa: E402
from langchain_huggingface import HuggingFaceEmbeddings  # noqa: E402

import retrieval  # noqa: E402
from rag_config import get_settings  # noqa: E402
from upload_rag import UserScopedRetriever  # noqa: E402

RETRIEVAL_ENV_KEYS = (
    "RAG_TOP_K", "RAG_FETCH_K", "RAG_MAX_DISTANCE", "RAG_HYBRID", "RAG_RRF_K", "RAG_BM25_TOP_K",
    "RAG_BM25_MIN_COVERAGE", "RAG_BM25_MIN_SCORE", "RAG_BM25_RESCUE_MARGIN",
)
CONTRACT_KEYS = {
    "citation", "source_name", "page_number", "section", "chunk_index", "doc_type",
    "dense_distance", "bm25_score", "rrf_score", "retrieval_method",
}


def clean_env():
    env = patch.dict(os.environ, {}, clear=False)
    env.start()
    for key in RETRIEVAL_ENV_KEYS:
        os.environ.pop(key, None)
    return env


class VocabularyEmbeddings(Embeddings):
    """Deterministic bag-of-words embeddings so tests can control distances."""

    def __init__(self, vocabulary):
        self.vocabulary = list(vocabulary)

    def _vector(self, text):
        tokens = text.lower().replace(".", " ").split()
        vector = [float(tokens.count(word)) for word in self.vocabulary] + [0.05]
        norm = sum(value * value for value in vector) ** 0.5
        return [value / norm for value in vector]

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        return self._vector(text)


class MetadataNormalisationTests(unittest.TestCase):
    def test_live_hospital_schema_page_is_zero_based(self):
        metadata = {
            "source": "data\\documents\\Hospital_Overview.pdf",
            "page": 6,
            "page_label": "7",
            "citation": "stale citation",
        }
        normalized = retrieval.normalize_metadata(metadata)
        self.assertEqual(normalized["source_name"], "Hospital_Overview.pdf")
        self.assertEqual(normalized["page_number"], 7)
        self.assertEqual(normalized["citation"], "Hospital_Overview.pdf, p. 7")
        self.assertEqual(normalized["doc_type"], "hospital")
        self.assertIsNone(normalized["section"])
        self.assertEqual(metadata["citation"], "stale citation")  # input not mutated

    def test_upload_and_rebuilt_schemas_are_one_based(self):
        upload = retrieval.normalize_metadata(
            {"source_name": "scan.pdf", "page_number": 3, "username": "u", "upload_id": "x"}
        )
        rebuilt = retrieval.normalize_metadata(
            {"source": "data/documents/a.pdf", "page": 2, "page_number": 3, "section": "2. Care"}
        )
        self.assertEqual(upload["citation"], "scan.pdf, p. 3")
        self.assertEqual(upload["doc_type"], "patient_upload")
        self.assertEqual(rebuilt["citation"], "a.pdf, p. 3")
        self.assertEqual(rebuilt["section"], "2. Care")

    def test_documents_without_pages(self):
        normalized = retrieval.normalize_metadata({"source_name": "notes.txt", "chunk_index": 4})
        self.assertIsNone(normalized["page_number"])
        self.assertEqual(normalized["citation"], "notes.txt")
        self.assertEqual(normalized["chunk_index"], 4)

    def test_doc_type_cannot_hide_patient_ownership(self):
        self.assertEqual(
            retrieval.doc_type_from({"doc_type": "hospital", "username": "patient-a"}),
            "patient_upload",
        )
        self.assertEqual(
            retrieval.doc_type_from({"doc_type": "patient_report", "username": "patient-a"}),
            "patient_report",
        )


class FusionAndDedupTests(unittest.TestCase):
    def test_reciprocal_rank_fusion_scores(self):
        scores = retrieval.reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]], rrf_k=60)
        self.assertAlmostEqual(scores["b"], 1 / 62 + 1 / 61)
        self.assertAlmostEqual(scores["a"], 1 / 61)
        self.assertEqual(sorted(scores, key=scores.get, reverse=True), ["b", "a", "d", "c"])

    def test_dedupe_by_normalised_text(self):
        documents = [
            Document(page_content="Visiting hours are 4-6 PM.", metadata={"n": 1}),
            Document(page_content="  visiting   hours are 4-6 pm. ", metadata={"n": 2}),
            Document(page_content="Different text", metadata={"n": 3}),
        ]
        self.assertEqual([doc.metadata["n"] for doc in retrieval.dedupe_documents(documents)], [1, 3])

    def test_tokenizer_drops_stopwords_and_plurals(self):
        self.assertEqual(retrieval.tokenize("What are the visiting hours?"), ["visiting", "hour"])


class ControlledHybridTests(unittest.TestCase):
    """Small FAISS index with controllable embeddings for ranking/gating rules."""

    def setUp(self):
        self.env = clean_env()
        vocabulary = ["visiting", "hours", "billing", "cardiology", "zx481", "cake", "parking"]
        self.embeddings = VocabularyEmbeddings(vocabulary)
        self.store = FAISS.from_documents(
            [
                Document(page_content="Visiting hours visiting hours visiting.", metadata={"source_name": "v.pdf"}),
                Document(page_content="Billing billing desk zx481 code.", metadata={"source_name": "b.pdf"}),
                Document(page_content="Cardiology clinic.", metadata={"source_name": "c.pdf"}),
                Document(page_content="Parking near gate.", metadata={"source_name": "p.pdf"}),
            ],
            self.embeddings,
        )
        retrieval.invalidate_cache()

    def tearDown(self):
        self.env.stop()

    def search(self, query, **overrides):
        settings = replace(get_settings(), **overrides)
        return retrieval.scoped_hybrid_search(
            self.store, query, retrieval.hospital_predicate, ("hospital",),
            k=5, max_distance=settings.max_distance, settings=settings,
        )

    def test_rrf_prefers_documents_found_by_both_rankers(self):
        results = self.search("visiting zx481", max_distance=2.0)
        names = [doc.metadata["source_name"] for doc in results]
        # Both v.pdf and b.pdf are found densely and by BM25; the others only densely.
        self.assertEqual(set(names[:2]), {"v.pdf", "b.pdf"})
        scores = [doc.metadata["rrf_score"] for doc in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(results[0].metadata["retrieval_method"], "hybrid")
        self.assertEqual(results[-1].metadata["retrieval_method"], "dense")
        self.assertIsNone(results[-1].metadata["bm25_score"])

    def test_bm25_keyword_hit(self):
        results = self.search("zx481", max_distance=2.0)
        self.assertEqual(results[0].metadata["source_name"], "b.pdf")
        self.assertGreater(results[0].metadata["bm25_score"], 0)
        hybrid_off = self.search("zx481", max_distance=2.0, hybrid=False)
        self.assertTrue(all(doc.metadata["bm25_score"] is None for doc in hybrid_off))

    def test_threshold_rejects_unrelated_queries(self):
        self.assertEqual(self.search("cake", max_distance=1.45), [])

    def test_bm25_rescue_requires_coverage_score_and_margin(self):
        query = "billing zx481 cake"
        distance = self.search(query, max_distance=99.0)[0].metadata["dense_distance"]
        b_pdf = [doc for doc in self.search(query, max_distance=99.0) if doc.metadata["source_name"] == "b.pdf"][0]
        self.assertGreater(b_pdf.metadata["bm25_score"], 0)
        just_below = distance - 0.05
        rescued = self.search(query, max_distance=just_below, bm25_min_score=0.0, bm25_rescue_margin=0.1)
        self.assertIn("b.pdf", [doc.metadata["source_name"] for doc in rescued])
        no_margin = self.search(query, max_distance=just_below, bm25_min_score=0.0, bm25_rescue_margin=0.0)
        self.assertNotIn("b.pdf", [doc.metadata["source_name"] for doc in no_margin])
        low_coverage = self.search(
            query, max_distance=just_below, bm25_min_score=0.0, bm25_rescue_margin=0.1, bm25_min_coverage=0.9
        )
        self.assertNotIn("b.pdf", [doc.metadata["source_name"] for doc in low_coverage])

    def test_bm25_cache_invalidates_on_index_change(self):
        self.search("parking", max_distance=2.0)
        before = retrieval.cache_stats()
        self.search("parking", max_distance=2.0)
        self.assertEqual(retrieval.cache_stats(), before)  # cached

        ids = self.store.add_documents(
            [Document(page_content="Parking zx481 permit office.", metadata={"source_name": "new.pdf"})]
        )
        results = self.search("permit zx481", max_distance=2.0)
        self.assertEqual(retrieval.cache_stats()["snapshot_builds"], before["snapshot_builds"] + 1)
        self.assertIn("new.pdf", [doc.metadata["source_name"] for doc in results])

        self.store.delete(ids=ids)
        results = self.search("permit zx481", max_distance=2.0)
        self.assertNotIn("new.pdf", [doc.metadata["source_name"] for doc in results])

    def test_duplicate_passages_are_returned_once(self):
        self.store.add_documents([
            Document(page_content="visiting  HOURS visiting hours visiting.", metadata={"source_name": "copy.pdf"})
        ])
        results = self.search("visiting hours", max_distance=2.0)
        texts = [retrieval.text_fingerprint(doc.page_content) for doc in results]
        self.assertEqual(len(texts), len(set(texts)))
        self.assertEqual(
            sum(doc.metadata["source_name"] in ("v.pdf", "copy.pdf") for doc in results), 1
        )


class RealIndexScopeTests(unittest.TestCase):
    """Real MiniLM + FAISS index: 2 patients, hospital docs and many other vectors."""

    @classmethod
    def setUpClass(cls):
        cls.embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        hospital = [
            Document(
                page_content="Inpatient visiting hours are from 4:00 PM to 6:00 PM every day.",
                metadata={"source": "data\\documents\\Hospital_Overview.pdf", "page": 6, "page_label": "7"},
            ),
            Document(
                page_content="The cardiology department offers ECG, echocardiography and angioplasty.",
                metadata={"source": "data\\documents\\cardiology.pdf", "page": 0, "page_label": "1"},
            ),
            Document(
                page_content="Payment modes accepted: cash, debit cards, credit cards and UPI.",
                metadata={"source_name": "policy.pdf", "page_number": 2, "upload_id": "hosp-policy",
                          "section": "Billing"},
            ),
        ]
        patient_a = [
            Document(page_content=text, metadata={
                "username": "patient-a", "upload_id": "a-1", "source_name": "a_allergy.txt", "chunk_index": i,
            })
            for i, text in enumerate([
                "Penicillin allergy recorded: rash and swelling after amoxicillin.",
                "Penicillin allergy confirmed by skin test in 2021.",
                "Avoid penicillin group antibiotics; use azithromycin instead.",
            ])
        ] + [Document(
            page_content="Patient A old penicillin allergy note from a deleted upload.",
            metadata={"username": "patient-a", "upload_id": "a-inactive", "source_name": "old.txt"},
        ), Document(
            page_content="Discharge summary page two: patient A stable.",
            metadata={"username": "patient-a", "upload_id": "a-1", "source_name": "a_summary.pdf",
                      "page_number": 2},
        )]
        patient_b = [
            Document(page_content="Patient B penicillin allergy with anaphylaxis in 2019.", metadata={
                "username": "patient-b", "upload_id": "b-1", "source_name": "b_secret.txt",
            }),
            Document(page_content="Patient B HbA1c is 9.1 percent, MRN-77412.", metadata={
                "username": "patient-b", "upload_id": "b-1", "source_name": "b_labs.txt",
            }),
        ]
        others = [
            Document(
                page_content=f"Penicillin allergy recorded for clinic patient number {i}: rash after amoxicillin.",
                metadata={"username": f"other-{i % 7}", "upload_id": f"o-{i}", "source_name": f"o{i}.txt"},
            )
            for i in range(150)
        ]
        cls.store = FAISS.from_documents(hospital + patient_a + patient_b + others, cls.embeddings)
        cls.lock = threading.RLock()

    def setUp(self):
        self.env = clean_env()

    def tearDown(self):
        self.env.stop()

    def retriever(self, username, active, **kwargs):
        return UserScopedRetriever(
            vectorstore=self.store, username=username, active_upload_ids=active,
            index_lock=self.lock, **kwargs,
        )

    def test_old_unscoped_search_would_starve_the_user(self):
        # Demonstrates the bug the scoped search fixes: LangChain's default fetch_k=20.
        legacy = self.store.similarity_search_with_score(
            "penicillin allergy rash", k=5,
            filter=lambda m: m.get("username") == "patient-a" and m.get("upload_id") == "a-1",
        )
        self.assertLess(len(legacy), 3)

    def test_user_scope_finds_all_user_chunks_among_many_vectors(self):
        # max_distance=4.0 = the largest possible squared L2 between unit vectors.
        results = self.retriever("patient-a", ["a-1"], scope="user", k=10, max_distance=4.0).invoke(
            "penicillin allergy rash"
        )
        names = [doc.metadata["source_name"] for doc in results]
        self.assertEqual(sorted(names), ["a_allergy.txt"] * 3 + ["a_summary.pdf"])
        for doc in results:
            self.assertEqual(doc.metadata["username"], "patient-a")
            self.assertTrue(CONTRACT_KEYS <= set(doc.metadata))

    def test_patient_a_never_sees_patient_b_or_others(self):
        for query in ("Patient B penicillin allergy with anaphylaxis", "MRN-77412 HbA1c 9.1",
                      "penicillin allergy clinic patient number 3"):
            with self.subTest(query=query):
                results = self.retriever("patient-a", ["a-1", "b-1", "o-3"], k=20, max_distance=2.0).invoke(query)
                for doc in results:
                    self.assertIn(doc.metadata.get("username"), (None, "patient-a"))
                    if doc.metadata.get("username"):
                        self.assertEqual(doc.metadata["upload_id"], "a-1")

    def test_inactive_uploads_are_excluded(self):
        results = self.retriever("patient-a", ["a-1"], scope="user", k=10, max_distance=2.0).invoke(
            "old penicillin allergy note deleted upload"
        )
        self.assertNotIn("old.txt", [doc.metadata["source_name"] for doc in results])

    def test_hospital_scope_never_returns_patient_documents(self):
        for kwargs in ({"scope": "hospital"}, {"only_hospital_documents": True}):
            with self.subTest(**kwargs):
                results = self.retriever("patient-a", ["a-1"], k=20, max_distance=2.0, **kwargs).invoke(
                    "Penicillin allergy recorded: rash and swelling after amoxicillin."
                )
                self.assertTrue(results)
                for doc in results:
                    self.assertNotIn("username", doc.metadata)
                    self.assertEqual(doc.metadata["doc_type"], "hospital")

    def test_scope_all_combines_hospital_and_user(self):
        results = self.retriever("patient-a", ["a-1"], max_distance=2.0).invoke("penicillin allergy visiting hours")
        types = {doc.metadata["doc_type"] for doc in results}
        self.assertEqual(types, {"hospital", "patient_upload"})
        self.assertLessEqual(len(results), 10)

    def test_page_numbers_for_both_metadata_schemes(self):
        results = self.retriever("patient-a", ["a-1"], k=10, max_distance=2.0).invoke(
            "visiting hours payment modes discharge summary"
        )
        citations = {doc.metadata["citation"] for doc in results}
        self.assertIn("Hospital_Overview.pdf, p. 7", citations)
        self.assertIn("policy.pdf, p. 2", citations)
        self.assertIn("a_summary.pdf, p. 2", citations)
        policy = next(doc for doc in results if doc.metadata["source_name"] == "policy.pdf")
        self.assertEqual(policy.metadata["section"], "Billing")

    def test_calibrated_default_threshold_rejects_off_topic(self):
        retriever = self.retriever("patient-a", ["a-1"])
        self.assertEqual(retriever.invoke("how do I bake a chocolate cake"), [])
        relevant = retriever.invoke("What are the inpatient visiting hours?")
        self.assertEqual(relevant[0].metadata["source_name"], "Hospital_Overview.pdf")

    def test_default_k_comes_from_environment(self):
        with patch.dict(os.environ, {"RAG_TOP_K": "2"}):
            results = self.retriever("patient-a", ["a-1"], scope="user", max_distance=2.0).invoke(
                "penicillin allergy"
            )
        self.assertEqual(len(results), 2)

    def test_results_are_copies_and_docstore_is_not_mutated(self):
        self.retriever("patient-a", ["a-1"], max_distance=2.0).invoke("visiting hours")
        for doc_id in self.store.index_to_docstore_id.values():
            stored = self.store.docstore.search(doc_id)
            self.assertNotIn("citation", stored.metadata)
            self.assertNotIn("rrf_score", stored.metadata)

    def test_invalid_scope_is_rejected(self):
        with self.assertRaises(ValueError):
            self.retriever("patient-a", ["a-1"], scope="everyone").invoke("visiting hours")


class LegacyVectorStoreTests(unittest.TestCase):
    """Stores without a FAISS docstore keep the original dense-only behaviour."""

    def test_filters_and_threshold_still_apply(self):
        documents = [
            (Document(page_content="hospital", metadata={"source_name": "h.pdf"}), 0.3),
            (Document(page_content="mine", metadata={"username": "a", "upload_id": "1"}), 0.4),
            (Document(page_content="theirs", metadata={"username": "b", "upload_id": "1"}), 0.1),
            (Document(page_content="far", metadata={"source_name": "far.pdf"}), 1.9),
        ]

        class Store:
            @staticmethod
            def similarity_search_with_score(query, k, filter):
                return [(doc, score) for doc, score in documents if filter(doc.metadata)]

        results = UserScopedRetriever(
            vectorstore=Store(), username="a", active_upload_ids=["1"],
            index_lock=threading.RLock(), max_distance=1.0,
        ).invoke("q")
        self.assertEqual(sorted(doc.page_content for doc in results), ["hospital", "mine"])
        for doc in results:
            self.assertEqual(doc.metadata["retrieval_method"], "dense")
            self.assertTrue(CONTRACT_KEYS <= set(doc.metadata))


if __name__ == "__main__":
    unittest.main()
