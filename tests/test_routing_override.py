"""Retrieval-confidence override: 'general' questions that strongly match hospital
documents are answered from those documents."""
import os
import unittest
from unittest.mock import patch

from langchain_core.documents import Document

import rag_engine
from tests.test_rag_engine_v2 import EngineTestCase, FakeLLM, ask


def retriever_with_distance(distance):
    class DistanceRetriever:
        instances = []

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            DistanceRetriever.instances.append(kwargs)

        def invoke(self, _query):
            return [Document(
                page_content="Fast for 6 hours before an angiography.",
                metadata={"citation": "cardiology.pdf, p. 2", "source_name": "cardiology.pdf",
                          "page_number": 2, "doc_type": "hospital",
                          "dense_distance": distance},
            )]

    return DistanceRetriever


class RoutingOverrideTests(EngineTestCase):
    def run_general(self, distance, *, faiss=True, env=None):
        retriever = retriever_with_distance(distance)
        llm = FakeLLM(route="GENERAL_HEALTHCARE",
                      answer="Fast for 6 hours [Source: cardiology.pdf, p. 2]")
        with patch("retrieval.is_faiss_store", return_value=faiss), \
                patch.dict(os.environ, env or {}):
            (_answer, _docs, label), details = ask(
                "How long must I fast before an angiography?", llm, retriever=retriever)
        return label, details, retriever

    def test_strong_hospital_match_overrides_general_route(self):
        label, details, retriever = self.run_general(0.5)
        self.assertEqual(details["route"], rag_engine.HOSPITAL_SPECIFIC)
        self.assertEqual(details["route_source"], "retrieval_override")
        self.assertEqual(label, rag_engine.HOSPITAL_DOCUMENT_LABEL)
        # The override probe searches hospital documents only, never patient uploads.
        self.assertEqual(retriever.instances[0]["scope"], "hospital")
        self.assertEqual(retriever.instances[0]["active_upload_ids"], [])

    def test_weak_match_keeps_general_answer(self):
        label, details, _ = self.run_general(1.2)
        self.assertEqual(details["route"], rag_engine.GENERAL_HEALTHCARE)
        self.assertEqual(label, rag_engine.GENERAL_ANSWER_LABEL)

    def test_threshold_is_inclusive_and_configurable(self):
        _label, details, _ = self.run_general(0.88)
        self.assertEqual(details["route"], rag_engine.HOSPITAL_SPECIFIC)
        _label, details, _ = self.run_general(0.5, env={"HOSPITAL_ROUTE_OVERRIDE_DISTANCE": "0"})
        self.assertEqual(details["route"], rag_engine.GENERAL_HEALTHCARE)

    def test_non_faiss_store_is_never_searched_for_general_questions(self):
        _label, details, retriever = self.run_general(0.1, faiss=False)
        self.assertEqual(details["route"], rag_engine.GENERAL_HEALTHCARE)
        self.assertEqual(retriever.instances, [])

    def test_invalid_env_value_falls_back_to_default(self):
        with patch.dict(os.environ, {"HOSPITAL_ROUTE_OVERRIDE_DISTANCE": "abc"}):
            self.assertEqual(rag_engine.hospital_route_override_distance(), 0.88)


if __name__ == "__main__":
    unittest.main()
