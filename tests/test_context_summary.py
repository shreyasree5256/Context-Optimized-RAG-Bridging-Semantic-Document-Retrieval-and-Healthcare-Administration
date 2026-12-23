import os
import threading
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import rag_engine


PASSAGES = [
    Document(
        page_content="Cardiology OPD runs Monday to Saturday, 9 AM to 1 PM. Consultation fee: Rs. 600.",
        metadata={"citation": "cardiology.pdf, page 2"},
    ),
    Document(
        page_content="Cardiology emergency care is available 24/7. Dr. Rao heads the department.",
        metadata={"citation": "Hospital_Overview.pdf, page 1"},
    ),
]


class FixedRetriever:
    def __init__(self, *_args, **_kwargs):
        pass

    @staticmethod
    def invoke(_query):
        return list(PASSAGES)


def run_rag(summary_reply):
    prompts = []

    def fake_gemini(**_kwargs):
        def respond(prompt_value):
            text = prompt_value.to_string()
            prompts.append(text)
            if text.startswith("Classify the user's request"):
                return AIMessage(content="HOSPITAL_SPECIFIC")
            if text.startswith("Condense retrieved hospital document passages"):
                return AIMessage(content=summary_reply)
            return AIMessage(content="Final answer [Source: cardiology.pdf, page 2]")

        return RunnableLambda(respond)

    with patch.object(rag_engine, "ChatGoogleGenerativeAI", side_effect=fake_gemini), \
            patch.object(rag_engine, "UserScopedRetriever", FixedRetriever):
        answer, documents, label = rag_engine.answer_with_rag(
            question="When is the cardiology OPD open and what is the fee?",
            username="patient-a",
            vectorstore=None,
            active_upload_ids=[],
            patient_history=rag_engine.NO_PATIENT_HISTORY,
            conversation_history="No prior conversation.",
            index_lock=threading.RLock(),
            gemini_api_key="test-key",
        )
    return answer, documents, label, prompts


class ContextSummaryTests(unittest.TestCase):
    def test_condensed_context_replaces_raw_passages_in_answer_prompt(self):
        summary = (
            "- Cardiology OPD: Monday to Saturday, 9 AM to 1 PM [Source: cardiology.pdf, page 2]\n"
            "- Consultation fee: Rs. 600 [Source: cardiology.pdf, page 2]\n"
            "- Emergency cardiac care is available 24/7 [Source: Hospital_Overview.pdf, page 1]"
        )
        answer, documents, label, prompts = run_rag(summary)

        self.assertEqual(answer, "Final answer [Source: cardiology.pdf, page 2]")
        self.assertEqual(label, rag_engine.DOCUMENT_ANSWER_LABEL)
        # Only the document the answer cites is returned (source chips = cited only).
        self.assertEqual(
            [document.metadata["citation"] for document in documents],
            ["cardiology.pdf, page 2"],
        )
        self.assertEqual(len(prompts), 3)
        self.assertTrue(prompts[1].startswith("Condense retrieved hospital document passages"))
        self.assertIn("Dr. Rao heads the department.", prompts[1])
        self.assertIn(summary, prompts[2])
        self.assertNotIn("Dr. Rao heads the department.", prompts[2])

    def test_summary_with_invented_number_falls_back_to_raw_passages(self):
        summary = "- Consultation fee: Rs. 750 [Source: cardiology.pdf, page 2]"
        _answer, _documents, _label, prompts = run_rag(summary)

        self.assertIn("Consultation fee: Rs. 600.", prompts[-1])
        self.assertNotIn("Rs. 750", prompts[-1])

    def test_summary_with_unknown_citation_falls_back(self):
        summary = "- OPD is open 9 AM to 1 PM [Source: invented.pdf, page 9]"
        _answer, _documents, _label, prompts = run_rag(summary)

        self.assertIn("Dr. Rao heads the department.", prompts[-1])

    def test_no_relevant_context_falls_back(self):
        _answer, _documents, _label, prompts = run_rag(rag_engine.NO_RELEVANT_CONTEXT)

        self.assertIn("Cardiology OPD runs Monday to Saturday", prompts[-1])

    def test_summary_can_be_disabled(self):
        with patch.dict(os.environ, {"RAG_CONTEXT_SUMMARY": "0"}):
            _answer, _documents, _label, prompts = run_rag("unused")

        self.assertEqual(len(prompts), 2)
        self.assertIn("Cardiology OPD runs Monday to Saturday", prompts[-1])

    def test_validator_accepts_reformatted_phone_digits(self):
        raw = "[Source: a.pdf]\nHelpline: 040-2345 6789"
        self.assertTrue(
            rag_engine.validate_condensed_context(
                "- Helpline 040-2345 6789 [Source: a.pdf]", raw, {"a.pdf"}
            )
        )
        self.assertFalse(
            rag_engine.validate_condensed_context(
                "- Helpline 040-2345 6780 [Source: a.pdf]", raw, {"a.pdf"}
            )
        )


if __name__ == "__main__":
    unittest.main()
