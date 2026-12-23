import threading
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import rag_engine


class GeminiConfigurationTests(unittest.TestCase):
    def test_rag_uses_gemini_when_gemini_key_is_configured(self):
        captured = {}

        def fake_gemini(**kwargs):
            captured.update(kwargs)

            def respond(prompt):
                prompt_text = prompt.to_string()
                if prompt_text.startswith("Classify the user's request"):
                    return AIMessage(content="GENERAL_HEALTHCARE")
                return AIMessage(content="Test answer")

            return RunnableLambda(respond)

        class NoSearchVectorStore:
            @staticmethod
            def similarity_search_with_score(*_args, **_kwargs):
                raise AssertionError("General questions must not search uploaded documents.")

        with patch.object(rag_engine, "ChatGoogleGenerativeAI", side_effect=fake_gemini):
            answer, documents, source_label = rag_engine.answer_with_rag(
                question="What is this?",
                username="patient-a",
                vectorstore=NoSearchVectorStore(),
                active_upload_ids=[],
                patient_history=rag_engine.NO_PATIENT_HISTORY,
                conversation_history="No prior conversation.",
                index_lock=threading.RLock(),
                gemini_api_key="test-gemini-key",
                groq_api_key="test-groq-key",
                model_name="gemini-test-model",
            )

        self.assertEqual(captured["google_api_key"], "test-gemini-key")
        self.assertEqual(captured["model"], "gemini-test-model")
        self.assertEqual(answer, "Test answer")
        self.assertEqual(documents, [])
        self.assertEqual(source_label, rag_engine.GENERAL_ANSWER_LABEL)

    def test_non_healthcare_question_is_refused_without_answering(self):
        prompts = []

        def fake_gemini(**_kwargs):
            def respond(prompt):
                prompts.append(prompt.to_string())
                if prompts[-1].startswith("Classify the user's request"):
                    return AIMessage(content="GENERAL_TOPIC")
                return AIMessage(content="Test answer")

            return RunnableLambda(respond)

        with patch.object(rag_engine, "ChatGoogleGenerativeAI", side_effect=fake_gemini):
            answer, documents, source_label = rag_engine.answer_with_rag(
                question="What changed in that century?",
                username="patient-a",
                vectorstore=None,
                active_upload_ids=[],
                patient_history=rag_engine.NO_PATIENT_HISTORY,
                conversation_history="No prior conversation.",
                index_lock=threading.RLock(),
                gemini_api_key="test-gemini-key",
            )

        self.assertEqual(answer, rag_engine.OUT_OF_SCOPE_MESSAGE)
        self.assertEqual(documents, [])
        self.assertEqual(source_label, "")
        self.assertEqual(len(prompts), 1)  # only the classification call

    def test_broad_question_about_user_is_refused_as_out_of_scope(self):
        prompts = []

        def fake_gemini(**_kwargs):
            def respond(prompt):
                prompt_text = prompt.to_string()
                prompts.append(prompt_text)
                if prompt_text.startswith("Classify the user's request"):
                    return AIMessage(content="PATIENT_HISTORY")
                return AIMessage(content="I don't know much about you yet.")

            return RunnableLambda(respond)

        with patch.object(rag_engine, "ChatGoogleGenerativeAI", side_effect=fake_gemini):
            answer, documents, source_label = rag_engine.answer_with_rag(
                question="Can u tell me abnout me?",
                username="patient-a",
                vectorstore=None,
                active_upload_ids=[],
                patient_history=rag_engine.NO_PATIENT_HISTORY,
                conversation_history="No prior conversation.",
                index_lock=threading.RLock(),
                gemini_api_key="test-gemini-key",
            )

        # Not a medical question: refused, and the model is only asked to classify.
        self.assertEqual(answer, rag_engine.OUT_OF_SCOPE_MESSAGE)
        self.assertEqual(documents, [])
        self.assertEqual(source_label, "")
        self.assertTrue(all(p.startswith("Classify the user's request") for p in prompts))

    def test_medical_history_question_still_requires_patient_records(self):
        prompt_count = 0

        def fake_gemini(**_kwargs):
            def respond(prompt):
                nonlocal prompt_count
                prompt_count += 1
                return AIMessage(content="PATIENT_HISTORY")

            return RunnableLambda(respond)

        with patch.object(rag_engine, "ChatGoogleGenerativeAI", side_effect=fake_gemini):
            answer, documents, source_label = rag_engine.answer_with_rag(
                question="What diagnosis is in my medical report?",
                username="patient-a",
                vectorstore=None,
                active_upload_ids=[],
                patient_history=rag_engine.NO_PATIENT_HISTORY,
                conversation_history="No prior conversation.",
                index_lock=threading.RLock(),
                gemini_api_key="test-gemini-key",
            )

        self.assertEqual(answer, rag_engine.PATIENT_HISTORY_UNAVAILABLE)
        self.assertEqual(documents, [])
        self.assertEqual(source_label, "")
        # "my medical report" is routed deterministically (keyword pre-router), so
        # no routing call is made at all.
        self.assertEqual(prompt_count, 0)

    def test_empty_model_answer_is_rejected(self):
        def fake_gemini(**_kwargs):
            def respond(prompt):
                if prompt.to_string().startswith("Classify the user's request"):
                    return AIMessage(content="GENERAL_HEALTHCARE")
                return AIMessage(content="  ")

            return RunnableLambda(respond)

        class NoSearchVectorStore:
            @staticmethod
            def similarity_search_with_score(*_args, **_kwargs):
                raise AssertionError("General questions must not search uploaded documents.")

        with patch.object(rag_engine, "ChatGoogleGenerativeAI", side_effect=fake_gemini):
            with self.assertRaisesRegex(RuntimeError, "empty response"):
                rag_engine.answer_with_rag(
                    question="What is this?",
                    username="patient-a",
                    vectorstore=NoSearchVectorStore(),
                    active_upload_ids=[],
                    patient_history=rag_engine.NO_PATIENT_HISTORY,
                    conversation_history="No prior conversation.",
                    index_lock=threading.RLock(),
                    gemini_api_key="test-gemini-key",
                    model_name="gemini-test-model",
                )
