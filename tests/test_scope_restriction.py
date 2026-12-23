"""The chat assistant answers only medical / healthcare / hospital questions."""
import threading
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import rag_engine


def ask(question, *, route, answer="A medical answer."):
    prompts = []

    def fake_gemini(**_kwargs):
        def respond(prompt):
            text = prompt.to_string()
            prompts.append(text)
            if text.startswith("Classify the user's request"):
                return AIMessage(content=route)
            return AIMessage(content=answer)
        return RunnableLambda(respond)

    with patch.object(rag_engine, "ChatGoogleGenerativeAI", side_effect=fake_gemini):
        result = rag_engine.answer_with_rag(
            question=question, username="patient-a", vectorstore=None, active_upload_ids=[],
            patient_history=rag_engine.NO_PATIENT_HISTORY, conversation_history="No prior conversation.",
            index_lock=threading.RLock(), gemini_api_key="test-key",
        )
    return result, prompts


class ScopeRestrictionTests(unittest.TestCase):
    def test_non_medical_topics_are_refused(self):
        for q in ("Who won the cricket world cup?", "Write a Python function to sort a list",
                  "What is the capital of France?", "Tell me a joke"):
            (answer, docs, label), prompts = ask(q, route="GENERAL_TOPIC")
            self.assertEqual(answer, rag_engine.OUT_OF_SCOPE_MESSAGE, q)
            self.assertEqual((docs, label), ([], ""))
            self.assertEqual(len(prompts), 1, "only classification may call the model")

    def test_medical_question_is_still_answered(self):
        (answer, _, label), _ = ask("What are the symptoms of diabetes?", route="GENERAL_HEALTHCARE",
                                    answer="Common symptoms include thirst and frequent urination.")
        self.assertIn("thirst", answer)
        self.assertEqual(label, rag_engine.GENERAL_ANSWER_LABEL)

    def test_misclassified_non_medical_question_is_caught_by_answer_prompt(self):
        (answer, _, label), prompts = ask("Who won the cricket world cup?", route="GENERAL_HEALTHCARE",
                                          answer="OUT_OF_SCOPE")
        self.assertEqual(answer, rag_engine.OUT_OF_SCOPE_MESSAGE)
        self.assertEqual(label, "")
        self.assertIn("reply with\nexactly OUT_OF_SCOPE", prompts[-1])

    def test_greetings_get_a_friendly_reply_without_model_calls(self):
        for q in ("hi", "Hello!", "thank you", "Good morning", "how are you?"):
            (answer, _, _), prompts = ask(q, route="GENERAL_TOPIC")
            self.assertEqual(answer, rag_engine.GREETING_MESSAGE, q)
            self.assertEqual(prompts, [])

    def test_greeting_followed_by_question_is_classified_normally(self):
        (answer, _, _), _ = ask("hi, what is the capital of France?", route="GENERAL_TOPIC")
        self.assertEqual(answer, rag_engine.OUT_OF_SCOPE_MESSAGE)


if __name__ == "__main__":
    unittest.main()
