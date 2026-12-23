import os
import sys
import threading
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import llm_provider
import rag_engine


ROUTE_PREFIX = "Classify the user's request"
CONDENSE_PREFIX = "Condense retrieved hospital document passages"

HOSPITAL_DOC = Document(
    page_content="Visiting hours are 4 PM to 6 PM. Consultation fee: Rs. 600.",
    metadata={"citation": "Hospital_Overview.pdf, p. 3", "source_name": "Hospital_Overview.pdf",
              "doc_type": "hospital", "dense_distance": 0.4},
)
BILLING_DOC = Document(
    page_content="Bills can be paid by card or UPI at the billing counter.",
    metadata={"citation": "Billing.pdf, p. 1", "source_name": "Billing.pdf", "doc_type": "hospital"},
)
OWN_UPLOAD = Document(
    page_content="Lab report: HbA1c 7.2 %. Fasting glucose 130 mg/dL.",
    metadata={"citation": "my-lab.pdf, p. 1", "source_name": "my-lab.pdf", "username": "patient-a",
              "upload_id": "up-a", "doc_type": "patient_upload"},
)
OTHER_PATIENT_UPLOAD = Document(
    page_content="Lab report of another patient: HbA1c 9.9 %.",
    metadata={"citation": "other-lab.pdf, p. 1", "source_name": "other-lab.pdf", "username": "patient-b",
              "upload_id": "up-b", "doc_type": "patient_upload"},
)

HISTORY = (
    "Medical report: discharge.pdf (2026-11-01)\n"
    "Diagnosis: Type 2 diabetes mellitus.\n"
    "Medications: Metformin 500 mg twice daily.\n\n"
    "Medical report: xray.pdf (2026-10-01)\n"
    "Chest X-ray: no fracture seen. Old football injury noted in 2019."
)


class FakeRetriever:
    instances = []
    by_scope = {
        "hospital": [HOSPITAL_DOC],
        "user": [OWN_UPLOAD, OTHER_PATIENT_UPLOAD],  # a leaky retriever: must be filtered
        "all": [HOSPITAL_DOC, OWN_UPLOAD, OTHER_PATIENT_UPLOAD],
    }

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        FakeRetriever.instances.append(kwargs)

    def invoke(self, _query):
        return list(self.by_scope[self.kwargs.get("scope", "all")])


class FakeLLM:
    """Gemini stand-in: answers by prompt prefix and records every prompt."""

    def __init__(self, route="HOSPITAL_SPECIFIC", summary="NO_RELEVANT_CONTEXT",
                 answer="Answer [Source: Hospital_Overview.pdf, p. 3]", error=None):
        self.route, self.summary, self.answer, self.error = route, summary, answer, error
        self.prompts = []

    def factory(self, **_kwargs):
        def respond(prompt_value):
            text = prompt_value.to_string()
            self.prompts.append(text)
            if self.error is not None and not text.startswith(ROUTE_PREFIX):
                raise self.error
            if text.startswith(ROUTE_PREFIX):
                return AIMessage(content=self.route)
            if text.startswith(CONDENSE_PREFIX):
                return AIMessage(content=self.summary)
            return AIMessage(content=self.answer)

        return RunnableLambda(respond)

    def answer_prompts(self):
        return [p for p in self.prompts if not p.startswith((ROUTE_PREFIX, CONDENSE_PREFIX))]


def ask(question, llm, *, history=rag_engine.NO_PATIENT_HISTORY, uploads=("up-a",), role=None,
        groq=None, retriever=FakeRetriever):
    details = {}
    patches = [
        patch.object(rag_engine, "ChatGoogleGenerativeAI", side_effect=llm.factory),
        patch.object(rag_engine, "UserScopedRetriever", retriever),
    ]
    if groq is not None:
        patches.append(patch.object(rag_engine, "ChatGroq", side_effect=groq.factory))
    for item in patches:
        item.start()
    try:
        result = rag_engine.answer_with_rag(
            question=question, username="patient-a", vectorstore=None,
            active_upload_ids=list(uploads), patient_history=history,
            conversation_history="No prior conversation.", index_lock=threading.RLock(),
            gemini_api_key="test-gemini", groq_api_key="test-groq" if groq else None,
            role=role, details=details,
        )
    finally:
        for item in reversed(patches):
            item.stop()
    return result, details


class EngineTestCase(unittest.TestCase):
    def setUp(self):
        llm_provider.clear_cache()
        FakeRetriever.instances = []
        self.registry = dict(rag_engine.ROUTE_HANDLERS)

    def tearDown(self):
        rag_engine.ROUTE_HANDLERS.clear()
        rag_engine.ROUTE_HANDLERS.update(self.registry)
        llm_provider.clear_cache()


class RouteParsingTests(unittest.TestCase):
    def test_labels_are_parsed_despite_punctuation_and_prefixes(self):
        cases = {
            "HOSPITAL_SPECIFIC.": "HOSPITAL_SPECIFIC",
            "Label: GENERAL_TOPIC": "GENERAL_TOPIC",
            "**PATIENT_HISTORY**": "PATIENT_HISTORY",
            "hospital-specific": "HOSPITAL_SPECIFIC",
            "general healthcare\n": "GENERAL_HEALTHCARE",
            "`CLINICAL_EVIDENCE`": "CLINICAL_EVIDENCE",
            "The label is appointment.": "APPOINTMENT",
            "I'm not sure": None,
            "": None,
        }
        for reply, expected in cases.items():
            with self.subTest(reply=reply):
                self.assertEqual(rag_engine.parse_route_label(reply), expected)

    def test_keyword_pre_router(self):
        cases = {
            "Can I book an appointment with cardiology next week?": "APPOINTMENT",
            "Show my upcoming appointments": "APPOINTMENT",
            "What does my uploaded report say about sugar?": "PATIENT_HISTORY",
            "According to my uploaded report, what is my HbA1c?": "PATIENT_HISTORY",
            "Which medicines are in my prescription?": "PATIENT_HISTORY",
            "What does the research say about intermittent fasting?": "RESEARCH_LITERATURE",
            "Recent studies on statins and memory": "RESEARCH_LITERATURE",
            "Give me an evidence summary for SGLT2 inhibitors in heart failure": "CLINICAL_EVIDENCE",
            "What do the guidelines recommend for hypertension?": "CLINICAL_EVIDENCE",
            "How do I pay my bill and does insurance cover it?": "ADMINISTRATIVE",
            "What are the visiting hours?": None,
            "What are the visitor guidelines?": None,
            "What is the cancellation policy?": None,
            "When is the cardiology OPD open and what is the fee?": None,
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(rag_engine.keyword_route(question), expected)


class RoutingBehaviourTests(EngineTestCase):
    def test_unparseable_model_label_defaults_to_hospital_specific(self):
        llm = FakeLLM(route="Sure! Here is my classification: hmm")
        (answer, documents, label), details = ask("What are the visiting hours?", llm, uploads=())
        self.assertEqual(details["route"], "HOSPITAL_SPECIFIC")
        self.assertEqual(details["route_source"], "default")
        self.assertEqual(label, rag_engine.HOSPITAL_DOCUMENT_LABEL)
        self.assertNotEqual(answer, "INVALID_QUESTION")

    def test_label_with_punctuation_from_model_is_used(self):
        llm = FakeLLM(route="GENERAL_HEALTHCARE.", answer="A fever is a raised temperature.")
        (answer, documents, label), details = ask("What is a fever?", llm)
        self.assertEqual(label, rag_engine.GENERAL_ANSWER_LABEL)
        self.assertEqual(details["route_source"], "llm")
        self.assertEqual(details["context_mode"], "none")
        self.assertEqual(details["evidence"]["strength"], "none")
        self.assertEqual(FakeRetriever.instances, [])

    def test_keyword_route_skips_the_routing_call(self):
        llm = FakeLLM()
        with patch.dict(sys.modules, {"appointments_service": None}):
            (answer, _documents, label), details = ask("I want to book an appointment", llm)
        self.assertEqual(details["route_source"], "keyword")
        self.assertFalse(any(p.startswith(ROUTE_PREFIX) for p in llm.prompts))
        self.assertEqual(label, rag_engine.APPOINTMENT_LABEL)
        self.assertIn("temporarily unavailable", answer)  # module missing -> graceful

    def test_appointment_route_lists_departments_and_upcoming_bookings(self):
        import appointments_service

        upcoming = [{"id": 1, "department": "Cardiology", "date": "2026-12-10", "time": "09:30",
                     "token": "T-AB12", "status": "booked"}]
        llm = FakeLLM()
        with patch.object(appointments_service, "list_departments", return_value=["Cardiology", "Neurology"]), \
                patch.object(appointments_service, "list_upcoming_appointments", return_value=upcoming) as lister:
            (answer, documents, label), details = ask("Show my upcoming appointments", llm)
        lister.assert_called_once_with("patient-a")
        self.assertIn("Cardiology, Neurology", answer)
        self.assertIn("T-AB12", answer)
        self.assertIn("9:30 AM", answer)
        self.assertEqual(documents, [])
        self.assertEqual(llm.prompts, [])  # no LLM call at all

    def test_research_route_reports_module_unavailable_until_registered(self):
        # Importing app registers the research handlers; start from an empty registry.
        rag_engine.ROUTE_HANDLERS.clear()
        llm = FakeLLM()
        (answer, documents, label), details = ask("What does the research say about coffee?", llm)
        self.assertEqual(answer, rag_engine.RESEARCH_UNAVAILABLE_MESSAGE)
        self.assertEqual(details["response_type"], "info")

        cited = Document(page_content="Coffee trial: 400 mg caffeine daily was safe.",
                         metadata={"citation": "PMID 123"})

        def research_handler(request):
            return ("Trials found 400 mg was safe [Source: PMID 123] [Source: made-up]",
                    [cited], rag_engine.RESEARCH_LABEL)

        rag_engine.register_route_handler("RESEARCH_LITERATURE", research_handler)
        (answer, documents, label), details = ask("What does the research say about coffee?", llm)
        self.assertEqual(label, rag_engine.RESEARCH_LABEL)
        self.assertNotIn("made-up", answer)
        self.assertEqual(documents, [cited])
        self.assertEqual(details["evidence"]["sources"], 1)

    def test_clinical_evidence_is_clinician_only(self):
        calls = []
        rag_engine.register_route_handler(
            "CLINICAL_EVIDENCE", lambda request: (calls.append(request.role) or "Summary", [], rag_engine.CLINICAL_LABEL)
        )
        question = "Give me an evidence summary for metformin in prediabetes"
        for role in (None, "patient", "admin"):
            with self.subTest(role=role):
                (answer, documents, label), details = ask(question, FakeLLM(), role=role)
                self.assertEqual(answer, rag_engine.CLINICIAN_ONLY_MESSAGE)
                self.assertIn("clinician", answer)
                self.assertIn("general health education", answer)
                self.assertEqual(label, "")
        self.assertEqual(calls, [])
        (answer, _documents, label), _details = ask(question, FakeLLM(), role="clinician")
        self.assertEqual((answer, label), ("Summary", rag_engine.CLINICAL_LABEL))
        self.assertEqual(calls, ["clinician"])

    def test_clinician_without_module_gets_unavailable_message(self):
        rag_engine.ROUTE_HANDLERS.clear()
        (answer, _documents, _label), details = ask(
            "What do the guidelines recommend for asthma?", FakeLLM(), role="clinician")
        self.assertEqual(answer, rag_engine.CLINICAL_UNAVAILABLE_MESSAGE)

    def test_administrative_route_uses_hospital_documents_only(self):
        class BillingRetriever(FakeRetriever):
            def invoke(self, _query):
                return [BILLING_DOC] if self.kwargs.get("scope") == "hospital" else [OWN_UPLOAD]

        llm = FakeLLM(answer="Pay by card or UPI [Source: Billing.pdf, p. 1]")
        (answer, documents, label), details = ask("How do I pay my bill?", llm, retriever=BillingRetriever)
        self.assertEqual(details["route"], "ADMINISTRATIVE")
        self.assertEqual(FakeRetriever.instances[0]["scope"], "hospital")
        self.assertEqual(documents, [BILLING_DOC])
        self.assertEqual(label, rag_engine.HOSPITAL_DOCUMENT_LABEL)


class PatientHistoryTests(EngineTestCase):
    def test_personal_upload_question_searches_only_the_users_own_uploads(self):
        llm = FakeLLM(answer="Your HbA1c is 7.2 % [Source: my-lab.pdf, p. 1]")
        (answer, documents, label), details = ask(
            "According to my uploaded report, what is my HbA1c?", llm, history=HISTORY)
        self.assertEqual(details["route"], "PATIENT_HISTORY")
        self.assertEqual(FakeRetriever.instances[0]["scope"], "user")
        self.assertEqual(documents, [OWN_UPLOAD])
        self.assertEqual(label, rag_engine.PATIENT_RECORD_LABEL)
        prompt = llm.answer_prompts()[-1]
        self.assertNotIn("another patient", prompt)
        self.assertNotIn("9.9", prompt)

    def test_patient_history_prompt_gets_only_relevant_record_parts(self):
        llm = FakeLLM(answer="You take Metformin 500 mg twice daily.")
        (answer, documents, label), details = ask(
            "Which medicines are in my prescription?", llm, history=HISTORY, uploads=())
        prompt = llm.answer_prompts()[-1]
        self.assertIn("Metformin 500 mg", prompt)
        self.assertNotIn("football injury", prompt)
        self.assertEqual(details["evidence"]["basis"], "patient_records")
        self.assertEqual(details["evidence"]["unsupported_claims"], [])
        self.assertNotEqual(details["evidence"]["strength"], "none")

    def test_hospital_question_receives_no_patient_history(self):
        llm = FakeLLM(route="HOSPITAL_SPECIFIC")
        (_answer, documents, _label), details = ask("What are the visiting hours?", llm, history=HISTORY)
        prompt = llm.answer_prompts()[-1]
        self.assertIn(rag_engine.HISTORY_NOT_INCLUDED, prompt)
        self.assertNotIn("Metformin", prompt)
        self.assertNotIn("diabetes", prompt)
        self.assertNotIn("another patient", prompt)  # other patients' uploads filtered out

    def test_explicitly_personal_hospital_question_gets_a_minimal_excerpt(self):
        llm = FakeLLM(route="HOSPITAL_SPECIFIC")
        ask("Which doctor should I see for my diabetes medication?", llm, history=HISTORY)
        prompt = llm.answer_prompts()[-1]
        self.assertIn("Metformin", prompt)
        self.assertNotIn("football injury", prompt)

    def test_history_excerpt_is_capped(self):
        long_history = "Medical report: big.pdf (2026)\n" + "\n".join(
            f"Medication note {i}: metformin dose review." for i in range(500))
        excerpt = rag_engine.select_relevant_history(long_history, "my medicines", max_chars=800)
        self.assertLessEqual(len(excerpt), 800)
        self.assertIn("metformin", excerpt)
        self.assertIsNone(rag_engine.select_relevant_history(rag_engine.NO_PATIENT_HISTORY, "my report"))

    def test_no_history_and_no_uploads_is_unavailable_without_llm_calls(self):
        llm = FakeLLM()
        (answer, _documents, label), _details = ask("What does my report say?", llm, uploads=())
        self.assertEqual(answer, rag_engine.PATIENT_HISTORY_UNAVAILABLE)
        self.assertEqual(llm.prompts, [])


class SummarizationAndValidationTests(EngineTestCase):
    def two_passage_retriever(self):
        second = Document(page_content="Visitors must carry an ID card.",
                          metadata={"citation": "Visitor_Policy.pdf, p. 2", "doc_type": "hospital"})

        class TwoPassages(FakeRetriever):
            def invoke(self, _query):
                return [HOSPITAL_DOC, second]

        return TwoPassages

    def test_provider_error_during_condense_falls_back_to_raw_passages(self):
        class FlakyLLM(FakeLLM):
            def factory(self, **_kwargs):
                inner = super().factory()

                def respond(prompt_value):
                    if prompt_value.to_string().startswith(CONDENSE_PREFIX):
                        raise ValueError("unexpected provider payload")
                    return inner.invoke(prompt_value)

                return RunnableLambda(respond)

        llm = FlakyLLM()
        with self.assertLogs("rag_engine", level="WARNING") as logs:
            (answer, documents, _label), details = ask(
                "What are the visiting hours?", llm, uploads=(), retriever=self.two_passage_retriever())
        self.assertEqual(details["context_mode"], "raw")
        self.assertTrue(details["context_reason"].startswith("provider_error"))
        self.assertIn("Visitors must carry an ID card.", llm.answer_prompts()[-1])
        self.assertTrue(any("bypassed" in line for line in logs.output))

    def test_valid_summary_is_used_and_reported(self):
        summary = ("- Visiting hours: 4 PM to 6 PM [Source: Hospital_Overview.pdf, p. 3]\n"
                   "- Visitors must carry an ID card [Source: Visitor_Policy.pdf, p. 2]")
        llm = FakeLLM(summary=summary)
        (_answer, _documents, _label), details = ask(
            "What are the visiting hours?", llm, uploads=(), retriever=self.two_passage_retriever())
        self.assertEqual(details["context_mode"], "condensed")
        self.assertIn(summary, llm.answer_prompts()[-1])

    def test_summary_dropping_a_warning_is_rejected(self):
        summary = ("- Visiting hours: 4 PM to 6 PM [Source: Hospital_Overview.pdf, p. 3]\n"
                   "- Visitors carry an ID card [Source: Visitor_Policy.pdf, p. 2]")
        llm = FakeLLM(summary=summary)
        (_answer, _documents, _label), details = ask(
            "What are the visiting hours?", llm, uploads=(), retriever=self.two_passage_retriever())
        self.assertEqual(details["context_mode"], "raw")
        self.assertIn("warning_omitted", details["context_reason"])

    def test_single_passage_skips_summarization(self):
        class OnePassage(FakeRetriever):
            def invoke(self, _query):
                return [HOSPITAL_DOC]

        llm = FakeLLM()
        (_answer, _documents, _label), details = ask("What are the visiting hours?", llm, uploads=(),
                                                     retriever=OnePassage)
        self.assertEqual(details["context_reason"], "single_passage")
        self.assertFalse(any(p.startswith(CONDENSE_PREFIX) for p in llm.prompts))

    def test_source_chips_are_cited_documents_only(self):
        llm = FakeLLM(answer="Visiting is 4 PM to 6 PM [Source: Hospital_Overview.pdf, p. 3]. "
                             "Fee Rs. 900 [Source: invented.pdf].")
        (answer, documents, _label), details = ask(
            "What are the visiting hours?", llm, uploads=(), retriever=self.two_passage_retriever())
        self.assertEqual(documents, [HOSPITAL_DOC])
        self.assertNotIn("invented.pdf", answer)
        evidence = details["evidence"]
        self.assertEqual(evidence["sources"], 1)
        self.assertTrue(evidence["unsupported_claims"])
        self.assertEqual(evidence["strength"], "weak")

    def test_nothing_retrieved_gives_insufficient_information(self):
        class Empty(FakeRetriever):
            def invoke(self, _query):
                return []

        (answer, documents, label), details = ask("What are the visiting hours?", FakeLLM(), uploads=(),
                                                  retriever=Empty)
        self.assertEqual((answer, documents, label), ("CONTACT_SUPPORT", [], rag_engine.HOSPITAL_UNAVAILABLE_LABEL))
        self.assertEqual(details["evidence"]["strength"], "none")


class ProviderFallbackIntegrationTests(EngineTestCase):
    def test_gemini_rate_limit_falls_back_to_groq_for_the_whole_request(self):
        class RateLimited(Exception):
            status_code = 429

        class AlwaysFail(FakeLLM):
            def factory(self, **_kwargs):
                def respond(prompt_value):
                    self.prompts.append(prompt_value.to_string())
                    raise RateLimited("quota")
                return RunnableLambda(respond)

        failing = AlwaysFail()
        groq = FakeLLM(route="GENERAL_HEALTHCARE", answer="Groq answer")
        (answer, _documents, label), details = ask("What is a fever?", failing, groq=groq)
        self.assertEqual(answer, "Groq answer")
        self.assertEqual(details["providers"], ["groq"])
        self.assertEqual(len(failing.prompts), 1)  # cooldown: Gemini not retried for the answer call


class MainChatPathTests(unittest.TestCase):
    def test_provider_error_messages(self):
        import main
        from google.api_core import exceptions as google_exceptions

        with patch.dict(os.environ, {"GEMINI_API_KEY": "x", "GROQ_API_KEY": "y"}):
            self.assertIn("Gemini is rate-limiting",
                          main._provider_error_detail(google_exceptions.ResourceExhausted("q")))
            timeout = google_exceptions.DeadlineExceeded("slow")
            timeout.llm_provider = "Groq"
            self.assertIn("Groq took too long", main._provider_error_detail(timeout))
            self.assertIn("model is unavailable",
                          main._provider_error_detail(google_exceptions.NotFound("model")))
            self.assertIn("rejected the API key",
                          main._provider_error_detail(Exception("API key not valid")))

    def test_ask_response_model_has_additive_fields(self):
        import main

        response = main.AskResponse(answer="a", type="success", sources=[], source_label="")
        self.assertEqual(response.context_mode, "none")
        self.assertIsNone(response.evidence)


if __name__ == "__main__":
    unittest.main()
