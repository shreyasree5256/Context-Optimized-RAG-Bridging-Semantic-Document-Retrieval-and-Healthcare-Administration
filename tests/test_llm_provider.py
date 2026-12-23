import os
import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda

import llm_provider
from llm_provider import LLMSession, classify_error, error_status_code


class FakeRateLimit(Exception):
    status_code = 429


class FakeServerError(Exception):
    status_code = 503


class FakeNotFound(Exception):
    status_code = 404


class FakeBadRequest(Exception):
    status_code = 400


class GoogleStyleError(Exception):
    """google.api_core errors expose the HTTP status as ``code``."""
    code = 429


class APITimeoutError(Exception):
    pass


PROMPT = PromptTemplate.from_template("Say {word}")


def make_factory(name, calls, behaviour):
    """Factory recording constructor kwargs; ``behaviour`` returns text or raises."""
    def factory(**kwargs):
        calls.setdefault(name + "_init", []).append(kwargs)

        def respond(prompt_value):
            calls.setdefault(name, []).append(prompt_value.to_string())
            return AIMessage(content=behaviour())

        return RunnableLambda(respond)

    return factory


def raiser(exc):
    def behaviour():
        raise exc
    return behaviour


class ProviderTestCase(unittest.TestCase):
    def setUp(self):
        llm_provider.clear_cache()
        self.env = patch.dict(os.environ, {
            "LLM_PRIMARY": "", "LLM_FALLBACK": "", "LLM_TIMEOUT": "", "LLM_MAX_RETRIES": "",
            "LLM_FAILOVER_COOLDOWN": "", "GEMINI_MODEL": "", "GROQ_MODEL": "",
        })
        self.env.start()

    def tearDown(self):
        self.env.stop()
        llm_provider.clear_cache()

    def run_chain(self, session, purpose="answer"):
        return (PROMPT | session.runnable(purpose) | StrOutputParser()).invoke({"word": "hi"})


class FallbackTests(ProviderTestCase):
    def test_gemini_is_primary_when_both_keys_are_set(self):
        calls = {}
        session = LLMSession(
            gemini_api_key="g-key", groq_api_key="q-key",
            gemini_factory=make_factory("gemini", calls, lambda: "from gemini"),
            groq_factory=make_factory("groq", calls, lambda: "from groq"),
        )
        self.assertEqual(self.run_chain(session), "from gemini")
        self.assertNotIn("groq", calls)
        self.assertEqual(session.providers_used(), ["gemini"])

    def test_rate_limit_falls_back_to_groq(self):
        calls = {}
        session = LLMSession(
            gemini_api_key="g-key", groq_api_key="q-key",
            gemini_factory=make_factory("gemini", calls, raiser(FakeRateLimit("quota"))),
            groq_factory=make_factory("groq", calls, lambda: "from groq"),
        )
        with self.assertLogs("llm_provider", level="WARNING") as logs:
            self.assertEqual(self.run_chain(session), "from groq")
        self.assertEqual(len(calls["gemini"]), 1)
        self.assertEqual(len(calls["groq"]), 1)
        self.assertTrue(any("kind=rate_limit" in line and "failover=True" in line for line in logs.output))
        self.assertFalse(any("g-key" in line or "q-key" in line for line in logs.output))
        self.assertEqual(session.calls[-1]["provider"], "groq")
        self.assertTrue(session.calls[-1]["fallback"])

    def test_timeout_server_error_and_missing_model_fall_back(self):
        for error in (APITimeoutError("timed out"), FakeServerError("busy"),
                      FakeNotFound("model not found"), GoogleStyleError("exhausted")):
            with self.subTest(error=type(error).__name__):
                llm_provider.clear_cache()
                calls = {}
                session = LLMSession(
                    gemini_api_key="g-key", groq_api_key="q-key",
                    gemini_factory=make_factory("gemini", calls, raiser(error)),
                    groq_factory=make_factory("groq", calls, lambda: "from groq"),
                )
                self.assertEqual(self.run_chain(session), "from groq")

    def test_non_transient_error_does_not_fall_back(self):
        calls = {}
        session = LLMSession(
            gemini_api_key="g-key", groq_api_key="q-key",
            gemini_factory=make_factory("gemini", calls, raiser(FakeBadRequest("bad prompt"))),
            groq_factory=make_factory("groq", calls, lambda: "from groq"),
        )
        with self.assertRaises(FakeBadRequest) as raised:
            self.run_chain(session)
        self.assertNotIn("groq", calls)
        self.assertEqual(raised.exception.llm_provider, "Gemini")

    def test_no_fallback_without_second_key(self):
        calls = {}
        session = LLMSession(
            gemini_api_key="g-key",
            gemini_factory=make_factory("gemini", calls, raiser(FakeRateLimit("quota"))),
            groq_factory=make_factory("groq", calls, lambda: "from groq"),
        )
        with self.assertRaises(FakeRateLimit):
            self.run_chain(session)
        self.assertNotIn("groq", calls)

    def test_both_providers_failing_raises_last_error_annotated(self):
        calls = {}
        session = LLMSession(
            gemini_api_key="g-key", groq_api_key="q-key",
            gemini_factory=make_factory("gemini", calls, raiser(FakeRateLimit("quota"))),
            groq_factory=make_factory("groq", calls, raiser(FakeServerError("down"))),
        )
        with self.assertRaises(FakeServerError) as raised:
            self.run_chain(session)
        self.assertEqual(raised.exception.llm_provider, "Groq")

    def test_fallback_can_be_disabled(self):
        calls = {}
        with patch.dict(os.environ, {"LLM_FALLBACK": "0"}):
            session = LLMSession(
                gemini_api_key="g-key", groq_api_key="q-key",
                gemini_factory=make_factory("gemini", calls, raiser(FakeRateLimit("quota"))),
                groq_factory=make_factory("groq", calls, lambda: "from groq"),
            )
        with self.assertRaises(FakeRateLimit):
            self.run_chain(session)
        self.assertNotIn("groq", calls)

    def test_primary_is_skipped_during_cooldown_after_failover(self):
        calls = {}
        gemini = make_factory("gemini", calls, raiser(FakeRateLimit("quota")))
        groq = make_factory("groq", calls, lambda: "from groq")
        first = LLMSession(gemini_api_key="g-key", groq_api_key="q-key",
                           gemini_factory=gemini, groq_factory=groq)
        self.assertEqual(self.run_chain(first), "from groq")
        second = LLMSession(gemini_api_key="g-key", groq_api_key="q-key",
                            gemini_factory=gemini, groq_factory=groq)
        self.assertEqual(self.run_chain(second), "from groq")
        self.assertEqual(len(calls["gemini"]), 1)  # not retried during the cooldown
        self.assertEqual(len(calls["groq"]), 2)

    def test_groq_primary_can_be_configured(self):
        calls = {}
        with patch.dict(os.environ, {"LLM_PRIMARY": "groq"}):
            session = LLMSession(
                gemini_api_key="g-key", groq_api_key="q-key",
                gemini_factory=make_factory("gemini", calls, lambda: "from gemini"),
                groq_factory=make_factory("groq", calls, lambda: "from groq"),
            )
        self.assertEqual(self.run_chain(session), "from groq")


class ClientConfigurationTests(ProviderTestCase):
    def test_clients_are_cached_and_get_explicit_timeout_and_retries(self):
        calls = {}
        factory = make_factory("gemini", calls, lambda: "ok")
        with patch.dict(os.environ, {"LLM_TIMEOUT": "12", "LLM_MAX_RETRIES": "2"}):
            for _ in range(3):
                session = LLMSession(gemini_api_key="g-key", gemini_factory=factory)
                self.run_chain(session)
        self.assertEqual(len(calls["gemini_init"]), 1)
        kwargs = calls["gemini_init"][0]
        self.assertEqual(kwargs["timeout"], 12.0)
        self.assertEqual(kwargs["max_retries"], 3)  # Gemini counts total attempts
        self.assertEqual(kwargs["model"], llm_provider.DEFAULT_GEMINI_MODEL)

    def test_groq_client_kwargs_and_default_timeout(self):
        calls = {}
        session = LLMSession(groq_api_key="q-key", groq_factory=make_factory("groq", calls, lambda: "ok"))
        self.run_chain(session)
        kwargs = calls["groq_init"][0]
        self.assertEqual(kwargs["model_name"], llm_provider.DEFAULT_GROQ_MODEL)
        self.assertEqual(kwargs["timeout"], llm_provider.DEFAULT_TIMEOUT_SECONDS)
        self.assertEqual(kwargs["max_retries"], llm_provider.DEFAULT_MAX_RETRIES)

    def test_models_come_from_env_and_model_name_applies_to_its_provider(self):
        calls = {}
        with patch.dict(os.environ, {"GROQ_MODEL": "groq-env-model"}):
            session = LLMSession(
                gemini_api_key="g-key", groq_api_key="q-key", model_name="gemini-custom",
                gemini_factory=make_factory("gemini", calls, raiser(FakeRateLimit("q"))),
                groq_factory=make_factory("groq", calls, lambda: "ok"),
            )
        self.run_chain(session)
        self.assertEqual(calls["gemini_init"][0]["model"], "gemini-custom")
        self.assertEqual(calls["groq_init"][0]["model_name"], "groq-env-model")

    def test_missing_keys_raise_value_error(self):
        with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY or GROQ_API_KEY"):
            LLMSession()


class ErrorClassificationTests(unittest.TestCase):
    def test_status_from_status_code_code_and_cause(self):
        self.assertEqual(error_status_code(FakeRateLimit()), 429)
        self.assertEqual(error_status_code(GoogleStyleError()), 429)
        try:
            try:
                raise FakeNotFound("model missing")
            except FakeNotFound as inner:
                raise RuntimeError("wrapped") from inner
        except RuntimeError as wrapped:
            self.assertEqual(error_status_code(wrapped), 404)
            self.assertEqual(classify_error(wrapped), "model_unavailable")

    def test_kinds(self):
        self.assertEqual(classify_error(FakeRateLimit()), "rate_limit")
        self.assertEqual(classify_error(APITimeoutError()), "timeout")
        self.assertEqual(classify_error(FakeServerError()), "server")
        self.assertEqual(classify_error(Exception("API key not valid. Please pass a valid API key.")), "auth")
        self.assertEqual(classify_error(ValueError("something else")), "other")

    def test_real_google_exception_types(self):
        from google.api_core import exceptions as google_exceptions

        self.assertEqual(classify_error(google_exceptions.ResourceExhausted("quota")), "rate_limit")
        self.assertEqual(classify_error(google_exceptions.DeadlineExceeded("slow")), "timeout")
        self.assertEqual(classify_error(google_exceptions.ServiceUnavailable("down")), "server")
        self.assertEqual(classify_error(google_exceptions.NotFound("no model")), "model_unavailable")
        self.assertEqual(error_status_code(google_exceptions.PermissionDenied("no")), 403)


class HealthCheckTests(ProviderTestCase):
    def test_offline_health_reports_configuration_without_keys(self):
        report = llm_provider.provider_health(gemini_api_key="secret-g", groq_api_key="")
        self.assertEqual(report["primary"], "gemini")
        names = {item["name"]: item for item in report["providers"]}
        self.assertTrue(names["gemini"]["configured"])
        self.assertFalse(names["groq"]["configured"])
        self.assertNotIn("secret-g", repr(report))
        self.assertTrue(report["healthy"])

    def test_live_health_check_uses_fake_clients(self):
        calls = {}
        report = llm_provider.provider_health(
            live=True, gemini_api_key="g", groq_api_key="q",
            factories={
                "gemini": make_factory("gemini", calls, raiser(FakeRateLimit("quota"))),
                "groq": make_factory("groq", calls, lambda: "OK"),
            },
        )
        names = {item["name"]: item for item in report["providers"]}
        self.assertFalse(names["gemini"]["live"]["ok"])
        self.assertEqual(names["gemini"]["live"]["error_kind"], "rate_limit")
        self.assertTrue(names["groq"]["live"]["ok"])
        self.assertTrue(report["healthy"])


if __name__ == "__main__":
    unittest.main()
