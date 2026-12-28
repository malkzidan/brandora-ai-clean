"""The understanding/reply provider chain: groq, then gemini, with the rules path as the floor."""
from dataclasses import replace

from app.config import Settings
from app.products_api import chat_provider_chain


def _settings(**overrides):
    base = Settings(ai_provider="rules")
    return replace(base, **overrides)


def test_chain_is_groq_then_gemini_by_default():
    chain = chat_provider_chain(_settings(groq_api_key="g-key", gemini_api_key="m-key"))
    assert [name for name, _ in chain.providers] == ["groq", "gemini"]
    assert type(chain.providers[1][1]).__name__ == "GeminiClient"


def test_chain_keeps_the_configured_order():
    chain = chat_provider_chain(_settings(groq_api_key="g-key", gemini_api_key="m-key",
                                          chat_provider_order=("gemini", "groq")))
    assert [name for name, _ in chain.providers] == ["gemini", "groq"]


def test_a_missing_key_leaves_that_provider_out():
    assert [name for name, _ in chat_provider_chain(_settings(gemini_api_key="m-key")).providers] == ["gemini"]
    assert [name for name, _ in chat_provider_chain(_settings(groq_api_key="g-key")).providers] == ["groq"]


def test_no_key_at_all_keeps_the_rules_floor():
    assert chat_provider_chain(_settings()) is None


def test_health_reports_which_provider_answered():
    """`/health.understanding` must name the provider, not just the model: with a chain it is the answer."""
    from app.chat import model_status
    from app.providers.failover import ProviderResult

    model_status.record_call("conversation-understanding",
                             ProviderResult({"reply": "x"}, "gemini-2.5-flash-lite", "gemini", ()))
    snapshot = model_status.snapshot()
    assert snapshot["last"]["provider"] == "gemini"
    assert snapshot["last"]["model"] == "gemini-2.5-flash-lite"
    assert snapshot["stages"]["conversation-understanding"]["provider"] == "gemini"
    assert snapshot["last"]["ok"] is True
