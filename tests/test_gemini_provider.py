"""Gemini retry / fallback / cooldown policy (the real GeminiClient code, scripted network)."""
import asyncio

import pytest
from google.genai import errors

from app.providers.base import ProviderUnavailable
from app.providers.gemini import GeminiClient, parse_router, parse_text
from app.schemas import Intent
from tests.fake_gemini import (GENERATOR_MODELS, ROUTER_MODELS, FakeGemini, api_error, gemini_settings, router_json,
                               timeout)


def call(fake: FakeGemini, models=ROUTER_MODELS, parse=parse_router, stage="router"):
    return asyncio.run(fake.call(stage=stage, models=models, system="s", user="u", parse=parse))


def test_success_on_the_first_model():
    f = FakeGemini({"r-a": router_json(["GREETING"])})
    rr, model = call(f)
    assert model == "r-a" and rr.intents == [Intent.GREETING] and f.sleeps == []


def test_503_moves_to_the_next_model_immediately_then_cools_down_then_recovers():
    f = FakeGemini({"r-a": api_error(errors.ServerError, 503, "overloaded", "UNAVAILABLE"), "r-b": router_json(["GREETING"])})
    _, model = call(f)
    assert model == "r-b" and f.models_called() == ["r-a", "r-b"] and f.sleeps == []
    assert {h["model"]: h["state"] for h in f.snapshot()}["r-a"] == "cooldown"
    call(f)
    assert f.models_called() == ["r-a", "r-b", "r-b"]      # r-a skipped while cooling down
    f.now += 61
    f.script["r-a"] = [router_json(["THANKYOU"])]
    assert call(f)[1] == "r-a"                              # cooldown over


def test_429_is_treated_like_overload():
    f = FakeGemini({"r-a": api_error(errors.ClientError, 429, "quota", "RESOURCE_EXHAUSTED"), "r-b": router_json(["GREETING"])})
    assert call(f)[1] == "r-b" and f.sleeps == []


def test_404_disables_the_model_for_the_process():
    f = FakeGemini({"r-a": api_error(errors.ClientError, 404, "not found", "NOT_FOUND"), "r-b": router_json(["GREETING"])})
    call(f); call(f)
    assert f.models_called().count("r-a") == 1
    assert {h["model"]: h["state"] for h in f.snapshot()}["r-a"] == "disabled"


@pytest.mark.parametrize("code", [401, 403])
def test_auth_errors_stop_everything(code):
    f = FakeGemini({"r-a": api_error(errors.ClientError, code, "denied", "PERMISSION_DENIED"), "r-b": router_json(["GREETING"])})
    with pytest.raises(ProviderUnavailable) as e:
        call(f)
    assert "authentication" in e.value.reason and f.models_called() == ["r-a"]


def test_bad_api_key_message_is_fatal_even_as_400():
    f = FakeGemini({"r-a": api_error(errors.ClientError, 400, "API key not valid", "INVALID_ARGUMENT"), "r-b": router_json(["GREETING"])})
    with pytest.raises(ProviderUnavailable):
        call(f)
    assert f.models_called() == ["r-a"]


def test_timeouts_retry_the_same_model_after_a_delay():
    f = FakeGemini({"r-a": [timeout(), timeout(), router_json(["GREETING"])]})
    _, model = call(f)
    assert model == "r-a" and f.models_called() == ["r-a"] * 3 and f.sleeps == [3.0, 3.0]


def test_bad_json_and_wrong_enum_are_retried_without_waiting():
    f = FakeGemini({"r-a": ["not json", '{"intents": ["MADE_UP"], "confidence": 0.9}', router_json(["GREETING"])]})
    rr, _ = call(f)
    assert rr.intents == [Intent.GREETING] and len(f.calls) == 3 and f.sleeps == []


def test_json_fences_and_extra_fields_are_tolerated():
    f = FakeGemini({"r-a": "```json\n" + router_json(["GREETING"], surprise="x") + "\n```"})
    assert call(f)[0].intents == [Intent.GREETING]


def test_schema_rejection_retries_in_plain_json_mode():
    f = FakeGemini({"r-a": [api_error(errors.ClientError, 400, "Invalid response_schema", "INVALID_ARGUMENT"), router_json(["GREETING"])]})
    asyncio.run(f.call(stage="router", models=("r-a",), system="s", user="u", parse=parse_router, schema=object))
    assert f._use_schema is False and f.models_called() == ["r-a", "r-a"]


def test_all_models_down():
    f = FakeGemini({m: api_error(errors.ServerError, 503) for m in ROUTER_MODELS})
    with pytest.raises(ProviderUnavailable):
        call(f)
    assert f.models_called() == list(ROUTER_MODELS)


def test_the_total_deadline_bounds_the_whole_chain():
    f = FakeGemini({"r-a": timeout()}, gemini_total_timeout_seconds=5.0)

    async def advancing(sec):
        f.now += 10

    f._sleep = advancing
    with pytest.raises(ProviderUnavailable) as e:
        call(f)
    assert "total timeout" in e.value.reason


def test_generator_text_parsing():
    assert parse_text('  "عندنا تيشيرت"  ') == "عندنا تيشيرت"
    assert parse_text("```\nhello\n```") == "hello"
    with pytest.raises(ValueError):
        parse_text("   ")


def test_health_snapshot_lists_both_roles_and_never_leaks_the_key():
    f = FakeGemini({"r-a": router_json(["GREETING"])})
    call(f)
    snap = f.snapshot()
    assert {h["model"] for h in snap} == set(ROUTER_MODELS + GENERATOR_MODELS)
    assert "fake-key" not in str(snap)


def test_gemini_schema_carries_no_array_bounds():
    """Gemini answers 400 "too many states" for a bounded list of bounded lists; the bounds stay local."""
    from app.chat.natural import NaturalReply
    from app.providers.structured import wire_json_schema

    sent = wire_json_schema(NaturalReply)

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                assert key not in {"minItems", "maxItems", "minimum", "maximum"}, key
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(sent)
    # What makes the reply usable is still there: the shapes, the enum values and the required keys.
    assert sent["type"] == "object"
    assert "sentences" in sent["properties"]
    assert sent["properties"]["warmth"]["enum"] == ["neutral", "friendly"]
    # And the local limits still hold where the reply is validated.
    from pydantic import ValidationError
    import pytest
    with pytest.raises(ValidationError):
        NaturalReply.model_validate({"sentences": [], "warmth": "neutral", "question_style": "direct"})


def _chain_with(failures):
    """A two-provider chain where the first provider fails with the given diagnostic."""
    from app.config import Settings
    from app.providers.failover import ProviderChain
    from app.providers.structured import ProviderDiagnostic
    from app.providers.base import ProviderUnavailable

    calls = []

    class Failing:
        failure = failures

        async def call(self, **kwargs):
            calls.append("first")
            raise ProviderUnavailable("nope", diagnostics=(self.failure,))

    class Working:
        async def call(self, **kwargs):
            calls.append("second")
            return {"reply": "ok"}, "m-b"

    chain = ProviderChain([("first", Failing()), ("second", Working())], Settings(ai_provider="rules"))
    return chain, calls, ProviderDiagnostic


def test_a_request_failure_does_not_take_the_provider_out_of_the_chain():
    """A schema the provider refuses is our request's fault: the provider is still up for the next call."""
    import asyncio
    chain, calls, make = _chain_with(None)
    chain.providers[0][1].failure = make("api_schema_or_request_error", "sdk")
    for _ in range(3):
        result = asyncio.run(chain.call(stage="s", models=(), system="", user="", parse=lambda s: s, schema=None))
        assert result.provider == "second"
    assert calls.count("first") == 3  # still tried every time, never circuit-opened


def test_an_availability_failure_does_take_the_provider_out_of_the_chain():
    import asyncio
    chain, calls, make = _chain_with(None)
    chain.providers[0][1].failure = make("rate_limit_or_quota", "sdk")
    for _ in range(4):
        asyncio.run(chain.call(stage="s", models=(), system="", user="", parse=lambda s: s, schema=None))
    # Two consecutive failures open it; the third and fourth calls skip it.
    assert calls.count("first") == 2


def test_our_own_semantic_rejection_does_not_bench_the_provider():
    """A proposal we judged unusable is our call, not the provider being down: it stays in the chain."""
    import asyncio
    chain, calls, make = _chain_with(None)
    chain.providers[0][1].failure = make("semantic_search_unusable", "parse")
    for _ in range(3):
        asyncio.run(chain.call(stage="s", models=(), system="", user="", parse=lambda s: s, schema=None))
    assert calls.count("first") == 3


def test_a_parse_stage_semantic_rejection_never_opens_a_circuit():
    """The real shape: the provider answers, our validation refuses it. The provider must stay in the chain."""
    import asyncio
    from app.config import Settings
    from app.providers.failover import ProviderChain
    from app.providers.structured import StructuredOutputError

    calls = []

    class Refusing:
        async def call(self, **kwargs):
            calls.append(1)
            raise StructuredOutputError("semantic_search_unusable")

    class Working:
        async def call(self, **kwargs):
            return {"reply": "ok"}, "m-b"

    chain = ProviderChain([("first", Refusing()), ("second", Working())], Settings(ai_provider="rules"))
    for _ in range(3):
        result = asyncio.run(chain.call(stage="s", models=(), system="", user="", parse=lambda s: s, schema=None))
        assert result.provider == "second"
        assert result.failures and result.failures[0].category == "semantic_search_unusable"
    assert len(calls) == 3


def test_each_provider_is_only_asked_for_models_it_can_serve():
    """A shared model list must not send a Groq id to Gemini: Gemini 404s on it and the call is wasted."""
    import asyncio
    from app.config import Settings
    from app.providers.failover import ProviderChain

    seen = {}

    class Recorder:
        def __init__(self, name, fail=False):
            self.name, self.fail = name, fail

        async def call(self, **kwargs):
            seen[self.name] = tuple(kwargs.get("models") or ())
            if self.fail:
                from app.providers.base import ProviderUnavailable
                from app.providers.structured import ProviderDiagnostic
                raise ProviderUnavailable("down", diagnostics=(ProviderDiagnostic("model_unavailable", "sdk"),))
            return {"reply": "ok"}, "m"

    chain = ProviderChain([("groq", Recorder("groq", fail=True)), ("gemini", Recorder("gemini"))],
                          Settings(ai_provider="rules"))
    asyncio.run(chain.call(stage="s", models=("qwen/qwen3.8-27b", "gemini-3.5-flash-lite"),
                           system="", user="", parse=lambda s: s, schema=None))
    assert seen["groq"] == ("qwen/qwen3.8-27b",)
    assert seen["gemini"] == ("gemini-3.5-flash-lite",)


def test_a_model_the_provider_does_not_have_leaves_it_in_the_chain():
    """A 404 for a model id says nothing about the provider: it must not open the circuit."""
    import asyncio
    chain, calls, make = _chain_with(None)
    chain.providers[0][1].failure = make("model_unavailable", "sdk")
    for _ in range(3):
        asyncio.run(chain.call(stage="s", models=(), system="", user="", parse=lambda s: s, schema=None))
    assert calls.count("first") == 3


def test_a_busy_503_is_retried_before_the_provider_counts_as_failed():
    """A 503 comes back in well under a second: retry it once in the same stage instead of failing over."""
    import asyncio
    from app.config import Settings
    from app.providers.base import ProviderUnavailable
    from app.providers.failover import ProviderChain
    from app.providers.structured import ProviderDiagnostic

    calls = []

    class BusyOnce:
        async def call(self, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise ProviderUnavailable("busy", diagnostics=(ProviderDiagnostic("api_unavailable", "sdk", 503),))
            return {"reply": "ok"}, "m-a"

    class Never:
        async def call(self, **kwargs):
            raise AssertionError("the chain must not move on before the retry")

    chain = ProviderChain([("gemini", BusyOnce()), ("groq", Never())], Settings(ai_provider="rules"))
    result = asyncio.run(chain.call(stage="s", models=(), system="", user="", parse=lambda s: s, schema=None))
    assert result.provider == "gemini" and len(calls) == 2


def test_every_stage_logs_which_provider_and_model_answered(caplog):
    """Attribution must survive the temporary diagnostic lines coming off."""
    import asyncio
    import logging
    from app.config import Settings
    from app.providers.failover import ProviderChain

    class Working:
        async def call(self, **kwargs):
            return {"reply": "ok"}, "gemini-3.5-flash-lite"

    chain = ProviderChain([("gemini", Working())], Settings(ai_provider="rules"))
    with caplog.at_level(logging.INFO, logger="brandora.providers"):
        asyncio.run(chain.call(stage="conversation-understanding", models=(), system="", user="",
                               parse=lambda s: s, schema=None))
    line = " ".join(record.getMessage() for record in caplog.records)
    assert "stage=conversation-understanding" in line
    assert "provider=gemini" in line and "model=gemini-3.5-flash-lite" in line


def test_a_single_503_never_benches_a_provider():
    """A busy provider may cost one turn; it must not cost the following ones."""
    import asyncio
    from app.config import Settings
    from app.providers.base import ProviderUnavailable
    from app.providers.failover import ProviderChain
    from app.providers.structured import ProviderDiagnostic

    calls = []

    class Busy:
        async def call(self, **kwargs):
            calls.append(1)
            raise ProviderUnavailable("busy", diagnostics=(ProviderDiagnostic("api_unavailable", "sdk", 503),))

    class Working:
        async def call(self, **kwargs):
            return {"reply": "ok"}, "m-b"

    chain = ProviderChain([("gemini", Busy()), ("groq", Working())], Settings(ai_provider="rules"))
    for _ in range(3):
        assert asyncio.run(chain.call(stage="s", models=(), system="", user="",
                                      parse=lambda s: s, schema=None)).provider == "groq"
    # Every call still tries the busy provider: it was never benched.
    assert len(calls) == 6  # one attempt plus the 503 retry, three times


def test_every_failure_is_logged_even_when_the_next_provider_succeeds(caplog):
    import asyncio
    import logging
    from app.config import Settings
    from app.providers.base import ProviderUnavailable
    from app.providers.failover import ProviderChain
    from app.providers.structured import ProviderDiagnostic

    class Refusing:
        async def call(self, **kwargs):
            raise ProviderUnavailable("nope", diagnostics=(ProviderDiagnostic("rate_limit_or_quota", "sdk", 429),))

    class Working:
        async def call(self, **kwargs):
            return {"reply": "ok"}, "m-b"

    chain = ProviderChain([("groq", Refusing()), ("gemini", Working())], Settings(ai_provider="rules"))
    with caplog.at_level(logging.WARNING, logger="brandora.providers"):
        result = asyncio.run(chain.call(stage="conversation-reply", models=(), system="", user="",
                                        parse=lambda s: s, schema=None))
    assert result.provider == "gemini"
    said = " ".join(record.getMessage() for record in caplog.records)
    assert "provider=groq failure=rate_limit_or_quota" in said
