"""Stage-local provider failover with bounded attempts and half-open recovery."""
import asyncio
import logging
from dataclasses import dataclass, replace
import math
import time

from .base import ProviderUnavailable
from .structured import ProviderDiagnostic, classify_failure

logger = logging.getLogger("brandora.providers")


# A provider refusing OUR REQUEST is not the provider being down: its schema limits, not its availability, are
# what failed, and taking it out of the chain for that turned one bad reply-stage call into thirty seconds of a
# working provider being skipped. Every other failure - a timeout, a rate limit, a bad key, unparseable output -
# still opens the circuit, because retrying it on the next call wastes the customer's wait.
REQUEST_REJECTIONS = frozenset({"api_schema_or_request_error", "sdk_schema_error", "sdk_configuration_error",
                                # "I do not have that model" is not "I am down". It is skipped for this turn and
                                # the provider stays in the chain for the next one.
                                "model_unavailable",
                                # Our own semantic validation refusing the model's proposal: the provider answered,
                                # we judged the answer unusable. That is not the provider being down, and benching
                                # it for it left the next turn with only the rate-limited leg and no answer at all.
                                "semantic_search_unusable", "comparison_selection_unusable",
                                # A provider that answered with a payload our own model could not validate is
                                # not a provider that is down. One bad payload must not bench it.
                                "validation_error"})


def _poisons_circuit(diagnostic) -> bool:
    return getattr(diagnostic, "category", None) not in REQUEST_REJECTIONS


@dataclass(frozen=True)
class ProviderResult:
    value: object
    model: str
    provider: str
    failures: tuple

    def __iter__(self):
        yield self.value
        yield self.model


GEMINI_PREFIXES = ("gemini-", "models/gemini")


def models_for(provider: str, models) -> tuple:
    """The model ids one provider can actually serve.

    A stage builds its model list once and the chain hands it to whichever provider it is trying, so a Groq id
    reached Gemini and 404'd there - Gemini disabled the model, the call was wasted, and a slow second attempt
    could end the provider. Groq already filters Gemini ids out of what it is given; this is the same rule for
    both directions, applied where the call is built.
    """
    ids = tuple(models or ())
    if provider == "gemini":
        mine = tuple(model for model in ids if str(model).startswith(GEMINI_PREFIXES))
    elif provider == "groq":
        mine = tuple(model for model in ids if not str(model).startswith(GEMINI_PREFIXES))
    else:
        return ids
    if mine:
        return mine
    # Nothing this provider can serve was asked for: use its own defaults rather than a model id it will reject.
    from ..config import DEFAULT_ROUTER_MODELS
    return tuple(model for model in DEFAULT_ROUTER_MODELS if str(model).startswith(GEMINI_PREFIXES)) \
        if provider == "gemini" else ids


# One failure is weather; two in a row is an outage. A single 503 from an overloaded provider used to bench it
# for thirty seconds, which dropped every following turn to the deterministic path.
# A provider that is briefly busy (503, or its own cooldown after one) is not a provider that is down: a single
# 503 may cost one turn, never the following ones. Only failures that say "this provider cannot serve" count.
CIRCUIT_FAILURE_CATEGORIES = frozenset({"timeout", "authentication", "permission_denied", "transport_error",
                                       "provider_error", "rate_limit_or_quota", "invalid_provider_output",
                                       "malformed_json"})
CIRCUIT_FAILURE_THRESHOLD = 2
CIRCUIT_FAILURE_WINDOW_SECONDS = 60.0
# Measured: these refusals come back in well under 1.5 seconds, so one short retry costs little and often wins.
BUSY_RETRY_BACKOFF_SECONDS = 0.5


class ProviderChain:
    def __init__(self, providers, settings, *, clock=time.monotonic):
        self.providers = tuple(providers)
        self.settings, self.clock = settings, clock
        for value in (settings.chat_provider_timeout_seconds, settings.chat_total_timeout_seconds, settings.chat_circuit_seconds):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Provider budgets must be positive and finite")
        self._circuits = {}  # provider health only
        self._probing = set()
        self._recent_failures = {}  # provider -> monotonic timestamps of availability failures

    def _counts_toward_circuit(self, name, diagnostic) -> bool:
        """Record an availability failure and say whether the provider has now earned a cooldown."""
        if getattr(diagnostic, "category", None) not in CIRCUIT_FAILURE_CATEGORIES:
            return False
        now = self.clock()
        recent = [stamp for stamp in self._recent_failures.get(name, ())
                  if now - stamp <= CIRCUIT_FAILURE_WINDOW_SECONDS]
        recent.append(now)
        self._recent_failures[name] = recent
        if len(recent) >= CIRCUIT_FAILURE_THRESHOLD:
            self._recent_failures[name] = []
            return True
        return False

    async def call(self, **kwargs):
        if not self.providers:
            raise ProviderUnavailable("No providers configured",diagnostics=(ProviderDiagnostic("missing_key_configuration","configuration"),))
        failures = []
        deadline = self.clock() + self.settings.chat_total_timeout_seconds
        for name, provider in self.providers:
            if self.clock() < self._circuits.get(name, 0) or name in self._probing:
                failures.append((name, ProviderDiagnostic("circuit_open", "circuit")))
                logger.info("stage=%s provider=%s skipped=circuit_open", kwargs.get("stage"), name)
                continue
            remaining = deadline - self.clock()
            if remaining <= 0:
                failures.append((name, ProviderDiagnostic("timeout", "deadline")))
                break
            half_open = name in self._circuits
            if half_open:
                self._probing.add(name)
            try:
                _kwargs = ({**kwargs, "models": models_for(name, kwargs.get("models"))}
                           if kwargs.get("models") is not None else kwargs)
                # A 503 is a provider that is momentarily busy, not a slow one: retry it once after a short
                # backoff before treating it as failed, inside the stage's own budget.
                for attempt in range(2):
                    try:
                        result, model = await asyncio.wait_for(provider.call(**_kwargs),
                            timeout=remaining if len(self.providers) == 1 else min(remaining, self.settings.chat_provider_timeout_seconds))
                    except ProviderUnavailable as error:
                        busy = any(getattr(d, "category", None) == "api_unavailable" for d in (error.diagnostics or ()))
                        if busy and attempt == 0 and (deadline - self.clock()) > 0:
                            # The refusal is still reported: the retry adds a second attempt, it does not erase
                            # what the provider said the first time.
                            failures.extend((name, d) for d in (error.diagnostics or ()))
                            await asyncio.sleep(min(BUSY_RETRY_BACKOFF_SECONDS,
                                                    max(0.0, deadline - self.clock())))
                            continue
                        raise
                    self._circuits.pop(name, None)
                    # Permanent attribution: one line per stage says which provider and model answered, so the
                    # question "which model said this" is answerable from the service log alone.
                    logger.info("stage=%s provider=%s model=%s ok=true attempts=%d",
                                kwargs.get("stage"), name, model, attempt + 1)
                    return ProviderResult(result,model,name,tuple(replace(d,provider=p) for p,d in failures))
            except asyncio.TimeoutError:
                failures.append((name, ProviderDiagnostic("timeout", "deadline")))
            except ProviderUnavailable as error:
                failures.extend((name, d) for d in error.diagnostics or (ProviderDiagnostic("provider_unavailable", "sdk"),))
            except Exception as error:
                failures.append((name, classify_failure(error,"parse") if isinstance(error,ValueError)
                                 else ProviderDiagnostic("provider_error", "sdk")))
            finally:
                if half_open:
                    self._probing.discard(name)
            _last = failures[-1][1] if failures else ProviderDiagnostic("provider_error", "sdk")
            logger.warning("stage=%s provider=%s failure=%s", kwargs.get("stage"), name,
                           getattr(_last, "category", "unknown"))
            if _poisons_circuit(_last) and self._counts_toward_circuit(name, _last):
                self._circuits[name] = self.clock() + self.settings.chat_circuit_seconds
        logger.warning("stage=%s provider=none failure=%s", kwargs.get("stage"),
                       ",".join(f"{name}:{diagnostic.category}" for name, diagnostic in failures) or "no_providers")
        raise ProviderUnavailable("Configured providers unavailable", diagnostics=tuple(replace(d,provider=p) for p,d in failures)) from None
