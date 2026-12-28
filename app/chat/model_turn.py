"""Model-first understanding: the model decides meaning, the code decides facts.

One call per turn, strict JSON out. Nothing here answers a customer: the reading it returns is turned into the
same Inquiry/Meaning the deterministic interpreter produces, so retrieval, planning and every guard behave
exactly as before. A failure of any kind returns None, and the caller keeps the deterministic reading.
"""
import asyncio
import json
from typing import Literal

from pydantic import ConfigDict, Field, StrictInt, StrictStr

from ..providers.structured import GeminiJSONModel, parse_structured, StructuredOutputError

class Counters:
    """Per-run numbers for the model-first layer: what it discarded and what fell back."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.readings = 0
        self.discarded_numbers = 0
        self.fallbacks = 0

    def snapshot(self):
        return {"readings": self.readings, "discarded_numbers": self.discarded_numbers,
                "fallbacks": self.fallbacks}


COUNTERS = Counters()

INTENTS = ("greet", "small_talk", "product_question", "price_question", "availability_question",
           "option_question", "order_start", "order_field", "confirm", "cancel", "policy_question",
           "complaint", "unclear")


class OptionRef(GeminiJSONModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    key: StrictStr = Field(min_length=1, max_length=40)
    value: StrictStr = Field(min_length=1, max_length=60)


class TurnReading(GeminiJSONModel):
    """What the model is allowed to decide about one message. No facts, no numbers it was not given."""
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    intent: Literal[INTENTS]  # type: ignore[valid-type]
    policy_topic: Literal["delivery", "payment", "returns", "hours", "wholesale", "other"] | None = None
    product_ref: StrictStr | None = Field(default=None, max_length=200)
    option_ref: OptionRef | None = None
    quantity: StrictInt | None = Field(default=None, ge=1, le=100)
    city: StrictStr | None = Field(default=None, max_length=80)
    reply: StrictStr = Field(min_length=1, max_length=400)


SYSTEM = """You read one customer message for a small Egyptian handmade-goods shop and return JSON only.

Decide the meaning. Never invent a fact: no price, no stock number, no delivery area, no date. Those come from
the shop's data elsewhere, and a number you were not given is a wrong number.

Fields:
- intent: one of greet, small_talk, product_question, price_question, availability_question, option_question,
  order_start, order_field, confirm, cancel, policy_question, complaint, unclear.
- policy_topic: only with policy_question: delivery, payment, returns, hours, wholesale, other.
- product_ref: the product words exactly as the customer wrote them, or null. Copy her words; do not translate,
  do not complete the name, do not pick a product she did not name.
- option_ref: {key, value} only when she names a colour, a size or another option, exactly as written.
- quantity: an integer only when she states a count ("اتنين" = 2, "قطعتين" = 2, "2" = 2).
- city: a place she names for delivery, or null.
- reply: one short, warm sentence in HER script (Egyptian Arabic, franco, or English) that answers what she
  actually said. No digits unless the customer's own message contained them. If she asked for a price and you
  were not given one, do not guess a number - ask or say the price is being checked.
"""


def _payload(text, script, recent, in_view, draft, store, rules_hint):
    return json.dumps({
        "message": text[:800],
        "script": script,
        "recent": [{"role": role, "text": body[:300]} for role, body in recent[-4:]],
        "in_view": in_view,
        "draft": draft,
        "store": store,
        "rules_hint": rules_hint,
    }, ensure_ascii=False)


async def read_turn(client, settings, *, text, script, recent=(), in_view=None, draft=None, store=None,
                    rules_hint=None):
    """The model's reading of one message, or None when the call failed or returned something unusable."""
    if client is None:
        return None
    try:
        result = await asyncio.wait_for(
            client.call(stage="turn-understanding", models=settings.router_models, system=SYSTEM,
                        user=_payload(text, script, tuple(recent), in_view, draft, store, rules_hint),
                        schema=TurnReading, parse=lambda raw: parse_structured(TurnReading, raw),
                        temperature=0.0, mime="application/json"),
            timeout=getattr(settings, "chat_total_timeout_seconds", 25.0))
        reading, model = result
        from .model_status import record as _record
        _record("turn-understanding", model, ok=isinstance(reading, TurnReading))
        return reading if isinstance(reading, TurnReading) else None
    except (asyncio.TimeoutError, StructuredOutputError, ValueError, TypeError, AttributeError, KeyError):
        return None
    except Exception:
        # A provider failure of any other shape is still just "no reading": the deterministic engine answers.
        return None
