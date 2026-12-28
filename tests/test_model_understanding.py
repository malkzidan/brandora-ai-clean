"""The model reads the message; the code decides every fact.

These tests pin the three things that keep the model-first layer safe: an unattested number in the model's
sentence is thrown away, a failed call leaves the deterministic engine answering, and the reading becomes the
same Inquiry the deterministic interpreter produces.
"""
import asyncio

import pytest

from app.chat.model_turn import TurnReading, read_turn
from app.chat.natural import model_sentence
from app.chat.understanding import ConversationInterpreter, Selection
from app.config import Settings


class FakeClient:
    """Stands in for the provider: returns one TurnReading, or raises."""
    def __init__(self, reading=None, error=None):
        self.reading, self.error, self.calls = reading, error, 0

    async def call(self, **kwargs):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.reading, "fake-model"


class Plan:
    """The bits of an EvidencePlan the sentence check reads."""
    def __init__(self, model_reply=None, customer_message="", prices=(), quantities=(), requested=None):
        self.model_reply = model_reply
        self.customer_message = customer_message
        self.variants = tuple(type("V", (), {"effective_price": price, "recorded_quantity": quantity})()
                              for price, quantity in zip(prices, quantities))
        self.requested_quantity = requested


def test_reading_is_parsed_from_strict_json():
    reading = read_turn.__wrapped__ if hasattr(read_turn, "__wrapped__") else None
    parsed = TurnReading.model_validate({"intent": "price_question", "product_ref": "شنطة شبك", "reply": "ثانية واحدة"})
    assert parsed.intent == "price_question" and parsed.product_ref == "شنطة شبك"
    with pytest.raises(Exception):
        TurnReading.model_validate({"intent": "price_question", "reply": "x", "invented": 1})


def test_a_model_sentence_with_an_unattested_number_is_thrown_away():
    plan = Plan(model_reply="شنطة شبك بـ275 جنيه", prices=[240], quantities=[5])
    assert model_sentence(plan) is None
    plan = Plan(model_reply="شنطة شبك بـ240 جنيه", prices=[240], quantities=[5])
    assert model_sentence(plan) == "شنطة شبك بـ240 جنيه"


def test_a_number_she_typed_is_attested():
    plan = Plan(model_reply="تمام، 2 قطعة", customer_message="عايزة 2", prices=[240], quantities=[5])
    assert model_sentence(plan) == "تمام، 2 قطعة"


def test_read_turn_returns_none_when_the_call_fails():
    settings = Settings(ai_provider="rules")
    assert asyncio.run(read_turn(None, settings, text="x", script="arabic")) is None
    failing = FakeClient(error=RuntimeError("provider down"))
    assert asyncio.run(read_turn(failing, settings, text="x", script="arabic")) is None


def test_a_reading_becomes_the_same_inquiry_the_rules_produce():
    interpreter = ConversationInterpreter(settings=Settings(ai_provider="rules"))
    reading = TurnReading.model_validate({"intent": "price_question", "product_ref": "شنطة شبك",
                                          "option_ref": {"key": "اللون", "value": "بيج"},
                                          "quantity": 2, "reply": "أكيد"})
    understood = interpreter._from_reading("بكام الشنطة البيج؟", Selection(), reading, 0.0)
    assert understood.source == "model"
    assert understood.inquiry.text == "شنطة شبك"
    assert dict(understood.inquiry.option_values) == {"اللون": "بيج"}
    assert understood.meaning.act == "price" and understood.meaning.quantity == 2
    assert understood.model_reply == "أكيد"


def test_a_reading_that_is_not_json_never_reaches_the_customer():
    settings = Settings(ai_provider="rules")
    class BadClient:
        async def call(self, **kwargs):
            return None, "x"
    assert asyncio.run(read_turn(BadClient(), settings, text="x", script="arabic")) is None
