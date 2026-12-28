"""A model reading the catalogue cannot place never becomes the answer.

The model decides meaning; when what it read cannot be verified against the catalogue, the deterministic engine
answers the same message - the fuzzy matcher, the product-in-view rule, the option renderer - and only if that
finds nothing does a fallback line go out.
"""
import pytest

from tests.handmade_store import HandmadeHarness

GENERIC_LINES = ("مش قادر أتحقق", "couldn't verify", "I couldn't verify", "مش لاقي حاجة")


def _harness():
    return HandmadeHarness(model_understanding_enabled=True)


def _reading(**patch):
    base = {"intent": "product_question", "reply": "تمام"}
    base.update(patch)
    return base


def _assert_product(reply, name):
    assert name in reply, reply
    for line in GENERIC_LINES:
        assert line not in reply, reply


def test_a_franco_question_the_model_cannot_place_is_answered_by_the_deterministic_engine():
    h = _harness()
    h.reading_replies["makrame boho"] = _reading(intent="unclear", product_ref="macrame wall hanging")
    reply = h.ask("makrame boho")["reply"]
    _assert_product(reply, "مكرمية بوهو")


def test_an_english_question_the_model_cannot_place_is_answered_by_the_deterministic_engine():
    h = _harness()
    h.reading_replies["sunflower bag"] = _reading(intent="unclear", product_ref="linen duvet cover")
    reply = h.ask("sunflower bag")["reply"]
    _assert_product(reply, "شنطة كروشية عباد الشمس")


def test_the_sunflower_bag_turns_the_model_could_not_place_still_reach_the_bag():
    h = _harness()
    h.reading_replies["شنطة عباد الشمس"] = _reading(product_ref="حقيبة قماش")
    h.reading_replies["بكام؟"] = _reading(intent="unclear", product_ref="سعر الحقيبة")
    h.ask("شنطة عباد الشمس")
    reply = h.ask("بكام؟")["reply"]
    _assert_product(reply, "شنطة كروشية عباد الشمس")
    assert "350" in reply, reply


def test_the_model_is_asked_only_where_the_rules_cannot_decide():
    """A turn the rules already answer must not spend a model call: at real traffic that is the rate limit."""
    from app.chat.model_turn import COUNTERS
    COUNTERS.reset()
    h = _harness()
    h.ask("عايزة شنطة كروشية عباد الشمس")
    h.ask("بكام؟")
    h.ask("فيه لون تاني؟")
    assert COUNTERS.readings + COUNTERS.fallbacks <= 1, COUNTERS.snapshot()
