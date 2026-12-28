"""Every accepted confirmation phrase registers the order, not just the intent.

A phrase list is not a confirmation path: the draft decides. Each phrase here goes through the same
OrderManager.confirm payload, so a new dialect word cannot stop at the intent while another one works.
"""
import pytest

from tests.handmade_store import HandmadeHarness

PHRASES = ["تمام", "تمام كده", "كده تمام", "تمام كدا", "تمام يا فندم", "ماشي كده", "ايوه اكد", "اكد الطلب", "اوكي"]


def _ready_order():
    h = HandmadeHarness()
    for text in ["عايزة اطلب شنطة كروشية عباد الشمس", "بيج", "2", "ملك", "01000000000", "شارع الهرم الجيزة"]:
        h.ask(text)
    return h


@pytest.mark.parametrize("phrase", PHRASES)
def test_each_confirmation_phrase_registers_the_order(phrase):
    h = _ready_order()
    result = h.ask(phrase)
    # The checkout tool call is the confirmation; the reply must not carry a second one (the Backend would
    # replay it and overwrite this text with a refusal), and it must not carry the order number.
    assert result.get("confirmedOrder") is None, result["reply"]
    assert "تم تسجيل طلبك" in result["reply"]


@pytest.mark.parametrize("phrase", ["تمام كده", "تمام", "اكد الطلب", "اوكي"])
def test_an_incomplete_draft_never_calls_the_checkout_tool(phrase):
    """The rule is structural: no checkout call while a required field is missing, whatever the words."""
    h = HandmadeHarness()
    for text in ["عايزة اطلب شنطة كروشية عباد الشمس", "بيج", "2"]:
        h.ask(text)
    h.ask(phrase)
    assert [call for call in h.calls if call["tool"] == "confirm_customer_order"] == []
    assert "اسمك" in h.ask(phrase)["reply"] or "فاضل" in h.ask(phrase)["reply"]


def test_a_product_question_is_never_recorded_as_a_customer_detail():
    """The interpreter decides what a message is: a product phrase is never her name."""
    h = HandmadeHarness()
    for text in ["عايزة اطلب شنطة كروشية عباد الشمس", "بيج"]:
        h.ask(text)
    result = h.ask("مكرمية بوهو")
    assert "تمام يا مكرمية" not in result["reply"]
    draft = result.get("orderDraft") or {}
    assert not draft.get("customerName")


def test_the_details_she_gave_are_the_details_the_draft_holds():
    """The reply and the draft come from one value: what it acknowledges is what is stored."""
    h = HandmadeHarness()
    h.ask("عايزة اطلب شنطة كروشية عباد الشمس")
    h.ask("بيج")
    h.ask("2")
    named = h.ask("ملك أحمد")
    assert "تمام يا ملك" in named["reply"]
    assert (named.get("orderDraft") or {}).get("customerName") == "ملك أحمد"
    phoned = h.ask("01000000000")
    assert (phoned.get("orderDraft") or {}).get("customerPhone")
    addressed = h.ask("شارع الهرم الجيزة")
    assert (addressed.get("orderDraft") or {}).get("shippingAddress")
    assert "الاسم" not in h.ask("تمام كده")["reply"]  # nothing is asked twice once it is stored
