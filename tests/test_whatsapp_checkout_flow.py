"""Regression for the WhatsApp ordering e2e: ordinals, pronouns, AI-led checkout, no false handoff."""
import asyncio

import pytest

from app.chat.understanding import ordinal_index
from tests.checkout_harness import Conversation

FLOW = ["السلام عليكم", "عايزة أشوف المنتجات اللي عندكم", "عايزة أول منتج ظهر ده", "هاخد 2 منها"]


def run(coro):
    return asyncio.run(coro)


async def drive(conv, messages):
    return [await conv.say(text) for text in messages]


@pytest.mark.parametrize("text,expected", [
    ("عايزة أول منتج ظهر ده", 0), ("التاني", 1), ("المنتج رقم 3", 2), ("هاخد التالتة", 2),
    ("the last one", -1), ("اول مرة اطلب", None), ("عايز حاجه تانيه كمان", None), ("رقمي 01015193700", None),
])
def test_ordinal_index(text, expected):
    assert ordinal_index(text) == expected


@pytest.mark.parametrize("with_llm", [False, True])
def test_ordinal_and_pronoun_resolve_to_listed_product(with_llm):
    conv = Conversation(with_llm=with_llm)
    replies = run(drive(conv, FLOW))
    assert "مش لاقي" not in replies[2].reply and "مكرمية بوهو قطن بعقد زخرفية" in replies[2].reply
    assert "تقصد أنهي" not in replies[3].reply
    draft = replies[3].orderDraft
    assert draft and [(i.productName, i.quantity) for i in draft.items] == [("مكرمية بوهو قطن بعقد زخرفية", 2)]
    assert all(r.requiresReview is False for r in replies)


def test_second_item_by_ordinal():
    conv = Conversation(with_llm=False)
    replies = run(drive(conv, ["عايزة أشوف المنتجات اللي عندكم", "التاني ده بكام؟"]))
    assert "معلقة مكرمية" in replies[1].reply


def test_full_checkout_is_ai_led_and_never_hands_off():
    conv = Conversation(with_llm=True)  # the fake model misreads a bare number as HUMAN_HANDOFF
    replies = run(drive(conv, FLOW + ["ملك أحمد", "01015193700", "بنها القليوبية شارع المحطة",
                                       "لا خلي الكمية واحدة بس"]))
    assert "اسمك" in replies[3].reply
    assert "رقم موبايلك" in replies[4].reply and replies[4].orderDraft.customerName == "ملك أحمد"
    # After the phone the customer is offered delivery or pickup before any street address: the store's settings
    # let her collect, and asking for a full address presumes a delivery she has not chosen.
    assert "الفرع" in replies[5].reply and replies[5].orderDraft.customerPhone == "201015193700"
    assert replies[6].orderDraft.stage.value == "CONFIRMING"
    assert replies[7].orderDraft.items[0].quantity == 1
    assert all(r.requiresReview is False for r in replies)
    assert all(calls <= 6 for _, _, calls in conv.log)          # request budget stays far below the cap
    assert not conv.backend.rejected                            # Backend accepted every revision


def test_unpatched_backend_asks_for_exact_confirmation_then_orders(monkeypatch):
    monkeypatch.setenv("BACKEND_LOOSE_CONFIRMATION", "false")
    conv = Conversation(with_llm=False)
    run(drive(conv, FLOW + ["ملك أحمد", "01015193700", "بنها القليوبية شارع المحطة"]))
    loose = run(conv.say("أيوه أكد الأوردر"))
    assert "أكد" in loose.reply and not conv.backend.confirmed
    done = run(conv.say("أكد"))
    # The tool call is the confirmation now: the reply must not repeat it, or the Backend replays it.
    assert done.confirmedOrder is None and len(conv.backend.confirmed) == 1
    assert "تم تسجيل طلبك" in done.reply


@pytest.mark.parametrize("phrase", ["أيوه أكد الأوردر", "أكد الطلب", "تمام", "موافق", "أيوه", "أوكي"])
def test_flexible_confirmation_with_patched_backend(phrase):
    conv = Conversation(with_llm=False, loose_confirmation=True)
    run(drive(conv, FLOW + ["ملك أحمد", "01015193700", "بنها القليوبية شارع المحطة"]))
    done = run(conv.say(phrase))
    # The tool call is the confirmation now: the reply must not repeat it, or the Backend replays it.
    assert done.confirmedOrder is None and len(conv.backend.confirmed) == 1
    assert "تم تسجيل طلبك" in done.reply


def test_invalid_phone_and_short_address_keep_the_question_open():
    conv = Conversation(with_llm=False)
    replies = run(drive(conv, FLOW + ["ملك أحمد", "0101519", "01015193700", "شارع", ]))
    assert replies[5].orderDraft is None and "مش واضح" in replies[5].reply
    assert replies[6].orderDraft.customerPhone == "201015193700"
    assert replies[7].orderDraft is None and "العنوان" in replies[7].reply


def test_bare_number_without_checkout_is_never_a_handoff():
    conv = Conversation(with_llm=True)
    reply = run(conv.say("01015193700"))
    assert reply.requiresReview is False


def test_name_with_ana_prefix_in_mixed_message():
    conv = Conversation(with_llm=False)
    run(drive(conv, FLOW))
    reply = run(conv.say("أنا ملك أحمد وعنواني بنها القليوبية شارع المحطة"))
    assert reply.orderDraft.customerName == "ملك أحمد"
    assert reply.orderDraft.shippingAddress == "بنها القليوبية شارع المحطة"
    assert "رقم موبايلك" in reply.reply


def test_ana_prefix_does_not_make_a_request_a_name():
    conv = Conversation(with_llm=False)
    run(drive(conv, FLOW))
    reply = run(conv.say("انا عايز اغير الكمية"))
    assert reply.orderDraft is None or reply.orderDraft.customerName is None


def test_rejected_confirmation_wording_keeps_confirming_stage():
    # Backend still on the exact allowlist while the AI accepts flexible wording
    conv = Conversation(with_llm=False, loose_confirmation=False)
    run(drive(conv, FLOW + ["ملك أحمد", "01015193700", "بنها القليوبية شارع المحطة"]))
    reply = run(conv.say("أيوه أكد الأوردر"))
    assert reply.orderDraft.stage.value == "CONFIRMING" and not reply.orderDraft.missing_fields()
    assert "أكد" in reply.reply
    done = run(conv.say("أكد"))
    assert done.confirmedOrder is None and len(conv.backend.confirmed) == 1
    assert "تم تسجيل طلبك" in done.reply


def test_confirmation_on_an_incomplete_draft_never_reaches_the_backend():
    """The negative path: no name, phone or address, then a confirmation phrase.

    Asserted at the client every path must pass through, not on one branch: the Backend is never
    asked to create an order, and the customer is asked for the field still missing.
    """
    conv = Conversation(with_llm=False)
    replies = run(drive(conv, ["عايزة أشوف المنتجات اللي عندكم", "عايزة أول منتج ظهر ده",
                               "هاخد 2 منها", "أكد"]))
    assert "confirm_customer_order" not in conv.backend.tool_calls
    assert conv.backend.confirmed == []
    assert conv.backend.order_draft is None or not conv.backend.order_draft.get("customerName")
    assert "اسمك" in replies[-1].reply
    # The payload matters as much as the call log: nothing in it may read as a confirmation.
    wire = replies[-1].model_dump(mode="json")
    assert wire.get("confirmedOrder") is None
    assert (wire.get("orderDraft") or {}).get("stage") != "CONFIRMED"


def test_the_client_itself_refuses_an_incomplete_checkout_before_posting():
    """The choke point: a caller that skips every earlier guard still cannot post an incomplete order."""
    import httpx
    from app.clients.backend_client import BackendClient, CONVERSATION_TOOLS
    from app.chat.synthetic import identifier
    from tests.checkout_harness import FakeBackend, TOKEN

    backend = FakeBackend()
    client = BackendClient("http://127.0.0.1:3000", "harness-service-token-" + "y" * 16,
                           allowed_tools=CONVERSATION_TOOLS,
                           transport=httpx.MockTransport(backend.handle))
    payload = dict(draftRevision=1, confirmationSnapshot="a" * 64,
                   items=[dict(productId=identifier(4, 10), variantId=identifier(5, 101), quantity=1)],
                   customerName="   ", customerPhone="201000000001",
                   shippingAddress="12 Synthetic Street Cairo", notes=None)
    with pytest.raises(ValueError):
        run(client.confirm_customer_order(payload, context_token=TOKEN))
    assert backend.tool_calls == []


def test_option_swap_matches_a_size_said_as_a_number():
    """The line's own option, said as a number, swaps that line - same product, same count."""
    from decimal import Decimal
    from types import SimpleNamespace
    from uuid import UUID

    from app.conversation_api import _option_swap
    from app.schemas.order_draft import OrderDraft, OrderDraftItem

    product_id, small, large = (UUID("00000000-0000-4000-8000-00000000000%d" % n) for n in (1, 2, 3))
    variants = [SimpleNamespace(id=small, optionValues={"المقاس": "120×180"}, effectivePrice=Decimal("850.00")),
                SimpleNamespace(id=large, optionValues={"المقاس": "160×200"}, effectivePrice=Decimal("1050.00"))]
    product = SimpleNamespace(id=product_id, options={"المقاس": ["120×180", "160×200"]}, variants=variants)
    draft = OrderDraft(items=(OrderDraftItem(productId=product_id, variantId=large, productName="مفرش",
                                             variantLabel="المقاس: 160×200", unitPrice=Decimal("1050.00"),
                                             quantity=2),))
    items, new_item = _option_swap(draft, SimpleNamespace(products={str(product_id): product}),
                                   "لا استنى 120 احسن")
    assert str(new_item.variantId) == str(small)
    assert new_item.quantity == 2 and new_item.unitPrice == Decimal("850.00")
    assert [str(item.variantId) for item in items] == [str(small)]
    # The same size again is not a swap, and neither is a different product's size.
    assert _option_swap(draft, SimpleNamespace(products={str(product_id): product}), "مقاس 160×200") is None


def test_a_refused_checkout_never_hands_a_confirmation_to_persistence(monkeypatch):
    """A client refusal is not an unknown result: the response carries no confirmation of any kind."""
    import app.clients.backend_client as backend_client

    def refuse(payload):
        raise ValueError("Incomplete checkout payload: customerName")

    monkeypatch.setattr(backend_client, "_checked_checkout", refuse)
    conv = Conversation(with_llm=False)
    replies = run(drive(conv, ["عايزة أشوف المنتجات اللي عندكم", "عايزة أول منتج ظهر ده", "هاخد 2 منها",
                               "ملك", "01015193700", "12 شارع الهرم الجيزة", "أكد"]))
    wire = replies[-1].model_dump(mode="json")
    assert wire.get("confirmedOrder") is None
    assert (wire.get("orderDraft") or {}).get("stage") != "CONFIRMED"
    assert conv.backend.confirmed == []
    assert "confirm_customer_order" not in conv.backend.tool_calls


def test_no_draft_leaves_the_ai_at_a_revision_the_backend_already_holds():
    """The live failure: a draft re-sent at the same revision is rejected as stale, and the customer sees a
    failure instead of the question. Every draft that leaves the AI advances the stored revision."""
    conv = Conversation(with_llm=False)
    replies = run(drive(conv, ["عايزة شنطة كروشية عباد الشمس", "Yellow", "2", "أكد"]))
    assert conv.backend.rejected == []
    assert replies[-1].reply and "اسمك" in replies[-1].reply
    assert replies[-1].orderDraft.revision == 2
    assert conv.backend.order_draft["revision"] == 2
    assert "confirm_customer_order" not in conv.backend.tool_calls


def test_a_turn_that_starts_with_no_draft_sends_revision_one():
    """The live shape (captured PF-3): no draft is served, so the AI cannot read the revision the Backend
    holds. A draft created from nothing must carry revision 1, or canonical() refuses it as stale and its
    failure text replaces the answer."""
    from app.conversation_api import _first_revision
    from app.schemas.order_draft import OrderDraft

    draft = OrderDraft.model_validate({"revision": 3, "stage": "COLLECTING", "items": [],
                                       "customerName": "منة", "customerPhone": "201122334455"})
    assert _first_revision(draft, 0).revision == 1     # nothing held: the first draft the Backend can take
    assert _first_revision(draft, 1).revision == 2     # a held revision of 1 takes exactly 2, whatever the AI had
    assert _first_revision(draft, 4).revision == 5     # the Backend's own number is the one that counts
    assert _first_revision(None, 0) is None            # no draft on the turn, nothing to number


def test_no_draft_line_ever_carries_a_count_the_customer_did_not_state():
    """The invariant behind the live regression: a line exists only once she says how many.

    A detail given before the count is kept, but the line waits with no number, no summary is printed and no
    order is registered - so every quantity on the wire is one she actually wrote.
    """
    import re

    conv = Conversation(with_llm=False)
    said, counts = [], []
    for text in ["عايزة طقم شموع صويا", "لافندر", "اسمي منة ورقمي 01122334455", "تمام",
                 "شارع الهرم الجيزة", "2", "تمام"]:
        said.append(text)
        stated = {int(number) for number in re.findall(r"\d+", " ".join(said)) if len(number) <= 2}
        reply = run(conv.say(text))
        for item in (reply.orderDraft.items if reply.orderDraft else ()):
            assert item.quantity in stated, f"{item.quantity} was never said"
        if not any(len(number) <= 2 for number in re.findall(r"\d+", " ".join(said))):
            assert not (reply.orderDraft.items if reply.orderDraft else ())
            assert conv.backend.confirmed == []
        assert "قطعة واحدة" not in (reply.reply or "")
        counts.append(len(reply.orderDraft.items) if reply.orderDraft else 0)
    assert conv.backend.confirmed and conv.backend.confirmed[0] != {"via": "invented"}


def test_a_confirm_turn_attempts_checkout_exactly_once_and_reports_the_success():
    """A created order must never be followed by a second attempt whose refusal becomes the reply."""
    conv = Conversation(with_llm=False)
    replies = run(drive(conv, ["عايزة أشوف المنتجات اللي عندكم", "عايزة أول منتج ظهر ده", "هاخد 2 منها",
                               "ملك", "01015193700", "12 شارع الهرم الجيزة", "أكد"]))
    assert conv.backend.tool_calls.count("confirm_customer_order") == 1
    assert len(conv.backend.confirmed) == 1
    assert "تم تسجيل طلبك" in replies[-1].reply
    assert "لم يتم" not in replies[-1].reply and "راجع المنتجات" not in replies[-1].reply


def test_no_customer_reply_carries_an_order_reference():
    """The order lives in the shop's app; a raw id must never reach the customer."""
    import re
    conv = Conversation(with_llm=False)
    replies = run(drive(conv, ["عايزة أشوف المنتجات اللي عندكم", "عايزة أول منتج ظهر ده", "هاخد 2 منها",
                               "ملك", "01015193700", "12 شارع الهرم الجيزة", "أكد"]))
    assert conv.backend.rejected == []
    assert "تم تسجيل طلبك" in replies[-1].reply
    pattern = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
    for reply in replies:
        assert not pattern.search(reply.reply or ""), reply.reply


@pytest.mark.parametrize("given,missing", [
    ((), ("اسمك", "موبايلك", "العنوان")),
    (("ملك",), ("موبايلك", "العنوان")),
    (("01015193700",), ("اسمك", "العنوان")),
    (("12 شارع الهرم الجيزة",), ("اسمك", "موبايلك")),
    (("ملك", "01015193700"), ("الفرع", "توصيل")),
    (("ملك", "12 شارع الهرم الجيزة"), ("موبايلك",)),
    (("01015193700", "12 شارع الهرم الجيزة"), ("اسمك",)),
])
def test_every_missing_detail_is_asked_for_and_blocks_the_order(given, missing):
    """The gate, field by field and pair by pair: the order is not created until all three are known."""
    conv = Conversation(with_llm=False)
    replies = run(drive(conv, ["عايزة أشوف المنتجات اللي عندكم", "عايزة أول منتج ظهر ده", "هاخد 2 منها",
                               *given, "أكد"]))
    assert "confirm_customer_order" not in conv.backend.tool_calls
    assert conv.backend.confirmed == []
    assert conv.backend.order_draft["stage"] != "CONFIRMED"
    assert any(word in replies[-1].reply for word in missing), replies[-1].reply
