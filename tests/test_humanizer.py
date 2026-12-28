"""The guarded humanizer: a rewrite may change the tone, never a fact.

These tests are the fallback contract she asked for: whatever the model does
(answers badly, invents a price, times out, disappears), the customer still
gets the verified draft.
"""
import asyncio

import pytest

from app.chat.humanize import HumanReply, Humanizer, Rewrite, guard
from app.chat.natural import NaturalResponder
from app.config import Settings
from app.providers.base import ProviderUnavailable
from app.providers.structured import StructuredOutputError
from tests.handmade_store import HandmadeHarness

DRAFT = "شنطة كروشيه شبك صيفي بـ275 جنيه (متاح). تحب تأكد الطلب؟"


class FakeClient:
    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.calls = reply, error, 0

    async def call(self, **kwargs):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return HumanReply(reply=self.reply), "fake-model"


def settings(**patch):
    patch.setdefault("humanizer_enabled", True)
    return Settings(ai_provider="rules", **patch)


def run(coro):
    return asyncio.run(coro)


def humanize(draft, reply=None, error=None, **patch):
    client = FakeClient(reply=reply, error=error)
    return run(Humanizer(client, settings(**patch)).apply(draft, customer_message="عايزة الشنطة")), client


def test_guard_accepts_a_faithful_rewrite():
    candidate = "شنطة كروشيه شبك صيفي موجودة بـ275 جنيه ومتاحة. تحب تأكد الطلب؟"
    assert guard(DRAFT, candidate) is None


@pytest.mark.parametrize("candidate,reason", [
    ("شنطة كروشيه شبك صيفي بـ250 جنيه (متاح). تحب تأكد الطلب؟", "invented_number"),   # price changed
    ("شنطة كروشيه بـ275 جنيه ومتاحة. تحب تأكد الطلب؟ 🌸", "emoji"),
    ("**شنطة كروشيه** بـ275 جنيه (متاح). تحب تأكد الطلب؟", "formatting"),
    ("شنطة كروشيه بـ275 جنيه (متاح).", "dropped_required_question"),
    ("شنطة كروشيه بـ275 جنيه (متاح)، هتابع معاك. تحب تأكد الطلب؟", "promise_or_confirmation"),
    ("Cotton bag for 275 EGP. Would you like to confirm the order?", "wrong_language"),
    ("", "empty"),
])
def test_guard_rejects_anything_that_changes_the_facts(candidate, reason):
    assert guard(DRAFT, candidate) == reason


def test_english_customer_never_gets_an_arabic_reply():
    draft = "Yes, the cotton bag is 275 EGP. Would you like to confirm the order?"
    assert guard(draft, "أهلاً بيك، الشنطة بـ275 جنيه. Would you like to confirm the order?", "en") == "wrong_language"
    assert guard(draft, "Yes, the cotton bag is 275 EGP. Would you like to confirm the order?", "en") is None


def test_guard_allows_extra_arabic_warmth_without_new_numbers():
    candidate = "أهلاً بيك يا فندم، شنطة كروشيه شبك صيفي بـ275 جنيه ومتاحة دلوقتي. تحب تأكد الطلب؟"
    assert guard(DRAFT, candidate) is None


def test_rewrite_is_used_when_it_passes_the_guard():
    good = "شنطة كروشيه شبك صيفي موجودة بـ275 جنيه. تحب تأكد الطلب؟"
    result, client = humanize(DRAFT, reply=good)
    assert (result.reply, result.source) == (good, "model")
    assert client.calls == 1


def test_invented_price_keeps_the_verified_draft():
    result, _ = humanize(DRAFT, reply="شنطة كروشيه بـ200 جنيه. تحب تأكد الطلب؟")
    assert result.reply == DRAFT and result.source == "deterministic"
    assert result.reason == "guard:invented_number"


def test_provider_outage_keeps_the_verified_draft():
    result, _ = humanize(DRAFT, error=ProviderUnavailable("groq down"))
    assert result.reply == DRAFT and result.source == "deterministic"
    assert result.reason.startswith("provider_unavailable")


def test_timeout_keeps_the_verified_draft():
    async def slow(**kwargs):
        await asyncio.sleep(5)

    class SlowClient:
        async def call(self, **kwargs):
            return await slow(**kwargs)

    result = run(Humanizer(SlowClient(), settings(humanizer_timeout_seconds=0.01)).apply(
        DRAFT, customer_message="عايزة الشنطة"))
    assert result.reply == DRAFT and result.reason == "timeout"


def test_unparseable_model_output_keeps_the_verified_draft():
    result, _ = humanize(DRAFT, error=StructuredOutputError("bad json"))
    assert result.reply == DRAFT and result.reason == "unparseable"


def test_disabled_humanizer_never_calls_the_model():
    result, client = humanize(DRAFT, reply="أي كلام", humanizer_enabled=False)
    assert (result.reply, result.reason, client.calls) == (DRAFT, "disabled", 0)


def test_end_to_end_reply_is_humanized_and_still_grounded():
    """The full signed /v2/ai/respond path with a model that only rewrites wording."""
    import httpx
    from app.http import create_app

    harness = HandmadeHarness(humanizer_enabled=True)
    client = FakeClient(reply="أهلاً بيك يا فندم، تحب أساعدك في حاجة من المتجر؟")
    harness.app = create_app(harness.settings, products_transport=httpx.MockTransport(harness._backend),
                             products_model_client=client)
    result = harness.ask("عايزة حاجة مش موجودة خالص")
    assert client.calls >= 1, "the humanizer stage was never reached"
    assert result["reply"].strip(), result


def test_end_to_end_keeps_the_draft_when_the_model_dies():
    import httpx
    from app.http import create_app

    harness = HandmadeHarness(humanizer_enabled=True)
    harness.app = create_app(harness.settings, products_transport=httpx.MockTransport(harness._backend),
                             products_model_client=FakeClient(error=ProviderUnavailable("groq 503")))
    result = harness.ask("عندكم شنطة كروشيه صيفي؟")
    assert result["reply"].strip(), result
    assert "275" in result["reply"] or "شنطة" in result["reply"], result


def test_option_key_parens_are_internal_syntax():
    """A parenthesised option key is the same leak as [key="value"]: it must never reach a customer."""
    from app.pipeline.evidence_planner import human_option_label, humanise_option_parens, looks_internal

    assert looks_internal("طقم شموع هدايا معطرة (الرائحة: قرفة): 280.00 جنيه، والمتاح 0.")
    assert looks_internal("(size: M) 200.00 EGP")
    assert humanise_option_parens("طقم شموع هدايا معطرة (الرائحة: قرفة): 280.00 جنيه") == \
        "طقم شموع هدايا معطرة برائحة قرفة: 280.00 جنيه"
    assert humanise_option_parens("إسورة ستانلس ستيل (المقاس: 16, اللون: أسود): 240.00 جنيه") == \
        "إسورة ستانلس ستيل بمقاس 16، بلون أسود: 240.00 جنيه"
    assert human_option_label("المقاس: 16", True) == "بمقاس 16"
    assert human_option_label("size: M", False) == "size M"
    # A sentence with no option field is left exactly as it is.
    assert humanise_option_parens("مقاس 16 بـ240 جنيه (متاح).") == "مقاس 16 بـ240 جنيه (متاح)."
    assert not looks_internal("مقاس 16 بـ240 جنيه (متاح).")


def test_bare_price_question_is_about_the_product_in_view():
    """'bekam?' / 'كام' after a size answer price that product; they are never a fresh catalogue search."""
    from app.chat.understanding import _bare_price_question

    for said in ("bekam?", "bekam", "bkam", "بكام", "بكام دي", "السعر", "كام", "كم", "el se3r", "how much"):
        assert _bare_price_question(said), said
    for said in ("عايزة إسورة ستانلس ستيل", "عندكم مقاسات تانية؟", "تحب أنهي مقاس؟"):
        assert not _bare_price_question(said), said


def test_review_block_is_written_in_the_customers_words():
    """The order review is the order's own text: جنيه and "بمقاس 16", never EGP and "(16)"."""
    from uuid import UUID

    from app.conversation_api import _review_reply, humanise_variant_parens
    from app.schemas.order_draft import OrderDraft, OrderDraftItem

    draft = OrderDraft(
        items=(
            OrderDraftItem(productId=UUID(int=1), variantId=UUID(int=2),
                           productName="إسورة ستانلس ستيل مطلية ذهب", variantLabel="المقاس: 16",
                           unitPrice="240.00", quantity=1),
            OrderDraftItem(productId=UUID(int=3), variantId=UUID(int=4),
                           productName="مفرش سرير كروشيه قطن", variantLabel="المقاس: 160×200",
                           unitPrice="1050.00", quantity=1),
        ),
        customerName="ملك", customerPhone="201015193700",
        shippingAddress="بنها القليوبية شارع المحطة", revision=8)

    review = _review_reply(draft, True)
    assert "إسورة ستانلس ستيل مطلية ذهب بمقاس 16 × 1 = 240.00 جنيه" in review
    assert "مفرش سرير كروشيه قطن بمقاس 160×200 × 1 = 1050.00 جنيه" in review
    assert "الإجمالي: 1290.00 جنيه" in review
    assert "EGP" not in review
    assert "(16)" not in review and "(160×200)" not in review

    # A model-written block that brackets the variant is read against the draft, not guessed from the number.
    live = ("إسورة ستانلس ستيل مطلية ذهب (16) × 1 — 240.00 EGP\n"
            "الإجمالي: 1290.00 EGP")
    assert "بمقاس 16" in humanise_variant_parens(live, draft)
    assert "(16)" not in humanise_variant_parens(live, draft)
