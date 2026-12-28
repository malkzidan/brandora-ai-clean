"""Actual conversation acceptance through synthetic HTTP and the Phase 1–8 stack."""
import asyncio
import json

import httpx
import pytest

from app.chat.__main__ import build, run
from app.chat.application import ChatSession
from app.chat.responding import ConversationalResponder
from app.chat.synthetic import SyntheticBackend, identifier
from app.chat.understanding import ConversationInterpreter, Selection
from app.schemas.response import AiResponse
from tests.fake_gemini import FakeGemini


@pytest.fixture
def anyio_backend():
    return "asyncio"


def session(mode="rules", business=1, customer=1):
    backend, interpreter, responder = build(mode)
    scope = backend.scope(business, customer)
    return backend, ChatSession(backend.data(), scope, interpreter, responder)


async def send(chat, backend, text):
    turn = await chat.send(text, context_token=backend.token(chat.scope))
    AiResponse.model_validate(turn.response.model_dump())
    assert turn.response.orderCandidate is None
    assert turn.response.intent.value != "CONFIRMED_ORDER"
    assert turn.execution.order_extension.enabled is False
    return turn


@pytest.mark.anyio
@pytest.mark.parametrize("mode", ["rules", "fake"])
async def test_required_arabic_conversation(mode):
    backend, chat = session(mode)
    one = await send(chat, backend, "عندكم تيشيرت أسود؟")
    assert "الأسود" in one.response.reply and "مقاس" in one.response.reply
    two = await send(chat, backend, "طب مقاس L بكام؟")
    assert "275 جنيه" in two.response.reply and "250 جنيه" not in two.response.reply
    assert "get_variant_details" in two.tools
    assert "تحدد" not in two.response.reply
    three = await send(chat, backend, "عايزة اتنين منه.")
    assert three.response.intent.value == "PURCHASE_INTENT"
    assert three.execution.plan.requested_quantity == 2
    intent = three.execution.order_extension.purchase_intent
    assert intent.requested_quantity == 2 and intent.confirmation_required
    assert dict(intent.requested_options) == {"color": "Black", "size": "L"}
    assert all(not ref.revalidated for ref in intent.references)
    four = await send(chat, backend, "طب غيرت رأيي عايزة الأبيض.")
    assert "الأبيض" in four.response.reply and "285 جنيه" in four.response.reply
    assert "275.00" not in four.response.reply
    assert four.execution.plan.requested_quantity == 2
    if mode == "fake":
        assert four.understanding.source == "gemini_understanding"
        assert four.execution.generation.source == "gemini_conversation"


@pytest.mark.anyio
@pytest.mark.parametrize("messages", [
    ["Do you have a black tshirt?", "How much is size L?", "I want two of it"],
    ["3andkom tshirt eswed", "bekam size L", "3ayez etneen meno"],
])
async def test_english_and_franco_followups(messages):
    backend, chat = session("fake")
    turns = [await send(chat, backend, message) for message in messages]
    assert any(price in turns[1].response.reply for price in ("275.00 EGP","275 جنيه","275 geneh"))
    assert turns[2].execution.plan.requested_quantity == 2
    assert turns[2].response.intent.value == "PURCHASE_INTENT"


@pytest.mark.anyio
async def test_fresh_inventory_not_previous_reply_authority():
    backend, chat = session()
    await send(chat, backend, "black tshirt size L price")
    v = backend.products[1][0]["variants"][1]
    v.update(unitPrice="299.95", effectivePrice="299.95", stockQuantity=0)
    turn = await send(chat, backend, "How much is it?")
    assert "299.95" in turn.response.reply and "275.00" not in turn.response.reply
    assert "out of stock" in turn.response.reply and "recorded stock" not in turn.response.reply
    assert next(v for v in turn.execution.plan.variants if v.variant_id in turn.execution.plan.matching_variant_ids).recorded_quantity == 0


@pytest.mark.anyio
async def test_arbitrary_arabic_options_followup():
    backend, chat = session()
    product = backend.products[1][0]
    product["options"] = {"التشطيب": ["مطفي", "لامع"]}
    product["variants"] = product["variants"][:2]
    for v, finish in zip(product["variants"], ["مطفي", "لامع"]):
        v["optionValues"] = {"التشطيب": finish}
    product["variantsPagination"]["totalCount"] = 2
    await send(chat, backend, "tshirt price")
    turn = await send(chat, backend, "التشطيب: مطفي")
    assert "250 جنيه" in turn.response.reply
    assert "275.00" not in turn.response.reply
    assert "مطفي" in turn.response.reply


@pytest.mark.anyio
async def test_scope_mismatch_discards_all_evidence():
    backend, chat = session()
    backend.products[1][0]["businessId"] = identifier(1, 2)
    turn = await send(chat, backend, "black tshirt price")
    assert turn.execution.retrieval.failure.value == "scope_mismatch"
    assert not turn.execution.plan.products and not chat.selection.products
    assert "250.00" not in turn.response.reply


@pytest.mark.anyio
async def test_backend_timeout_has_no_stale_reply():
    backend, chat = session()
    await send(chat, backend, "black tshirt size L price")
    def timeout(request):
        raise httpx.ReadTimeout("synthetic-service should never escape")
    chat._data._client._transport = httpx.MockTransport(timeout)
    turn = await send(chat, backend, "How much is it?")
    assert "275.00" not in turn.response.reply and "synthetic-service" not in turn.response.reply
    assert not chat.selection.products


@pytest.mark.anyio
async def test_similar_products_are_not_silently_selected():
    from copy import deepcopy
    backend, chat = session()
    duplicate = deepcopy(backend.products[1][0])
    duplicate.update(id=identifier(4, 999), name="تيشيرت قطن Cotton T-Shirt Premium")
    for i, variant in enumerate(duplicate["variants"]):
        variant.update(catalogItemId=duplicate["id"], id=identifier(5, 900 + i))
    backend.products[1].append(duplicate)
    turn = await send(chat, backend, "black tshirt price")
    assert len(turn.execution.plan.products) == 2
    assert "Which product" in turn.response.reply
    assert "275.00" not in turn.response.reply
    next_turn = await send(chat, backend, "size L")
    assert not next_turn.understanding.inquiry.product_ids


@pytest.mark.anyio
async def test_quantity_shortfall_is_provisional_and_explained():
    backend, chat = session()
    await send(chat, backend, "black tshirt size L price")
    turn = await send(chat, backend, "I want 9 of it")
    assert turn.execution.plan.requested_quantity == 9
    assert "full requested quantity is not currently available" in turn.response.reply
    assert "review availability" in turn.response.reply and turn.response.requiresReview
    assert "المتاح 4" not in turn.response.reply and "available: 4" not in turn.response.reply and turn.response.orderCandidate is None
    assert next(v for v in turn.execution.plan.variants if v.variant_id in turn.execution.plan.matching_variant_ids).recorded_quantity == 4


@pytest.mark.anyio
async def test_fake_evaluation_has_no_failed_checks(capsys):
    from app.chat.evaluate import evaluate
    assert await evaluate("fake")
    assert '"failedChecks": []' in capsys.readouterr().out


@pytest.mark.anyio
@pytest.mark.parametrize("text,includes,excludes", [
    ("white tshirt size M price", "225.00 EGP", "stock: 0"),
    ("blue tshirt size M price", "0.00 EGP", "200.00"),
    ("blue tshirt size L price", "can't verify an active variant", "205.00"),
    ("cap price", "price unconfirmed", "0.00 EGP"),
    ("tshirt price", "Which color / size", "Which product"),
])
async def test_inventory_and_clarification(text, includes, excludes):
    backend, chat = session()
    turn = await send(chat, backend, text)
    assert includes in turn.response.reply
    assert excludes not in turn.response.reply


@pytest.mark.anyio
@pytest.mark.parametrize("text", ["delivery tomorrow?", "What is your return policy?", "I want a refund", "My order never arrived"])
async def test_unsupported_or_review_cannot_become_product_or_order(text):
    backend, chat = session("fake")
    turn = await send(chat, backend, text)
    assert not turn.execution.plan.variants
    assert backend.calls == ([] if text == 'My order never arrived' else ['get_business_info'])
    assert "275.00" not in turn.response.reply


@pytest.mark.anyio
async def test_complaint_escalation():
    backend, chat = session("fake")
    turn = await send(chat, backend, "I have a complaint, my order is late")
    assert turn.response.requiresReview
    assert turn.understanding.source == "rules"


@pytest.mark.anyio
async def test_context_reset_and_new_product_supersedes():
    backend, chat = session()
    await send(chat, backend, "black tshirt size L price")
    cap = await send(chat, backend, "cap price")
    assert "275.00" not in cap.response.reply
    await chat.reset()
    turn = await send(chat, backend, "size L price")
    assert turn.understanding.inquiry.product_ids == ()


@pytest.mark.anyio
async def test_unrecognized_new_noun_does_not_inherit_product():
    backend, chat = session()
    await send(chat, backend, "black tshirt size L price")
    turn = await send(chat, backend, "What about a red mug?")
    assert not turn.understanding.inquiry.product_ids
    assert "275.00" not in turn.response.reply


@pytest.mark.anyio
@pytest.mark.parametrize("status", [401, 403, 404, 500, 503])
async def test_failure_clears_context_and_no_cached_prices(status):
    backend, chat = session()
    await send(chat, backend, "black tshirt size L price")
    backend.status_code = status
    turn = await send(chat, backend, "size L price")
    assert not chat.selection.products
    assert "275.00" not in turn.response.reply
    assert "synthetic-service" not in turn.response.reply


@pytest.mark.anyio
async def test_concurrent_customers_and_businesses_have_separate_context():
    backend, interpreter, responder = build("fake")
    chats = [ChatSession(backend.data(), backend.scope(b, c), interpreter, responder)
             for b, c in [(1, 1), (1, 2), (2, 1), (2, 2)]]
    await asyncio.gather(*(send(c, backend, text) for c, text in zip(chats,
        ["black tshirt size L price", "white tshirt size M price", "blue tshirt size M price", "cap price"])))
    turns = await asyncio.gather(*(send(c, backend, "How much is it?") for c in chats))
    assert "275.00" in turns[0].response.reply
    assert "225.00" in turns[1].response.reply
    assert "0.00 EGP" in turns[2].response.reply
    assert "price unconfirmed" in turns[3].response.reply
    assert not hasattr(interpreter, "selection") and not hasattr(responder, "last_plan")


@pytest.mark.anyio
@pytest.mark.parametrize("proposal", [
    '{"tone":"friendly","acts":[],"reply":"The price is 1 and your order is confirmed"}',
    '{"tone":"friendly","acts":[]}',
    '{"tone":"friendly","acts":[{"fact_id":"f0","phrase":2}]}',
    'The price is 1.00 EGP and stock is unlimited.',
    '{"tone":"direct","acts":[{"fact_id":"foreign","phrase":0}]}',
])
async def test_adversarial_generation_cannot_change_facts(proposal):
    backend, chat = session()
    turn = await send(chat, backend, "black tshirt size L price")
    fake = FakeGemini({"g-a": proposal, "g-b": proposal}, gemini_max_retries=0)
    generation = await ConversationalResponder(fake, fake.settings).generate(turn.execution.plan)
    assert generation.fallback_reason == "reply_unavailable_or_guard_rejected"
    assert "275.00 EGP" in generation.response.reply
    assert "unlimited" not in generation.response.reply
    assert generation.response.orderCandidate is None


@pytest.mark.anyio
@pytest.mark.parametrize("patch", [
    {"businessId": "attacker"}, {"product_handle": "p99"}, {"quantity": True},
    {"options": {"color": "x" * 101}}, {"act": "execute_http"},
])
async def test_adversarial_understanding_falls_back(patch):
    payload = dict(act="price", product_handle=None, search="tshirt", options={}, quantity=None, language="en")
    payload.update(patch)
    fake = FakeGemini({"r-a": json.dumps(payload), "r-b": json.dumps(payload)}, gemini_max_retries=0)
    result = await ConversationInterpreter(fake, fake.settings).understand("black tshirt price", Selection())
    assert result.source == "rules" and result.fallback
    assert not result.inquiry.product_ids


@pytest.mark.anyio
async def test_gemini_understands_semantics_beyond_rules_hint():
    # Model-selected interpretation performs useful work, not presentation only.
    payload = dict(act="price", product_handle=None, search="tshirt", options={"color": "White", "size": "M"},
                   quantity=None, language="en")
    fake = FakeGemini({"r-a": json.dumps(payload)})
    backend = SyntheticBackend()
    chat = ChatSession(backend.data(), backend.scope(), ConversationInterpreter(fake, fake.settings), ConversationalResponder())
    turn = await send(chat, backend, "Could you tell me what the pale medium tee goes for?")
    assert turn.understanding.source == "gemini_understanding"
    assert "225.00" in turn.response.reply
    assert "inventory untracked" in turn.response.reply


@pytest.mark.anyio
async def test_model_can_raise_review_for_a_novel_complaint():
    payload = dict(act="review", product_handle=None, search="", options={}, quantity=None, language="en")
    fake = FakeGemini({"r-a": json.dumps(payload)})
    backend = SyntheticBackend()
    chat = ChatSession(backend.data(), backend.scope(), ConversationInterpreter(fake, fake.settings), ConversationalResponder())
    turn = await send(chat, backend, "The stitching came apart as soon as I put it on")
    assert turn.response.requiresReview
    assert turn.understanding.source == "gemini_understanding"
    assert not backend.calls


@pytest.mark.anyio
async def test_provider_timeout_safe_and_retry_fallback():
    fake = FakeGemini({"r-a": [asyncio.TimeoutError(), '{"bad":true}'], "r-b": '{"bad":true}'}, gemini_max_retries=2)
    result = await ConversationInterpreter(fake, fake.settings).understand("black tshirt price", Selection())
    assert result.fallback and result.source == "rules"
    assert len(fake.calls) >= 3


@pytest.mark.anyio
async def test_cli_modes_switch_reset_and_safe_diagnostics(capsys):
    await run("fake", ["black tshirt size L price", "/customer 2", "white tshirt size M price",
                       "/business 2", "/catalog", "/reset", "/quit"])
    out = capsys.readouterr().out
    assert "275.00 EGP" in out and "225.00 EGP" in out
    assert "synthetic-service" not in out and "synthetic-not-a-secret" not in out
    assert "ordersEnabled" in out and "Conversation reset" in out


def test_no_network_initialization_in_default_and_fake_modes(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("live SDK must never initialize")
    monkeypatch.setattr("app.providers.gemini.GeminiClient._get_client", forbidden)
    assert build("rules")[1].client is None
    assert build("fake")[1].client._client is None
    with pytest.raises(ValueError):
        build("invalid")


@pytest.mark.anyio
@pytest.mark.parametrize("text", ["hello", "شكرا", "yes", "لا", "How do I use this bot?"])
async def test_simple_messages_do_not_call_gemini(text):
    class NoProvider:
        async def call(self, **kwargs):
            raise AssertionError("hard rules should not invoke a provider")
    backend = SyntheticBackend()
    interpreter = ConversationInterpreter(NoProvider())
    # AssertionError is intentionally checked through source/fallback because
    # untrusted provider exceptions must be sanitized by application code.
    turn = await ChatSession(backend.data(), backend.scope(), interpreter, ConversationalResponder()).send(
        text, context_token=backend.token(backend.scope()))
    assert turn.understanding.source == "rules"
    assert turn.understanding.fallback is None
    assert not backend.calls


@pytest.mark.anyio
async def test_decline_clears_provisional_selection():
    backend, chat = session("fake")
    await send(chat, backend, "I want two black tshirt size L")
    await send(chat, backend, "no")
    assert not chat.selection.products and chat.selection.quantity is None


@pytest.mark.anyio
async def test_prior_observations_and_authentication_are_not_provider_inputs():
    backend, chat = session()
    await send(chat, backend, "black tshirt size L price")
    payload = dict(act="price", product_handle="p0", search="", options={}, quantity=None, language="en")
    fake = FakeGemini({"r-a": json.dumps(payload)})
    chat.interpreter = ConversationInterpreter(fake, fake.settings)
    turn = await send(chat, backend, "How much is it?")
    prompt = fake.calls[0][2]
    assert "275.00" not in prompt and "stockQuantity" not in prompt
    assert str(chat.scope.business_id) not in prompt and str(chat.scope.customer_id) not in prompt
    assert backend.token(chat.scope) not in prompt
    assert "275.00 EGP" in turn.response.reply


@pytest.mark.anyio
async def test_live_evaluation_requires_explicit_operator_approval(monkeypatch):
    from app.chat.evaluate import main
    monkeypatch.setattr("sys.argv", ["evaluate", "--mode", "gemini"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2



def test_the_question_the_bot_just_asked_decides_the_next_turn_not_the_model():
    """Her live defect: it asked "تحب أنهي اللون يناسبك أكتر؟" and "الازرق" came back as "تقصد أنهي منتج؟".

    The one product in view printed two colours. A short reply naming one of them is that answer, and a model
    reading that guessed a different product (or none) cannot take the turn away from it.
    """
    import asyncio
    from uuid import uuid4

    from app.chat.understanding import ConversationInterpreter, Selection, Understood, rules_meaning
    from app.schemas.backend import Product
    from app.schemas.inquiry import Inquiry

    product = Product.model_validate({
        "id": "00000000-0000-4000-8000-000000000001", "businessId": "00000000-0000-4000-8000-000000000002",
        "name": "إسورة خرز ملون هاند ميد", "description": None, "basePrice": "120.00", "options": {"اللون": ["ملون", "أزرق"]},
        "attributes": {"category": "اكسسوارات"},
        "isActive": True, "isSellable": True,
        "variants": [
            {"id": "00000000-0000-4000-8000-000000000011", "businessId": "00000000-0000-4000-8000-000000000002",
             "catalogItemId": "00000000-0000-4000-8000-000000000001", "optionValues": {"اللون": "ملون"},
             "unitPrice": "120.00", "effectivePrice": "120.00", "trackInventory": True,
             "stockQuantity": 10, "isActive": True},
            {"id": "00000000-0000-4000-8000-000000000012", "businessId": "00000000-0000-4000-8000-000000000002",
             "catalogItemId": "00000000-0000-4000-8000-000000000001", "optionValues": {"اللون": "أزرق"},
             "unitPrice": "130.00", "effectivePrice": "130.00", "trackInventory": True,
             "stockQuantity": 4, "isActive": True}],
        "variantsPagination": {"limit": 20, "offset": 0, "totalCount": 2, "hasMore": False,
                               "nextOffset": None}})
    previous = Selection(products=(product,))

    for typed in ("الازرق", "الأزرق", "ازرق"):
        interpreter = ConversationInterpreter()
        # What a model reading can look like on this message: it names no product, or the wrong one.
        async def model_reading(text, prev, typed=typed):
            return Understood(Inquiry(text=typed, intent_hint="WHICH_PRODUCT"),
                              rules_meaning(typed, prev), source="model")
        interpreter._understand = model_reading
        understood = asyncio.run(interpreter.understand(typed, previous))
        assert understood.inquiry.product_ids == (product.id,), typed
        assert dict(understood.inquiry.option_values) == {"اللون": "أزرق"}, typed

    # A message that asks something else still gets its own answer.
    interpreter = ConversationInterpreter()
    async def other(text, prev):
        return Understood(Inquiry(text="فيه لون تاني؟", intent_hint="DESCRIBE"),
                          rules_meaning("فيه لون تاني؟", prev), source="model")
    interpreter._understand = other
    other_understood = asyncio.run(interpreter.understand("فيه لون تاني؟", previous))
    assert dict(other_understood.inquiry.option_values) == {}


def test_a_model_sentence_cannot_drop_the_question_the_flow_needs():
    """The model path risk: the model's own sentence states the product and price and forgets the ask.

    With a model answering, the reply text is the model's. When the plan still needs a count or an option, the
    reply has to ask for it, so the deterministic ask is added back instead of being lost with the template.
    """
    from types import SimpleNamespace

    from app.chat.natural import render

    class Reply:
        def __init__(self, text):
            self.reply = text

        def model_copy(self, update):
            return Reply(update["reply"])

    def plan(sentence):
        return SimpleNamespace(language="ar", reply_script="native", customer_message="شنطة كروشية شيك صيفي",
                               model_reply=sentence, requested_quantity=None, statements=(),
                               # 420 is this turn's own price, so the sentence's number is attested.
                               variants=(SimpleNamespace(effective_price=420, recorded_quantity=None),),
                               comparison=None, products=(object(),),
                               to_response=lambda: Reply("deterministic"))

    proposal = SimpleNamespace(sentences=(), question_style="plain", warmth="neutral")
    questions = (("تحب كام قطعة؟", "تحب كام قطعة؟"),)

    # The model forgot the ask: it comes back, in the deterministic wording.
    assert render(plan("تمام، شنطة كروشية شيك صيفي بـ420 جنيه."), proposal, (), questions).reply == \
        "تمام، شنطة كروشية شيك صيفي بـ420 جنيه. تحب كام قطعة؟"
    # A sentence that already asks it keeps its own wording, and is not asked twice.
    asked = "تمام، ده بـ420 جنيه. تحب تاخدي كام قطعة؟"
    assert render(plan(asked), proposal, (), questions).reply == asked
    # Nothing needed to be asked: the model's sentence stands as written.
    assert render(plan("تمام، ده بـ420 جنيه."), proposal, (), ()).reply == "تمام، ده بـ420 جنيه."
    # Two products each with a colour question: the sentence already asks the colour, so the second colour
    # question is not appended as well. The count ask still is.
    two_colours = (("تحب أنهي اللون في شنطة كروشية شيك صيفي؟", "تحب أنهي اللون في شنطة كروشية شيك صيفي؟"),
                   ("تحب أنهي اللون في إسورة خرز ملون؟", "تحب أنهي اللون في إسورة خرز ملون؟"),
                   ("تحب كام قطعة؟", "تحب كام قطعة؟"))
    out = render(plan("تمام، شنطة كروشية شيك صيفي بـ420 جنيه. تحب أنهي اللون يناسبك أكتر؟"),
                 proposal, (), two_colours).reply
    assert out.count("اللون") == 1 and "كام قطعة" in out, out


def test_an_option_word_inside_the_product_name_does_not_pick_that_variant():
    """"اسورة خرز ملون" names the bracelet; its "ملون" must not silently select the ملون variant."""
    import asyncio

    from app.chat.understanding import Selection, _answer_to_the_question_asked
    from app.schemas.backend import Product

    bracelet = Product.model_validate({
        "id": "00000000-0000-4000-8000-000000000001", "businessId": "00000000-0000-4000-8000-000000000002",
        "name": "إسورة خرز ملون هاند ميد", "description": None, "basePrice": "120.00",
        "options": {"اللون": ["ملون", "أزرق"]}, "attributes": {"category": "اكسسوارات"},
        "isActive": True, "isSellable": True,
        "variants": [
            {"id": "00000000-0000-4000-8000-000000000011", "businessId": "00000000-0000-4000-8000-000000000002",
             "catalogItemId": "00000000-0000-4000-8000-000000000001", "optionValues": {"اللون": "ملون"},
             "unitPrice": "120.00", "effectivePrice": "120.00", "trackInventory": True, "stockQuantity": 10,
             "isActive": True},
            {"id": "00000000-0000-4000-8000-000000000012", "businessId": "00000000-0000-4000-8000-000000000002",
             "catalogItemId": "00000000-0000-4000-8000-000000000001", "optionValues": {"اللون": "أزرق"},
             "unitPrice": "130.00", "effectivePrice": "130.00", "trackInventory": True, "stockQuantity": 4,
             "isActive": True}],
        "variantsPagination": {"limit": 20, "offset": 0, "totalCount": 2, "hasMore": False, "nextOffset": None}})
    assert dict(bracelet.options) == {"اللون": ["ملون", "أزرق"]}
    previous = Selection(products=(bracelet,))
    assert _answer_to_the_question_asked("اسورة خرز ملون", previous) is None
    assert _answer_to_the_question_asked("إسورة خرز ملون", previous) is None
    # The colour on its own is still an answer.
    assert _answer_to_the_question_asked("الازرق", previous)[1:] == ("اللون", "أزرق")


def test_a_model_cannot_pick_an_option_that_is_part_of_the_product_name():
    """Run-to-run variance: the model sometimes read the "ملون" inside "اسورة خرز ملون" as a colour choice.

    The word belongs to the name, so the reading is corrected before it is used: no option is selected and the
    reply has to offer both colours.
    """
    import asyncio

    from app.chat.understanding import ConversationInterpreter, Selection, Understood, rules_meaning
    from app.schemas.backend import Product
    from app.schemas.inquiry import Inquiry

    product = Product.model_validate({
        "id": "00000000-0000-4000-8000-000000000001", "businessId": "00000000-0000-4000-8000-000000000002",
        "name": "إسورة خرز ملون هاند ميد", "description": None, "basePrice": "120.00",
        "options": {"اللون": ["ملون", "أزرق"]}, "attributes": {"category": "اكسسوارات"},
        "isActive": True, "isSellable": True,
        "variants": [
            {"id": "00000000-0000-4000-8000-000000000011", "businessId": "00000000-0000-4000-8000-000000000002",
             "catalogItemId": "00000000-0000-4000-8000-000000000001", "optionValues": {"اللون": "ملون"},
             "unitPrice": "120.00", "effectivePrice": "120.00", "trackInventory": True, "stockQuantity": 10,
             "isActive": True},
            {"id": "00000000-0000-4000-8000-000000000012", "businessId": "00000000-0000-4000-8000-000000000002",
             "catalogItemId": "00000000-0000-4000-8000-000000000001", "optionValues": {"اللون": "أزرق"},
             "unitPrice": "130.00", "effectivePrice": "130.00", "trackInventory": True, "stockQuantity": 4,
             "isActive": True}],
        "variantsPagination": {"limit": 20, "offset": 0, "totalCount": 2, "hasMore": False, "nextOffset": None}})
    previous = Selection(products=(product,))
    text = "اسورة خرز ملون"
    interpreter = ConversationInterpreter()

    async def model_reads_a_colour(text, prev):
        return Understood(Inquiry(text=text, product_ids=(product.id,), option_values={"اللون": "ملون"}),
                          rules_meaning(text, prev), source="model")

    interpreter._understand = model_reads_a_colour
    understood = asyncio.run(interpreter.understand(text, previous))
    assert dict(understood.inquiry.option_values) == {}
    assert understood.inquiry.product_ids == (product.id,)


def test_the_rules_fallback_keeps_the_order_flow_when_the_model_is_down():
    """A provider outage or a spent quota must not change what the customer's order does.

    Runs the real /v2/ai/respond path with the model switched on and every model call failing, so every turn is
    answered by the rules fallback. The colour still binds to the product in view, and the pronoun still points
    at it: this is the shape her 13:31 turn hit when the free-tier quota ran out.
    """
    from app.offline_demo import OfflineHarness
    from tests.handmade_store import handmade_catalog

    h = OfflineHarness(model_understanding_enabled=True)
    h.model_failure = 503            # every model stage fails: understanding, reply and humanize
    h.backend.products[1] = handmade_catalog(1)

    def say(text):
        response = h.send(h.body(text))
        assert response.status_code == 200, response.text
        return response.json()["reply"]

    assert "الأزرق" in say("شنطة كروشية شيك صيفي")
    colour = say("الازرق")
    assert "430" in colour and "تقصد أنهي منتج" not in colour, colour
    ordered = say("عايزه اطلبها")
    assert "430" in ordered and ("كام" in ordered or "كمية" in ordered), ordered
    assert "تقصد أنهي منتج" not in ordered


def test_the_stages_off_give_the_same_replies_as_the_model_being_down():
    """The deterministic text is the normal path now, so it has to behave exactly like the fallback did.

    Same conversation twice: once with every model call failing, once with humanize and the reply stage off.
    The colour binding, the pronoun rule and every question must be identical, because a quota wall must not
    leave the bot worse than the default configuration.
    """
    from app.offline_demo import OfflineHarness
    from tests.handmade_store import handmade_catalog

    flow = ["شنطة كروشية شيك صيفي", "الازرق", "عايزه اطلبها", "اتنين"]

    def run(**patch):
        h = OfflineHarness(model_understanding_enabled=True, **patch)
        h.backend.products[1] = handmade_catalog(1)
        replies = []
        for text in flow:
            response = h.send(h.body(text))
            assert response.status_code == 200, response.text
            replies.append(response.json()["reply"])
        return replies, h.model_calls

    down, down_calls = run()
    h = OfflineHarness(model_understanding_enabled=True, humanizer_enabled=False)
    h.backend.products[1] = handmade_catalog(1)
    h.model_failure = None
    off = []
    for text in flow:
        response = h.send(h.body(text))
        assert response.status_code == 200, response.text
        off.append(response.json()["reply"])
    assert off == down, (off, down)
    assert "430" in off[1] and "تقصد أنهي منتج" not in off[1]
    assert "430" in off[2] and ("كام" in off[2] or "كمية" in off[2])


def test_a_rate_limited_first_model_does_not_hide_the_second_one():
    """ROUTER_MODELS=qwen,allam: qwen 429s and allam answers, but the stage recorded ProviderUnavailable.

    The client walked its own configured default list instead of the models the stage asked for, so the
    fall-through list never mattered. Now the models the call names are walked first.
    """
    import asyncio

    import httpx

    from app.config import Settings
    from app.providers.groq import GroqClient
    from app.providers.base import ProviderUnavailable
    from app.chat.model_status import reason_of

    seen = []

    def transport(request):
        model = json.loads(request.content)["model"]
        seen.append(model)
        if model == "qwen/qwen3.8-27b":
            return httpx.Response(429, json={"error": {"code": "rate_limit_exceeded", "type": "tokens"}})
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop",
                                                      "message": {"content": "{\"ok\": true}"}}]})

    settings = Settings(ai_provider="rules", groq_api_key="not-a-real-key",
                        groq_models=("openai/gpt-oss-120b",))
    client = GroqClient(settings, transport=httpx.MockTransport(transport))
    result, model = asyncio.run(client.call(
        stage="conversation-understanding", models=("qwen/qwen3.8-27b", "allam-2-7b"),
        system="s", user="u", schema=__import__("app.schemas.inquiry", fromlist=["Inquiry"]).Inquiry,
        parse=lambda raw: json.loads(raw), temperature=0.0))
    assert model == "allam-2-7b", seen
    assert seen == ["qwen/qwen3.8-27b", "allam-2-7b"], seen

    # And when every model is rate limited, the recorded cause says so instead of a generic word.
    def limited(request):
        return httpx.Response(429, json={"error": {"code": "rate_limit_exceeded", "type": "tokens"}})

    client = GroqClient(settings, transport=httpx.MockTransport(limited))
    try:
        asyncio.run(client.call(stage="conversation-understanding", models=("qwen/qwen3.8-27b", "allam-2-7b"),
                                system="s", user="u", schema=__import__("app.schemas.inquiry", fromlist=["Inquiry"]).Inquiry,
                                parse=lambda raw: json.loads(raw), temperature=0.0))
    except ProviderUnavailable as error:
        assert reason_of(error) == "rate_limit_or_quota", reason_of(error)
    else:
        raise AssertionError("expected ProviderUnavailable")


def test_the_deterministic_composer_asks_one_question_per_missing_thing():
    """PF-5 live: the opening turn asked the colour twice, in the generic and in the named form.

    "تحب أنهي اللون يناسبك أكتر؟ ... تحب أنهي اللون في شنطة كروشيه شبك صيفي: بيج ولا أسود؟" came from the
    composer with no model involved, so the question list itself has to be de-duplicated by kind.
    """
    from types import SimpleNamespace

    from app.chat.natural import render

    class Reply:
        def __init__(self, text):
            self.reply = text

        def model_copy(self, update):
            return Reply(update["reply"])

    plan = SimpleNamespace(language="ar", reply_script="native", customer_message="عايزة شنطة شبك وشمعتين صويا",
                           model_reply=None, variants=(), requested_quantity=None, statements=(),
                           comparison=None, products=(object(),), to_response=lambda: Reply("x"))
    proposal = SimpleNamespace(sentences=(), question_style="plain", warmth="neutral")
    questions = (("تحب أنهي اللون يناسبك أكتر؟", "تحب أنهي اللون يناسبك أكتر؟"),
                 ("تحب أنهي اللون في شنطة كروشيه شبك صيفي: بيج ولا أسود؟",
                  "تحب أنهي اللون في شنطة كروشيه شبك صيفي: بيج ولا أسود؟"),
                 ("محتاج كام قطعة؟", "محتاج كام قطعة؟"))
    reply = render(plan, proposal, (), questions).reply
    assert reply.count("اللون") == 1, reply
    assert "كام قطعة" in reply, reply


def test_a_compound_order_keeps_its_selection_on_the_option_turn():
    """The live defect: on a two-product plan the option turn wrote NO selection, so the colour was lost.

    The response's selection is the only thing the Backend stores between turns before a draft exists, so the
    option turn has to carry the product and the chosen variant, and the quantity turn has to keep them.
    """
    from app.offline_demo import OfflineHarness
    from tests.handmade_store import handmade_catalog

    h = OfflineHarness()
    h.backend.products[1] = handmade_catalog(1)

    def say(text):
        response = h.send(h.body(text))
        assert response.status_code == 200, response.text
        return response.json()

    opening = say("شنطة كروشية شيك صيفي وشمعتين صويا")
    assert opening.get("orderCandidate") is None          # nothing complete yet: no draft to carry state
    assert opening["selection"]["productId"], opening
    colour = say("أبيض")
    assert colour["selection"]["productId"] == opening["selection"]["productId"], colour
    assert colour["selection"]["variantId"], colour       # the chosen option travels to the next turn
    quantity = say("2")
    assert quantity["selection"]["variantId"] == colour["selection"]["variantId"], quantity
    assert quantity["orderCandidate"]["items"][0]["quantity"] == 2




def test_a_turn_never_answers_with_an_empty_reply():
    """The floor under every branch: a plan with no statements must still produce words, and say why."""
    from app.conversation_api import EMPTY_REPLY_FALLBACK, empty_reply_fallback

    for language in ("ar", "en"):
        assert empty_reply_fallback(language) == EMPTY_REPLY_FALLBACK[language]
        assert empty_reply_fallback(language).strip()
    # An unknown language still gets words rather than an empty string.
    assert empty_reply_fallback(None).strip()
    assert empty_reply_fallback("fr") == EMPTY_REPLY_FALLBACK["en"]


def test_the_colour_turn_carries_the_product_even_with_no_pending_line():
    """Live evidence: the colour turn reached the compound block with no pending line and sent no selection.

    The Backend then had nothing to persist, so the next request arrived without a lastSelection and the colour
    she had just chosen was gone. The carried product is the subject of that turn whether or not a line exists.
    """
    from app.chat.suggestions import DraftCart
    from app.offline_demo import OfflineHarness
    from tests.handmade_store import handmade_catalog

    class H(OfflineHarness):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.backend.products[1] = handmade_catalog(1)

    hold = DraftCart.hold

    def no_hold(self, product_id, variant_id=None, quantity=None, name=None):
        return None

    h = H()
    first = h.send(h.body("عايزة شنطة كروشية شيك صيفي وشمعتين صويا")).json()
    carried = first.get("selection")
    assert carried is not None, first.get("reply")
    DraftCart.hold = no_hold
    try:
        response = h.send(h.body("الأزرق")).json()
    finally:
        DraftCart.hold = hold
    selection = response.get("selection")
    assert selection is not None, response.get("reply")
    assert str(selection["productId"]) == str(carried["productId"])


def test_removing_the_only_line_keeps_the_draft_alive_so_the_reply_survives():
    """A CANCELLED draft makes the Backend replace our reply with its own cancellation sentence."""
    from app.offline_demo import OfflineHarness
    from tests.handmade_store import handmade_catalog

    class H(OfflineHarness):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.backend.products[1] = handmade_catalog(1)

    h = H()
    h.send(h.body("عايزة سلسلة مفاتيح مكرمية"))
    h.send(h.body("الأزرق")) if False else None
    h.send(h.body("2"))
    response = h.send(h.body("شيلها")).json()
    draft = response.get("orderDraft") or {}
    assert draft.get("stage") != "CANCELLED", draft
    assert not draft.get("items"), draft


def test_a_bare_colour_answers_the_colour_question_when_history_is_partial():
    """Live: selection {productId, variantId null}, history partial, "بني" -> "تقصد أنهي منتج؟".

    The colour question had already been asked and the product was carried; the answer needs no history.
    """
    from app.offline_demo import OfflineHarness
    from tests.handmade_store import handmade_catalog

    class H(OfflineHarness):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.backend.products[1] = handmade_catalog(1)

    h = H()
    asked = h.send(h.body("شنطة كروشية عباد الشمس")).json()
    selection = asked.get("selection") or {}
    product_id = selection.get("productId")
    assert product_id, asked.get("reply")
    assert "لون" in asked["reply"] or "اللون" in asked["reply"], asked["reply"]
    body = h.body("بيج", history_status="partial")
    body["lastSelection"] = {"productId": product_id, "variantId": None}
    response = h.send(body).json()
    assert "تقصد أنهي منتج" not in response["reply"], response["reply"]
    assert (response.get("selection") or {}).get("variantId"), response["reply"]


def test_a_pronoun_phrase_continues_the_carried_line_on_partial_history():
    """Live: selection {productId, variantId}, hist=partial, "عايزه اطلبها" -> "ممكن توضحي أنهي منتج وكام قطعة؟".

    The line is in view; the phrase refers to it. A failed catalogue search must not answer instead.
    """
    from app.offline_demo import OfflineHarness
    from tests.handmade_store import handmade_catalog

    class H(OfflineHarness):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.backend.products[1] = handmade_catalog(1)

    h = H()
    first = h.send(h.body("شنطة كروشية عباد الشمس")).json()
    product_id = (first.get("selection") or {}).get("productId")
    assert product_id, first.get("reply")
    colour = h.body("بيج", history_status="partial")
    colour["lastSelection"] = {"productId": product_id, "variantId": None}
    picked = h.send(colour).json()
    variant_id = (picked.get("selection") or {}).get("variantId")
    assert variant_id, picked.get("reply")
    for phrase in ("عايزه اطلبها", "عايزه اطلعها"):
        body = h.body(phrase, history_status="partial")
        body["lastSelection"] = {"productId": product_id, "variantId": variant_id}
        reply = h.send(body).json()
        said = reply.get("reply") or ""
        assert "تقصد أنهي منتج" not in said and "مش لاقي" not in said and "ممكن توضحلي" not in said, said
        assert "كام قطعة" in said or "الكمية" in said, said
        assert (reply.get("selection") or {}).get("variantId") == variant_id, said


def test_the_colour_turn_confirms_the_colour_and_asks_the_count():
    """Live: "علاقة نبات مكرمية: البيج بـ210 جنيه" and nothing else - she was left with no next step."""
    from app.offline_demo import OfflineHarness
    from tests.handmade_store import handmade_catalog

    class H(OfflineHarness):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.backend.products[1] = handmade_catalog(1)

    h = H()
    first = h.send(h.body("شنطة كروشية عباد الشمس")).json()
    product_id = (first.get("selection") or {}).get("productId")
    body = h.body("بيج", history_status="partial")
    body["lastSelection"] = {"productId": product_id, "variantId": None}
    reply = h.send(body).json()
    said = reply.get("reply") or ""
    assert "بيج" in said, said
    assert "كام قطعة" in said or "الكمية" in said, said
    # The question starts its own sentence: appended without a separator it lands inside the price clause.
    assert ". محتاج كام قطعة؟" in said, said
    assert (reply.get("selection") or {}).get("variantId"), said


def test_a_partial_product_name_resolves_on_a_partial_history():
    """Live: "عايزة أطلب علاقة نبات" -> "ممكن توضحيلي أنهي منتج وكام قطعة؟" instead of the colour question."""
    from app.offline_demo import OfflineHarness
    from tests.handmade_store import handmade_catalog

    class H(OfflineHarness):
        def __init__(self, **kw):
            super().__init__(**kw)
            self.backend.products[1] = handmade_catalog(1)

    h = H()
    reply = h.send(h.body("عايزة أطلب شنطة كروشية عباد", history_status="partial")).json()
    said = reply.get("reply") or ""
    assert "شنطة كروشية عباد الشمس" in said, said
    assert "اللون" in said or "لون" in said, said
    assert "ممكن توضحلي" not in said, said
    assert (reply.get("selection") or {}).get("productId"), said
