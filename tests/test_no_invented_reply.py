"""Replies may not invent a team, a recording, or a name.

These guards exist because the live stack's model path produced shapes the rules-only harness never does:
"تمام يا تكون، ممكن اسمك بالكامل؟" for "تكون هاند ميد", and "سجلت إنك عايز تكلم حد من فريق خدمة العملاء" for
"طب معلش اسأل بس". The replies below are the literal stack text, so the guard is tested against the failure itself.
"""
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

from app.conversation_api import _no_invented_name, _no_invented_support_team
from app.schemas.response import AiResponse
from app.schemas.backend import SelectionRef


@dataclass
class _Exec:
    response: object


@dataclass
class _Turn:
    execution: _Exec

    @property
    def response(self):
        return self.execution.response


def _turn(reply):
    response = AiResponse.model_construct(reply=reply, requiresReview=False)
    return _Turn(execution=_Exec(response=response))


def _body(message):
    from types import SimpleNamespace
    return SimpleNamespace(message=message, language="ar")


def test_a_request_to_ask_is_not_a_handoff_to_a_team():
    turn = _turn("تمام، سجلت إنك عايز تكلم حد من فريق خدمة العملاء. ممكن تكتبلي تفاصيل اللي محتاجه؟")
    out = _no_invented_support_team(turn, _body("طب معلش اسأل بس"))
    assert "فريق" not in out.response.reply, out.response.reply
    assert "اسألي" in out.response.reply, out.response.reply


def test_the_handoff_names_the_owner_not_a_team():
    turn = _turn("تمام، سجلت إنك عايز تكلم حد من فريق خدمة العملاء.")
    out = _no_invented_support_team(turn, _body("عايزة أكلم حد"))
    assert "فريق" not in out.response.reply, out.response.reply
    assert "صاحب المحل" in out.response.reply, out.response.reply


def test_a_verb_is_never_her_name():
    turn = _turn("تمام يا تكون، ممكن اسمك بالكامل؟")
    out = _no_invented_name(turn, _body("تكون هاند ميد"), ["عايزة حاجة اعلق فيها المفاتيح", "تكون هاند ميد"])
    assert "يا تكون" not in out.response.reply, out.response.reply
    assert "اسمك بالكامل" not in out.response.reply, out.response.reply
    assert "صاحب المحل" in out.response.reply, out.response.reply


def test_a_bare_name_answering_the_name_ask_keeps_its_greeting():
    turn = _turn("تمام يا ملك، رقم موبايلك للتواصل؟")
    out = _no_invented_name(turn, _body("ملك أحمد"), ["اسمك ايه؟", "ملك أحمد"])
    assert "يا ملك" in out.response.reply, out.response.reply


def test_a_name_she_stated_keeps_its_greeting_and_is_not_asked_for_again():
    turn = _turn("تمام يا منة، ممكن اسمك بالكامل؟")
    out = _no_invented_name(turn, _body("اسمي منة"), ["اسمك ايه؟", "اسمي منة"])
    assert "يا منة" in out.response.reply, out.response.reply
    assert "اسمك بالكامل" not in out.response.reply, out.response.reply


def _cart_with(*products):
    from types import SimpleNamespace
    return SimpleNamespace(products={p.id: p for p in products}, selection=lambda: None)


def _product(identifier, name, description):
    from types import SimpleNamespace
    return SimpleNamespace(id=identifier, name=name, description=description)


def test_handmade_is_answered_from_the_product_description():
    from app.conversation_api import _handmade_from_the_record
    bracelet = _product("p1", "إسورة خرز ملون هاند ميد", "إسورة خرز ملون معمولة بالإيد، كل واحدة شكلها مختلف.")
    turn = _turn("تمام، هسأل صاحب المحل عن التفاصيل دي وأرد عليك.")
    out = _handmade_from_the_record(turn, _body("تكون هاند ميد"), _cart_with(bracelet))
    assert "معمولة بالإيد" in out.response.reply, out.response.reply


def test_handmade_is_not_asserted_when_the_description_does_not_say_it():
    from app.conversation_api import _handmade_from_the_record
    keychain = _product("p2", "سلسلة مفاتيح مكرمية صغيرة", "سلسلة مفاتيح مكرمية صغيرة، مناسبة كهدية بسيطة.")
    turn = _turn("تمام، هسأل صاحب المحل عن التفاصيل دي وأرد عليك.")
    out = _handmade_from_the_record(turn, _body("تكون هاند ميد"), _cart_with(keychain))
    assert out.response.reply == turn.response.reply, out.response.reply
    assert "معمولة" not in out.response.reply


def test_a_how_question_in_a_return_conversation_is_not_answered_with_prices():
    from types import SimpleNamespace
    from app.conversation_api import _return_context_wins
    turn = _turn("معلقة مكرمية حائط قطن: مقاس كبير بـ650 جنيه (متاح)، ومقاس صغير بـ450 جنيه (متاح).")
    prepared = SimpleNamespace(messages=[
        SimpleNamespace(content="اجيبه ازاي", sender_type="CUSTOMER"),
        SimpleNamespace(content="سياسة الاستبدال مش مسجلة عندي. صاحب المحل هو اللي يقدر يوضحلك الشروط.",
                        sender_type="AI"),
    ])
    out = _return_context_wins(turn, _body("اجيبه ازاي"), prepared)
    assert "جنيه" not in out.response.reply, out.response.reply
    assert "صاحب المحل" in out.response.reply, out.response.reply


def test_the_open_colour_is_asked_instead_of_the_name_she_just_gave():
    from types import SimpleNamespace
    from app.conversation_api import _open_attribute_before_name
    bag = SimpleNamespace(id="p3", name="شنطة كروشيه شبك صيفي", description="",
                          options={"اللون": ["بيج", "أسود"]})
    turn = _turn("تمام يا هبة، ممكن اسمك بالكامل؟")
    out = _open_attribute_before_name(turn, _body("اسمي هبة وعنواني فيصل"), _cart_with(bag))
    assert "اسمك بالكامل" not in out.response.reply, out.response.reply
    assert "اللون" in out.response.reply, out.response.reply


def test_the_same_proposal_is_never_shown_twice():
    from types import SimpleNamespace
    from app.conversation_api import _no_repeated_proposal
    proposal = "اللي اتسجل: الاسم، الرقم، العنوان. هسجلها قطعة واحدة، تمام؟"
    turn = _turn(proposal)
    prepared = SimpleNamespace(messages=[
        SimpleNamespace(content="تمام كده؟", sender_type="CUSTOMER"),
        SimpleNamespace(content=proposal, sender_type="AI"),
    ])
    out = _no_repeated_proposal(turn, _body("تمام كده؟"), prepared)
    assert out.response.reply != proposal, out.response.reply
    assert "أأكد الطلب" in out.response.reply, out.response.reply


def test_the_return_route_keeps_only_what_her_record_holds():
    """The unplaced-route hand-off named a courier return her shop never recorded. Branch pickup is recorded."""
    import re
    from pathlib import Path
    source = Path(__file__).resolve().parents[1] / "app" / "conversation_api.py"
    text = source.read_text(encoding="utf-8")
    assert "مع المندوب" not in text, "a courier return route her record does not hold"
    assert re.search(r"الاستلام من الفرع متاح", text)


def test_a_glued_greeting_is_not_answered_as_a_missing_record():
    """HO-02 T1 on the stack: "مساءالخيركنت عايزةاسألعنتكموشكرا" -> "معنديش معلومة مؤكدة عن ده دلوقتي." """
    from app.conversation_api import _greeting_is_not_a_missing_record
    turn = _turn("معنديش معلومة مؤكدة عن ده دلوقتي.")
    out = _greeting_is_not_a_missing_record(turn, _body("مساءالخيركنت عايزةاسألعنتكموشكرا"))
    assert "معنديش" not in out.response.reply, out.response.reply
    assert "أهلاً" in out.response.reply, out.response.reply


def test_a_normal_greeting_reply_is_left_alone():
    from app.conversation_api import _greeting_is_not_a_missing_record
    turn = _turn("وعليكم السلام ورحمة الله وبركاته! أقدر أساعدك إزاي؟")
    out = _greeting_is_not_a_missing_record(turn, _body("السلام عليكو"))
    assert out.response.reply == turn.response.reply


def test_agreeing_to_buy_asks_for_her_details_not_the_quantity_again():
    """HO-01 T5 on the stack: "تمام هاخدها" -> the quantity question once more."""
    from app.conversation_api import _a_yes_to_buy_asks_for_details
    turn = _turn("تمام، بالنسبة لقطعة واحدة من الرايحة لافندر بـ240 جنيه للقطعة (متاح) محتاج كام قطعة من شمعة "
                 "صويا معطرة في برطمان؟")
    out = _a_yes_to_buy_asks_for_details(turn, _body("تمام هاخدها"))
    assert "كام قطعة" not in out.response.reply, out.response.reply
    assert "اسمك" in out.response.reply and "رقم موبايلك" in out.response.reply, out.response.reply


def test_a_recap_does_not_make_the_proposal_fresh():
    from types import SimpleNamespace
    from app.conversation_api import _no_repeated_proposal
    first = "اللي اتسجل: الاسم، الرقم، العنوان. هسجلها قطعة واحدة، تمام؟"
    again = "تمام، الاسم والرقم والعنوان اتسجلو. هسجلها قطعة واحدة، تمام؟"
    prepared = SimpleNamespace(messages=[
        SimpleNamespace(content="تمام كده؟", sender_type="CUSTOMER"),
        SimpleNamespace(content=first, sender_type="AI"),
    ])
    out = _no_repeated_proposal(_turn(again), _body("تمام كده؟"), prepared)
    assert out.response.reply != again, out.response.reply
    assert "أأكد الطلب" in out.response.reply, out.response.reply


def test_how_buying_works_is_explained_not_asked_again():
    """HO-12 T1 and T2 on the v51 stack both answered "أكيد، تحبي تطلبي أنهي منتج؟" """
    from app.conversation_api import _how_buying_works
    # T1 ("انا عايزة اشتري من عندكم") is a plain wish to buy and the product question is right for it; T2 asks
    # how buying works, and that is the turn that must not repeat the question.
    turn = _turn("أكيد، تحبي تطلبي أنهي منتج؟")
    out = _how_buying_works(turn, _body("اشترى ازاي يعني"))
    assert "عشان تطلب" in out.response.reply, out.response.reply


def test_a_product_question_is_not_turned_into_the_how_to_buy_speech():
    from app.conversation_api import _how_buying_works
    turn = _turn("تحبي تطلبي أنهي منتج؟")
    out = _how_buying_works(turn, _body("عايزة شمعة سيراميك"))
    assert out.response.reply == turn.response.reply


def test_a_fit_question_with_one_product_in_evidence_is_an_options_question():
    """HO-27 T1 on the v53 stack: "مقاس الاسورة الستانلس بيتظبط؟" answered with the product name and nothing else."""
    from types import SimpleNamespace
    from app.pipeline.evidence_planner import _asks_about_options_of_the_product_in_view
    product = SimpleNamespace(id="p1", name="إسورة ستانلس ستيل مطلية ذهب")
    query = SimpleNamespace(text="مقاس الاسورة الستانلس بيتظبط؟", product_ids=())
    assert _asks_about_options_of_the_product_in_view(query, {"p1": (product, None)}) is True


def test_a_bill_turn_needs_no_product_from_the_message():
    """The absent-state case: no product named in her message, no carried product, only the cart's own line."""
    import inspect
    from app import conversation_api
    source = inspect.getsource(conversation_api)
    # The bill is reachable from the cart's own line: the pending line's product is a candidate even when the
    # turn names nothing and the Backend carries nothing.
    assert "for _candidate in (_pending_product, _customer_named, carried_product):" in source, (
        "the bill must be reachable from the cart's line alone")
    # And a bill prices a line, never a product the selection merely carries after she removed it.
    assert "_cart_line_ids" in source


def test_turns_that_do_not_need_a_product_do_not_read_one():
    from app.conversation_api import _needs_the_product_in_view
    for message in ("السلام عليكم", "تمام", "شكرا", "عايزة شمعة سيراميك"):
        assert _needs_the_product_in_view(message) is False, message
    for message in ("كام بقى", "كام بقي", "اكتبلي الحساب", "اللون ده متاح؟"):
        assert _needs_the_product_in_view(message) is True, message


def test_a_turn_that_keeps_the_product_keeps_her_size():
    """HO-13 T3 on the stack: the reply kept the bed sheet and reported variantId null, and every bill turn
    after it had no size. The Backend only reports the previous reply's selection, so the app must carry it."""
    import asyncio
    from types import SimpleNamespace
    from uuid import uuid4
    from app.conversation_api import _carry_the_variant
    _product, _variant = str(uuid4()), str(uuid4())
    response = AiResponse.model_construct(reply="x", requiresReview=False,
                                          selection=SelectionRef(productId=_product, variantId=None))
    turn = _Turn(execution=_Exec(response=response))
    body = SimpleNamespace(conversationId=str(uuid4()), messageId=str(uuid4()))

    class _Bounded:
        async def get_conversation_history(self, *a, **k):
            return SimpleNamespace(status="available",
                                   envelope=SimpleNamespace(data=SimpleNamespace(
                                       lastSelection=SimpleNamespace(productId=_product, variantId=_variant))))

    out = asyncio.run(_carry_the_variant(turn, body, _Bounded(), None, None))
    assert out.response.selection.variantId == _variant, out.response.selection
