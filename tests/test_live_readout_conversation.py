"""The table as conversations, not isolated turns.

Order-dependent bugs cannot be caught one message at a time: a filter left behind by one turn shrinks the next
turn's list, and a wrong product left in view answers the two turns after it. These run one history, in sequence,
with an assertion on every turn.
"""
import re
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools")]

from app.offline_demo import OfflineHarness


def her_store():
    # A copy per test. Five tests in this file set deliveryFee=50 as a NUMBER to check the fee line, and a number
    # fails the backend's validation, so on the shared dict every test after them ran against an invalid business
    # record and answered "مش قادر أتحقق" - which looked like the catalogue read degrading after eighty
    # conversations. It also shows what a malformed fee from the real backend would do to every reply.
    import copy
    from deployed_catalog import deployed_products
    from run_customer_corpus import BUSINESS_INFO
    h = OfflineHarness()
    h.backend.products[1] = deployed_products(business=1)
    h.backend.business_info[1] = copy.deepcopy(BUSINESS_INFO)
    return h


def send(h, message):
    response = h.send(h.body(message)).json()
    assert response.get("reply"), (message, response)
    return response


def prices(reply):
    return [float(value.replace(",", "")) for value in re.findall(r"(\d[\d.,]*)\s*جنيه", reply or "")]


def test_her_eleven_turns_in_one_conversation():
    """Turn 4 asks for another product after turn 3 asked for a description: the list must still be the whole
    store, and the product in view must still be the مفرش when turns 6 to 9 talk about it."""
    h = her_store()
    assert "مش لاقي" in send(h, "بكام محمد؟")["reply"]
    assert "أوصفلك" in send(h, "تقدر توصفهولي")["reply"]
    assert "أوصفلك" in send(h, "انا عايز اعرف هو عبارة عن ايه")["reply"]
    listing = send(h, "خلاص اتكلم عن منتج تاني")["reply"]
    assert len(prices(listing)) >= 4, ("the list must be the whole store", listing)
    budget = send(h, "معايا ١٣٠٠ جنيه")["reply"]
    assert prices(budget) and max(prices(budget)) <= 1300, budget
    praise = send(h, "حلو المفرش ده")["reply"]
    assert "مفرش" in praise, praise
    colour = send(h, "طيب لونه ايه")["reply"]
    assert "مفرش" in colour and ("لون" in colour or "ألوان" in colour), colour
    named = send(h, "المفرش")["reply"]
    assert "مفرش" in named and len(prices(named)) >= 2, named
    assert "مفرش" in send(h, "تعرف ايه لونه")["reply"]
    assert "مفرش" not in send(h, "شكراً، عجبني")["reply"]
    assert "مفرش" in send(h, "اهلا")["reply"]


def test_the_six_live_turns_in_one_conversation():
    """The sequence the wire ran: two requirement asks, then a list request straight after them (the list must
    not shrink to what the previous search returned), then praise and a colour question on the product it left
    in view."""
    h = her_store()
    winter = send(h, "عايز شتوي")["reply"]
    assert "مفيش عندنا" in winter and "الأقسام عندنا" in winter and "جنيه" not in winter, winter
    assert "صيفي" not in winter, ("a summer bag is not an answer to winter", winter)
    same = send(h, "عايز حاجة للشتا")["reply"]
    assert "مفيش عندنا" in same and "الأقسام عندنا" in same, same
    cheap = send(h, "عايز حاجة رخيصة")["reply"]
    assert "مفيش عندنا" in cheap and "الأقسام عندنا" in cheap and "جنيه" not in cheap, cheap
    listing = send(h, "خلاص اتكلم عن منتج تاني")["reply"]
    assert len(prices(listing)) >= 4, ("the previous turns must not shrink the list", listing)
    assert "؟" not in listing.rstrip(), listing
    praise = send(h, "حلو المفرش ده")["reply"]
    assert "مفرش" in praise, ("praise must land on the product she praised", praise)
    colour = send(h, "طيب لونه ايه")["reply"]
    assert "مفرش" in colour and ("لون" in colour or "ألوان" in colour), colour


def test_praise_right_after_the_requirement_answer_still_lands_on_the_product():
    """The leak that broke build 12: whatever answered the requirement turn must leave nothing behind, so the very
    next turn about the مفرش is still about the مفرش."""
    h = her_store()
    assert "مفيش عندنا" in send(h, "عايز شتوي")["reply"]
    praise = send(h, "حلو المفرش ده")["reply"]
    assert "مفرش" in praise, ("the requirement turn leaked into the next turn", praise)
    assert "شتوي" not in praise and "الأقسام" not in praise, praise


def _model_harness():
    """The same store, with the model-written sentence path enabled through the harness's scripted provider, so a
    turn the model answers is exercised too. This is the provider seam the test stack uses: groq first, then
    gemini; here the chain is scripted, so no network and no key."""
    from deployed_catalog import deployed_products
    from run_customer_corpus import BUSINESS_INFO
    h = OfflineHarness(ai_provider="gemini", gemini_api_key="offline-model-not-a-real-key")
    h.backend.products[1] = deployed_products(business=1)
    h.backend.business_info[1] = BUSINESS_INFO
    return h


def test_the_same_sequences_with_the_model_path_writing_the_sentence():
    """Both conversations again, with the sentence written by the model provider rather than the template, and the
    provider that answered each turn printed. A branch that only wins because the template wrote the reply is not
    a branch that survives the wire."""
    import logging
    rows = []
    logger = logging.getLogger("brandora.conversation")
    logger.setLevel(logging.INFO)

    class Collect(logging.Handler):
        def emit(self, record):
            message = record.getMessage()
            if message.startswith("turn "):
                rows.append(message)

    handler = Collect()
    handler.setLevel(logging.INFO)
    logger.addHandler(handler)

    h = _model_harness()
    turn1 = send(h, "عايز شتوي")["reply"]
    assert "مفيش عندنا" in turn1 and "الأقسام عندنا" in turn1 and "جنيه" not in turn1, turn1
    praise = send(h, "حلو المفرش ده")["reply"]
    assert "مفرش" in praise, ("the requirement turn leaked into the next turn", praise)
    colour = send(h, "طيب لونه ايه")["reply"]
    assert "مفرش" in colour and ("لون" in colour or "ألوان" in colour), colour
    listing = send(h, "خلاص اتكلم عن منتج تاني")["reply"]
    assert len(prices(listing)) >= 4, ("the list shrank after the earlier turns", listing)

    h = _model_harness()
    assert "مش لاقي" in send(h, "بكام محمد؟")["reply"]
    assert "أوصفلك" in send(h, "تقدر توصفهولي")["reply"]
    listing = send(h, "خلاص اتكلم عن منتج تاني")["reply"]
    assert len(prices(listing)) >= 4, listing
    budget = send(h, "معايا ١٣٠٠ جنيه")["reply"]
    assert prices(budget) and max(prices(budget)) <= 1300, budget
    assert "مفرش" in send(h, "حلو المفرش ده")["reply"]
    assert "مفرش" in send(h, "المفرش")["reply"]

    print("\nprovider that answered each turn:")
    for row in rows:
        source = row.split("reply_source=")[1].split()[0]
        understanding = row.split("understanding=")[1].split()[0]
        print(f"  reply_source={source:<16} understanding={understanding}")
    assert rows, "no capture line: the turn log is the only record of which provider wrote the reply"
    assert any("reply_source=groq_conversation" in row for row in rows), rows
    logger.removeHandler(handler)


def test_a_request_for_a_missing_product_is_not_a_complaint():
    """Live, "عايز حاجة مش موجودة" was answered "آسف على اللي حصل…" with a review flag - a not-found turn in the
    owner's inbox. The classifier is forced to COMPLAINT here, which is the live misclassification, and the turn
    must still answer as not-found with no review flag."""
    h = her_store()
    h.intent_replies["عايز حاجة مش موجودة"] = "COMPLAINT"
    response = send(h, "عايز حاجة مش موجودة")
    assert "مش لاقي" in response["reply"], response
    assert "آسف على اللي حصل" not in response["reply"], response
    assert response.get("requiresReview") is not True, ("a not-found turn must not raise a review flag", response)


def test_the_streak_reaches_three_and_hands_over():
    """Probe C: a list is productive and resets nothing, then three unproductive turns in a row. The third one
    hands her to the owner. The misrouted complaint turn is what silently broke this chain."""
    h = her_store()
    listing = send(h, "خلاص اتكلم عن منتج تاني")
    assert len(prices(listing["reply"])) >= 4, listing
    assert send(h, "عايز حاجة مش موجودة").get("requiresReview") is not True
    assert send(h, "مفيش حاجة تانية؟").get("requiresReview") is not True
    third = send(h, "طيب حاجة تالتة")
    assert third.get("requiresReview") is True, ("the third unproductive turn must hand over", third)
    assert "هحوّلك لصاحب المحل" in third["reply"], third


def test_praise_right_after_a_list_lands_on_the_product_she_named():
    """After a five-item list the carry is the list's first item. "حلو المفرش ده" names the مفرش, and named in the
    current message wins over the carry - on the praise branch too."""
    h = her_store()
    listing = send(h, "خلاص اتكلم عن منتج تاني")
    assert len(prices(listing["reply"])) >= 4, listing
    anchor = (listing.get("selection") or {}).get("productId")
    praise = send(h, "حلو المفرش ده")
    assert "مفرش" in praise["reply"], ("praise must follow the noun she named, not the list anchor", praise)
    # The product she praised becomes the product in view: the selection must not stay on the list's first item,
    # which is what made the next turn drift onto a product she never mentioned.
    praised = (praise.get("selection") or {}).get("productId")
    assert praised and praised != anchor, ("the list anchor must not stay selected", anchor, praised)
    colour = send(h, "طيب لونه ايه")
    assert "مفرش" in colour["reply"], ("and the product in view must be the one she praised", colour)
    assert (colour.get("selection") or {}).get("productId") == praised, colour
    # No silent failure on the praise turn: if it read the store, the read landed.
    import logging
    records = []

    class Collect(logging.Handler):
        def emit(self, record):
            message = record.getMessage()
            if message.startswith("turn ") and "praise_engaged" in message:
                records.append(message)

    logger = logging.getLogger("brandora.conversation")
    logger.setLevel(logging.INFO)
    handler = Collect()
    handler.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        h2 = her_store()
        send(h2, "خلاص اتكلم عن منتج تاني")
        send(h2, "حلو المفرش ده")
    finally:
        logger.removeHandler(handler)
    assert records, "the praise turn must log a capture line"
    read = records[-1].split("catalogue_read=")[1].split()[0]
    assert not read.startswith("failed"), ("a catalogue read failed on the praise turn", read)


def test_a_praise_never_resolves_to_a_product_she_did_not_name():
    """The live failure: after a list whose five items did not include the مفرش, "حلو المفرش ده" resolved to a
    product that WAS in the list. A resolver that returns its best guess instead of "nothing" is what answered her
    about طقم شموع. It must return nothing when her word is not a product's word."""
    from app.conversation_api import _named_product_in
    from deployed_catalog import deployed_products
    catalogue = deployed_products(business=1)
    others = [product for product in catalogue if "مفرش" not in (product.get("name") or "")]
    assert others, "the catalogue must have products other than the مفرش for this row to mean anything"
    assert _named_product_in("حلو المفرش ده", others) is None, (
        "a praise must not resolve to a product she did not name", _named_product_in("حلو المفرش ده", others))
    matched = _named_product_in("حلو المفرش ده", catalogue)
    assert matched is not None and "مفرش" in (matched.get("name") or ""), matched


def _a_line_in_view(h):
    """One line established the way a customer establishes it: the product, its size, then the count."""
    send(h, "عايز مفرش سرير")
    send(h, "مقاس 160×200")
    send(h, "١")
    return h


def test_a_total_reads_the_order_it_already_has():
    """P1: "مفيش إجمالي لسه، مفيش حاجة في الطلب" said while a line exists is a confident false statement about her
    own order."""
    h = _a_line_in_view(her_store())
    total = send(h, "اجمالي كام")["reply"]
    assert "مفيش إجمالي" not in total, total
    assert "مفرش" in total, total
    assert 1050.0 in prices(total), total


def test_a_bill_request_is_a_total_and_never_a_name():
    """HO-13 t4: "اكتبلي الحساب" was answered "تمام يا اكتبلي، الاسم اتسجل" - a bill read as her name."""
    h = _a_line_in_view(her_store())
    bill = send(h, "اكتبلي الحساب")["reply"]
    assert "يا اكتبلي" not in bill and "الاسم اتسجل" not in bill, bill
    assert "مفرش" in bill and 1050.0 in prices(bill), bill


def test_two_of_the_line_in_view_is_twice_its_price():
    """HO-03 t5 and "بكام الاتنين": two of the line is twice its price, with the line kept, not another product."""
    h = _a_line_in_view(her_store())
    two = send(h, "بكام الاتنين")["reply"]
    assert 2100.0 in prices(two), two
    assert "مفرش" in two, two


def test_a_total_with_partial_history_never_says_the_order_is_empty():
    """The live condition: the history page comes back partial, so the cart is not rebuilt from it. The total must
    still be about the line in view, and must never be a catalogue search for the word "الحساب"."""
    h = her_store()
    send(h, "عايز مفرش سرير")
    send(h, "مقاس 160×200")
    total = h.send(h.body("اجمالي كام", history_status="partial")).json()
    assert total.get("reply"), total
    assert "مفيش إجمالي" not in total["reply"], total
    assert "مش لاقي" not in total["reply"], total
    assert "مفرش" in total["reply"] and 1050.0 in prices(total["reply"]), total


def test_a_model_written_reply_cannot_move_the_product():
    """The live regression: her turn 9 "تعرف ايه لونه" came back as a sentence about إسورة ستانلس ستيل, a product she
    never named, and the selection was written from that sentence. The guard reads the sentence and the selection,
    not the rule that produced them, because a model-written reply carries no rule."""
    from dataclasses import dataclass, replace as dc_replace
    from app.conversation_api import _guard_reply_product
    from app.schemas.suggestions import CanonicalAiResponse
    from app.schemas.backend import SelectionRef
    from deployed_catalog import deployed_products

    @dataclass
    class FakeExecution:
        response: object

    @dataclass
    class FakeTurn:
        execution: FakeExecution

        @property
        def response(self):
            return self.execution.response

    catalogue = deployed_products(business=1)
    bed_sheet = next(p for p in catalogue if "مفرش" in (p.get("name") or ""))
    bracelet = next(p for p in catalogue if "ستانلس" in (p.get("name") or ""))

    def turn_about(product, reply):
        return FakeTurn(FakeExecution(CanonicalAiResponse.model_validate({
            "intent": "INQUIRY", "reply": reply, "requiresReview": False, "orderCandidate": None,
            "selection": {"productId": str(product.get("id")), "variantId": None}})))

    # A model sentence naming another product, with the selection moved onto it.
    fixed, rejected = _guard_reply_product(
        turn_about(bracelet, "إسورة ستانلس ستيل مطلية ذهب."), bed_sheet, catalogue, "تعرف ايه لونه",
        named_now=None, list_answer=False, listing_turn=False)
    assert rejected is True
    assert "مفرش" in fixed.execution.response.reply, fixed.execution.response.reply
    assert str(fixed.execution.response.selection.productId) == str(bed_sheet.get("id"))

    # The same sentence with the selection still on the مفرش: the words alone are enough to reject it.
    wrong_words = turn_about(bed_sheet, "إسورة ستانلس ستيل مطلية ذهب.")
    _, rejected_words = _guard_reply_product(
        wrong_words, bed_sheet, catalogue, "تعرف ايه لونه",
        named_now=None, list_answer=False, listing_turn=False)
    assert rejected_words is True

    # A handover is not a product answer and is never rewritten into one.
    handover = FakeTurn(FakeExecution(CanonicalAiResponse.model_validate({
        "intent": "OTHER", "reply": "هحوّلك لصاحب المحل.", "requiresReview": True, "orderCandidate": None})))
    _, rejected_handover = _guard_reply_product(
        handover, bed_sheet, catalogue, "طيب حاجة تالتة",
        named_now=None, list_answer=False, listing_turn=False)
    assert rejected_handover is False


def test_a_bare_follow_up_still_answers_about_the_product_in_view():
    """P2's exception, asserted BEFORE the not-found rule changes: a turn that names no product but has one in view
    is a product turn. "بكام" alone, "لونه ايه" and "المقاس التاني" must answer about the مفرش, never fall into
    whatever replaces the not-found line."""
    h = her_store()
    send(h, "عايز مفرش سرير")
    send(h, "مقاس 160×200")
    bare_price = send(h, "بكام")["reply"]
    assert "مفرش" in bare_price and prices(bare_price), bare_price
    colour = send(h, "لونه ايه")["reply"]
    assert "مفرش" in colour and ("لون" in colour or "ألوان" in colour), colour
    other_size = send(h, "المقاس التاني")["reply"]
    assert "مفرش" in other_size, other_size


def test_the_total_turn_stores_the_product_it_is_about():
    """The live drift: the total turn answered about the مفرش but stored the list's first item (طقم شموع) as the
    selection, so the next turn answered from a product she never chose. The reply was right and the state was
    wrong, which is exactly the kind of defect the reply text cannot show."""
    h = her_store()
    listing = send(h, "خلاص اتكلم عن منتج تاني")
    anchor = (listing.get("selection") or {}).get("productId")
    praise = send(h, "حلو المفرش ده")
    praised = (praise.get("selection") or {}).get("productId")
    assert praised and praised != anchor, (anchor, praised)
    total = send(h, "اجمالي كام")
    assert "مفرش" in total["reply"], total
    stored = (total.get("selection") or {}).get("productId")
    assert stored == praised, ("the total turn must store the product it is about", stored, praised, anchor)


def test_the_shop_classes_are_not_product_searches():
    """P2: the not-found line was the answer to 18 turns that never named a product. Each class now answers from
    what the store records, and none of them may fall into "مش لاقي حاجة في المتجر تطابق كلامك"."""
    cases = {
        "ينفع ادفع عند الاستلام؟": ("الدفع عند الاستلام", "الدفع الإلكتروني"),
        # A store that records no delivery says so; one that delivers inside Cairo and Giza says where it does
        # not. Both are a plain no, and neither may be a product search.
        "بتوصلوا اسكندرية؟": ("توصيل",),
        "انا في دبي": ("توصيل",),
        "هتيجي امتي": ("توصيل",),
        "فين مكانه": ("مش مسجلة",),
        "رقمه 88f2a1": ("88f2a1",),
        "هستنى": ("صاحب المحل",),
    }
    for message, expected in cases.items():
        h = her_store()
        reply = send(h, message)["reply"]
        assert "مش لاقي حاجة في المتجر" not in reply, (message, reply)
        assert ("غير متاح" in reply or "مش متاح" in reply or "مفيش توصيل" in reply
                or expected != ("توصيل",)), (message, reply)
        for fragment in expected:
            assert fragment in reply, (message, fragment, reply)
    # An order number is captured and handed over, never looked up as a product.
    h = her_store()
    number = send(h, "رقمه 88f2a1")
    assert number.get("requiresReview") is True, number
    # Waiting keeps her with the owner without raising a new flag.
    h = her_store()
    assert send(h, "هستنى").get("requiresReview") is not True


def test_a_complaint_is_acknowledged_by_its_own_subject():
    """P3: "آسف على اللي حصل. ممكن تقولي إيه المشكلة بالظبط؟" to a customer who has just said what the problem is
    reads like a machine. Each subject gets its own route, none of them promises an amount or a date, and all of
    them reach the owner."""
    cases = {
        "الشمعة اللي جبتها الشهر اللي فات ريحتها راحت": ("صورة", "رقم الطلب"),
        # A refund request on a store that records no return policy hands the terms to the owner rather than quoting
        # a window the shop never wrote. The subject stays its own: the amount is the owner's call.
        "عايزة فلوسي رجع": ("هسأل صاحب المحل", "صاحب المحل"),
        "الطلب لسه مجاش": ("رقم الطلب",),
        "مش عاجباني خالص": ("مش عاجبك",),
    }
    for message, expected in cases.items():
        h = her_store()
        response = send(h, message)
        reply = response["reply"]
        assert "إيه المشكلة بالظبط" not in reply, (message, reply)
        assert "مش لاقي حاجة في المتجر" not in reply, (message, reply)
        for fragment in expected:
            assert fragment in reply, (message, fragment, reply)
        assert response.get("requiresReview") is True, (message, response)


def test_the_answer_is_in_the_language_she_wrote_in():
    """The most machine-like thing the bot does: an English or franco question answered with an Arabic template.
    The product facts stay in the catalogue's own words; the sentence around them follows her."""
    h = her_store()
    send(h, "عايز مفرش سرير")
    send(h, "مقاس 160×200")
    english = send(h, "do you have it in white?")["reply"]
    assert "available" in english.lower() or "colour" in english.lower() or "color" in english.lower(), english
    assert "تحب" not in english and "المقاسات" not in english, english
    assert "مفرش" in english, ("the product stays the one in view", english)

    h = her_store()
    send(h, "عايز مفرش سرير")
    send(h, "مقاس 160×200")
    franco = send(h, "w fe maqasat eh")["reply"]
    # A franco size question is answered about the product in view, never with the not-found line.
    assert "مش لاقي حاجة في المتجر" not in franco, franco
    assert "مفرش" in franco and ("مقاس" in franco or "size" in franco.lower()), franco


def test_a_franco_or_english_size_reference_stays_on_the_product_in_view():
    """HO-03 t3 and t4, exact text: "el 160*200 de available?" answered with the gift set's out-of-stock line while
    the مفرش was in view, and the next turn repeated it. Both languages, both turns."""
    for question, follow in (("el 160*200 de available?", "tayeb law 3ayez 2 menha"),
                             ("is the 160x200 available?", "i'd like two of them")):
        h = her_store()
        send(h, "عايز مفرش سرير")
        send(h, "مقاس 160×200")
        first = send(h, question)
        assert "مفرش" in first["reply"], (question, first["reply"])
        assert "طقم شموع" not in first["reply"], (question, first["reply"])
        assert (first.get("selection") or {}).get("productId", "").startswith("f1b7013e"), first
        second = send(h, follow)
        assert "طقم شموع" not in second["reply"], (follow, second["reply"])
        assert (second.get("selection") or {}).get("productId", "").startswith("f1b7013e"), second


def test_a_recommendation_request_after_a_list_picks_from_it():
    """HO-02 t3: "ايه رايك" after a list got "رأيي في إيه بالظبط؟". A recommendation request picks one from what she
    was shown, with its real price."""
    h = her_store()
    listing = send(h, "خلاص اتكلم عن منتج تاني")["reply"]
    opinion = send(h, "ايه رايك")
    assert "رأيي في إيه" not in opinion["reply"], opinion
    assert prices(opinion["reply"]), ("a recommendation carries a real price", opinion)
    assert any(name in opinion["reply"] for name in ("إسورة", "شنطة", "مفرش", "شمعة", "مكرمية", "طقم")), opinion
    assert prices(listing), listing


def test_taking_one_starts_the_order_instead_of_repeating_the_sizes():
    """HO-04 t5: "great, i'll take one" re-asked the size and asked for no order details. With a product in view
    that is the start of an order, and an order needs a name, a phone, a quantity and a delivery or pickup."""
    h = her_store()
    send(h, "عايز مفرش سرير")
    send(h, "مقاس 160×200")
    take = send(h, "great, i'll take one")["reply"]
    lowered = take.lower()
    assert "name" in lowered or "اسمك" in take, take
    assert "mobile" in lowered or "موبايل" in take, take
    assert "cairo" in lowered or "القاهرة" in take, take
    assert "120×180" not in take, ("it must not repeat the size list", take)


def test_ho03_four_turns_in_order():
    """The exact HO-03 sequence that broke on the wire, including the dead-end turn in the middle. A green row that
    starts with the product already in view does not describe this, which is why it has to be the four turns."""
    h = her_store()
    first = send(h, "3ayez a3raf el bed sheet el crochet be kam")["reply"]
    assert "مفرش" in first and len(prices(first)) >= 2, first
    second = send(h, "w fe maqasat eh")["reply"]
    assert "مش لاقي حاجة في المتجر" not in second, second
    assert "مفرش" in second, second
    third = send(h, "el 160*200 de available?")
    assert "مفرش" in third["reply"], third["reply"]
    assert "طقم شموع" not in third["reply"], ("it must not fall back to another product", third["reply"])
    assert "out of stock" not in third["reply"].lower() or "160×200" in third["reply"], third["reply"]
    assert (third.get("selection") or {}).get("productId", "").startswith("f1b7013e"), third
    fourth = send(h, "tayeb law 3ayez 2 menha")
    assert "طقم شموع" not in fourth["reply"], fourth["reply"]
    assert (fourth.get("selection") or {}).get("productId", "").startswith("f1b7013e"), fourth


def test_an_order_number_is_captured_even_when_it_looks_like_a_phone():
    """Wire: "طلبي رقم 12345" -> "رقم الموبايل اللي كتبته ناقص". The phone branch was winning over the order one."""
    h = her_store()
    response = send(h, "طلبي رقم 12345")
    assert "12345" in response["reply"], response["reply"]
    assert "الموبايل" not in response["reply"], response["reply"]
    assert response.get("requiresReview") is True, response


def test_a_return_request_flags_and_a_policy_question_does_not():
    """Wire: "عايزة أرجّع وأسترد فلوسي" answered correctly but with no flag, because it fell on the policy side."""
    h = her_store()
    request = send(h, "عايزة أرجّع وأسترد فلوسي")
    assert request.get("requiresReview") is True, request
    # This store records no return policy. The reply used to quote a copy of the shop's own sentence ("14 يوم") that
    # the owner could not correct and that would go stale the day she changed her terms. Where the record is empty
    # the handoff is the answer.
    assert "هسأل صاحب المحل" in request["reply"], request
    h = her_store()
    policy = send(h, "سياسة الاسترجاع ايه؟")
    assert policy.get("requiresReview") is not True, policy
    assert "هسأل صاحب المحل" in policy["reply"], policy


def test_an_english_question_gets_one_english_sentence():
    """Wire: "do you have it in white?" -> "That option isn't available here, and Available: المقاس: ..." - the right
    product with two fragments glued together."""
    h = her_store()
    send(h, "عايز مفرش سرير")
    send(h, "مقاس 160×200")
    reply = send(h, "do you have it in white?")["reply"]
    for arabic_template in ("المقاس", "المتاح", "تحب", "أنهي", "الرايحة"):
        assert arabic_template not in reply, (arabic_template, reply)
    assert "مفرش" in reply, reply


def test_a_greeting_run_on_is_greeted_and_never_a_product_search():
    """HO-02 t1: "مساءالخيركنت عايزةاسألعنتكموشكرا" answered with the not-found line. A greeting written as one run-on
    word is still a greeting."""
    h = her_store()
    reply = send(h, "مساءالخيركنت عايزةاسألعنتكموشكرا")["reply"]
    assert "مش لاقي" not in reply, reply
    assert "أهلاً" in reply or "اهلا" in reply, reply


def test_a_run_on_message_carries_its_budget():
    """HO-02 t2: a run-on with a 200 budget answered with a three-item dump that ignored it."""
    h = her_store()
    reply = send(h, "اناعايزةشنطةكروشيهللبحرومعاياهاديةلصحبتيوميزانيتيمشكبيرةيعنيحواليميتين")["reply"]
    assert "200" in reply, reply
    assert prices(reply) and max(prices(reply)) <= 200, reply


def test_a_size_question_gives_the_sizes_with_their_prices():
    """HO-03 t3: "w fe maqasat eh" answered with the sizes and no prices."""
    h = her_store()
    send(h, "عايز مفرش سرير")
    send(h, "مقاس 160×200")
    reply = send(h, "w fe maqasat eh")["reply"]
    assert "120×180" in reply and "160×200" in reply, reply
    assert 850.0 in prices(reply) and 1050.0 in prices(reply), reply


def test_a_photo_request_is_answered_as_a_photo_request():
    """HO-02 t5: "خلاص ابعتيلي صورتها" answered as a product question."""
    h = her_store()
    reply = send(h, "خلاص ابعتيلي صورتها")["reply"]
    assert "مش واضح" not in reply and "تقصد أنهي منتج" not in reply, reply
    assert "صور" in reply, reply


def test_a_recommendation_stays_inside_the_stated_budget():
    """HO-02 t3: a 280 gift set recommended to a beach-bag customer with a 200 budget. A budget on the table is a
    limit on the recommendation, not a decoration on the list."""
    h = her_store()
    send(h, "اناعايزةشنطةكروشيهللبحرومعاياهاديةلصحبتيوميزانيتيمشكبيرةيعنيحواليميتين")
    opinion = send(h, "ايه رايك")["reply"]
    assert prices(opinion), ("a recommendation carries a price", opinion)
    assert max(prices(opinion)) <= 200, ("the recommendation must fit the budget", opinion)


def test_the_recommendation_comes_from_the_list_she_was_shown_and_stays_in_budget():
    """Wire: after the 200-budget list, "ايه رايك" recommended an 850 bed sheet and claimed it was "من اللي شوفتيه".
    The recommendation must come from the products actually in the previous list, inside any stated budget."""
    h = her_store()
    listing = send(h, "اناعايزةشنطةكروشيهللبحرومعاياهاديةلصحبتيوميزانيتيمشكبيرةيعنيحواليميتين")["reply"]
    assert "200" in listing and max(prices(listing)) <= 200, listing
    opinion = send(h, "ايه رايك")["reply"]
    assert prices(opinion), ("a recommendation carries a price", opinion)
    assert max(prices(opinion)) <= 200, ("it must stay inside the budget", opinion)
    # The product it names must be one that was in the list.
    named = [name.split()[0] for name in (
        "إسورة خرز أحجار ستايل بوهو", "سلسلة مفاتيح مكرمية صغيرة", "شمعة معطرة في كوب سيراميك",
        "إسورة خرز ملون هاند ميد", "شمعة صويا معطرة في برطمان", "طقم شموع هدايا معطرة") if name.split()[0] in listing]
    assert any(token in opinion for token in named), ("it must name a product from the list", opinion, listing)
    assert "مفرش" not in opinion, ("the bed sheet was not in that list", opinion)


# The branches built from Arabic customer text, asked in English. Each was specified from Arabic and, before these
# rows, a pattern written with ة or ؤ could not match normalised text at all, so an English or franco customer
# reached the branch only by luck. One row per branch, in the register that used to miss it.
def test_an_english_customer_taking_the_offer_starts_the_order_on_it():
    """HO-04: after a recommendation of one product, "great, i'll take one" is an acceptance of it. Asking her to
    name the product again loses the thing she was just shown."""
    h = her_store()
    assert "EGP" in send(h, "do you have the big bed sheet?")["reply"]
    taken = send(h, "great, i'll take one")
    assert "مفرش" in taken["reply"], taken
    assert "which product" not in taken["reply"].lower(), taken


def test_an_english_price_objection_holds_the_price_and_says_handmade():
    h = her_store()
    send(h, "how much is the mesh bag?")
    reply = send(h, "275 is too much")["reply"]
    assert "handmade" in reply.lower() or "مصنوع" in reply, reply
    assert "sorry" not in reply.lower(), reply


def test_an_english_payment_question_answers_payment():
    h = her_store()
    reply = send(h, "can i pay on delivery?")["reply"]
    assert "Cash on delivery" in reply or "cash on delivery" in reply, reply
    assert "مش لاقي" not in reply, reply


def test_an_english_complaint_about_reply_speed_is_acknowledged_without_an_order():
    h = her_store()
    reply = send(h, "why are you so slow to reply?")["reply"]
    assert "order number" not in reply.lower(), reply
    assert "مش لاقي" not in reply, reply


def test_an_english_vague_opener_asks_one_narrowing_question():
    h = her_store()
    reply = send(h, "i want something nice")["reply"]
    assert "gift" in reply.lower() or "budget" in reply.lower(), reply
    assert "مش لاقي" not in reply, reply


def test_an_english_gift_wrap_question_hands_over_instead_of_listing_products():
    h = her_store()
    reply = send(h, "do you gift wrap?")["reply"]
    assert "جنيه" not in reply or "gift wrap" in reply.lower(), reply


def test_the_stored_return_policy_is_quoted_word_for_word():
    """Her store records "الاسترجاع خلال 14 يوم بشرط إن المنتج بحالته." - the answer is that sentence, and no
    condition the shop never wrote."""
    h = her_store()
    h.backend.business_info[1]["settings"] = dict(
        h.backend.business_info[1]["settings"],
        returnPolicy="الاسترجاع خلال 14 يوم بشرط إن المنتج بحالته.")
    reply = send(h, "سياسة الاسترجاع ايه؟")["reply"]
    assert "الاسترجاع خلال 14 يوم بشرط إن المنتج بحالته" in reply, reply
    assert "من الاستلام" not in reply, reply


def test_no_reply_invents_a_return_condition():
    """The complaint rows keep the owner-decides line; they do not add "من الاستلام" to a policy that has none."""
    h = her_store()
    for message in ("سياسة الاسترجاع ايه؟", "لو المقاس مش عاجبني ارجعه؟", "عايزة أرجّع المنتج"):
        reply = send(h, message)["reply"]
        assert "من الاستلام" not in reply, (message, reply)


def test_a_confirmation_prefix_is_not_added_to_a_product_answer():
    """"قصدك X؟" in front of a right answer reads as the assistant guessing, and it rewrites a turn whose sizes
    and prices were already correct."""
    h = her_store()
    reply = send(h, "ok. and how much is the big bed sheet in english please")["reply"]
    assert not reply.startswith("قصدك"), reply


def test_a_one_word_answer_answers_the_question_the_bot_just_asked():
    """The wire row, as five turns in order: the scent question is asked by the assistant, and "vanilla" is the
    answer to it. A one-word answer after our own question is never a fresh product search - that is the general
    rule, and "2" answering a quantity question is the same rule."""
    h = her_store()
    send(h, "بكام طقم الشموع؟")
    send(h, "ايه رايك")
    asked = send(h, "great, i will take one")
    assert "which scent" in asked["reply"].lower(), asked
    answered = send(h, "vanilla")
    assert "which product" not in answered["reply"].lower(), answered
    assert "فانيليا" in answered["reply"], answered
    counted = send(h, "2")
    assert "which product" not in counted["reply"].lower(), counted
    assert "مش لاقي" not in counted["reply"], counted


def test_a_bill_request_is_answered_with_the_right_figure():
    """Exact numbers, not a total-shaped reply. She chose 160×200 at 1050, so two is 2100; a build that billed
    the 850 line passed a "must contain a total" gate and was wrong by 400 EGP."""
    h = her_store()
    send(h, "عايز مفرش سرير")
    send(h, "مقاس 160×200")
    send(h, "هاخد 2")
    bill = send(h, "اكتبلي الحساب")["reply"]
    assert "2100" in bill, bill
    assert "1700" not in bill and "850" not in bill, bill
    for banned in ("مفيش إجمالي", "لسه مفيش", "no total yet"):
        assert banned not in bill, bill


def test_the_variant_she_chose_survives_the_count_turn():
    """The Backend's lastSelection can come back with a null variantId on the count turn. The line still knows
    which variant she picked, and the price must come from it, never from another variant of the same product."""
    h = her_store()
    send(h, "عايز مفرش سرير")
    chosen = send(h, "مقاس 160×200")
    assert (chosen.get("selection") or {}).get("variantId"), chosen
    counted = send(h, "هاخد 2")
    assert (counted.get("selection") or {}).get("variantId") == (chosen.get("selection") or {}).get("variantId"), counted
    assert "2100" in counted["reply"], counted
    assert "1700" not in counted["reply"] and "850" not in counted["reply"], counted


def test_three_single_line_totals_are_the_right_figures():
    """The three totals the wire already gets right, written with their numbers so a future build cannot pass
    them with a wrong one: the mesh bag at 275 twice is 550, two ceramic candles at 190 is 380, three keychains
    at 65 is 195."""
    h = her_store()
    send(h, "بكام الشنطة الشبك")
    assert "550" in send(h, "هاخد 2")["reply"]
    h = her_store()
    send(h, "بكام شمعة السيراميك")
    assert "380" in send(h, "هاخد اتنين")["reply"]
    h = her_store()
    send(h, "بكام سلسلة مفاتيح مكرمية")
    assert "195" in send(h, "هاخد 3")["reply"]


def test_naming_a_colour_that_exists_never_gets_a_refusal():
    """Intent, not wording: when she names a colour the product has, the reply names that colour with its price and
    never refuses it - and never lists the same colour as the alternative to itself."""
    h = her_store()
    send(h, "بكام شنطة كروشيه شبك صيفي؟")
    reply = send(h, "عايز البيج")["reply"]
    assert "بيج" in reply, reply
    assert "مش موجود" not in reply and "مش متاح" not in reply, reply
    assert "275" in reply, reply


def test_a_payment_detail_question_is_never_answered_with_a_total():
    """The mirror of the money bug: "ابعتلي رقم الحساب" asks where to send the money, and a total answers a
    question she did not ask. It must answer payment and carry no order total."""
    h = her_store()
    send(h, "بكام الشنطة الشبك")
    reply = send(h, "ابعتلي رقم الحساب")["reply"]
    assert "الدفع" in reply or "cash" in reply.lower(), reply
    assert "إجمالي" not in reply and "اجمالي" not in reply, reply
    assert "275" not in reply, reply


def test_a_bill_request_does_not_answer_payment():
    h = her_store()
    send(h, "بكام الشنطة الشبك")
    reply = send(h, "اكتبلي الحساب")["reply"]
    assert "275" in reply, reply
    assert "الدفع" not in reply, reply


def test_send_me_that_one_keeps_the_product_and_moves_the_order_on():
    """HO-24's last turn: "ابعت" with a product on screen is "send me that one", not an unknown message."""
    h = her_store()
    send(h, "بكام شمعة الصويا")
    reply = send(h, "ابعت")["reply"]
    assert "شمعة" in reply, reply
    assert "معلش مش فاهم" not in reply, reply
    assert "220" in reply or "240" in reply, reply


def test_no_reply_adds_a_condition_to_the_stored_policy():
    """The model path put "من الاستلام" back into the return sentence after the engine had stopped saying it.
    The guard rejects a rewrite that adds it, and every engine wording quotes the shop's own sentence."""
    from app.chat.humanize import guard
    stored = "الاسترجاع خلال 14 يوم بشرط إن المنتج بحالته."
    assert guard(stored, "الاسترجاع خلال 14 يوم من الاستلام، بشرط إن المنتج بحالته.") == "invented_policy_condition"
    assert guard(stored, stored) is None
    h = her_store()
    for message in ("يعني ارميها؟", "عايزة فلوسي رجع", "سياسة الاسترجاع ايه؟"):
        reply = send(h, message)["reply"]
        assert "من الاستلام" not in reply, (message, reply)


def test_a_two_line_total_is_itemised_and_sums_its_lines():
    """Intent, not string: with two items in the draft, a total request must name both lines with their prices and
    one total equal to their sum. The bed sheet is 850 × 2 and the soy candle 220 × 1, so the total is 1920."""
    h = her_store()
    send(h, "عايزة مفرش سرير مقاس 120")
    send(h, "٢")
    send(h, "وكمان شمعة صويا فانيليا")
    reply = send(h, "اجمالي كام")["reply"]
    assert "مفرش" in reply and "شمعة" in reply, reply
    assert "1700" in reply and "220" in reply, reply
    assert "1920" in reply, reply
    assert "مفيش إجمالي" not in reply and "لسه مفيش" not in reply, reply


def test_a_two_line_bill_is_itemised_and_sums_its_lines():
    h = her_store()
    send(h, "عايزة مفرش سرير مقاس 120")
    send(h, "٢")
    send(h, "وكمان شمعة صويا فانيليا")
    reply = send(h, "اكتبلي الحساب")["reply"]
    assert "مفرش" in reply and "شمعة" in reply, reply
    assert "1920" in reply, reply


def test_a_stock_count_we_were_not_given_is_not_asserted():
    """HO-27 asserted "المتاح منها 3 بس" about a product whose variants record no such count, and contradicted its
    own size answer two turns later. A count we were not given is a promise the shop cannot keep."""
    from app.conversation_api import _invented_stock_count
    h = her_store()
    product = next(iter(h.backend.products[1]))
    assert _invented_stock_count("الكمية اللي طلبتيها المتاح منها 3 بس، تحبي أقللها؟", product) is True
    # A reply with no count at all is never touched.
    assert _invented_stock_count("المنتج متاح دلوقتي، تحبي تكمل؟", product) is False
    # A count the catalogue does record is not an invention: the guard only fires on a number it cannot find.
    assert _invented_stock_count("المتاح منها 3 بس، تحبي أقللها؟",
                                 {"variants": [{"trackInventory": True, "stockQuantity": 3}]}) is False


def test_an_invented_size_is_not_asserted():
    """HO-27 invented "المقاس 18 مش متاحة" for a product whose sizes are 40×60 and 60×80. An unavailable size is
    answered from the declared list, never from a number we made up, and a declared size is left untouched."""
    from app.conversation_api import _invented_size
    product = {"options": {"المقاس": ["40×60 سم", "60×80 سم"]}}
    assert _invented_size("المقاس 18 مش متاحة، تحب تشوف مقاس تاني؟", product) is True
    assert _invented_size("مقاس 40×60 متاح بـ850 جنيه", product) is False
    assert _invented_size("المنتج متاح، تحب تكمل؟", product) is False
    # A product with no size option at all is never touched.
    assert _invented_size("المقاس 18 مش متاحة", {"options": {}}) is False


def test_a_definite_out_of_stock_stays_definite():
    """Zero is a number the catalogue holds: "طقم شموع" has 0 on both scent variants, and a reply that says it is
    out of stock must never be rewritten into "the quantity isn't recorded"."""
    from app.conversation_api import _invented_stock_count
    product = {"variants": [{"trackInventory": True, "stockQuantity": 0},
                            {"trackInventory": True, "stockQuantity": 0}]}
    assert _invented_stock_count("المتاح منها 0 بس، مش متاح دلوقتي.", product) is False


def test_a_number_that_is_a_declared_size_is_a_size_not_a_count():
    """HO-27's wire: 16 and 18 are the bracelet's sizes. "يعني 16 ينفع لايد كبيرة" must answer size 16 with its
    price and ask the count, never read 16 as sixteen bracelets and compare it against a stock of 3."""
    h = her_store()
    listed = send(h, "مقاس الاسورة الستانلس بيتظبط؟")
    assert "16" in listed["reply"] and "18" in listed["reply"], listed
    asked = send(h, "يعني 16 ينفع لايد كبيرة")
    assert "16" in asked["reply"], asked
    assert "3840" not in asked["reply"] and "الكمية اللي طلبتيها" not in asked["reply"], asked
    assert "مش متاحة" not in asked["reply"], asked


def test_an_out_of_area_customer_gets_the_refusal_and_never_a_delivery_fee():
    """HO-04 (Alexandria) and HO-09 (Mansoura): the plain refusal, the area that does exist, the pickup
    alternative - and the recorded delivery fee must not appear in an out-of-area customer's turn."""
    for place in ("اسكندرية", "المنصورة", "دبي"):
        h = her_store()
        h.backend.business_info[1]["settings"] = dict(h.backend.business_info[1]["settings"],
                                                      deliveryEnabled=True, deliveryFee=50)
        reply = send(h, f"بتوصلوا {place}؟")["reply"]
        assert "مفيش توصيل" in reply, reply
        assert "القاهرة والجيزة" in reply, reply
        assert "الفرع" in reply, reply
        assert "50" not in reply, reply
        assert "لـال" not in reply, reply


def test_the_preposition_joins_the_name_the_way_arabic_writes_it():
    """A name carrying the article takes a joined ل and drops the article's alif; any other name keeps the
    separated form. This is a join rule, not a special case for one city."""
    from app.nlu import with_lam
    assert with_lam("المنصورة") == "للمنصورة"
    assert with_lam("القاهرة") == "للقاهرة"
    assert with_lam("الكويت") == "للكويت"
    assert with_lam("اسكندرية") == "لـاسكندرية"
    assert with_lam("دبي") == "لـدبي"
    # Both spellings of the same city read correctly in a sentence.
    for place, joined in (("المنصورة", "مفيش توصيل للمنصورة"), ("اسكندرية", "مفيش توصيل لـإسكندرية")):
        h = her_store()
        h.backend.business_info[1]["settings"] = dict(h.backend.business_info[1]["settings"],
                                                      deliveryEnabled=True, deliveryFee=50)
        reply = send(h, f"بتوصلوا {place}؟")["reply"]
        assert joined in reply, reply


def test_why_do_you_not_deliver_gets_the_owners_reason():
    """The honest reason is the owner's own delivery area, not a courier policy and not the not-found line."""
    h = her_store()
    send(h, "بتوصلوا المنصورة؟")
    reply = send(h, "ليه مش بتوصلوا")["reply"]
    assert "القاهرة والجيزة" in reply, reply
    assert "مش لاقي" not in reply, reply
    assert "صاحب المحل" in reply, reply


def test_the_pinned_line_survives_a_contentless_follow_up_and_opens_the_order():
    """HO-14, the whole sequence from the first product turn: beige binds, "كام بقى" keeps that line, and
    "ماشي هاتها" opens the order for the same item at its own price instead of searching for another product."""
    h = her_store()
    send(h, "عايزة اسورة خرز احجار")
    send(h, "البني")
    send(h, "خلاص غيرها خليها الملونة")
    bound = send(h, "لا استنى خليها الاحجار البيج")["reply"]
    assert "البيج" in bound and "180" in bound, bound
    kept = send(h, "كام بقى")["reply"]
    assert "180" in kept, kept
    assert "إسورة خرز أحجار" in kept, kept
    opened = send(h, "ماشي هاتها")["reply"]
    assert "إسورة خرز أحجار" in opened, opened
    assert "180" in opened, opened
    assert "تقصد أنهي منتج" not in opened, opened
    assert "ستانلس" not in opened, opened
    assert "مفرش" not in opened, opened
    assert "اسمك" in opened, opened


def test_a_take_it_confirmation_opens_the_line_in_view_not_a_new_search():
    """HO-01: lavender was chosen, and "تمام هاخدها" opens that candle at its own price."""
    h = her_store()
    send(h, "عندكو شمع")
    send(h, "بكام الشمعه الصويا")
    send(h, "لا خليها لافندر")
    opened = send(h, "تمام هاخدها")["reply"]
    assert "شمعة صويا" in opened, opened
    assert "240" in opened, opened
    assert "تقصد أنهي منتج" not in opened, opened
    assert "اسمك" in opened, opened


def test_a_product_named_mid_draft_owns_the_next_turn():
    """HO-30, from the first product turn: "و شنطة شبك بيج" prices the bag, and the bare "البيج" after it is the
    bag's colour, not a bed-sheet size. The turn that names a product must leave that product as the line in view."""
    h = her_store()
    send(h, "عايزة مفرش 120")
    named = send(h, "و شنطة شبك بيج")["reply"]
    assert "275" in named, named
    assert "شنطة" in named or "البيج" in named, named
    after = send(h, "البيج")["reply"]
    assert "شنطة" in after, after
    assert "275" in after, after
    assert "الاختيار ده مش موجود" not in after, after
    assert "مقاس" not in after, after
    counted = send(h, "2")["reply"]
    assert "550" in counted, counted
    assert "شنطة" in counted, counted


def test_the_rebind_does_not_depend_on_the_option_arriving_with_the_name():
    """The same row with the colour named a turn later: "و شنطة شبك" then "بيج"."""
    h = her_store()
    send(h, "عايزة مفرش 120")
    named = send(h, "و شنطة شبك")["reply"]
    assert "شنطة" in named, named
    assert "275" in named, named
    chosen = send(h, "بيج")["reply"]
    assert "شنطة" in chosen, chosen
    assert "275" in chosen, chosen
    assert "مقاس" not in chosen, chosen


def test_a_deferral_names_the_product_it_is_deferring_from():
    """A second product named mid-draft is set aside by name: the sentence says which item she is finishing and
    which one waits, renders with single spaces, and never leaves a bare "الأول" with no product in it."""
    h = her_store()
    send(h, "عايزة اسورة ستانلس")
    reply = send(h, "و شنطة شبك بيج")["reply"]
    assert "خلينا نكمل إسورة ستانلس ستيل مطلية ذهب" in reply, reply
    assert "نضيف شنطة كروشيه شبك صيفي" in reply, reply
    assert "  " not in reply, reply
    assert "نكمل  الأول" not in reply, reply
    assert "275" in reply, reply


def test_a_size_typed_in_arabic_indic_digits_is_the_same_size():
    """The price stages were dead for months because a local name shadowed their function. This row is the gap
    that hid: a size typed ١٨ has to match the recorded 18 and come back with its price."""
    h = her_store()
    send(h, "عايزة اسورة ستانلس")
    answered = send(h, "مقاس ١٨")["reply"]
    assert "18" in answered, answered
    assert "240" in answered, answered
    assert "مش مسجل" not in answered, answered
    # And a size the catalogue does not hold still comes back as the recorded list, never invented.
    h2 = her_store()
    send(h2, "عايزة مفرش 120")
    missing = send(h2, "مقاس ٦٠×٨٠")["reply"]
    assert "120×180" in missing and "160×200" in missing, missing
    assert "60×80 بـ" not in missing, missing


def test_a_size_answer_carries_its_recorded_price():
    """The bare-size stage adds the price to a size answer; a size named with no price beside it was the shape
    that survived while the stage was dead."""
    h = her_store()
    send(h, "عايزة اسورة ستانلس")
    for size, price in (("مقاس 16", "240"), ("مقاس 18", "240")):
        answered = send(h, size)["reply"]
        assert price in answered, answered


def test_a_phone_number_is_never_read_as_a_size():
    """A checkout detail must not become a size question. The size matcher once had an optional separator, and
    "01015193700" matched as "مقاس 010×151"; this row exists so that widening the matcher again fails here first."""
    h = her_store()
    send(h, "عايزة مفرش 120")
    answered = send(h, "01015193700")["reply"]
    assert "مقاس 010" not in answered, answered
    assert "×" not in answered or "120×180" in answered or "160×200" in answered, answered
    # And the size matcher still works for a real size after the guard.
    real = send(h, "مقاس 120×180")["reply"]
    assert "850" in real, real


def test_one_question_per_reply_across_the_product_and_option_shapes():
    """The bot read like a form because two questions arrived joined by a full stop. One question per reply, and
    the options, their prices and the sizes all stay as information."""
    # "عايزة مفرش 120" names the 120×180 size by its number alone, so it is priced and the other size is not
    # offered: the row asserted both prices when the number settled nothing.
    shapes = [("عايزة مفرش 120", ("850",)),
              ("عايزة اسورة خرز احجار", ("180", "190")),
              ("عايزة شمعة صويا", ("220", "240")),
              ("عايزة اسورة ستانلس", ("240",))]
    for opening, prices in shapes:
        h = her_store()
        reply = send(h, opening)["reply"]
        assert reply.count("؟") == 1, (opening, reply)
        for price in prices:
            assert price in reply, (opening, price, reply)
        assert "مقاس" in reply or "لون" in reply or "رايحة" in reply, reply


def test_one_question_per_reply_through_the_order_turns():
    """The count turn, the name-and-phone turn and the delivery-or-pickup turn each ask exactly one thing."""
    h = her_store()
    send(h, "عايزة اسورة ستانلس")
    send(h, "مقاس 16")
    counted = send(h, "2")["reply"]
    assert counted.count("؟") == 1, counted
    assert "480" in counted, counted
    assert "اسمك" in counted, counted


def test_the_name_and_phone_turn_keeps_the_delivery_or_pickup_choice():
    """One question, and the choice the store offers is the question: "تمام يا محمد، الاسم اتسجل. رقم موبايلك..."
    then, once the number is in, the delivery-or-pickup choice - never a street address that presumes delivery."""
    h = her_store()
    send(h, "عايزة اسورة ستانلس")
    send(h, "مقاس 16")
    send(h, "2")
    named = send(h, "محمد")["reply"]
    assert named.count("؟") == 1, named
    assert "الاسم اتسجل" in named, named
    phone = send(h, "01015193700")["reply"]
    assert phone.count("؟") == 1, phone
    assert "الفرع" in phone, phone
    assert "توصيل" in phone, phone
    assert "عنوان التوصيل بالتفصيل" not in phone, phone


def test_the_address_is_asked_after_delivery_and_skipped_for_pickup():
    """The choice decides the next question: delivery asks for the address, pickup never does and never claims one."""
    delivery = her_store()
    delivery.backend.business_info[1]["settings"] = dict(delivery.backend.business_info[1]["settings"],
                                                         deliveryEnabled=True, deliveryFee=50)
    for message in ("عايزة اسورة ستانلس", "مقاس 16", "2", "محمد", "01015193700", "توصيل"):
        asked = send(delivery, message)["reply"]
    # The row asserts the question mark and the address words in the same reply: three builds passed the sentence
    # somewhere else and failed here, so a fourth cannot pass by moving it.
    assert "العنوان" in asked, asked
    assert "؟" in asked, asked
    assert asked.count("؟") == 1, asked
    pickup = her_store()
    for message in ("عايزة اسورة ستانلس", "مقاس 16", "2", "محمد", "01015193700", "استلم من الفرع"):
        answered = send(pickup, message)["reply"]
    assert "هتستلم من الفرع" in answered, answered
    assert "العنوان اتسجل" not in answered, answered


def test_an_address_outside_the_area_is_refused_at_checkout_and_never_summarised():
    """The headline row: a full checkout sequence ending in an Alexandria address must refuse the delivery and offer
    pickup, and must not print an order summary for an address the store cannot serve. Cairo completes normally."""
    outside = her_store()
    outside.backend.business_info[1]["settings"] = dict(outside.backend.business_info[1]["settings"],
                                                        deliveryEnabled=True, deliveryFee=50)
    for message in ("عايزة اسورة ستانلس", "مقاس 16", "2", "محمد", "01015193700", "توصيل"):
        send(outside, message)
    refused = send(outside, "مقيم في إسكندرية، سموحة")["reply"]
    assert "مفيش توصيل" in refused, refused
    assert "الفرع" in refused, refused
    assert "ملخص طلبك" not in refused, refused

    inside = her_store()
    inside.backend.business_info[1]["settings"] = dict(inside.backend.business_info[1]["settings"],
                                                       deliveryEnabled=True, deliveryFee=50)
    for message in ("عايزة اسورة ستانلس", "مقاس 16", "2", "محمد", "01015193700", "توصيل"):
        send(inside, message)
    done = send(inside, "مقيم في الجيزة، الدقي")["reply"]
    assert "ملخص طلبك" in done, done
    assert "مفيش توصيل" not in done, done


def test_a_confirmation_pins_the_variant_it_confirmed():
    """HO-05: "اها هي دي" confirms the hanger at 450 and the selection must carry that variant, so the follow-up
    "بكام" answers 450 for the small one instead of re-opening the size list."""
    h = her_store()
    send(h, "عايزة حاجة تكون حلوة")
    send(h, "مش عارفة اسمها بالظبط")
    send(h, "هي بتتعلق على الحيطة")
    confirmed = send(h, "اها هي دي")
    assert (confirmed.get("selection") or {}).get("variantId"), confirmed
    answered = send(h, "بكام")["reply"]
    assert "450" in answered, answered
    assert "650" not in answered, answered
    assert "تحب أنهي المقاس" not in answered, answered
    assert "كام قطعة" in answered, answered


def test_a_price_only_question_answers_for_the_item_in_view_after_every_confirmation_shape():
    """The confirmation shapes that could leave the line unpinned: a bare "تمام", a confirmation after a switch,
    and two products in play. Each is followed by "بكام", which must answer one item at its own price."""
    bare = her_store()
    send(bare, "عايزة اسورة ستانلس")
    send(bare, "تمام")
    answered = send(bare, "بكام")["reply"]
    # Nothing was chosen on that shape, so the answer is the choice, never a single figure for a size she has not
    # picked: both sizes are 240 here, and a bed sheet's two sizes are not the same price.
    assert "240" in answered, answered
    assert "مقاس" in answered, answered

    switched = her_store()
    send(switched, "عايزة اسورة خرز احجار")
    send(switched, "البني")
    send(switched, "لا استنى خليها البيج")
    send(switched, "تمام")
    after_switch = send(switched, "بكام")["reply"]
    assert "180" in after_switch, after_switch
    assert "تحب أنهي لون" not in after_switch, after_switch

    two = her_store()
    send(two, "عايزة مفرش 120")
    send(two, "و شنطة شبك بيج")
    send(two, "تمام")
    in_play = send(two, "بكام")["reply"]
    assert "275" in in_play, in_play
    assert "850" not in in_play, in_play


def test_a_colour_question_is_not_a_price_question():
    """The trigger is price-and-nothing-else. These two messages broke a wider version of it and must keep their
    answers: the colour list, and the quantity."""
    h = her_store()
    colours = send(h, "عندكم ألوان تانية في شنطة عباد الشمس؟")["reply"]
    assert "أصفر" in colours or "اصفر" in colours, colours
    assert "أوف وايت" in colours, colours
    h2 = her_store()
    quantity = send(h2, "عايزة اتنين شنطة عباد الشمس")["reply"]
    assert "لون" in quantity or "اللون" in quantity, quantity


def test_a_total_never_claims_to_be_the_order_total_while_a_line_is_waiting():
    """HO-13 t4: three products named, one line built, and "طيب اكتبلي الحساب" answered "وده إجمالي الطلب" over one
    line. A partial sum is said as a partial sum, and the line still waiting is named."""
    h = her_store()
    send(h, "عايزة مفرش سرير 160 وشمعة فانيليا وكمان سلسلة مفاتيح")
    send(h, "الكل مع بعض")
    send(h, "ليه الكلام ده كله مش فاهمة")
    answered = send(h, "طيب اكتبلي الحساب")["reply"]
    assert "إجمالي الطلب" not in answered, answered
    # The line carries 160x200, so it quotes that size's own price. This used to expect 850, the family's lowest,
    # which told a customer who had picked the 160 that the sheet might be the cheaper one.
    assert "1050" in answered, answered
    assert "لسه فاضل" in answered, answered


def test_a_single_line_total_still_says_it_is_the_total():
    """The other side: one line, nothing waiting, and the total is stated as the total."""
    h = her_store()
    send(h, "عايزة مفرش 120")
    send(h, "مقاس 120×180")
    answered = send(h, "كام الاجمالي")["reply"]
    assert "850" in answered, answered
    # The word for the final figure is reserved for the figure the backend's confirmation block will show. With
    # the count still open this is the line's own price, so the word is not printed here - the price and the one
    # question left are.
    assert "الإجمالي" not in answered and "اجمالي" not in answered, answered
    assert "كام قطعة" in answered or "قطعة" in answered, answered


def test_a_bill_never_prices_the_line_she_removed():
    """The money bug behind the handoff: the Backend's lastSelection only ever repeats the previous reply, so
    after "شيلها" it still names the item she took out. A bill asked next must not price it."""
    h = her_store()
    send(h, "عايزة شنطة كروشية عباد الشمس")
    send(h, "بيج")
    send(h, "والشنطة شيلها")
    total = send(h, "كام بقى")["reply"]
    assert "مفيش حاجة في الطلب" in total, total
    assert not prices(total), ("a cancelled line has no price", total)


def test_a_bill_prices_a_half_built_line_with_no_count_yet():
    """The other side of the same rule: "in the cart" includes a pending line. The bracelet has a colour and no
    count, and the total must be its own price, not the empty-order denial."""
    h = her_store()
    send(h, "عايزة اسورة خرز احجار")
    send(h, "البني")
    total = send(h, "كام بقى")["reply"]
    assert "190" in total, total
    assert "إسورة خرز أحجار" in total, total
    assert "مفيش حاجة في الطلب" not in total, total


def test_the_total_path_is_one_definition_and_reachable_from_both_branches():
    """A dead branch and an empty state look identical from outside: a shadowed name made this branch raise on
    every turn and nothing in the suite noticed. One definition, imported by both, and a match on the phrase she
    actually types."""
    from app import conversation_api
    from app.chat import suggestions
    assert conversation_api._TOTAL_ASK is suggestions.TOTAL_ASK
    assert suggestions.TOTAL_ASK.search("كام بقى")
    assert suggestions.TOTAL_ASK.search("كام بقي")
    assert suggestions.TOTAL_ASK.search("اكتبلي الحساب")


def test_a_named_product_is_answered_about_itself_not_the_shop():
    """Binding: "بكام وسادة مكرمية مزخرفة؟" listed every product in the shop while "كام وسادة مكرمية مزخرفة؟"
    priced it - a price word diluted the match and the answer became the catalogue. Whatever she names is what
    gets priced."""
    from deployed_catalog import deployed_products
    for product in deployed_products(business=1):
        name = product["name"]
        h = her_store()
        reply = send(h, f"بكام {name}؟")["reply"]
        assert name.split()[0] in reply, (name, reply)
        assert "المتاح عندنا دلوقتي" not in reply, ("a named product is not a catalogue listing", name, reply)


def test_naming_a_product_called_handmade_is_not_asking_how_it_is_made():
    """The word can be in her message only because the product's name is "هاند ميد". Naming it is a price
    question; the description is quoted only when she asks about the making, and only for the product in view."""
    h = her_store()
    priced = send(h, "بكام إسورة خرز ملون هاند ميد؟")["reply"]
    assert "إسورة خرز ملون هاند ميد" in priced, priced
    assert "مكتوب في وصف المنتج" not in priced, priced
    asked = send(h, "هو معمول بالإيد؟")["reply"]
    assert "وصف المنتج" in asked or "مش متأكد" in asked or "مش لاقي" in asked, asked


def test_a_product_she_describes_resolves_to_itself():
    """HO-15 T1: "وصلني الاستانلس مقاس 16 وهو ضيق" is one bracelet in her shop, and it was answered "which
    product?" because "الاستانلس" and the catalogue's "ستانلس" were two different strings. The mechanism is the
    carrier read, tested here without a live send because the send path is order-dependent in the suite (see the
    note in the run report): after several conversations in one process the catalogue read fails and the reply
    becomes "مش قادر أتحقق", which is itself a defect worth its own row."""
    from app.pipeline.evidence_planner import _carried_by
    from deployed_catalog import deployed_products

    class _Product:
        def __init__(self, row):
            self.id, self.name, self.variants = row["id"], row["name"], row["variants"]

    catalogue = [_Product(row) for row in deployed_products(business=1)]
    carried = [product.name for product in _carried_by("وصلني الاستانلس مقاس 16 وهو ضيق", catalogue)]
    assert carried == ["إسورة ستانلس ستيل مطلية ذهب"], carried


def test_words_carried_by_several_products_are_a_question_not_a_guess():
    """A scent is not a product name: "شمعة الفانيليا" is carried by three candles, so the honest answer is to ask
    which one. The carrier is read from names and option values together, because that is where her word lives."""
    from app.pipeline.evidence_planner import _carried_by
    from deployed_catalog import deployed_products

    class _Product:
        def __init__(self, row):
            self.id, self.name, self.variants = row["id"], row["name"], row["variants"]

    catalogue = [_Product(row) for row in deployed_products(business=1)]
    carried = [product.name for product in _carried_by("بكام شمعة الفانيليا", catalogue)]
    assert len(carried) == 3, carried
    assert all("شمعة" in name or "شموع" in name for name in carried), carried
    # And a name she uses exactly still binds one product, not the three that share a word with it.
    from app.pipeline.evidence_planner import _bound_by_name
    bound = _bound_by_name("بكام وسادة مكرمية مزخرفة", catalogue)
    assert bound is not None and bound.name == "وسادة مكرمية مزخرفة", bound


def test_nothing_in_view_still_asks_and_never_invents_a_product():
    """The absent state, the other direction: "بكام محمد؟" names nothing in her shop, so the answer is the
    question - not a price, and not a product row invented from his name."""
    h = her_store()
    reply = send(h, "بكام محمد؟")["reply"]
    assert "تقصد أنهي منتج" in reply or "مش لاقي" in reply, reply
    assert "جنيه" not in reply, ("no price for a product that is not there", reply)


def test_a_greeting_is_not_answered_with_the_product_in_view():
    """His conversation: after a price question, "ازيك" answered with the sheet's sizes and prices, because the
    model writes that turn and it wrote it from the product in view. A greeting gets the greeting, and the product
    stays in view for the next turn."""
    h = her_store()
    send(h, "بكام المفرش")
    greeting = send(h, "ازيك")["reply"]
    assert "جنيه" not in greeting, ("a greeting carries no price", greeting)
    assert "أقدر أساعدك إزاي" in greeting, greeting
    # And the product is still there when she asks about it again.
    again = send(h, "وكم سعره")["reply"]
    assert "مفرش" in again and "850" in again, again


def test_only_a_name_offered_as_a_name_is_recorded():
    """His session filed "فل" and "ملابس" as the customer's name, and the draft held customerName "ملابس". A
    vocative and a department are not names."""
    from app.conversation_api import _is_a_name_words
    for not_a_name in ("فل يا صديقي", "ملابس", "يا باشا", "هدوم", "ماشي تمام", "اسمك ايه؟"):
        assert not _is_a_name_words(not_a_name), not_a_name
    for name in ("ساره", "سارة أحمد", "ملك أحمد", "محمد علي حسن"):
        assert _is_a_name_words(name), name


def test_a_complaint_about_the_bot_is_never_a_product_question():
    """A customer turn: "الرد مش متناسق مع اخر رساله دايما صح؟" - the one turn where a customer says the bot is not
    making sense - went to a catalogue search and asked which product. A complaint about the service is
    acknowledged and handed over, and never searches the catalogue."""
    h = her_store()
    send(h, "بكام المفرش")
    for complaint in ("الرد مش متناسق مع اخر رساله دايما صح؟", "انت بتتكلم مع نفسك ولا ايه"):
        reply = send(h, complaint)["reply"]
        assert "تقصد أنهي منتج" not in reply, (complaint, reply)
        assert "مش لاقي حاجة في المتجر" not in reply, (complaint, reply)
        assert "صاحب المحل" in reply, (complaint, reply)
    # And with a half-built line waiting on a count: the handoff is composed last, so the count question cannot be
    # welded onto it. That weld is what the live capture showed, and it undoes the handoff in the same breath.
    waiting = her_store()
    send(waiting, "عايزة شنطة شبك")
    send(waiting, "بيج")
    handed = send(waiting, "الرد مش متناسق مع اخر رساله دايما صح؟")["reply"]
    assert "كام قطعة" not in handed, handed
    assert handed.rstrip().endswith(("موجود.", "موجود")), handed


def test_an_availability_question_about_something_she_does_not_sell_gets_a_plain_no():
    """A customer turn: "كنت عايز اعرف هل عندكم قمصان ؟" was answered from the product in view, then with three
    products he never asked about. A plain no and the departments is the honest answer - and the request form
    ("عايزة عطر") keeps the offer of what the shop does have, which is the shape its own row was written for."""
    h = her_store()
    asked = send(h, "كنت عايز اعرف هل عندكم قمصان ؟")["reply"]
    assert "مفيش عندنا قسم بالوصف ده" in asked, asked
    assert "الأقسام عندنا" in asked, asked
    assert "مش لاقي المنتج ده" not in asked, asked
    wanted = send(h, "عايزة عطر")["reply"]
    assert "مش لاقي المنتج ده في المتجر" in wanted, wanted
    assert "تحب أشوفلك" in wanted, wanted


def test_a_question_survives_the_canonical_rewrite():
    """The understanding stage turned her message into "I want to buy …" before any plan saw it, so an availability
    question arrived as a purchase and was answered from the product in view. The canonical text now carries her
    own words whenever it would change what kind of message this is."""
    from app.chat.understanding import ConversationInterpreter
    h = her_store()
    asked = send(h, "كنت عايز اعرف هل عندكم قمصان ؟")["reply"]
    assert "مفيش عندنا قسم بالوصف ده" in asked, asked
    assert "كام قطعة" not in asked, asked
    # A plain purchase is untouched: the canonical rewrite still does its job for it.
    bought = send(h, "عايزة شنطة شبك")["reply"]
    assert "شنطة" in bought and "275" in bought, bought
