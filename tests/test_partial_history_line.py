"""The colour -> count -> draft path on a partial history, as the live conversation ran it.

The live conversation went partial after three turns and stayed partial, and on that page the colour answer
priced the item but never said it was available, the count question ran into the colour question, and the bare
count produced no draft line at all - so the next turn asked for the quantity again. These are reply-level
tests: they assert on what she reads and on what the wire carries, not on the prompt.
"""
import pytest

from app.chat.suggestions import DraftCart
from app.offline_demo import OfflineHarness

PRODUCT = "تيشيرت قطن Cotton T-Shirt"


def harness():
    h = OfflineHarness()
    first = h.send(h.body(f"بكام {PRODUCT}؟")).json()
    assert first["selection"]["productId"]
    return h, first["selection"]["productId"]


def test_colour_answer_on_a_partial_history_marks_stock_and_separates_the_count_question():
    h, product_id = harness()
    body = h.body("الأسود مقاس M", history_status="partial")
    body["lastSelection"] = {"productId": product_id, "variantId": None}
    response = h.send(body).json()
    reply = response["reply"]
    assert "(متاح)" in reply, reply
    assert "كام قطعة" in reply, reply
    # Two questions stacked read as one run-on sentence.
    assert "؟ محتاج" not in reply and "؟ تحب" not in reply, reply
    assert response["selection"]["variantId"], response["selection"]


def test_bare_count_on_a_partial_history_becomes_a_draft_line():
    h, product_id = harness()
    colour = h.body("الأسود مقاس M", history_status="partial")
    colour["lastSelection"] = {"productId": product_id, "variantId": None}
    variant_id = h.send(colour).json()["selection"]["variantId"]
    body = h.body("اتنين", history_status="partial")
    body["lastSelection"] = {"productId": product_id, "variantId": variant_id}
    response = h.send(body).json()
    items = (response.get("orderCandidate") or {}).get("items") or []
    assert len(items) == 1, response.get("orderCandidate")
    assert items[0]["quantity"] == 2
    assert items[0]["productId"] == product_id
    assert items[0]["variantId"] == variant_id


def test_the_count_question_names_the_colour_already_chosen():
    h, product_id = harness()
    product = next(p for p in h.backend.products[1] if p["id"] == product_id)
    variant = product["variants"][0]
    cart = DraftCart()
    cart.products = {product_id: _Product(product)}
    question = cart.open_question({"productId": product_id, "variantId": variant["id"],
                                   "quantity": None, "name": product["name"]}, "ar")
    assert question and "كام قطعة" in question, question
    assert product["name"] in question, question
    label = " / ".join(str(value) for value in variant["optionValues"].values())
    assert label and label in question, question


class _Product:
    """The catalog row as the cart reads it: attributes, not a dict."""

    def __init__(self, row):
        self.id = row["id"]
        self.name = row["name"]
        self.options = row.get("options") or {}
        self.variants = [_Variant(variant) for variant in row["variants"]]


class _Variant:
    def __init__(self, row):
        self.id = row["id"]
        self.optionValues = row.get("optionValues") or {}
        self.stockQuantity = row.get("stockQuantity")


def test_a_bare_count_never_becomes_a_which_product_question():
    """The live count turn arrives with lastSelection.variantId null; the product is still the line in play."""
    h, product_id = harness()
    body = h.body("اتنين", history_status="partial")
    body["lastSelection"] = {"productId": product_id, "variantId": None}
    response = h.send(body).json()
    reply = response["reply"]
    assert "تقصد أنهي منتج" not in reply, reply
    assert "مش لاقي" not in reply, reply
    assert response["selection"]["productId"] == product_id, response["selection"]


def test_a_bare_count_fills_an_empty_candidate_instead_of_being_silent(monkeypatch):
    """The live turn carried product + variant and still wrote no draft: an empty candidate is not a line, and
    treating it as one is what left the Backend with nothing and re-asked the quantity."""
    import app.chat.suggestions as suggestions
    from app.chat.suggestions import SuggestedOrder
    from dataclasses import replace

    h, product_id = harness()
    colour = h.body("الأسود مقاس M", history_status="partial")
    colour["lastSelection"] = {"productId": product_id, "variantId": None}
    variant_id = h.send(colour).json()["selection"]["variantId"]

    original = suggestions.DraftCart.response

    def empty_candidate(cart, text, turn, action, complete):
        result = original(cart, text, turn, action, complete)
        if text.strip() in {"اتنين", "2"}:
            response = result.execution.response
            result = replace(result, execution=replace(result.execution, response=response.model_copy(
                update={"orderCandidate": SuggestedOrder(items=[], discountRequest=None)})))
        return result

    monkeypatch.setattr(suggestions.DraftCart, "response", empty_candidate)
    body = h.body("اتنين", history_status="partial")
    body["lastSelection"] = {"productId": product_id, "variantId": variant_id, "shownProductIds": []}
    response = h.send(body).json()
    items = (response.get("orderCandidate") or {}).get("items") or []
    assert len(items) == 1, response.get("orderCandidate")
    assert items[0]["quantity"] == 2
    assert items[0]["variantId"] == variant_id


def test_a_finished_line_on_a_partial_history_attaches_the_draft_like_the_complete_path():
    """Same request, two histories. The complete path answered with the draft acknowledgement and an orderDraft;
    the partial path answered from the price branch with no draft, so the next turn asked for the count again."""
    import sys
    from pathlib import Path
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools")]
    from deployed_catalog import deployed_products
    from run_customer_corpus import BUSINESS_INFO

    replies = {}
    for status in ("complete", "partial"):
        h = OfflineHarness()
        h.backend.products[1] = deployed_products(business=1)
        h.backend.business_info[1] = BUSINESS_INFO
        first = h.send(h.body("علاقة نبات", history_status=status)).json()
        product_id = first["selection"]["productId"]
        colour = h.body("البيج", history_status=status)
        colour["lastSelection"] = {"productId": product_id, "variantId": None}
        variant_id = h.send(colour).json()["selection"]["variantId"]
        body = h.body("اتنين", history_status=status)
        body["lastSelection"] = {"productId": product_id, "variantId": variant_id, "shownProductIds": None}
        replies[status] = h.send(body).json()

    partial, complete = replies["partial"], replies["complete"]
    draft = partial.get("orderDraft") or {}
    assert draft.get("stage") == "COLLECTING", draft
    items = draft.get("items") or []
    assert len(items) == 1, draft
    assert items[0]["quantity"] == 2
    assert items[0]["productName"] == "علاقة نبات مكرمية"
    assert items[0]["unitPrice"] == "210.00"
    assert "بيج" in (items[0].get("variantLabel") or "")
    assert "تمام: 2 ×" in partial["reply"], partial["reply"]
    assert "ممكن اسمك بالكامل" in partial["reply"], partial["reply"]
    # The two histories answer the same way: that is the whole point of the fix.
    assert partial["reply"] == complete["reply"], (partial["reply"], complete["reply"])
    assert draft == complete.get("orderDraft"), (draft, complete.get("orderDraft"))


def _her_catalogue():
    import sys
    from pathlib import Path
    sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools")]
    from deployed_catalog import deployed_products
    from run_customer_corpus import BUSINESS_INFO
    h = OfflineHarness()
    h.backend.products[1] = deployed_products(business=1)
    h.backend.business_info[1] = BUSINESS_INFO
    return h


def _line_in_play(h):
    """The live shape: her macrame hanger, colour بيج chosen, count still owed."""
    first = h.send(h.body("علاقة نبات")).json()
    product_id = first["selection"]["productId"]
    colour = h.body("بيج")
    colour["lastSelection"] = {"productId": product_id, "variantId": None}
    variant_id = h.send(colour).json()["selection"]["variantId"]
    return product_id, variant_id


@pytest.mark.parametrize("word,count", [("قطعة", 1), ("واحدة", 1), ("حبة", 1), ("قطعتين", 2), ("حبتين", 2)])
def test_a_bare_quantity_word_finishes_the_line_like_a_digit(word, count):
    """Her live loop: she answered the count question with "قطعة" and got the colour question back, forever."""
    h = _her_catalogue()
    product_id, variant_id = _line_in_play(h)
    body = h.body(word)
    body["lastSelection"] = {"productId": product_id, "variantId": variant_id, "shownProductIds": None}
    response = h.send(body).json()
    items = (response.get("orderCandidate") or {}).get("items") or []
    assert len(items) == 1, (word, response.get("orderCandidate"), response["reply"])
    assert items[0]["quantity"] == count, (word, items)
    assert items[0]["variantId"] == variant_id
    draft = response.get("orderDraft") or {}
    assert draft.get("stage") == "COLLECTING", (word, draft)
    assert draft["items"][0]["unitPrice"] == "210.00", (word, draft)
    assert "تحب أنهي" not in response["reply"], (word, response["reply"])
    assert "عشان نسجل الطلب" in response["reply"], (word, response["reply"])


def test_a_piece_word_on_an_empty_conversation_does_not_pick_a_product():
    h = _her_catalogue()
    h.send(h.body("السلام عليكم"))
    response = h.send(h.body("قطعة")).json()
    assert not (response.get("selection") or {}).get("productId"), response.get("selection")
    assert not ((response.get("orderCandidate") or {}).get("items") or []), response.get("orderCandidate")
    assert "تحب أنهي اللون" not in response["reply"], response["reply"]


def test_the_colour_is_not_asked_again_once_it_is_settled():
    h = _her_catalogue()
    product_id, variant_id = _line_in_play(h)
    for word in ("قطعة", "تمام"):
        body = h.body(word)
        body["lastSelection"] = {"productId": product_id, "variantId": variant_id, "shownProductIds": None}
        reply = h.send(body).json()["reply"]
        assert "تحب أنهي اللون" not in reply, (word, reply)


def test_the_live_colour_and_count_loop_ends_in_a_line():
    """Her transcript, both turns: "قطعة" must never take the variant away or ask the colour again."""
    h = _her_catalogue()
    product_id, variant_id = _line_in_play(h)
    for turn_no in (1, 2):
        body = h.body("قطعة")
        body["lastSelection"] = {"productId": product_id, "variantId": variant_id, "shownProductIds": []}
        response = h.send(body).json()
        assert "تحب أنهي اللون" not in response["reply"], (turn_no, response["reply"])
        assert "تحب أنهي" not in response["reply"], (turn_no, response["reply"])
        draft = response.get("orderDraft") or {}
        assert draft.get("items"), (turn_no, response["reply"], draft)
        assert draft["items"][0]["quantity"] == 1, (turn_no, draft)
