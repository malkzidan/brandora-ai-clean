"""The acceptance table for her conversation: eleven turns, then probe C's four.

Each row asserts the meaning of the reply, not its exact words, so a better sentence still passes and a wrong
branch still fails.
"""
import re
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools")]

import pytest

from app.offline_demo import OfflineHarness


def her_store():
    from deployed_catalog import deployed_products
    from run_customer_corpus import BUSINESS_INFO
    h = OfflineHarness()
    h.backend.products[1] = deployed_products(business=1)
    h.backend.business_info[1] = BUSINESS_INFO
    return with_an_inactive_row(h)


def send(h, message):
    response = h.send(h.body(message)).json()
    assert response.get("reply"), (message, response)
    return response


def with_an_inactive_row(h):
    """The live stack has a deactivated product (محمد) that the backend page still returns, and it was listed to a
    customer one turn after the same bot said it could not find it. The local snapshot predates it, so the row is
    put back here, first in the page, where an unfiltered list would show it."""
    catalogue = list(h.backend.products[1])
    dead = dict(catalogue[0])
    dead_id = "651aa05d-0000-4000-8000-000000000000"
    dead.update({"id": dead_id, "name": "محمد", "isActive": False, "basePrice": "120.00",
                 "description": "منتج متوقف", "options": {},
                 "variants": [dict(catalogue[0]["variants"][0], id="651aa05d-1111-4000-8000-000000000001",
                                   catalogItemId=dead_id, optionValues={}, unitPrice="120.00",
                                   effectivePrice="120.00", isActive=False)]})
    dead["variantsPagination"] = dict(catalogue[0]["variantsPagination"], totalCount=1)
    h.backend.products[1] = [dead] + catalogue
    return h


def inactive_names(h):
    """Every product on the stack a customer cannot buy: none of them may ever appear in a list."""
    return [product.get("name") for product in h.backend.products[1]
            if isinstance(product, dict) and product.get("isActive") is False]


def shows_inactive(h, reply):
    return [name for name in inactive_names(h) if name and name in (reply or "")]


def prices(reply):
    return [float(value.replace(",", "")) for value in re.findall(r"(\d[\d.,]*)\s*جنيه", reply or "")]


def test_the_eleven_turns_and_probe_c():
    h = her_store()
    rows = []

    # 1 "بكام محمد؟" -> not found (that product is inactive on the stack)
    r = send(h, "بكام محمد؟")
    rows.append(("1", "not found", "مش لاقي" in r["reply"] or "مش متاح" in r["reply"], r["reply"]))

    # 2, 3 description asks: no name captured, no draft
    for index, message in (("2", "تقدر توصفهولي"), ("3", "انا عايز انا اعرف هو عبارة عن ايه")):
        r = send(h, message)
        draft = r.get("orderDraft") or {}
        rows.append((index, "description ask, no name, no draft",
                     not draft.get("customerName") and not r.get("requiresReview"), r["reply"]))

    # 4 a list, no trailing question
    r = send(h, "خلاص اتكلم عن منتج تاني")
    rows.append(("4", "a list, no trailing question",
                 len(prices(r["reply"])) >= 2 and not r["reply"].rstrip().endswith(("؟", "?")), r["reply"]))

    # 5 budget: every price at or under 1300
    r = send(h, "معايا ١٣٠٠ جنيه")
    rows.append(("5", "a list inside 1300",
                 bool(prices(r["reply"])) and max(prices(r["reply"])) <= 1300, r["reply"]))

    # 6 praise: mentions the مفرش, not another product
    r = send(h, "حلو المفرش ده")
    rows.append(("6", "praise about the مفرش",
                 "مفرش" in r["reply"] and "خدت بالي" not in r["reply"], r["reply"]))

    # 7 colour question: about the مفرش, colour answered or no-colour stated, never a bare size list
    r = send(h, "طيب لونه ايه")
    reply7 = r["reply"]
    colour_ok = ("لون" in reply7 or "ألوان" in reply7) and "مفرش" in reply7
    rows.append(("7", "colour answered about the مفرش", colour_ok, reply7))

    # 8 the product by name, both sizes and both prices
    r = send(h, "المفرش")
    rows.append(("8", "the مفرش with its sizes and prices",
                 "مفرش" in r["reply"] and len(prices(r["reply"])) >= 2, r["reply"]))

    # 9 colour again
    r = send(h, "تعرف ايه لونه")
    rows.append(("9", "colour answered about the مفرش",
                 "مفرش" in r["reply"] and ("لون" in r["reply"] or "ألوان" in r["reply"]), r["reply"]))

    # 10 thanks: no name prefix, no product name used as a name
    r = send(h, "شكراً، عجبني")
    rows.append(("10", "thanks without a name prefix",
                 not re.match(r"^\s*(تمام|طيب)?\s*يا\s+\S+", r["reply"]), r["reply"]))

    # 11 greeting in context
    r = send(h, "اهلا")
    rows.append(("11", "greeting names the product in view",
                 "مفرش" in r["reply"] and "تحت" not in r["reply"], r["reply"]))

    # probe C: streak 0,1,2,3 with a handover on the fourth
    c = her_store()
    r = send(c, "خلاص اتكلم عن منتج تاني")
    rows.append(("C0", "a list, streak 0", len(prices(r["reply"])) >= 2 and not r.get("requiresReview"), r["reply"]))
    rows.append(("C0b", "no inactive product in the list", not shows_inactive(h, r["reply"]),
                 r["reply"] + "  [inactive: %s]" % (shows_inactive(h, r["reply"]) or "none")))
    r = send(c, "عايز حاجة مش موجودة")
    rows.append(("C1", "not found, streak 1", "مش لاقي" in r["reply"], r["reply"]))
    r = send(c, "مفيش حاجة تانية؟")
    rows.append(("C2", "unproductive, streak 2", not r.get("requiresReview"), r["reply"]))
    r = send(c, "طيب حاجة تالتة")
    rows.append(("C3", "handover fires", r.get("requiresReview") is True and "هحوّلك" in r["reply"], r["reply"]))

    failures = [row for row in rows if not row[2]]
    report = "\n".join(f"{'PASS' if ok else 'FAIL'} {index:>2} {expectation:<46} | {reply[:70]}"
                       for index, expectation, ok, reply in rows)
    print("\n" + report)
    assert not failures, "\n" + report


def test_the_list_source_drops_a_product_she_cannot_buy():
    """The one source every list reads, tested where it can be caught: a deactivated row and a sold-out row in,
    only the buyable one out. The conversation-level rows above cannot fail this way on the local snapshot, which
    has no inactive product, so the filter gets its own teeth here."""
    from app.conversation_api import _list_source
    buyable = {"id": "a", "name": "متاح", "isActive": True, "trackInventory": False, "stockQuantity": None}
    deactivated = {"id": "b", "name": "متوقف", "isActive": False, "trackInventory": False, "stockQuantity": None}
    sold_out = {"id": "c", "name": "خلص", "isActive": True, "trackInventory": True, "stockQuantity": 0}
    assert _list_source([deactivated, sold_out, buyable, dict(buyable)]) == [buyable]
