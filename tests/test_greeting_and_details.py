"""A greeting on a conversation with no order answers as a greeting, and a detail she gives moves the order on.

Both were live regressions on v77: "مساء الخير" as an opener priced the bedsheet and asked for a count, and a name
followed by a phone number repeated the same sentence instead of asking for the next field.
"""
import sys

sys.path[:0] = ["tools"]

from app.offline_demo import OfflineHarness
from deployed_catalog import deployed_products
from run_customer_corpus import BUSINESS_INFO


def store():
    h = OfflineHarness()
    h.backend.products[1] = deployed_products(business=1)
    h.backend.business_info[1] = BUSINESS_INFO
    return h


def sheet():
    return next(p for p in deployed_products(business=1) if "مفرش" in p["name"])


def test_a_greeting_with_a_product_carried_is_still_a_greeting():
    product = sheet()
    for selection in ({"productId": product["id"], "variantId": product["variants"][1]["id"]},
                      {"productId": product["id"], "variantId": None}):
        h = store()
        body = h.body("مساء الخير")
        body["lastSelection"] = selection
        reply = h.send(body).json()["reply"]
        assert "أقدر أساعدك" in reply, reply
        assert "جنيه" not in reply and "كام قطعة" not in reply, reply


def test_a_name_then_a_phone_moves_the_order_on():
    h = store()
    h.send(h.body("عايزة مفرش مقاس 120"))
    named = h.send(h.body("اسمي سارة")).json()["reply"]
    assert "سارة" in named, named
    after_phone = h.send(h.body("رقمي 01012345678")).json()["reply"]
    assert "الرقم اتسجل" in after_phone, after_phone
    assert after_phone != named, after_phone
    assert "توصيل" in after_phone or "الفرع" in after_phone, after_phone
