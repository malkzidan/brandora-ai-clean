"""An option with no stock is not offered with "how many would you like?".

The live reply was "شنطة كروشيه شبك صيفي: تمام، الأسود بـ275 جنيه (مش متاح دلوقتي) محتاج كام قطعة؟" - the
sentence said the colour cannot be sent and then asked her to order it. The question is dropped; the colour
that IS available is a sentence for the shop to write, and the bot does not write new ones.
"""
import sys

sys.path[:0] = ["tools"]

from app.offline_demo import OfflineHarness
from deployed_catalog import deployed_products
from run_customer_corpus import BUSINESS_INFO


def bags(colour):
    h = OfflineHarness()
    h.backend.products[1] = deployed_products(business=1)
    h.backend.business_info[1] = BUSINESS_INFO
    h.send(h.body("عندكم شنط؟"))
    return h.send(h.body(f"في حاجه منهم لونها {colour}")).json()["reply"]


def test_an_option_with_no_stock_names_what_is_available_and_asks_which():
    reply = bags("اسود")
    # The shop's own sentence, reused: the choice is gone, the one that is available is named, and the turn
    # ends on a question instead of asking her to order what cannot be sent.
    assert "الاختيار ده مش موجود عندنا" in reply, reply
    assert "المتاح" in reply and "بيج" in reply, reply
    assert reply.rstrip().endswith("؟"), reply
    assert "كام قطعة" not in reply, reply


def test_an_option_in_stock_still_asks_for_the_count():
    reply = bags("بيج")
    assert "متاح" in reply, reply
    assert "كام قطعة" in reply, reply
