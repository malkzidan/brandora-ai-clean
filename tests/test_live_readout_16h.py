"""The 14:04-14:09 readout: a verb taken as a name, a product name greeting her, two replies glued, and a
product lost one message after she praised it. Strings are the live transcript."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "tools")]

import pytest

from app.conversation_api import _is_catalog_name, _looks_like_name
from app.offline_demo import OfflineHarness


def her_store():
    from deployed_catalog import deployed_products
    from run_customer_corpus import BUSINESS_INFO
    h = OfflineHarness()
    h.backend.products[1] = deployed_products(business=1)
    h.backend.business_info[1] = BUSINESS_INFO
    return h


@pytest.mark.parametrize("message", ["تقدر توصفهولي", "انا عايز اعرف هو عبارة عن ايه", "قطعة", "محتاج مساعدة",
                                     "ممكن تقولي السعر", "حلو المفرش ده"])
def test_a_request_is_never_stored_as_a_customer_name(message):
    assert _looks_like_name(message) is False, message


@pytest.mark.parametrize("message", ["منة", "سارة", "Malak"])
def test_a_plain_name_is_still_a_name(message):
    assert _looks_like_name(message) is True, message


def test_a_catalogue_product_name_is_never_a_customer_name():
    class Product:
        name = "محمد"

    assert _is_catalog_name("محمد", [Product()]) is True
    assert _is_catalog_name("منة", [Product()]) is False


def test_a_listing_is_one_reply_and_does_not_glue_a_second_answer_onto_it():
    """The offer is a follow-up, not a second answer: after a list she asked for, and after a budget, it is
    not made at all."""
    h = her_store()
    reply = h.send(h.body("خلاص اتكلم عن منتج تاني")).json()["reply"]
    assert "تحب أرشحلك حاجة في أنهي قسم" not in reply, reply
    budget = h.send(h.body("معايا ١٣٠٠ جنيه")).json()["reply"]
    assert "تحب أرشحلك حاجة في أنهي قسم" not in budget, budget


def test_the_product_she_praised_is_still_the_one_asked_about():
    h = her_store()
    praised = h.send(h.body("حلو المفرش ده")).json()
    product_id = (praised.get("selection") or {}).get("productId")
    assert product_id, praised
    answer = h.send(h.body("طيب لونه ايه")).json()
    assert "تقصد أنهي منتج" not in answer["reply"], answer["reply"]
    assert "مفرش" in answer["reply"], answer["reply"]
    assert (answer.get("selection") or {}).get("productId") == product_id, answer.get("selection")


def test_the_definite_article_resolves_to_the_product():
    """"الإسورة" is إسورة with the article, and it must resolve to the catalogue product the plan itself resolves."""
    from app.conversation_api import _named_product_in
    h = her_store()
    catalogue = h.backend.products[1]
    names = [p["name"] if isinstance(p, dict) else p.name for p in catalogue]
    assert any("إسورة" in name for name in names), names
    found = _named_product_in("الإسورة", catalogue)
    assert found is not None, names
    name = found["name"] if isinstance(found, dict) else found.name
    assert "إسورة" in name, name
