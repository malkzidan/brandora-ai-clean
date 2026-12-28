"""A message that brings its own subject is never answered from the product in view.

Mohammad Essam's turn 24 - "تمام كده بدأت تفهمني كنت عايز اعرف هل عندكم قمصان ؟" - was answered
"محتاج كام قطعة من سلسلة مفاتيح مكرمية صغيرة؟": the cart held the line in view for a message that named a
product the store may not have, and the held line then replaced the plan's own answer with its count question.
"""
from app.chat.suggestions import answers_the_line_in_view
from app.offline_demo import OfflineHarness

PRODUCT = "تيشيرت قطن Cotton T-Shirt"


def test_a_message_that_refers_to_the_line_keeps_it():
    # The words that only make sense about the line the conversation is on.
    for said in ("عايزة أطلبها", "الاخضر", "2", "بكام؟", "طيب", "وكمان واحدة", "مقاس 160"):
        assert answers_the_line_in_view(said), said


def test_a_message_that_brings_its_own_subject_does_not():
    for said in ("هل عندكم قمصان ؟", "بتعرف تعمل ايه ؟", "عندكم ملابس ؟", "عايزة عطر"):
        assert not answers_the_line_in_view(said), said


def test_naming_the_product_in_view_is_still_the_line():
    class _P:
        name = "مكرمية بوهو قطن بعقد زخرفية"
    assert answers_the_line_in_view("عايزة أطلب مكرمية بوهو قطن بعقد زخرفية", _P())
    # One shared word is not the product: five names carry "مكرمية".
    assert not answers_the_line_in_view("عايزة مكرمية تانية", _P())


def test_a_different_product_question_is_not_answered_with_the_count_of_the_one_in_view():
    h = OfflineHarness()
    first = h.send(h.body(f"بكام {PRODUCT}؟")).json()
    assert first["selection"]["productId"]
    body = h.body("هل عندكم أحذية ؟")
    body["lastSelection"] = {"productId": first["selection"]["productId"], "variantId": None}
    reply = h.send(body).json()["reply"]
    assert "كام قطعة" not in reply, reply
    assert "تيشيرت" not in reply, reply


def test_the_cart_never_composes_the_count_of_the_line_in_view_for_a_new_subject(monkeypatch):
    """Mohammad Essam's turn 24, on the catalogue and the turns the live conversation used.

    The cart is asked for a reply on every turn; on the turn that asks whether the store has shirts, the reply
    it hands back must not be the count question for the keychain that happened to be in view.
    """
    import sys
    sys.path[:0] = ['tools']
    from deployed_catalog import deployed_products
    from run_customer_corpus import BUSINESS_INFO
    from app.chat.suggestions import DraftCart

    seen = []
    original = DraftCart.response

    def spy(self, text, turn, action, complete):
        out = original(self, text, turn, action, complete)
        if "قمصان" in (text or ""):
            seen.append(out.execution.response.reply or "")
        return out

    monkeypatch.setattr(DraftCart, "response", spy)
    h = OfflineHarness()
    h.backend.products[1] = deployed_products(business=1)
    h.backend.business_info[1] = BUSINESS_INFO
    for said in ("سلام عليكم", "بكام محمد؟", "تقدر توصفهولي", "انا عايز اعرف هو عبارة عن ايه",
                 "خلاص اتكلم عن منتج تاني", "معايا ١٣٠٠ جنيه", "عايز شتوي", "في حاجه منهم لونها اسود",
                 "اهلا", "عندكم منتجات إيه؟", "حلو المفرش ده", "طيب لونه ايه", "المفرش", "تعرف ايه لونه",
                 "ازيك", "في حاجه غيرها", "في منتج اسمه محمد؟", "ايه هي المكرمية؟", "حلو ده", "الاخضر",
                 "اسمي ايه؟", "بتعرف تعمل ايه ؟", "الرد مش متناسق مع اخر رساله دايما صح؟"):
        h.send(h.body(said))
    h.send(h.body("تمام كده بدأت تفهمني   كنت عايز اعرف هل عندكم قمصان ؟"))
    assert seen, "the cart was not asked for a reply on that turn"
    assert "كام قطعة" not in seen[0], seen[0]
