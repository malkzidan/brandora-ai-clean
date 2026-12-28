"""After three unproductive turns the owner gets the conversation, not a fourth "I cannot help"."""
import pytest

from app.offline_demo import OfflineHarness
from app.chat.synthetic import identifier

# The live transcript: three unproductive turns in a row, fresh conversation, complete history. Each reply is
# one of the shop's own give-up sentences - the off-topic redirect, the "I cannot help with that" line, and the
# "I would not know" line.
UNANSWERABLE = ("الجو عامل ايه النهاردة؟", "مين رئيس مصر؟", "قوليلي نكتة")
PRODUCTIVE = "عايزة أشوف منتجاتكم"
HANDOVER = "هحوّلك لصاحب المحل"


class Chat:
    """A conversation with the stored history the Backend would have: every message, both directions."""

    def __init__(self):
        self.h = OfflineHarness()
        self.rows = []
        self.turn_no = 0

    def say(self, message):
        self.turn_no += 1
        response = self.h.send(self.h.body(message, history=tuple(self.rows))).json()
        assert response.get("reply"), response
        self.rows.append({"id": identifier(9, 700000 + self.turn_no), "senderType": "CUSTOMER",
                          "messageType": "TEXT", "content": message})
        self.rows.append({"id": identifier(9, 800000 + self.turn_no), "senderType": "AI",
                          "messageType": "TEXT", "content": response["reply"]})
        return response


def test_three_unproductive_turns_end_in_a_handover():
    chat = Chat()
    first, second = chat.say(UNANSWERABLE[0]), chat.say(UNANSWERABLE[1])
    assert first["requiresReview"] is False, first
    assert second["requiresReview"] is False, second
    third = chat.say(UNANSWERABLE[2])
    assert third["requiresReview"] is True, third
    assert HANDOVER in third["reply"], third["reply"]
    assert "مش لاقي" not in third["reply"], third["reply"]


def test_the_owner_is_kept_on_after_the_handover():
    chat = Chat()
    for message in UNANSWERABLE:
        chat.say(message)
    fourth = chat.say("طب قوليلي حاجة عن السياسة")
    assert fourth["requiresReview"] is True, fourth
    assert HANDOVER in fourth["reply"], fourth["reply"]


def test_a_productive_turn_breaks_the_run():
    chat = Chat()
    chat.say(UNANSWERABLE[0])
    chat.say(UNANSWERABLE[1])
    productive = chat.say(PRODUCTIVE)
    assert productive["requiresReview"] is False, productive
    after = chat.say("ومين نائب رئيس مصر؟")
    assert after["requiresReview"] is False, after
    assert HANDOVER not in after["reply"], after["reply"]


def test_a_complaint_still_escalates_on_the_first_turn():
    chat = Chat()
    first = chat.say("الكوبون بتاعي مش شغال وخصمكم كدب")
    assert first["requiresReview"] is True, first


# The live money-back phrasings, verbatim: a refund request is an owner matter on the first turn, whatever verb
# it uses, and never a product lookup.
REFUNDS = ("عايزة استرجع فلوس الطلب اللي جبته", "عايزة استرداد فلوسي من الطلب",
           "الطلب وصل غلط وعايزة أرجعه وأخد فلوسي", "ممكن ترجعولي فلوسي")


@pytest.mark.parametrize("message", REFUNDS)
def test_a_money_back_request_reaches_the_owner_and_not_a_product_search(message):
    chat = Chat()
    response = chat.say(message)
    assert response["requiresReview"] is True, response
    assert "مش لاقي" not in response["reply"], response["reply"]
    assert "تقصد أنهي منتج" not in response["reply"], response["reply"]
