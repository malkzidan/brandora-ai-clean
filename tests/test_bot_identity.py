"""The two questions about the assistant itself, in the shop owner's own words.

Her sentences, used verbatim: the reply a customer reads about the bot is hers to choose. She also asked that the
offer in the first one be a real offer - a yes after it must show the products, not ask which colour.
"""
from app.conversation_api import _BOT_CAPABILITY_LINE, _BOT_IDENTITY_LINE
from app.offline_demo import OfflineHarness


def ask(text, history=()):
    h = OfflineHarness()
    return h.send(h.body(text, history=list(history))).json()["reply"]


def test_what_is_my_name_is_answered_with_her_sentence():
    assert ask("اسمي ايه؟") == _BOT_IDENTITY_LINE


def test_what_can_you_do_is_answered_with_her_sentence():
    assert ask("بتعرف تعمل ايه ؟") == _BOT_CAPABILITY_LINE


def test_a_name_she_gives_is_not_a_question_about_the_assistant():
    reply = ask("اسمي منة")
    assert reply != _BOT_IDENTITY_LINE, reply


def test_a_yes_to_the_offer_shows_the_products():
    """She asked for this one herself: the offer has to be a real offer."""
    reply = ask("أيوه", history=[
        {"id": "00000000-0000-4000-8000-000000000901", "senderType": "CUSTOMER", "content": "اسمي ايه؟"},
        {"id": "00000000-0000-4000-8000-000000000902", "senderType": "AI", "content": _BOT_IDENTITY_LINE}])
    assert "تحب أنهي" not in reply and "اللون" not in reply, reply
    assert "هراجع تفاصيل الطلب" not in reply, reply
    assert "المتاح عندنا" in reply or "شنطة" in reply, reply
