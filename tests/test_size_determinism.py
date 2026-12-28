"""The size she wrote is settled by her words, not by whether the model copied them.

"عايزة مفرش 160 بكام؟" settled on 160×200 at 1050 on some runs and on the catalogue's first variant on others.
The model-first reading carries the option only when it fills `option_ref`, and a reading that left it empty
lost her size. These tests hand the reading no option - the shape that produced the flake - and assert the size
is still settled, and that a reading can never overrule the words she wrote.
"""
from types import SimpleNamespace

from app.chat.model_turn import OptionRef, TurnReading
from app.chat.understanding import ConversationInterpreter, Selection

SHEET = SimpleNamespace(name="مفرش سرير كروشيه قطن", id="p1",
                        options={"المقاس": ["120×180", "160×200"]}, variants=())


def reading(option_ref=None, reply="تمام"):
    return TurnReading(intent="price_question", product_ref="مفرش", option_ref=option_ref,
                       quantity=None, city=None, reply=reply)


def understood(text, option_ref=None):
    return ConversationInterpreter()._from_reading(text, Selection((SHEET,)), reading(option_ref), 0.0)


def test_a_reading_that_left_the_size_out_still_settles_it_from_her_words():
    assert dict(understood("عايزة مفرش 160 بكام؟").meaning.options) == {"المقاس": "160×200"}


def test_a_reading_cannot_overrule_the_size_she_wrote():
    stated = OptionRef(key="المقاس", value="120×180")
    assert dict(understood("عايزة مفرش 160 بكام؟", stated).meaning.options) == {"المقاس": "160×200"}


def test_a_message_with_no_size_settles_none():
    assert dict(understood("بكام المفرش؟").meaning.options) == {}
