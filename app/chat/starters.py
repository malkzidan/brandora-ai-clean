"""Starter questions for a brand-new conversation.

Roddely's console opens a chat with a few ready-made questions so the customer knows what to ask. Ours are written in
the customer's own voice and built from the products this business actually has, so tapping one is a question the bot can
answer: the price of a named product, its colours (or sizes), whether it is in stock, and how to order.

Nothing here invents a fact. A question is only offered when the catalogue can answer it, and the text is a numbered
list, which every channel (WhatsApp Cloud API text, the Android app) can render without interactive buttons.
"""
from __future__ import annotations

MAX_STARTERS = 3   # WhatsApp interactive reply buttons carry three; a fourth line is plain text, not tappable
_COLOUR_KEYS = {"لون", "اللون", "color", "colour"}
_SIZE_KEYS = {"مقاس", "المقاس", "حجم", "الحجم", "size"}


def _option_word(product) -> str | None:
    """The Arabic word for the option a product varies by ("ألوان", "مقاسات"), else None."""
    for key in product.options:
        lowered = str(key).lower()
        if lowered in _COLOUR_KEYS:
            return "ألوان"
        if lowered in _SIZE_KEYS:
            return "مقاسات"
    return None


BROAD_QUESTION = "عندكم منتجات إيه؟"


def starter_pairs(products, limit: int = MAX_STARTERS) -> tuple[tuple[str, str], ...]:
    """Three (button label, question) pairs: a label of 20 characters or fewer, and the question it sends.

    Slot 1 is the broad catalogue question every new customer opens with; the rest are the most common first
    questions in Egyptian store chat, price then availability. No two slots about the same product.
    """
    active = [product for product in products if getattr(product, "isActive", True)]

    def in_stock(product):
        return any(variant.effectivePrice is not None and getattr(variant, "inventory", None) != "RECORDED_ZERO"
                   and (getattr(variant, "stockQuantity", None) is None or variant.stockQuantity > 0)
                   for variant in product.variants)

    def answerable(product):
        options = getattr(product, "options", None) or {}
        return any(str(key).lower() in (_COLOUR_KEYS | _SIZE_KEYS) and len(values or ()) > 1
                   for key, values in options.items())

    def one_per_family(items):
        picked, seen = [], set()
        for product in items:
            family = (str(product.name).split() or [""])[0]
            if family in seen:
                continue
            seen.add(family)
            picked.append(product)
        return picked

    priced = one_per_family([product for product in active if in_stock(product)])
    pairs: list[tuple[str, str]] = [("المنتجات المتاحة", BROAD_QUESTION)]
    if priced:
        first_noun = (str(priced[0].name).split() or [""])[0]
        pairs.append((f"بكام {first_noun}؟", f"بكام {priced[0].name}؟"))
        optioned = next((product for product in priced[1:] if _option_word(product) and answerable(product)), None)
        if optioned is not None:
            noun = (str(optioned.name).split() or [""])[0]
            pairs.append((f"{_option_word(optioned)} {noun}؟", f"عندكم {optioned.name} ب{_option_word(optioned)} تانية؟"))
        elif len(priced) > 1:
            noun = (str(priced[1].name).split() or [""])[0]
            pairs.append((f"متاح {noun}؟", f"{priced[1].name} متاح؟"))
    pairs.append(("أطلب إزاي؟", "أعرف أطلب إزاي؟"))
    seen_labels, unique = set(), []
    for label, question in pairs:
        if label in seen_labels:
            continue
        seen_labels.add(label)
        unique.append((label[:20], question))
    return tuple(unique[:limit])


def starter_questions(products, limit: int = MAX_STARTERS) -> tuple[str, ...]:
    """The questions behind the three buttons, in the same order."""
    return tuple(question for _, question in starter_pairs(products, limit))


def with_starters(reply: str, pairs, *, header: str = "اكتب اللي عايزه أو اختار من اللي تحت.") -> str:
    """A welcome and one line inviting the customer to start. The questions travel as buttons, not as text."""
    if not pairs:
        return reply
    return reply.rstrip() + "\n" + header
