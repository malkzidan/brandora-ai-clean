"""Conservative dynamic-option matching, shared by retrieval and evidence planning.

Declared values constrain requests; only actual variant records establish a
combination. Arbitrary option names/values use exact normalized matching.
"""
from dataclasses import dataclass, field
import re
from typing import Mapping

from ..nlu import extract_entities, norm_color, norm_size, norm_token, normalize
from ..schemas.backend import Product, ProductVariant

_COLOR = frozenset(normalize(k) for k in ("color", "colour", "colors", "colours", "لون", "اللون", "الوان", "الألوان"))
_SIZE = frozenset(normalize(k) for k in ("size", "sizes", "مقاس", "المقاس", "مقاسات"))


def _kind(key):
    normalized = normalize(key)
    return "color" if normalized in _COLOR else "size" if normalized in _SIZE else normalized


def _value(key, value):
    kind = _kind(key)
    return norm_color(value) if kind == "color" else norm_size(value) if kind == "size" else normalize(value)


def _mentioned(text, phrase):
    """The phrase as a whole word, with or without the Arabic article: "الاوف وايت" names "أوف وايت"."""
    return bool(phrase and re.search(r"(?<!\w)(?:ال)?" + re.escape(phrase) + r"(?!\w)", text))


@dataclass(frozen=True)
class OptionSelection:
    values: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    unresolved: tuple[str, ...] = field(default=(), repr=False)
    alternatives: tuple[tuple[str, tuple[str, ...]], ...] = field(default=(), repr=False)


_ORDINALS = (("اول", 0), ("أول", 0), ("الاول", 0), ("الأول", 0), ("first", 0),
             ("تاني", 1), ("التاني", 1), ("ثاني", 1), ("الثاني", 1), ("second", 1),
             ("تالت", 2), ("التالت", 2), ("ثالث", 2), ("الثالث", 2), ("third", 2))
_OPTION_WORDS = ("مقاس", "لون", "اختيار", "واحد", "قطعة", "size", "color", "option")


_ASKS_FOR_ANOTHER = ("فيه", "في", "عندكم", "عندك", "هل", "is there", "do you have", "any other")


def _ordinal_index(text: str) -> int | None:
    """'اول مقاس' / 'تاني لون' pick a declared option by position."""
    lowered = (text or "").lower()
    if not any(word in lowered for word in _OPTION_WORDS):
        return None
    # "فيه لون تاني؟" asks whether another option exists; it is not "the second colour".
    if (any(word in lowered for word in _ASKS_FOR_ANOTHER)
            and any(word in lowered for word in ("تاني", "تانى", "تانية", "ثاني", "اخر", "آخر"))):
        return None
    for word, index in _ORDINALS:
        if word in lowered:
            return index
    return None


def resolve_options(product: Product, text: str, explicit: Mapping[str, str] | None = None,
                    alternatives: Mapping[str, tuple[str, ...]] | None = None) -> OptionSelection:
    entities = extract_entities(text)
    normalized = normalize(text)
    selected, unresolved = {}, []
    choices = {}
    for requested_key, values in (alternatives or {}).items():
        for value in values:
            resolved = resolve_options(product, "", {requested_key: value})
            if resolved.unresolved or len(resolved.values) != 1:
                unresolved.append(requested_key)
                continue
            key, canonical = resolved.values[0]
            choices.setdefault(key, []).append(canonical)
    unresolved.extend(key for key, values in choices.items() if len(set(values)) < 2)

    def assign(request_key, requested):
        exact = [key for key in product.options if normalize(key) == normalize(request_key)]
        keys = exact or [key for key in product.options if _kind(key) == _kind(request_key)]
        if not keys:
            # An option this product does not declare at all belongs to a different product: a size carried over
            # from the line she was just looking at, on a bag that has only colours. It is not an unavailable
            # choice and it is not a question - nothing is refused for a key the product never had.
            return
        if len(keys) != 1:
            unresolved.append(request_key)
            return
        key = keys[0]
        if key in choices:
            # Alternatives, not an accidental first color entity, define this
            # option's OR predicate. Unknown contradictory input still fails.
            if not any(_value(key, v) == _value(key, requested) for v in choices[key]):
                unresolved.append(key)
            return
        values = [v for v in product.options[key] if _value(key, v) == _value(key, requested)]
        if not values and _kind(key) == "size":
            # A size recorded as "160×200" is the size a customer calls "160": match on the numbers she said.
            numbers = set(re.findall(r"\d+", normalize(str(requested))))
            if numbers:
                values = [v for v in product.options[key] if numbers <= set(re.findall(r"\d+", normalize(str(v))))]
        if len(values) != 1 or (key in selected and selected[key] != values[0]):
            unresolved.append(key)
        else:
            selected[key] = values[0]
            # A value that matched is not unresolved, even if an earlier looser guess ("وايت" for
            # "أوف وايت") put the key there.
            while key in unresolved:
                unresolved.remove(key)

    # A number she wrote that matches exactly one recorded size IS that size. "عايزة مفرش 120" on a product that
    # declares 120×180 and 160×200 names the 120 size exactly as "مقاس 120" does, and "وبكام 160" is a question
    # about the 160 size rather than a quantity of 160 pieces. The word مقاس is not what makes a number a size -
    # the product's own declared values are. A number two values carry settles nothing, and a number that matches
    # no recorded value is not a size at all: both are asked back, never guessed. A count she stated is a count.
    if not selected and entities.quantity is None:
        numbers = set(re.findall(r"\d{2,4}", normalized))
        size_keys = [key for key in product.options if _kind(key) == "size"]
        if numbers and len(size_keys) == 1:
            sized = [v for v in product.options[size_keys[0]]
                     if numbers <= set(re.findall(r"\d+", normalize(str(v))))]
            if len(sized) == 1:
                selected[size_keys[0]] = sized[0]
                while size_keys[0] in unresolved:
                    unresolved.remove(size_keys[0])

    ordinal = _ordinal_index(normalized)
    if ordinal is not None and len(product.options) == 1:
        only_key = next(iter(product.options))
        values = list(product.options[only_key])
        if 0 <= ordinal < len(values):
            assign(only_key, values[ordinal])

    for key, value in (explicit or {}).items():
        assign(key, value)
    for key in product.options:
        labeled = re.search(r"(?<!\w)" + re.escape(norm_token(key)) + r"\s*[:=]\s*([^,;?؟\n]+)", norm_token(text))
        if labeled:
            assign(key, labeled.group(1).strip())
    if entities.color:
        keys = [key for key in product.options if _kind(key) == "color"]
        if len(keys) > 1:
            unresolved.extend(keys)
        elif keys or not any(normalize(value) == normalize(entities.raw_color or entities.color)
                             for values in product.options.values() for value in values):
            assign("color", entities.raw_color or entities.color)
    if entities.size:
        keys = [key for key in product.options if _kind(key) == "size"]
        if len(keys) > 1:
            unresolved.extend(keys)
        elif keys or not any(normalize(value) == normalize(entities.size)
                             for values in product.options.values() for value in values):
            assign("size", entities.size)
    # Detect arbitrary declared values, without fuzzy synonyms or translation.
    mentions = {}
    for key, values in product.options.items():
        for value in values:
            if _mentioned(normalized, normalize(value)):
                mentions.setdefault(normalize(value), []).append((key, value))
    name_spoken = normalize(str(getattr(product, "name", "") or ""))
    for phrase, occurrences in mentions.items():
        # A value that also appears in the product's own name is a description of the product, not a choice:
        # "إسورة خرز ملون" names the product, so with more than one colour recorded the answer asks which colour.
        if (phrase and phrase in name_spoken
                and any(len({normalize(str(value)) for value in product.options[key]}) > 1 for key, _ in occurrences)):
            # Left unchosen, not rejected: the normal "which option?" question follows, and the customer is not
            # told her product's own name is an unavailable choice.
            continue
        labeled = [(key, value) for key, value in occurrences if re.search(
            r"(?<!\w)" + re.escape(normalize(key)) + r"\s*[:=]?\s+" + re.escape(phrase) + r"(?!\w)", normalized)]
        occurrences_to_assign = labeled or occurrences
        if len(occurrences_to_assign) == 1:
            assign(*occurrences_to_assign[0])
        elif not any(key in selected for key, _ in occurrences_to_assign):
            unresolved.extend(key for key, _ in occurrences_to_assign)
    return OptionSelection(tuple(selected.items()), tuple(dict.fromkeys(unresolved)),
                           tuple((k, tuple(dict.fromkeys(v))) for k, v in choices.items()))


def canonical_option_pair(key: str, value: str) -> tuple[str, str]:
    """Use the same option aliases for matching and derived comparisons."""
    return _kind(key), _value(key, value)


def variant_options_valid(product: Product, variant: ProductVariant) -> bool:
    """Missing/ambiguous option metadata cannot establish a verified combination."""
    expected = {normalize(key): key for key in product.options}
    actual = {normalize(key): key for key in variant.optionValues}
    if len(expected) != len(product.options) or len(actual) != len(variant.optionValues) or expected.keys() != actual.keys():
        return False
    return all(any(_value(expected[key], value) == _value(expected[key], variant.optionValues[actual[key]])
                   for value in product.options[expected[key]]) for key in expected)


def variant_matches_options(product: Product, variant: ProductVariant, selection: OptionSelection) -> bool:
    if selection.unresolved or not variant_options_valid(product, variant):
        return False
    values = {normalize(key): value for key, value in variant.optionValues.items()}
    return (all(_value(key, values[normalize(key)]) == _value(key, requested) for key, requested in selection.values)
        and all(any(_value(key, values[normalize(key)]) == _value(key, requested) for requested in allowed)
                for key, allowed in selection.alternatives))
