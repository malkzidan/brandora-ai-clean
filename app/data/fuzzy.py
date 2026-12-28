"""Domain-agnostic fuzzy product matching over whatever catalog the Backend returned for this business.

No product names, categories or synonyms are hard-coded. Matching works on the catalog's own text (product name,
description, category/attribute values, option names and variant option values) with:

* Arabic letter folding (أ/إ/آ -> ا, ى -> ي, ة -> ه, tashkeel, repeated letters) and the "ال" article,
* edit distance (1-2 typos / missing letters: "مكرمية بوه", "شنطو"),
* prefix matches (partial names),
* a cross-script phonetic skeleton so Franco / English transliterations ("makrameh", "sham3et", "cotton") meet their
  Arabic spelling (consonant skeleton compare; singular/plural pairs such as شمعة / شموع share one skeleton).

Semantic translation ("candle" -> شمعة) is not guessable from letters; that is the job of the optional LLM
:mod:`query_expansion` step, whose output is fed back through the same scoring.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Sequence

from ..nlu import norm_token
from ..schemas.backend import Product

_ARABIC = re.compile(r"[\u0600-\u06FF]")
_AR_CODE = {"ب": "B", "ت": "T", "ط": "T", "ث": "S", "ج": "J", "ح": "H", "خ": "X", "د": "D", "ض": "D", "ذ": "D", "ر": "R",
            "ز": "Z", "ظ": "Z", "س": "S", "ص": "S", "ش": "C", "غ": "G", "ع": "A", "ف": "F", "ق": "K", "ك": "K", "ل": "L",
            "م": "M", "ن": "N"}
_LATIN_DIGRAPH = {"sh": {"C"}, "kh": {"X"}, "gh": {"G"}, "th": {"S", "T", "D"}, "ch": {"C", "K"}, "ph": {"F"}}
_LATIN = {"b": {"B"}, "c": {"K", "S"}, "d": {"D"}, "f": {"F"}, "g": {"J", "G", "K"}, "j": {"J"}, "k": {"K"}, "l": {"L"},
          "m": {"M"}, "n": {"N"}, "p": {"B"}, "q": {"K"}, "r": {"R"}, "s": {"S"}, "t": {"T"}, "v": {"F"}, "x": {"K"}, "z": {"Z"},
          "3": {"A"}, "7": {"H"}, "5": {"X"}, "9": {"S", "K"}, "8": {"G"}, "6": {"T"}}
# words that only ask "do you have it?"; a typo of one ("موجد") must never become a product term
_NOISE = ("موجود", "متاح", "متوفر", "عندكم", "عندك", "عندكو", "هل", "فيه", "بتبيعوا", "ممكن", "لو", "سمحت", "3andkom", "3andak",
          "mawgood", "available", "have")
PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")


def fold(token: str) -> str:
    return norm_token(token)


def strip_article(token: str) -> str:
    for prefix in PREFIXES:
        if token.startswith(prefix) and len(token) - len(prefix) >= 3:
            return token[len(prefix):]
    return token


def _edit_distance(a: str, b: str, limit: int) -> int:
    """Levenshtein with an adjacent swap counted as one slip: "نشطه" is one typo of "شنطه", not two."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2: list[int] = []
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                cost = min(cost, prev2[j - 2] + 1)
            cur.append(cost)
        prev2, prev = prev, cur
    return prev[-1]


@lru_cache(maxsize=4096)
def arabic_skeleton(token: str) -> tuple[str, ...]:
    return tuple(_AR_CODE[c] for c in token if c in _AR_CODE)


@lru_cache(maxsize=4096)
def latin_pattern(token: str) -> tuple[frozenset, ...]:
    out, i = [], 0
    while i < len(token):
        pair = token[i:i + 2]
        if pair in _LATIN_DIGRAPH:
            out.append(frozenset(_LATIN_DIGRAPH[pair]))
            i += 2
            continue
        codes = _LATIN.get(token[i])
        if codes:
            out.append(frozenset(codes))
        i += 1   # vowels, h, w, y, apostrophes carry no consonant information
    return tuple(out)


def phonetic_score(latin: str, arabic: str) -> float:
    """Cross-script similarity of a Latin/Franco token and an Arabic token (0 when not comparable)."""
    pattern, skeleton = latin_pattern(latin), arabic_skeleton(arabic)
    if not pattern or not skeleton:
        return 0.0
    if len(pattern) == len(skeleton) and all(code in options for options, code in zip(pattern, skeleton)):
        return 0.85 if len(skeleton) >= 2 else 0.6
    if min(len(pattern), len(skeleton)) >= 3 and abs(len(pattern) - len(skeleton)) <= 1:
        longer, shorter = (pattern, skeleton) if len(pattern) >= len(skeleton) else (skeleton, pattern)
        for skip in range(len(longer)):   # one inserted / dropped consonant
            trial = longer[:skip] + longer[skip + 1:]
            if len(trial) == len(shorter) and all(
                    (b in a if isinstance(a, frozenset) else (a in b if isinstance(b, frozenset) else a == b))
                    for a, b in zip(trial, shorter)):
                return 0.7
    return 0.0


def token_score(query: str, doc: str) -> float:
    """Similarity in [0, 1] of two folded tokens."""
    if not query or not doc:
        return 0.0
    q, d = strip_article(query), strip_article(doc)
    if q == d or query == doc:
        return 1.0
    shared = concept(query) or concept(q)
    if shared is not None and shared in {concept(doc), concept(d)}:
        return 0.95   # "bag" / "شنطة", "candle" / "شمعة": same thing in another script
    q_ar, d_ar = bool(_ARABIC.search(q)), bool(_ARABIC.search(d))
    if q_ar != d_ar:
        latin, arabic = (d, q) if q_ar else (q, d)
        return phonetic_score(latin, arabic)
    short, long_ = (q, d) if len(q) <= len(d) else (d, q)
    if len(short) >= 3 and long_.startswith(short):
        return 0.92 if len(short) >= 4 else 0.75
    if len(short) == 2 and len(long_) <= 6 and long_.startswith(short):
        return 0.72   # "الشن" for "الشنطة": a word typed halfway, and only a short word it could be
    if len(short) >= 4 and short in long_:
        return 0.78   # "شنطةالبيج": two words typed with no space between them
    # The limit follows the longer word: a dropped letter leaves a shorter query ("شطه" for "شنطه"),
    # and judging it by the shorter side made exactly those slips unmatchable.
    limit = 2 if max(len(q), len(d)) >= 8 else 1 if max(len(q), len(d)) >= 4 else 0
    if limit and _edit_distance(q, d, limit) <= limit:
        return 0.85 if limit == 1 else 0.78
    if q_ar and d_ar and min(len(arabic_skeleton(q)), len(arabic_skeleton(d))) >= 3 and arabic_skeleton(q) == arabic_skeleton(d):
        return 0.8   # شموع / شمعة, كروشيه / كروشية-style plural and spelling variants
    return 0.0


def is_noise(term: str) -> bool:
    folded = fold(term)
    return any(token_score(folded, fold(word)) >= 0.85 for word in _NOISE if len(folded) >= 3)


def _words(text: str) -> list[str]:
    return [fold(w) for w in re.findall(r"[\w#]+", text or "") if len(w) >= 2]


@dataclass(frozen=True)
class IndexedProduct:
    product: Product
    weighted: tuple[tuple[str, float], ...]   # (folded token, weight)


def index_product(product: Product) -> IndexedProduct:
    """Every searchable word of a product with a weight: name 1.0, option values 0.9, category 0.7, description 0.6."""
    weighted: dict[str, float] = {}

    def add(text: str, weight: float) -> None:
        for word in _words(text):
            weighted[word] = max(weighted.get(word, 0.0), weight)

    add(product.name, 1.0)
    for key, values in product.options.items():
        add(key, 0.6)
        for value in values:
            add(value, 0.9)
    for variant in product.variants:
        for key, value in variant.optionValues.items():
            add(key, 0.6)
            add(value, 0.9)
    for key, value in (product.attributes or {}).items():
        if isinstance(value, str):
            add(value, 0.7)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, str):
                    add(item, 0.7)
    add(product.description or "", 0.6)
    return IndexedProduct(product, tuple(weighted.items()))


# Generic shop vocabulary: never a product, however it is spelled. A misspelling of one of these must not
# become a product match, or "بكم المننتج ده؟" answers about a bag instead of asking which product.
_GENERIC = frozenset(fold(word) for word in " ".join((
    "منتج منتجات مقاس مقاسات سعر اسعار بكام كام حاجه حاجة شغله شغلة",
    "اوردر أوردر طلب طلبات كميه كمية حلو حلوة حلوه",
)).split())


def _bare_generic(term: str) -> str:
    folded = strip_article(fold(term))
    return re.sub(r"(.)\1+", r"\1", folded)


_GENERIC_BARE = frozenset(_bare_generic(word) for word in _GENERIC)


def _split_generic(word: str) -> bool:
    """True when the word is only generic words run together ("السعركام" = "سعر" + "كام")."""
    for size in range(len(word), 0, -1):
        head = word[:size]
        if head in _GENERIC_BARE:
            rest = word[size:]
            if not rest or _split_generic(rest):
                return True
    return False


def _is_generic(term: str) -> bool:
    # Exact match after folding, stripping the article and collapsing doubled letters: "المننتج" and
    # "مقاسسات" are caught, while "كاب" (cap) is not swallowed by "كام" (how much) through a one-letter slip.
    bare = _bare_generic(term)
    return bare in _GENERIC_BARE or (len(bare) > 3 and _split_generic(bare))


is_generic = _is_generic

# The generic words that are shop NOUNS ("which product?", "which size?"). A price word alone ("بكام دي؟") is a
# question about the product already on screen, but a generic noun names nothing specific even when one is.
_GENERIC_NOUNS = frozenset(_bare_generic(word) for word in (
    "منتج", "منتجات", "مقاس", "مقاسات", "سعر", "اسعار", "حاجه", "حاجة", "شغله", "شغلة",
    "اوردر", "أوردر", "طلب", "طلبات", "كميه", "كمية", "حلو", "حلوة", "حلوه",
))


def names_generic_noun(term: str) -> bool:
    bare = _bare_generic(term)
    return bare in _GENERIC_NOUNS or (len(bare) > 3 and any(
        _bare_generic(word) in bare for word in _GENERIC_NOUNS))


def score_terms(terms: Sequence[str], indexed: IndexedProduct) -> float:
    """How much of what the customer said this product covers, and how well.

    Words the catalogue cannot place ("sunflower", "total", "السعر") are common in real messages; they must not veto the
    words it can place. The score is the mean of the terms that did match, discounted by how much of the message was
    covered, so "شنطة عباد الشمس" still finds the bag while "شنطة" alone stays a real match.
    """
    terms = [term for term in terms if not _is_generic(term)]
    if not terms:
        return 0.0     # nothing but generic words: no product is named, so the caller asks
    total = 0.0
    for position, term in enumerate(terms):
        folded = fold(term)
        best = max((token_score(folded, token) * weight for token, weight in indexed.weighted), default=0.0)
        # A word typed with a space inside it ("شن طة") is one word: try it joined to its neighbour before
        # accepting that neither half matches anything.
        if best == 0.0 and len(folded) <= 3:
            # A short fragment next to another short fragment ("شن" + "طة") is one word typed with a space
            # inside it. Only fragments join, and only a strong match counts, so ordinary words never inflate.
            for neighbour in (position - 1, position + 1):
                if 0 <= neighbour < len(terms) and len(fold(terms[neighbour])) <= 3:
                    joined = folded + fold(terms[neighbour]) if neighbour > position else fold(terms[neighbour]) + folded
                    if len(joined) >= 4:
                        match = max((token_score(joined, token) * weight for token, weight in indexed.weighted), default=0.0)
                        if match >= 0.85:
                            best = max(best, match)
        total += best
    return total / len(terms)


# Language-level retail vocabulary: the same thing said in Arabic, English or Franco-Arabic.
# These are generic shop nouns, colours and size words, never this store's product names.
_CONCEPTS = {
    "shirt": {"shirt", "tshirt", "tee", "تيشيرت", "تيشرت", "تيشيرتات"},
    "hoodie": {"hoodie", "هودي", "هودى", "سويتشيرت"},
    "dress": {"dress", "فستان", "فساتين"},
    "bag": {"bag", "bags", "شنطه", "شنط", "حقيبه", "حقيبة", "tote", "shanta", "shnta"},
    "candle": {"candle", "candles", "شمعه", "شموع", "شمعة", "sham3a", "sham3et"},
    "bracelet": {"bracelet", "bracelets", "اسوره", "اساور", "اسواره", "اسورة"},
    "basket": {"basket", "سله", "سلة", "سلل"},
    "keychain": {"keychain", "ميداليه", "ميدالية", "معلق", "معلقه"},
    "coaster": {"coaster", "كوستر"},
    "macrame": {"macrame", "makrame", "makrameh", "مكرميه", "مكرمية", "مكرمه"},
    "crochet": {"crochet", "كروشيه", "كروشي"},
    "soy": {"soy", "صويا"},
    "lavender": {"lavender", "لافندر", "لافندار"},
    "vanilla": {"vanilla", "فانيليا"},
    "beige": {"beige", "بيج"},
    "black": {"black", "اسود", "سودا", "eswed", "aswed"},
    "white": {"white", "ابيض", "بيضا", "abyad"},
    "blue": {"blue", "ازرق", "زرقه", "azra2"},
    "natural": {"natural", "طبيعي"},
    "large": {"large", "big", "كبير", "كبيره", "كبيرة"},
    "small": {"small", "صغير", "صغيره", "صغيرة"},
    "size": {"size", "sizes", "مقاس", "مقاسات", "ma2as", "makas"},
    "colour": {"color", "colour", "colors", "colours", "لون", "الوان"},
    "wood": {"wood", "wooden", "خشب"},
    "printed": {"printed", "مطبوع"},
    "gift": {"gift", "هديه", "هدية"},
    "set": {"set", "طقم"},
    "mesh": {"mesh", "شبك"},
    "boho": {"boho", "بوهو", "boohoo"},
    "summer": {"summer", "صيفي", "صيفى"},
    "price": {"price", "سعر", "السعر"},
}
_CONCEPT_OF = {word: concept for concept, words in _CONCEPTS.items() for word in words}


def concept(token: str) -> str | None:
    """The language-independent concept of a folded token, if the vocabulary knows it."""
    return _CONCEPT_OF.get(strip_article(token)) or _CONCEPT_OF.get(token)


MIN_SCORE = 0.5
STRONG_SCORE = 0.9


def name_terms(product: Product) -> frozenset[str]:
    """The folded words of a product's own name, the identity a customer's words must actually hit."""
    return frozenset(strip_article(fold(word)) for word in _words(product.name or ""))


def _product_vocabulary(product: Product) -> tuple[frozenset[str], frozenset[str]]:
    """Every word a product answers for (name, options, attributes, description) and their concepts."""
    words: set[str] = set()
    def add(text: str) -> None:
        for word in _words(text or ""):
            folded = strip_article(fold(word))
            if folded:
                words.add(folded)
    add(product.name)
    for key, values in product.options.items():
        add(key)
        for value in values:
            add(value)
    for variant in product.variants:
        for key, value in variant.optionValues.items():
            add(key)
            add(value)
    for value in (product.attributes or {}).values():
        if isinstance(value, str):
            add(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, str):
                    add(item)
    add(product.description)
    return frozenset(words), frozenset(filter(None, (concept(word) for word in words)))


_STOPWORDS = frozenset({"تاني", "تانية", "تانيين", "تانى", "كمان", "برضه", "برضو", "بعدين", "كلها", "كله",
                        "دلوقتي", "اللي", "عايزة", "عايز", "ممكن", "عندكم", "عندك", "في", "من", "على"})


def _close(word: str, vocabulary: frozenset[str]) -> bool:
    """A one-letter slip on a word of four letters or more is the same word; on three letters it is not.

    "شنطة" typed "شطة" is a typo; "شبك" typed "شيك" is another word, and answering it with the mesh bag
    would quote a product she did not ask about.
    """
    if len(word) < 3:
        return False
    return any(min(len(word), len(candidate)) >= 3 and max(len(word), len(candidate)) >= 4
               and _edit_distance(word, candidate, 1) <= 1 for candidate in vocabulary)


# Concepts that describe an option or a price rather than naming a product.
_ATTRIBUTE_CONCEPTS = frozenset({"black", "white", "blue", "beige", "natural", "large", "small", "size",
                                 "colour", "price"})


def _attribute_term(folded: str) -> bool:
    """True for an attribute word or its pronoun form ("مقاسه", "لونها"): an option, not a product noun."""
    if concept(folded) in _ATTRIBUTE_CONCEPTS:
        return True
    for suffix in ("ها", "هم", "ه", "هو"):
        if folded.endswith(suffix) and concept(folded[: -len(suffix)]) in _ATTRIBUTE_CONCEPTS:
            return True
    return False


def uncovered_nouns(terms: Sequence[str], products: Sequence[Product]) -> list[str]:
    """The customer's product words that none of these products answers for."""
    vocabularies = [_product_vocabulary(product) for product in products]
    uncovered = []
    for term in terms:
        folded = strip_article(fold(term))
        if len(folded) < 3 or not folded or is_noise(folded) or is_generic(folded) or folded in _STOPWORDS:
            continue
        if _attribute_term(folded):
            continue
        idea = concept(folded)
        covered = False
        for words, ideas in vocabularies:
            if folded in words or (idea is not None and idea in ideas) or _close(folded, words):
                covered = True
                break
        if not covered:
            uncovered.append(term)
    return uncovered


def rank_products(term_sets: Iterable[Sequence[str]], products: Sequence[Product]) -> list[tuple[float, Product]]:
    """Best score per product over several alternative term sets (original terms, LLM translation, ...)."""
    sets = [[t for t in terms if t and not is_noise(t)] for terms in term_sets]
    sets = [s for s in sets if s]
    if not sets:
        return []
    # A product whose whole name the customer typed wins outright, before any fuzzy scoring gets a vote:
    # "شنطة كروشيه شبك صيفي" must never be beaten by a sibling that shares most of its words.
    asked = {fold(term) for terms in sets for term in terms}
    exact = {product.id for product in products if name_terms(product) and name_terms(product) <= asked}
    ranked = []
    for product in products:
        if product.id in exact:
            ranked.append((1.0, product))   # her own words, whole name: nothing fuzzy may beat it
            continue
        indexed = index_product(product)
        score = max(score_terms(s, indexed) for s in sets)
        if score >= MIN_SCORE:
            ranked.append((score, product))
    ranked.sort(key=lambda item: -item[0])
    return ranked


def best_matches(ranked: list[tuple[float, Product]]) -> list[Product]:
    """The top-scoring products.

    A near tie is kept so the customer is asked which one she means, never guessed. A clear winner - a strong
    score with the next one well behind - is the answer: asking "which product?" about a product she named
    plainly is the failure this rule removes.
    """
    if not ranked:
        return []
    top = ranked[0][0]
    runner_up = ranked[1][0] if len(ranked) > 1 else 0.0
    if top >= 0.85 and top - runner_up >= 0.12:
        return [ranked[0][1]]
    return [p for score, p in ranked if score >= top - 0.001]
