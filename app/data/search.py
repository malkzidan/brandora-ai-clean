"""Standalone product-search terms, separated from conversational intent text.

Reuse legacy token aliases/Arabic article normalization without changing v1 NLU
or loosening its matcher threshold. Comparison/question language is not a name.
"""
import re

from ..nlu import extract_entities, normalize, color_of, SYN, strip_order_filler


_FILLER = frozenset(normalize("""
products product show catalog catalogue قصدي اقصد المقصود قارن مقارنه انا محتار محتاره بين
انهي ايهما واحد ارخص اغلي اوفر افضل احسن بس مش عارف عارفه السعر فرق الفرق
compare comparison cheaper cheapest expensive less more difference versus vs better prefer
torn between about actually please tell goes both الاتنين طب رايي غيرت بدل
quantity كميه pale
ana me7tar ben wel anhi a7san arkhas ar5as far2 se3r
3andkom 3ayez 3ayza bekam bkam etneen meno
el al bel bil b fi men 3ala 3an ya kam eh eih kda bas howa heya ana enta total
تاني تانية تانين تانيه تانى اخرى اخر غير كمان برضه برضو
غالي غاليه غالية رخيص رخيصه رخيصة شويه شوية اوي أوي كتير جدا
محل المحل محلي شغل شغلي بيزنس shop store business
expensive pricey cheap cheaper cheapest costly
""").split())
_ATTRIBUTE_WORDS = frozenset("مقاس مقاسات لون الوان سعر اسعار كميه كميه كمية حجم احجام".split())
_LEXICAL = {  # Query aliases help find catalog evidence without establishing product facts.
    "cotton": "قطن",
    "اساور": "اسوره",
    "اسواره": "اسوره",
    "اسورات": "اسوره",
    "bracelet": "اسوره",
    "bracelets": "اسوره",
    "bead": "خرز",
    "beads": "خرز",
    "colorful": "ملون",
    "colourful": "ملون",
    "شموع": "شمعه",
    "candle": "شمعه",
    "candles": "شمعه",
    "معلقات": "معلقه",
    "مكرمه": "مكرميه",
    "كروشي": "كروشيه",
    "كروشى": "كروشيه",
    # English and Franco product nouns, mapped onto the Arabic catalogue terms. The model expander still
    # carries the long tail in production; these are the words customers actually type.
    "sunflower": "عباد الشمس",
    "sunflowers": "عباد الشمس",
    "bag": "شنطه",
    "bags": "شنطه",
    "pouch": "شنطه",
    "soy": "صويا",
    "soya": "صويا",
    "lavender": "لافندر",
    "mesh": "شبك",
    "net": "شبك",
    "macrame": "مكرميه",
    "macramé": "مكرميه",
    "makrame": "مكرميه",
    "crochet": "كروشيه",
    "candle": "شمعه",
    "candles": "شمعه",
    "bracelet": "اسوره",
    "bracelets": "اسوره",
    "keychain": "سلسله",
    "shams": "الشمس",
    "3abbad": "عباد",
    "3abad": "عباد",
    "3abed": "عباد",
    "3abbshams": "عباد الشمس",
    "shabak": "شبك",
    "shaneta": "شنطه",
    "shanta": "شنطه",
    "shanet": "شنطه",
    "sham3a": "شمعه",
    "shama": "شمعه",
    "eswera": "اسوره",
    "aswera": "اسوره",
    "eswara": "اسوره",
}
_FRANCO = {"eswed":"Black", "aswed":"Black", "abyad":"White", "azra2":"Blue"}
_TRANSLITERATED_TERMS = {"sayfy": "صيفي", "sayfi": "صيفي", "seify": "صيفي",
                         "mo3alaa": "معلقه", "mo3alla": "معلقه", "mo3alaqa": "معلقه"}


_REFERENCE_ONLY = frozenset({
    "منه", "منها", "منهم", "ده", "دي", "ديه", "دول", "وده", "ودي", "وديه", "ودول", "مقاسه", "مقاسها",
    "لونه", "لونها", "سعره", "سعرها", "كام", "بكام", "بكم", "ايه", "إيه", "الاتنين", "التلاته", "واحد",
    "واحده", "واحدة", "طيب", "خلاص", "meno", "menha", "it", "that", "this", "them", "these", "same", "one",
    "how", "much", "is", "the", "a", "of", "in", "stock", "left",
    # a bare attribute reference ("نفس المقاس", "نفس اللون") is about the last product too
    "نفس", "مقاس", "المقاس", "لون", "اللون", "سعر", "السعر", "نفسه", "نفسها",
    "size", "color", "colour", "price",
})


def names_its_own_subject(text: str) -> bool:
    """True when the message carries a word that could name something, not just a pronoun or a price word.

    A pronoun next to a subject the customer names herself ("الشنطة الكروشيه في منها الوان؟") is about that
    subject, not about the last product: the question has to be looked up, never replaced by "which product?".
    """
    return bool(set(search_terms(text or "")) - _REFERENCE_ONLY)


# English product phrases the catalogue names in Arabic. A single word alias cannot reach these: "bed sheet" is
# two tokens, and neither of them is the product.
_ENGLISH_PHRASES = {
    "bed sheet": "مفرش سرير", "bed sheets": "مفرش سرير", "bedsheet": "مفرش سرير", "bedsheets": "مفرش سرير",
    "sheet set": "مفرش سرير", "bed cover": "مفرش سرير", "bedspread": "مفرش سرير",
    "wall hanging": "مكرمية", "wall art": "مكرمية", "key chain": "سلسلة مفاتيح", "key ring": "سلسلة مفاتيح",
    "table runner": "مفرش سفرة", "gift box": "علبة هدايا", "gift set": "طقم هدايا",
    "beaded bracelet": "اسورة خرز", "bead bracelet": "اسورة خرز", "steel bracelet": "اسورة ستانلس",
    "crochet bag": "شنطة كروشيه", "mesh bag": "شنطة شبك", "candle set": "طقم شموع",
}


def search_terms(text):
    terms = []
    text = re.sub(r"^(?:حلو|تمام|ماشي) (?=(?:عايز\w*|عاوز\w*|هاخد|هاتي|هاتلي)\b)", "", normalize(text))
    text = re.sub(r"\b(?:el|al) (\w+)", lambda match:
                  match[1] if match[1] in _TRANSLITERATED_TERMS else match[0], text)
    # An English phrase for a product the catalogue names in Arabic is the product's name, not two stray words.
    for phrase, arabic in _ENGLISH_PHRASES.items():
        text = re.sub(r"(?<!\w)" + re.escape(phrase) + r"(?:e?s)?(?!\w)", arabic, text, flags=re.I)
    for token in extract_entities(strip_order_filler(text)).product_tokens:
        word, key = normalize(token.orig), token.key
        # Also compare the bare form without the leading conjunction/article so lexical aliases can match it.
        original = token.orig
        original_unjoined = original[1:] if original.startswith("و") else original
        unjoined = word[1:] if word.startswith("و") else word
        bare = unjoined[2:] if original_unjoined.startswith("ال") else unjoined
        # "للمفرش" is "إلى المفرش": the ل + ال prefix is the same article, and the word after it is the product
        # she is naming. Without this "نرجع للمفرش تاني" named no product at all and the bag stayed in focus.
        if original_unjoined.startswith("لل") and len(unjoined) > 3:
            bare = unjoined[2:]
        # "بمقاسات تانية" asks about an attribute, it does not name a product: the preposition form is dropped too.
        prefixed = unjoined[1:] if unjoined[:1] in {"ب", "ل", "ك", "ف"} else ""
        if (word in _FILLER or key in _FILLER or unjoined in _FILLER or bare in _FILLER
                or prefixed in _ATTRIBUTE_WORDS or prefixed in _FILLER
                or re.fullmatch(r"زود(?:ي|لي|يلنا)?", word)):
            continue
        if word != bare and not (
            extract_entities(bare).product_tokens
            or _LEXICAL.get(bare) or _LEXICAL.get(unjoined) or _TRANSLITERATED_TERMS.get(bare)
        ):
            continue
        if color_of(normalize(_FRANCO.get(bare, bare))) is not None:
            continue
        key = (_TRANSLITERATED_TERMS.get(bare) or _LEXICAL.get(bare) or _LEXICAL.get(unjoined)
               or _LEXICAL.get(key) or (bare if word != bare else key) or key)
        if key not in terms:
            terms.append(key)
    return tuple(terms)


def canonical_search(text):
    return " ".join(search_terms(text))[:160]


def named_comparison(text: str) -> tuple[str, ...]:
    """Extract two named subjects from an explicit comparison question."""
    question = normalize(text)
    english = re.fullmatch(r"(?:compare|(?:what is |whats )?the difference between) (.+?) (?:and|versus|vs) (.+)", question)
    arabic = re.fullmatch(r"(?:(?:ايه|ما) )?(?:الفرق|فرق|المقارنه) بين (.+)", question)
    if english:
        pairs = [english.groups()]
    elif arabic:
        subjects = arabic[1]
        pairs = [(subjects[:separator.start()], subjects[separator.end():].lstrip())
                 for separator in _comparison_separators(subjects)]
    elif re.search(r"(?:انهي|ايهما|مين|which|what)\b.*(?:ارخص|اغلي|احسن|افضل|cheaper|cheapest|better)", question) and _comparison_separators(question):
        # "أنهي أرخص، شنطة عباد الشمس ولا الشيك الصيفي؟": the separator already names both subjects.
        pairs = [(question[:separator.start()], question[separator.end():].lstrip())
                 for separator in _comparison_separators(question)]
        # Drop the leading question words from the first subject ("انهي ارخص، ...").
        pairs = [(re.sub(r"^.*?(?:ارخص|اغلي|احسن|افضل|cheaper|cheapest|better)\s*", "", first).lstrip(" ،,"), second)
                 for first, second in pairs]
    else:
        # "مش عارفة أختار بين الشمعة والاسورة" / "can't decide between the candle and the bracelet".
        cue = re.search(r"(?:مش عارف\w*|مش قادر\w*|محتار\w*|مش متأكد\w*|اختار|أختار|اختيار|افضل|أفضل|احسن|أحسن|"
                        r"choose|pick|decide|undecided|torn)", question)
        between = re.search(r"\bbetween\s+(.+)|(?:^|\s)بين\s+(.+)", question)
        if not cue or not between:
            return ()
        subjects = (between[1] or between[2]).strip()
        pairs = [(subjects[:separator.start()], subjects[separator.end():].lstrip())
                 for separator in _comparison_separators(subjects)]
    valid = [pair for pair in pairs if all(search_terms(subject) for subject in pair)]
    return valid[0] if len(valid) == 1 else ()


def _comparison_separators(subjects: str):
    # Arabic attaches the conjunction: "الشمعة والاسورة" has no space before "و".
    return list(re.finditer(r"\s+ولا\s+|\s+و\s+|\s+and\s+|\s+vs\.?\s+|\s+or\s+|(?<=\s)و(?=\S)", subjects))


def product_anchors(text):
    return frozenset(search_terms(text)) & frozenset(SYN.values())


def mentioned_colors(text):
    colors = []
    for word in normalize(text).split():
        word = word[1:] if word.startswith("و") else word
        color = color_of(normalize(_FRANCO.get(word,word)))
        if color is not None and color not in colors:
            colors.append(color)
    return tuple(colors)


def is_price_comparison(text):
    words = {w[2:] if w.startswith("ال") else w for w in normalize(text).split()}
    return bool(words & {"ارخص","اغلي","اوفر","cheaper","cheapest","expensive","difference","arkhas","ar5as","far2"}
                or "فرق السعر" in normalize(text))


def selection_text(text):
    """Remove only an explicitly superseded known option, never a product noun.

    Works on either side of a correction: White instead of Black, or instead
    of Black I want a cap. The original message still goes to understanding.
    """
    value=normalize(text)
    cue=r"(?:بدلا من|بدل|instead of|rather than)"
    def old_size(match):
        return " " if extract_entities(match.group()).size else match.group()
    value=re.sub(r"(?<!\w)"+cue+r"\s+(?:مقاس|size)\s+\S+",old_size,value)
    def old_color(match):
        return " " if color_of(normalize(match.group(1))) is not None else match.group()
    return re.sub(r"(?<!\w)"+cue+r"\s+(?:(?:اللون|لون|color|colour)\s+)?(\S+)",old_color,value)
