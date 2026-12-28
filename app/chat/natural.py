"""Question-focused composition of typed evidence into natural sales replies.

The model composes sentences from fact references, not arbitrary factual prose.
Each reference renders current immutable slots. Mandatory warnings are attached
to the variant they qualify and cannot be dropped, moved to another variant or
replaced by a provider. This is a compositional grammar, not whole-reply templates.
"""
import asyncio
import re
from dataclasses import dataclass, replace
import json
from typing import Literal

from pydantic import Field, StrictStr

from ..nlu import FRANCO_HINT as _FRANCO_HINT, is_internal_option, norm_color, normalize
from ..pipeline.evidence_guard import compile_manifest, GroundingLimits
from ..pipeline.evidence_planner import Resolution
from ..pipeline.price_comparison import compare_verified_pair
from ..providers.base import ProviderUnavailable
from ..providers.evidence import GroundedGeneration
from ..providers.structured import GeminiJSONModel, parse_structured, StructuredOutputError, classify_failure
from ..schemas.backend import InventoryState
from ..schemas.response import E03Intent, ReviewReason
from .responding import ConversationalResponder
from .humanize import Humanizer


class Sentence(GeminiJSONModel):
    fact_ids: list[StrictStr] = Field(min_length=1, max_length=16)
    join: Literal["and", "sentences", "semicolon"]


class NaturalReply(GeminiJSONModel):
    sentences: list[Sentence] = Field(min_length=1, max_length=24)
    warmth: Literal["neutral", "friendly"]
    question_style: Literal["direct", "gentle"]


@dataclass(frozen=True)
class FactClause:
    id: str
    text: str
    kind: str


def money(value, language, script="native"):
    # Decimal formatting only; no binary float or derived/invented price.
    amount = format(value, "f").rstrip("0").rstrip(".") if "." in format(value,"f") else format(value,"f")
    return f"{amount} geneh" if script == "franco" else f"{amount} جنيه" if language == "ar" else f"{value:.2f} EGP"


def option_label(options, language, *, common_size=None, script="native"):
    labels = []
    color_ar = {"اسود":"الأسود", "ابيض":"الأبيض", "ازرق":"الأزرق", "احمر":"الأحمر",
                "اخضر":"الأخضر", "رمادي":"الرمادي", "بيج":"البيج", "وردي":"الوردي"}
    for key,value in options:
        if key.lower() in {"color","colour"} or key in {"اللون","لون"}:
            franco={"اسود":"el eswed","ابيض":"el abyad","ازرق":"el azra2","احمر":"el a7mar","اخضر":"el akhdar"}
            labels.append(franco.get(norm_color(value),value) if script == "franco" else color_ar.get(norm_color(value), value) if language == "ar" else value)
        elif key.lower() == "size" or key in {"مقاس","المقاس"}:
            labels.append(("b nafs el ma2as" if script == "franco" else "بنفس المقاس" if language == "ar" else "in the same size") if common_size == value
                          else (f"ma2as {value}" if script == "franco" else f"مقاس {value}" if language == "ar" else f"size {value}"))
        elif not is_internal_option(key, value):
            labels.append(f"{key} {value}")
    return " ".join(labels)


def stock_review(plan):
    matches = [v for v in plan.variants if v.variant_id in plan.matching_variant_ids]
    return (plan.review_reason == ReviewReason.OUT_OF_STOCK_RISK
            and plan.intent == E03Intent.PURCHASE_INTENT and plan.resolution == Resolution.SINGLE_VARIANT
            and len(plan.products) == len(matches) == 1 and not plan.ambiguities
            and not set(plan.limitations)-{"recorded_observations_not_reservations","no_stable_snapshot"}
            and matches[0].active and matches[0].parent_active and matches[0].options_verified
            and matches[0].recorded_quantity is not None and plan.requested_quantity is not None
            and plan.requested_quantity > matches[0].recorded_quantity)


def _plain_number(text: str) -> str:
    """240.00 and 240 are the same number: compare them as one token."""
    said = text or ""
    if "." in said:
        said = said.rstrip("0").rstrip(".")
    return said or "0"


def _attested_numbers(plan, message=""):
    """Every number this turn can legitimately say: the plan's own facts, plus what she typed."""
    values = set()

    def add(value):
        if value is None:
            return
        try:
            text = f"{float(value):.2f}"
        except (TypeError, ValueError):
            return
        values.add(_plain_number(text))

    for variant in getattr(plan, "variants", ()) or ():
        add(variant.effective_price)
        add(variant.recorded_quantity)
    add(getattr(plan, "requested_quantity", None))
    for number in re.findall(r"\d+(?:[.,]\d+)?", message or ""):
        values.add(_plain_number(number.replace(",", ".")))
    return values


def model_sentence(plan):
    """The model's own sentence, but only when every number in it is attested. Otherwise None."""
    said = (getattr(plan, "model_reply", None) or "").strip()
    if not said:
        return None
    allowed = _attested_numbers(plan, getattr(plan, "customer_message", "") or "")
    for token in re.findall(r"\d+(?:[.,]\d+)?", said):
        if _plain_number(token.replace(",", ".")) not in allowed:
            # The sentence is dropped, not the meaning: the deterministic renderer writes it from the same facts.
            from .model_turn import COUNTERS
            COUNTERS.discarded_numbers += 1
            return None
    return said


def clauses_for(plan):
    compile_manifest(plan, GroundingLimits())
    if (plan.requires_review and not stock_review(plan)) or plan.resolution in {Resolution.SIMPLE_RESPONSE,Resolution.UNSUPPORTED,
            Resolution.UNAVAILABLE,Resolution.INVALID,Resolution.AUTHORIZATION_FAILED,Resolution.SCOPE_MISMATCH,
            Resolution.BUSINESS_INFO,Resolution.CATALOG_LISTING,Resolution.OUT_OF_STOCK,Resolution.NO_MATCH_EXHAUSTED,
            Resolution.NO_MATCH_PARTIAL} or not plan.products:
        return (), ()
    ar = plan.language == "ar"
    franco = plan.reply_script == "franco" or bool(_FRANCO_HINT.search(getattr(plan, "customer_message", "") or ""))
    # The store, the catalogue and every other reply are Arabic: a Franco message is understood as Franco and
    # answered in Arabic, the way a human moderator would, instead of a half-English reply.
    if franco:
        # A Franco message is answered in Arabic, like the rest of the store; English keeps English.
        ar, franco = True, False
    clauses, questions = [], []
    def add(text,kind):
        clauses.append(FactClause(f"f{len(clauses)}",text,kind))
    if len(plan.products) > 1:
        # A category question gets the products and what each costs, not a roll call of names: she asked what
        # is there, and a name without a price is not an answer.
        def _price(product):
            prices = [v.effective_price for v in plan.variants
                      if v.product_id == product.product_id and v.active and v.parent_active
                      and v.effective_price is not None]
            if not prices:
                return ""
            low, high = min(prices), max(prices)
            if low == high:
                return money(low, plan.language, plan.reply_script)
            return (f"من {money(low, plan.language, plan.reply_script)} لـ{money(high, plan.language, plan.reply_script)}"
                    if ar else f"{money(low, plan.language, plan.reply_script)} to {money(high, plan.language, plan.reply_script)}")
        rows = []
        for product in plan.products:
            if not product.active:
                continue
            price = _price(product)
            rows.append(f"{product.name} ({price})" if price else product.name)
        add(" / ".join(rows), "products")
        questions.append(("تقصد أنهي منتج؟", "ممكن تحدد المنتج اللي تقصده؟") if ar
                         else ("Which product do you mean?", "Which of these products did you mean?"))
        return tuple(clauses),tuple(questions)
    product = plan.products[0]
    # A number that is one of the matched variant's own option values is that option, never a count. The plan is
    # rewritten here, once, so nothing downstream of the render can speak of "eighteen pieces" or total them:
    # "تمام 18" on a bracelet sized 16/18 confirms size 18.
    if plan.requested_quantity is not None:
        _one = [v for v in plan.variants if v.variant_id in plan.matching_variant_ids]
        if len(_one) == 1:
            _own = {digits for _key, _value in _one[0].option_values
                    for digits in re.findall(r"\d+", normalize(str(_value)))}
            if str(plan.requested_quantity) in _own:
                plan = replace(plan, requested_quantity=None)

    matched = [v for v in plan.variants if v.variant_id in plan.matching_variant_ids
               and v.active and v.parent_active and v.options_verified]
    if not product.active or not matched:
        # The customer asked for a value this product does not have. Say what it does have,
        # from the verified catalog options, instead of a generic "cannot verify".
        readable = {"color": "اللون", "colour": "اللون", "size": "المقاس"}
        # The value she asked for is the one being refused: listing it under "المتاح" contradicts the refusal in
        # the same sentence ("الاختيار ده مش موجود، والمتاح: بيج").
        _said_values = {normalize(str(value)) for value in (plan.customer_message or "").split()}
        shown = []
        for key, values in product.declared_options:
            if is_internal_option(key) or not values:
                continue
            _rest = [str(value) for value in values
                     if not any(normalize(str(value)) in word or word in normalize(str(value))
                                for word in _said_values if len(word) > 1)]
            if not _rest:
                continue
            label = readable.get(key.lower(), key) if ar else key
            shown.append(f"{label}: {'، '.join(_rest)}")
        if product.active and not shown:
            # The catalog only carries store codes for this product: name the verified prices instead.
            prices = []
            for variant in plan.variants:
                if (variant.product_id == product.product_id and variant.active and variant.parent_active
                        and variant.effective_price is not None):
                    label = money(variant.effective_price, plan.language, plan.reply_script)
                    if label not in prices:
                        prices.append(label)
            if prices:
                add((f"{product.name}: الاختيار ده مش موجود عندنا" if ar else f"{product.name}: That option isn't available here"),
                    "unavailable_selection")
                add(("المتاح عندنا: " + " و ".join(prices)) if ar else ("Available: " + ", ".join(prices)), "available_options")
                questions.append((("تحب أنهي واحد؟",)*2) if ar else (("Which one would you like?",)*2))
                return tuple(clauses), tuple(questions)
        if product.active and shown:
            add((f"{product.name}: الاختيار ده مش موجود عندنا" if ar else f"{product.name}: That option isn't available here"),
                "unavailable_selection")
            add(("المتاح: " + "؛ ".join(shown)) if ar else ("Available: " + "; ".join(shown)), "available_options")
            questions.append((("تحب أنهي واحد؟",)*2) if ar else (("Which one would you like?",)*2))
        else:
            add("مش قادر أتحقق من اختيار نشط بالمواصفات دي" if ar
                else "I can't verify an active variant matching those selections", "unverified")
            questions.append(("تحب نشوف لون أو مقاس تاني؟",)*2 if ar else ("Would you like to check another color or size?",)*2)
        return tuple(clauses), tuple(questions)
    differing = [key for key, _ in product.declared_options
                 if len({dict(v.option_values).get(key) for v in matched}) > 1]
    if len(matched) > 1 and differing and all(is_internal_option(key) for key in differing):
        # The only difference between these variants is a store-side code: the customer sees the
        # same product and price twice. Show each price once, preferring an available variant.
        keep = {}
        for variant in matched:
            current = keep.get(variant.effective_price)
            if current is None or (current.inventory == InventoryState.RECORDED_ZERO
                                   and variant.inventory != InventoryState.RECORDED_ZERO):
                keep[variant.effective_price] = variant
        matched = [v for v in matched if keep.get(v.effective_price) is v]
    first_size = None
    # Arabic customer-facing list: say the shared option once ("باللون الأسود") instead of repeating it per variant.
    shared = {}
    if ar and not franco and not plan.comparison and len(matched) > 1:
        for key in {k for v in matched for k,_ in v.option_values}:
            values = {dict(v.option_values).get(key) for v in matched}
            if len(values) == 1 and None not in values:
                shared[key] = values.pop()
    avail_focus = {"availability","stock","purchase"} if ar and not franco else {"availability","stock"}
    untracked_focus = {"availability","purchase","stock"} if ar and not franco else {"availability","purchase","discovery","stock"}
    for index,v in enumerate(matched[:6]):
        size = next((value for key,value in v.option_values if key.lower() == "size" or key in {"مقاس","المقاس"}),None)
        label = option_label([(k,val) for k,val in v.option_values if k not in shared],
                             "ar" if ar and not franco else plan.language,
                             common_size=first_size if plan.comparison else None,
                             script="native" if (ar and not franco) else plan.reply_script)
        label = label or product.name
        if index == 0:
            first_size = size
        focus = plan.reply_focus
        show_price = (plan.show_price or focus != "purchase" or plan.comparison) and focus != "stock"
        if show_price:
            text = (f"{label} b {money(v.effective_price,plan.language,plan.reply_script)}" if franco else f"{label} بـ{money(v.effective_price,'ar')}" if ar else f"{label}: {money(v.effective_price,plan.language)}") if v.effective_price is not None else (
                f"سعر {label} مش مؤكد" if ar else f"{label}: price unconfirmed")
            if franco and v.effective_price is None:
                text = f"se3r {label} mesh met2akked"
        else:
            text = label
        if plan.intent == E03Intent.PURCHASE_INTENT and plan.requested_quantity is not None and len(matched) == 1:
            q=plan.requested_quantity
            text=(f"lel {q} ket3a men {text}" if franco else f"بالنسبة للـ{q} قطع من {text}" if ar and q > 1
                  else f"بالنسبة لقطعة واحدة من {text}" if ar
                  else f"For {q} units of {text}" if q > 1 else f"For one unit of {text}")
            if show_price and v.effective_price is not None:
                text += " lel ket3a" if franco else " للقطعة" if ar else " per unit"
        # Inventory remains internal unless explicitly requested AND permitted
        # by operator-owned tenant policy. No observation is a reservation.
        if v.inventory == InventoryState.RECORDED_ZERO:
            text += "; mesh metah delwa2ty" if franco else " (مش متاح دلوقتي)" if ar else "; currently out of stock according to the latest information"
        elif focus in {"stock", "price"} and v.recorded_quantity is not None and len(matched) == 1 \
                and plan.allow_stock_quantity_disclosure:
            # A price question about the one variant in view answers with what is recorded as available for it.
            text += f"; el metah {v.recorded_quantity}, mehtag ta2keed" if franco else f" (المتاح {v.recorded_quantity} قطعة)" if ar else f"; latest availability: {v.recorded_quantity} units"
        elif (focus in avail_focus or focus == "price" or len(matched) > 1) and v.inventory == InventoryState.RECORDED_POSITIVE:
            # The same option list says the same thing whichever question produced it.
            # The English said more than the Arabic and the franco: "appears available ... final availability needs
            # confirmation" is a hedge where a price was owed. What is recorded is what is said, in every language,
            # and the standing note that the catalogue can change is a separate sentence, not a qualifier on each
            # line.
            text += "; el tawafor mehtag ta2keed" if franco else " (متاح)" if ar else "; available"
        elif focus in untracked_focus and v.inventory == InventoryState.UNTRACKED:
            text += "; el tawafor mehtag ta2keed" if franco else "، والتوافر محتاج تأكيد" if ar else "; availability needs confirmation"
        if v.effective_price is None and not show_price and focus != "stock":
            text += "; el se3r lesa mesh met2akked" if franco else "، والسعر لسه مش مؤكد" if ar else "; price unconfirmed"
        if shared and index == 0:
            parts = [("باللون " if k.lower() in {"color","colour"} or k in {"اللون","لون"} else "") + option_label([(k,val)], plan.language)
                     for k,val in shared.items()]
            text = f"عندنا {product.name} {' '.join(parts)}: {text}"
        elif index == 0 and len(matched) > 1 and not plan.comparison and product.name not in text:
            # The answer opens with the product, never with "قصدك X؟": the confirmation reads as the assistant
            # guessing, and it rewrites the wording of a turn whose sizes and prices were already right. The
            # loose-match statement stays in the plan for review; it does not get spoken.
            text = f"{product.name}: {text}"   # variants that differ only by a code/option must still say which product they belong to
        add(text,"variant")
        if (plan.requested_quantity is not None and v.recorded_quantity is not None and plan.requested_quantity > v.recorded_quantity
                and len(matched) == 1):   # with several variants the total-stock sentence below says it once
            add("el kammiya mesh metaha bel kamel delwa2ty" if franco else "الكمية دي مش متاحة بالكامل حاليًا" if ar
                else "the full requested quantity is not currently available", "quantity_unavailable")
    exceeded = False
    if (plan.intent == E03Intent.PURCHASE_INTENT and plan.requested_quantity is not None and len(matched) > 1
            and all(v.recorded_quantity is not None for v in matched)):
        total = sum(v.recorded_quantity for v in matched if v.inventory == InventoryState.RECORDED_POSITIVE)
        exceeded = plan.requested_quantity > total
        if exceeded:   # the request cannot be met even across every listed variant
            detail = (f" (المتاح {total} قطعة)" if ar else f" (available: {total})") if plan.allow_stock_quantity_disclosure else ""
            add(f"el kammiya el matloba {plan.requested_quantity} aktar men el metah delwa2ty" if franco
                else f"الكمية المطلوبة ({plan.requested_quantity}) أكتر من المتاح حاليًا{detail}" if ar
                else f"The requested quantity ({plan.requested_quantity}) exceeds what is currently available{detail}", "quantity_exceeds_stock")
    if len(matched) > 6:
        add("فيه اختيارات تانية كمان؛ المعروض هنا جزء منها" if ar
            else "More verified variants exist; these are only some of them", "more_options")
    comparison = compare_verified_pair(plan)
    if comparison is not None:
        by_id = {v.variant_id:v for v in matched}
        lower = option_label(by_id[comparison.lower_id].option_values,plan.language,script=plan.reply_script)
        if comparison.difference == 0:
            text = "el etneen b nafs el se3r" if franco else "الاتنين بنفس السعر" if ar else "Both variants have the same price"
        else:
            difference = money(comparison.difference, "ar" if ar else plan.language,
                               "native" if ar else plan.reply_script)
            text = (f"{lower} arkhas b {difference}" if franco else f"{lower} أرخص بـ{difference}" if ar
                    else f"{lower} is cheaper by {difference}")
        add(text,"verified_price_difference")
    elif plan.comparison and plan.comparison_metric == "price":
        add("el far2 mehtag se3r mo2akkad lel ekhteyareen" if franco else "محتاج سعر مؤكد لكل بديل مطلوب عشان أقارن بينهم" if ar
            else "A confirmed price for each requested alternative is needed for comparison", "comparison_unverified")
    if len(matched) > 1 and comparison is None and any(v.inventory != InventoryState.RECORDED_ZERO for v in matched):
        keys = [key for key,_ in product.declared_options
                if len({dict(v.option_values).get(key) for v in matched}) > 1 and not is_internal_option(key)]
        readable = {"color":"لون", "colour":"لون", "size":"مقاس"}
        english = {"لون":"colour", "اللون":"colour", "مقاس":"size", "المقاس":"size",
                   "حجم":"size", "الحجم":"size", "رايحه":"scent", "الرايحه":"scent",
                   "رائحة":"scent", "الرائحة":"scent"}
        # The reply speaks the customer's language: an Arabic option key never leaks into an English question.
        label = " / ".join(readable.get(k,k) for k in keys) if ar else " / ".join(english.get(k, k) for k in keys)
        if franco:
            questions.append(("anhi ekhteyar ynasebak?","t7eb anhi ekhteyar?"))
        elif ar:
            questions.append((f"تحب أنهي {label} يناسبك أكتر؟",)*2 if label else ("تحب أنهي واحد يناسبك أكتر؟",)*2)
        elif label:
            questions.append((f"Which {label} do you prefer?",f"Which {label} would you like?"))
        else:
            questions.append(("Which one would you prefer?","Which one would you like?"))
    if plan.comparison and len(matched) < 2:
        add("مش لاقي كل البدائل المطلوبة" if ar else "I couldn't find all the requested alternatives", "incomplete")
    if plan.intent == E03Intent.PURCHASE_INTENT:
        q = plan.requested_quantity
        if q is not None:
            if len(matched) == 1 and q > 1 and matched[0].effective_price is not None:
                line_total = matched[0].effective_price * q
                add(("el egbary " if franco else "الإجمالي " if ar else "Total ")
                    + money(line_total, plan.language, plan.reply_script), "order_total")
            if len(matched) != 1 and not exceeded:
                add(f"el matloob {q} ket3a" if franco else f"الكمية المطلوبة مبدئيًا {q} قطع" if ar
                    else f"Requested quantity: {q}", "purchase")
            if stock_review(plan):
                questions.append(("nerage3 el tawafor ma3 el mas2ool?",)*2 if franco else
                    ("نراجع إمكانية توفير الكمية مع المسؤول؟",)*2 if ar else
                    ("Would you like the team to review availability for this quantity?",)*2)
            elif len(matched) == 1 and matched[0].inventory == InventoryState.RECORDED_POSITIVE and not (ar and not franco):
                add("el tawafor el neha2y mehtag ta2keed" if franco else "التوافر النهائي محتاج تأكيد" if ar
                    else "Final availability needs confirmation", "availability_caveat")
        elif not (len(matched) == 1 and matched[0].inventory == InventoryState.RECORDED_ZERO):
            # The one option in view has no stock on its record. The sentence above already says it is not
            # available; asking how many of it she wants asks her to order what the shop cannot send. The
            # question is dropped, not reworded: naming the colour that IS available instead is the shop's own
            # sentence to write, and the bot does not write new ones.
            questions.append(("mehtag kam ket3a?","t7eb kam ket3a?") if franco else ("محتاج كام قطعة؟","تحب كام قطعة؟") if ar else ("How many would you like?","What quantity would you like?"))
    return tuple(clauses),tuple(questions)


def validate_composition(proposal, clauses):
    if not isinstance(proposal,NaturalReply):
        raise StructuredOutputError("grounding_guard_rejected")
    ids = [identifier for sentence in proposal.sentences for identifier in sentence.fact_ids]
    if ids != [c.id for c in clauses]:
        raise StructuredOutputError("grounding_guard_rejected")
    return proposal


# The asks a turn can need, and the words that show the reply already makes one. A model sentence may phrase
# the ask its own way; what must not happen is the ask disappearing.
_ASK_WORDS = {
    "quantity": ("كام", "كم", "كمية", "قطعة", "قطعتين", "quantity", "how many"),
    "option": ("لون", "اللون", "مقاس", "المقاس", "colour", "color", "size"),
    "product": ("منتج", "أنهي", "انهي", "which product", "which one", "تقصد"),
}


def _ask_kind(question: str) -> str | None:
    said = normalize(question or "")
    for kind, words in _ASK_WORDS.items():
        if any(normalize(word) in said for word in words):
            return kind
    return None


def _asks_about(reply: str, question: str) -> bool:
    """True when the reply already asks what `question` asks, in any wording of the same kind."""
    kind = _ask_kind(question)
    if kind is None:
        return False
    said = normalize(reply or "")
    return any(normalize(word) in said for word in _ASK_WORDS[kind])


def _questions_only(text: str) -> str:
    """Only the sentences that ask something, so a word inside a statement never counts as a question."""
    return " ".join(sentence for sentence in re.split(r"(?<=[؟?])\s*", text or "")
                    if "؟" in sentence or "?" in sentence)


_NAME_PREFIX = re.compile(r"^\s*(?:تمام|طيب|أهلاً|اهلا)\s+يا\s+([^،,\s]+)")


def _model_sentence_ok(plan, sentence) -> bool:
    """The two failure modes her live turns showed: a greeting by a name we do not have, and a sentence said
    twice in one message."""
    said = (sentence or "").strip()
    if not said:
        return False
    match = _NAME_PREFIX.match(said)
    if match:
        known = str(getattr(plan, "customer_name", "") or "").strip()
        if not known or match.group(1) != known.split()[0]:
            return False
    parts = [part.strip() for part in re.split(r"(?<=[.!؟])\s+", said) if part.strip()]
    keys = [normalize(part) for part in parts]
    if len(keys) != len(set(keys)):
        return False
    return True


def render(plan, proposal, clauses, questions):
    lookup = {c.id:c.text for c in clauses}
    ar = plan.language == "ar"
    franco = plan.reply_script == "franco" or bool(_FRANCO_HINT.search(getattr(plan, "customer_message", "") or ""))
    if franco:
        # A Franco message is answered in Arabic, like the rest of the store; English keeps English.
        ar, franco = True, False
    adopted = model_sentence(plan)
    if adopted is not None and not _model_sentence_ok(plan, adopted):
        # A model sentence that greets her by a name we do not have, or says the same thing twice, is not used:
        # the plan's own sentence is the answer.
        adopted = None
    if adopted is not None:
        # Her own sentence, already checked against this turn's facts. The guards below still run on it.
        if ar:
            adopted = re.sub(r"\s*\bEGP\b", " جنيه", adopted)
        # The question this turn needs is not the model's to drop. A model sentence that states the product and
        # its price but never asks for the count leaves the order flow with nothing to answer, so any ask the
        # deterministic reply would have made is added back when the sentence does not already make it.
        missing, _kinds = [], set()
        for pair in (questions or ()):
            kind = _ask_kind(pair[0])
            # One question per kind, and none that the sentence already asks: a two-product turn carries a
            # colour question per product, and appending the second one reads as asking the colour twice.
            if kind is None or kind in _kinds or _asks_about(adopted, pair[0]):
                continue
            _kinds.add(kind)
            missing.append(pair[0])
        if missing:
            adopted = adopted.rstrip(" .،") + ". " + " ".join(missing)
        return plan.to_response().model_copy(update={"reply": adopted})
    sentences = []
    for sentence in proposal.sentences:
        join = (" w " if franco else "، و" if ar else ", and ") if sentence.join == "and" else ("; " if franco else "؛ " if ar else "; ") if sentence.join == "semicolon" else ". "
        sentences.append(join.join(lookup[i] for i in sentence.fact_ids))
    reply = ". ".join(sentences)
    if ar:
        # An Arabic reply never carries the Latin currency code.
        reply = re.sub(r"\s*\bEGP\b", " جنيه", reply)
    _loose_open = any(getattr(statement, "kind", "") == "loose_match" and getattr(statement, "text", "")
                      for statement in (getattr(plan, "statements", ()) or ()))
    if proposal.warmth == "friendly" and not plan.comparison and not _loose_open:
        # "تمام،" in front of "قصدك X؟" would read as agreeing with itself; the confirmation opens the reply.
        reply = ("tamam, " if franco else "تمام، " if ar else "Sure, ") + reply
    if questions:
        # One question per missing thing: a two-product turn can carry a colour question per product, and the
        # reply then asks the colour twice ("تحب أنهي اللون يناسبك أكتر؟" and "تحب أنهي اللون في شنطة شبك: بيج
        # ولا أسود؟"). The first of each kind is kept, in the order the plan produced them.
        kept, _kinds = [], set()
        for pair in questions:
            kind = _ask_kind(pair[0])
            if kind is not None and kind in _kinds:
                continue
            # The sentence the plan already wrote may ask the same thing in other words: "محتاج كام قطعة؟" from
            # the planner and "محتاج كام قطعة من X؟" from the cart are one question, and asking it twice reads
            # as a bot that did not hear the first one.
            if kind is not None and _asks_about(_questions_only(reply), pair[0]):
                continue
            if kind is not None:
                _kinds.add(kind)
            kept.append(pair)
        reply += ". " + " ".join(pair[proposal.question_style == "gentle"] for pair in kept)
    # A sentence the planner wrote for this turn - "the discount is the shop owner's call" - is part of the
    # answer: a price complaint answered with the price alone reads as if the complaint was ignored.
    for statement in getattr(plan, "statements", ()) or ():
        if getattr(statement, "kind", "") in {"owner_review", "discount_review"} and getattr(statement, "text", ""):
            reply += " " + statement.text
            break
    if ar and not franco:
        # An Arabic reply carries no Latin currency code: the amount is written in Arabic either way.
        reply = re.sub(r"\s*\bEGP\b", " جنيه", reply)
    return plan.to_response().model_copy(update={"reply":reply})


class NaturalResponder(ConversationalResponder):
    """Provider-independent guarded composer used by every local chat mode."""
    def fallback(self, plan, reason, violations=()):
        try:
            clauses, questions = clauses_for(plan)
            if clauses:
                proposal = NaturalReply(sentences=[Sentence(fact_ids=[c.id for c in clauses],join="and")],
                                        warmth="neutral",question_style="direct")
                return GroundedGeneration(render(plan,proposal,clauses,questions),"deterministic",
                                          fallback_reason=reason,guard_violations=tuple(violations))
        except (ValueError,TypeError,AttributeError):
            pass
        return super().fallback(plan,reason,violations)

    async def generate(self,plan):
        generation = await self._compose(plan)
        return await self._humanized(plan,generation)

    async def _humanized(self,plan,generation):
        """One guarded rewrite for a human tone; the verified draft survives any failure."""
        rewrite = await Humanizer(self.client,self.settings).apply(
            generation.response.reply,
            customer_message=getattr(plan,"customer_message","") or "",
            language=getattr(plan,"language","ar"))
        if rewrite.source != "model":
            return generation
        return GroundedGeneration(generation.response.model_copy(update={"reply":rewrite.reply}),
                                  generation.source + "_humanized", model=generation.model,
                                  fallback_reason=generation.fallback_reason,
                                  provider_diagnostics=generation.provider_diagnostics)

    async def _compose(self,plan):
        try:
            clauses,questions = clauses_for(plan)
        except (ValueError,TypeError,AttributeError):
            return self.fallback(plan,"invalid_plan")
        if not clauses:
            return self.fallback(plan,"protected_plan")
        default = NaturalReply(sentences=[Sentence(fact_ids=[c.id for c in clauses],join="and")],
                               warmth="neutral",question_style="direct")
        proposal,source,model,failure,diagnostics = default,"conversational_rules",None,None,()
        if self.client is not None:
            payload = {"language":plan.language,"focus":plan.reply_focus,"comparison":plan.comparison,
                       "facts":[{"id":c.id,"clause":c.text,"kind":c.kind} for c in clauses],
                       "questionsRequired":bool(questions)}
            def parse(text):
                return validate_composition(parse_structured(NaturalReply,text),clauses)
            try:
                prompt = json.dumps(payload,ensure_ascii=False)
                if len(prompt) > 16000:
                    raise StructuredOutputError("prompt_limit")
                provider_result = await asyncio.wait_for(self.client.call(stage="conversation-reply",models=self.settings.generator_models,
                    system=("Compose a concise natural sales reply, especially Egyptian Arabic. Group related verified clauses "
                            "into sentences with appropriate conjunctions. Use every fact id exactly once, in supplied order. "
                            "Choose warmth and question style for the customer. No free prose, new facts, prices, preferences "
                            "or order actions. Never imply a notification, reservation, stock guarantee or restock promise. "
                            "Inventory disclosure and review offers are controlled by Python; preserve every warning. "
                            "Questions and factual slots are rendered by Python. Return NaturalReply JSON."),
                    user=prompt,schema=NaturalReply,parse=parse,temperature=0.3,mime="application/json"),
                    timeout=self.settings.chat_total_timeout_seconds + 1)
                proposal,model = provider_result
                validate_composition(proposal,clauses)
                source = getattr(provider_result,"provider","gemini") + "_conversation"
                diagnostics = getattr(provider_result,"failures",())
            except Exception as error:
                proposal = default
                failure = "reply_unavailable_or_guard_rejected"
                diagnostics = error.diagnostics if isinstance(error,ProviderUnavailable) else (classify_failure(error,"parse"),)
        response = render(plan,proposal,clauses,questions)
        if len(response.reply) > 20000:
            return self.fallback(plan,"reply_limit")
        return GroundedGeneration(response,source,model=model,fallback_reason=failure,provider_diagnostics=diagnostics)
