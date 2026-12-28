"""Standalone read-only planning from scoped Backend evidence. No tool execution.

Draft statements are deterministic material for later generation/guarding, not a
new live response path. Legacy Planner, Guard and v1 behavior remain unchanged.
"""
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from enum import Enum
from uuid import UUID

from pydantic import ValidationError

from ..data.history import PreparedHistory, is_contextual_followup
from ..data.options import resolve_options, variant_matches_options, variant_options_valid
from ..data.retrieval import RetrievalDecision, RetrievalQuery, RetrievalResult, SearchCoverage, VariantCoverage
from ..nlu import FRANCO_HINT, is_asking_for_the_rest, is_decline, is_internal_option, is_pure_confirmation, detect_language, extract_entities, normalize, with_lam
from ..data.routing import inquiry_intent
from ..data.catalog_view import all_variants_out_of_stock, categories, price_range, product_in_stock
from ..data.price_filter import parse_price_filter
from ..data.search import product_anchors, search_terms
from ..data.fuzzy import STRONG_SCORE, best_matches, fold, index_product, rank_products, score_terms, strip_article, token_score
from ..layer1 import closing_kind, is_symbols_only, social_kind, split_greeting, strict_greeting
from ..prompts.templates import t
from ..schemas import E03Intent, Intent, OWNER_REVIEW_INTENTS
from ..schemas.backend import SelectionRef, APPLICATION_CURRENCY, BusinessInformation, InventoryState, Page, Product, ProductVariant, RetrievalStatus
from ..schemas.response import AiResponse, ReviewReason
from ..schemas.inquiry import Inquiry as PlanningInquiry  # compatibility name

logger = logging.getLogger(__name__)


class Resolution(str, Enum):
    SIMPLE_RESPONSE = "simple_response"
    BUSINESS_INFO = "business_info"
    PRODUCT_AMBIGUITY = "product_ambiguity"
    SINGLE_VARIANT = "single_variant"
    MULTIPLE_VARIANTS = "multiple_variants"
    NO_MATCH_EXHAUSTED = "no_match_exhausted"
    NO_MATCH_PARTIAL = "no_match_partial"
    MISSING_DETAIL = "missing_detail"
    INACTIVE = "inactive"
    CLARIFY = "clarify"
    UNSUPPORTED = "unsupported"
    CATALOG_LISTING = "catalog_listing"
    OUT_OF_STOCK = "out_of_stock"
    UNAVAILABLE = "unavailable"
    INVALID = "invalid"
    AUTHORIZATION_FAILED = "authorization_failed"
    SCOPE_MISMATCH = "scope_mismatch"


@dataclass(frozen=True)
class EvidenceSource:
    tool: str
    envelope_index: int | None
    path: str = field(repr=False)


@dataclass(frozen=True)
class ProductFact:
    product_id: UUID = field(repr=False)
    business_id: UUID = field(repr=False)
    name: str = field(repr=False)
    base_price: Decimal | None
    active: bool
    sellable: bool
    declared_options: tuple[tuple[str, tuple[str, ...]], ...] = field(repr=False)
    source: EvidenceSource


@dataclass(frozen=True)
class VariantFact:
    product_id: UUID = field(repr=False)
    variant_id: UUID = field(repr=False)
    option_values: tuple[tuple[str, str], ...] = field(repr=False)
    effective_price: Decimal | None
    currency: str
    inventory: InventoryState
    recorded_quantity: int | None
    active: bool
    parent_active: bool
    options_verified: bool
    source: EvidenceSource
    parent_source: EvidenceSource


@dataclass(frozen=True)
class CandidateReference:
    product_id: UUID = field(repr=False)
    variant_id: UUID | None = field(repr=False)
    origin: str
    revalidated: bool


@dataclass(frozen=True)
class GroundedStatement:
    kind: str
    text: str = field(repr=False)
    sources: tuple[EvidenceSource, ...]
    product_id: UUID | None = field(default=None, repr=False)
    variant_id: UUID | None = field(default=None, repr=False)


@dataclass(frozen=True)
class EvidencePlan:
    intent: E03Intent
    language: str
    resolution: Resolution
    products: tuple[ProductFact, ...] = field(default=(), repr=False)
    variants: tuple[VariantFact, ...] = field(default=(), repr=False)
    references: tuple[CandidateReference, ...] = field(default=(), repr=False)
    matching_variant_ids: tuple[UUID, ...] = field(default=(), repr=False)
    selected_variant_id: UUID | None = field(default=None, repr=False)
    requested_quantity: int | None = None  # customer request, never reserved inventory
    requires_clarification: bool = False
    requires_review: bool = False
    missing_facts: tuple[str, ...] = ()
    ambiguities: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    catalog_coverage: SearchCoverage = SearchCoverage.NOT_SEARCHED
    variant_coverage: tuple[VariantCoverage, ...] = field(default=(), repr=False)
    statements: tuple[GroundedStatement, ...] = field(default=(), repr=False)
    comparison: bool = False
    reply_focus: str = "discovery"
    show_price: bool = True
    reply_script: str = "native"
    comparison_metric: str = "preference"
    comparison_alternatives: tuple[tuple[str, tuple[str, ...]], ...] = field(default=(), repr=False)
    review_reason: ReviewReason | None = None
    allow_stock_quantity_disclosure: bool = False
    # The delivery fee the store records, supplied by the stage that read the record: a summary renders this
    # number, it never works one out. None means the store records no fee or delivery is switched off.
    delivery_fee: Decimal | None = None
    customer_message: str = ""                    # the turn being answered, for tone only (never a fact source)
    model_reply: str | None = None                # the model's own sentence, used only if its numbers are attested

    # Statement kinds that may be shown to a customer. Everything else is evidence for the model and the guard:
    # raw observations, option keys and recorded quantities are internal state, never a shop's sentence.
    INTERNAL_KINDS = frozenset({"variant_observation", "product_observation", "catalog_observation",
                                "observation", "evidence", "stock_observation"})

    @property
    def draft(self) -> str:
        return "\n".join(statement.text for statement in self.statements)

    @property
    def customer_draft(self) -> str:
        """Only the sentences a customer may read, in order. Empty when the plan holds nothing sayable."""
        said = [statement.text for statement in self.statements if statement.kind not in self.INTERNAL_KINDS]
        return "\n".join(text for text in said if text.strip())

    @property
    def selection(self):
        """The one product (and variant) this answer put in front of the customer, for the next turn."""
        if not self.products:
            return None
        # A list is state too: the first product anchors it and the whole ordered list travels with it,
        # so an ordinal ("التانية") still resolves on the next turn without any reconstruction.
        product = self.products[0]
        variant = self.selected_variant_id
        if variant is None and len(self.matching_variant_ids) == 1:
            variant = self.matching_variant_ids[0]
        return SelectionRef(productId=str(product.product_id),
                            variantId=str(variant) if variant is not None else None,
                            shownProductIds=[str(fact.product_id) for fact in self.products])

    def to_response(self) -> AiResponse:
        """Schema-compatible deterministic draft; never creates an order candidate.

        The reply is built from customer-safe sentences only. A plan that holds nothing sayable - a fallback that
        only has raw observations - asks the one clarifying question instead of leaking its facts.
        """
        return AiResponse(intent=self.intent, reply=self.draft, requiresReview=self.requires_review,
                          orderCandidate=None, selection=self.selection)


# Anything that only exists inside our own reasoning: raw option-key syntax, our field labels, a Latin currency
# code inside Arabic text, or a pipe-separated fact list. None of it may reach a customer.
_INTERNAL_MARKERS = re.compile(r'\[\s*[^\]\n]{1,40}=\s*"|(?:^|\n)\s*(?:المنتج|الكمية المسجلة|المخزون المسجل)\s*:'
                               r'|recorded stock\s*:|option_values'
                               r'|لم يتم إنشاء أو تعديل طلب|no order has been created or changed'
                               r'|لم يتم تغيير سعر أو طلب فعلي|no price or actual order was changed')
# A parenthesised option key and value is the same internal syntax in another costume: "(الرائحة: قرفة)",
# "(المقاس: 16, اللون: أسود)", "(size: M)". A customer reads "برائحة قرفة" / "بمقاس 16", never the field form.
_OPTION_PAREN = re.compile(r"\(\s*([^()\n:]{1,40}?)\s*[:：]\s*([^()\n]{1,60}?)\s*\)")
_ARABIC = re.compile(r"[\u0600-\u06FF]")


def _option_phrase(key: str, value: str, ar: bool) -> str:
    """One option as a customer says it: "مقاس 16" / "برائحة قرفة" / "size M"."""
    said = (key or "").strip()
    if ar and said.startswith("ال") and len(said) > 2:
        return f"ب{said[2:]} {value.strip()}"
    return f"{said} {value.strip()}".strip()


def human_option_label(label: str, ar: bool | None = None) -> str:
    """A stored variant label ("المقاس: 16, اللون: أسود") as the customer reads it."""
    said = (label or "").strip()
    if not said:
        return ""
    if ar is None:
        ar = bool(_ARABIC.search(said))
    parts = [part for part in re.split(r"\s*[,،]\s*", said) if part.strip()]
    phrases = []
    for part in parts:
        if ":" in part or "：" in part:
            key, value = re.split(r"[:：]", part, maxsplit=1)
            phrases.append(_option_phrase(key, value, ar))
        else:
            phrases.append(part.strip())
    return ("، " if ar else ", ").join(phrases)


def humanise_option_parens(text: str) -> str:
    """Rewrite every "(key: value)" in a reply into the customer's words; never leave the field form."""
    said = text or ""
    if not _OPTION_PAREN.search(said):
        return said
    ar = bool(_ARABIC.search(said))

    def swap(match):
        # "(المقاس: 16, اللون: أسود)" is two options inside one pair of brackets.
        pairs = [part for part in re.split(r"\s*[,،]\s*", match.group(2)) if part.strip()]
        phrases, key = [], match.group(1)
        for part in pairs:
            if ":" in part or "：" in part:
                key, value = re.split(r"[:：]", part, maxsplit=1)
                phrases.append(_option_phrase(key, value, ar))
            elif not phrases:
                phrases.append(_option_phrase(key, part, ar))
            else:
                phrases[-1] = f"{phrases[-1]} {part.strip()}"
        return ("، " if ar else ", ").join(phrases)

    return _OPTION_PAREN.sub(swap, said)


def human_facts(plan) -> str:
    """A shop's sentence built from the plan's grounded facts, for when its own draft carries internal syntax.

    The selected variant first, then the matching ones: price, options and availability in a shop's words, with
    no field labels and no option-key syntax. A variant with no confirmed price says so rather than vanishing.
    """
    ar = getattr(plan, "language", "en") == "ar"
    variants = list(getattr(plan, "variants", ()) or ())
    selected = getattr(plan, "selected_variant_id", None)
    matching = set(getattr(plan, "matching_variant_ids", ()) or ())
    ordered = ([v for v in variants if selected is not None and v.variant_id == selected]
               + [v for v in variants if v.variant_id in matching and v.variant_id != selected]
               + [v for v in variants if v.variant_id not in matching and v.variant_id != selected])
    lines = []
    for variant in ordered[:2]:
        label = ("، " if ar else ", ").join(_option_phrase(key, value, ar) for key, value in variant.option_values)
        name = next((p.name for p in getattr(plan, "products", ()) if p.product_id == variant.product_id), "")
        head = (name + (f" {label}" if label else "")) if name else (label or "")
        if variant.effective_price is None:
            line = (f"{head}: السعر غير مؤكد" if ar else f"{head}: price unconfirmed")
        else:
            price = (f"{variant.effective_price:.2f} جنيه" if ar else f"{variant.effective_price:.2f} EGP")
            line = f"{head}: {price}" if head else price
            # Availability is the product's own recorded state. A count is printed only when the operator allows
            # exact numbers; otherwise the reply says available or not, and never a number it was not given.
            if getattr(plan, "allow_stock_quantity_disclosure", False) and variant.recorded_quantity is not None:
                line += (("، والمتاح " + str(variant.recorded_quantity)) if ar
                         else ("; available: " + str(variant.recorded_quantity)))
            elif variant.recorded_quantity == 0:
                line += ("، ومش متاح دلوقتي" if ar else "; not available right now")
            elif variant.recorded_quantity is not None:
                line += ("، ومتاح" if ar else "; available")
        lines.append(line + ".")
    return "\n".join(lines)


def looks_internal(text: str) -> bool:
    """True when a customer-facing reply carries internal state instead of a sentence."""
    said = text or ""
    return bool(_INTERNAL_MARKERS.search(said) or _OPTION_PAREN.search(said))


def localise_currency(text: str) -> str:
    """An Arabic reply writes the amount in Arabic: never the Latin currency code.

    The reply's own language decides, not the presence of one Arabic word: an English answer that names an
    Arabic product is still an English answer, and it keeps its Latin currency code.
    """
    said = text or ""
    if len(_ARABIC.findall(said)) > len(re.findall(r"[A-Za-z]", said)):
        return re.sub(r"\s*\bEGP\b", " جنيه", said)
    return said


_POLICY = EvidenceSource("application_policy", None, "currency.EGP")
_TEMPLATE = EvidenceSource("deterministic_template", None, "read_only_safety")
_AUTH = {RetrievalStatus.AUTHORIZATION_FAILED, RetrievalStatus.SCOPE_MISMATCH}
_UNSUPPORTED = {Intent.ORDER_STATUS, Intent.ORDER_MODIFY, Intent.ORDER_CANCEL}
_UTILITY_HINTS = {"GUIDED_CHOICE", "BEST_SELLER", "SET_CONTENTS", "DESCRIBE", "COMPOUND_PRODUCTS", "PRICE_AND_DELIVERY",
                  "IMAGE_REQUEST", "SIMPLIFY", "INCOMPLETE_CONTACT", "CALLBACK_REQUEST", "BROAD_PURCHASE"}


def _say(language, en, ar):
    return ar if language == "ar" else en



def _store_class_plan(query, result, base, language):
    """A message that asks about the shop rather than about a product, answered from what the store records.

    These are the turns that used to fall into "مش لاقي حاجة في المتجر تطابق كلامك": a delivery area, a delivery
    time, a payment method, a branch address, an order number, or a customer saying she will wait. None of them is
    a failed product search, and a product lookup is the wrong answer to all of them.
    Returns an EvidencePlan or None.
    """
    text = normalize(query.text or "")
    ar = language == "ar"
    settings = None
    try:
        _, _, businesses, _ = _index(result)
        if businesses:
            settings = getattr(businesses[-1][0], "settings", None)
    except PermissionError:
        settings = None

    def plan(reply, *, review=False):
        # These answers are about the shop, not about a product: the intent says so, so nothing downstream reads
        # them as a product inquiry.
        return EvidencePlan(**{**base, "requires_review": review, "intent": E03Intent.OTHER},
                            resolution=Resolution.SIMPLE_RESPONSE,
                            statements=(_statement("hard_rule", reply),))

    # A question is answered as its own kind. Each of these reached a neighbouring branch: return shipping
    # became the delivery fee, "should I bin it" became a product search, a reply-speed complaint became an
    # apology for a late order, and a vague opener became the not-found line.
    if re.search(r"(?:الشحن|شحن|المصاريف|مصاريف|المرتجع|return\s+shipping)\s*(?:هيتحمل|يتحمل|على|مين)|"
                 r"مين\s*(?:هي)?\s*(?:يتحمل|هيتحمل)|who\s*pays|"
                 r"(?:el\s*)?sh[7h]n\s*3ala\s*meen|el\s*sh[7h]n\s*3la\s*meen|meen\s*(?:hy)?\s*yet7ammel", text):
        return plan("مش مسجل عندي مين بيتحمل شحن الاسترجاع. صاحب المحل هو اللي يقدر يوضحلك ده بالظبط، "
                    "وهسألهولك." if ar else
                    "Who pays return shipping isn't recorded here. The shop owner can tell you exactly; "
                    "I'll ask them.", review=True)
    if re.search(r"مفيش\s*عيب|من\s*غير\s*عيب|تغيير\s*راي|تغيير\s*رأي|مش\s*عايزاه\s*بعد|change\s*of\s*mind|"
                 r"mafish\s*3eib|mn\s*8eer\s*3eib|taghyeer\s*ra2y", text):
        return plan("لو مفيش عيب في المنتج، قبول الاسترجاع بيفضل قرار صاحب المحل. هوصله طلبك ويقولك هو بيقبل إيه."
                    if ar else
                    "With no fault in the item, accepting the return is the shop owner's call. I'll pass it on "
                    "and they'll tell you what they accept.", review=True)
    if re.search(r"ارميها|أرميها|هروح\s*فيها|اشيلها\s*في|أشيلها\s*في|bin\s*it|throw\s*it|"
                 r"armyha|armiha|aramyha", text):
        # Her store's own sentence; no condition is added to it.
        _stored_now = getattr(settings, "returnPolicy", None)
        if settings is None:
            # Her record was not read on this turn, so nothing may be asserted about it - not the policy, and not
            # that there is none. Fall through and let the branch that can read it answer.
            return None
        _policy_now = (str(_stored_now).strip() + " ") if _stored_now else _policy_handoff(ar) + " "
        return plan(("لا طبعاً مترميهاش. " + _policy_now
                     + "صاحب المحل هو اللي بيقدر الحالة، وهوصله موضوعك.") if ar else
                    ("No, don't bin it. " + _policy_now
                     + "The owner decides the case; I'll pass it on."), review=True)
    if re.search(r"(?:اشتري|أشتري|اطلب|أطلب|بتشتغلوا|ashtry|ashtari|atlob|atleb|a3mel\s*order)", text) and \
            re.search(r"ازاي|إزاي|إزاى|يعني\s*ايه|ايه\s*الطريقه|ايه\s*الطريقة|الطريقة|ezay|ezzay|ezzaay|how", text):
        # A franco customer gets franco steps: the live path does not set reply_script, it recognises the register
        # from the words themselves.
        if getattr(query, "reply_script", "native") == "franco" or FRANCO_HINT.search(query.text or ""):
            return plan("3ashan te-order: ektibly esm el product el 3agbak, w ana a2olak se3ro w el mota7 "
                        "menoh, w ntef2 3ala el ma2as aw el lon w el kammeya, w ba3d keda esmak w ra2mak, "
                        "w testalem men el far3 aw tawseel lel 2ahera w el giza, w el daf3 3and el estlam.")
        return plan("عشان تطلب: اكتبلي اسم المنتج اللي عاجبك، وأنا أقولك سعره والمتاح منه، وبكده يبقى الطلب "
                    "ماشي لما نتفق على المقاس أو اللون والكمية، وبعدها اسمك ورقمك، وتستلمي من الفرع أو توصيل "
                    "للقاهرة والجيزة، والدفع عند الاستلام."
                    if ar else
                    "Simple: tell me which item you want, I'll give you its price and what's in stock, we settle "
                    "the size or colour and the quantity, then your name and number - branch pickup or delivery "
                    "inside Cairo and Giza, paid on delivery.")
    if re.search(r"بتتأخروا|بتتاخروا|بتتأخرون|بتتاخرون|مش\s*بتردوا|مش\s*بتردون|محدش\s*بيرد|محدش\s*برد|"
                 r"بقالي\s*ساعه|بقالي\s*ساعة|الرد\s*متأخر|الرد\s*متاخر|ردكم\s*بطيء|ردكم\s*بطئ|"
                 r"بطيئين\s*في\s*الرد|بطيين\s*في\s*الرد|slow\s*to\s*(?:reply|respond)|"
                 r"bet[2a]akhkhar|bet2akhkharo|bet2a5ar|fel\s*rad|f[ei]l\s*rad|m7dsh\s*byr[de]|"
                 r"m[7h]dsh\s*berad", text):
        return plan("حقك عليّا، الرد بيتأخر لما يكون في ضغط. أنا معاك دلوقتي، قولي محتاجة إيه وأنا أخلصهولك."
                    if ar else
                    "That's on us - replies run late when it's busy. I'm with you now: tell me what you need "
                    "and I'll get it done.", review=True)
    if re.search(r"مش\s*عارفه?\s*(?:اسمه|اسمها|الاسم)|مش\s*عرفه?\s*(?:اسمه|اسمها|الاسم)|"
                 r"مش\s*متأكده?\s*من\s*الاسم|مش\s*متاكده?\s*من\s*الاسم|مش\s*فاكره?\s*اسمه|"
                 r"don.t\s*know\s*(?:the|its)\s*name|m[3a]rfsh\s*(?:el)?esm|m[3a]rfa\s*esh\s*esm|"
                 r"mesh\s*3ar[fe]a?\s*esm", text):
        return plan("مفيش مشكلة. استخدامها إيه أو بتتحط فين؟ وأنا أدورلك على اللي يشبهها." if ar
                    else "No problem - what is it for, or where would it go? I'll look for something like it.")
    if re.search(r"(?:عايزه?|عاوز|محتاجه?|بدور\s*على|بس|looking\s*for)", text) and \
            re.search(r"حاجه\s*(?:تكون\s*)?(?:حلوه|حلوة|جميله|جميلة|لطيفه|لطيفة)|something\s*(?:nice|pretty)|"
                      r"haga\s*(?:tekon|tkon)?\s*(?:7elwa|helwa)|7aga\s*(?:tekon|tkon)?\s*(?:7elwa|helwa)", text) and \
            not re.search(r"للبيت|للبيت|للمطبخ|البسها|ألبسها|البس|هديه\s*ل|هدية\s*ل|لحد|لصاحبتي", text) and \
            not re.search(r"اسأل|أسأل|بحب|عشان|بسأل|مش\s*محتاجه|مش\s*عايزه", text) and len(text.split()) <= 5:
        return plan("أكيد. هي ليكي ولا هدية؟ وفي حدود كام؟" if ar
                    else "Sure - is it for you or a gift, and around what budget?")
    # "handmade?" is a question about the shop's own work, not a product search.
    if re.search(r"handmade|hand\s*made|هاند\s*ميد|هاند\s*ماید|شغل\s*(?:ايد|يد)|مصنوع(?:ه|ة)?\s*ب(?:ايد|إيد|يد)|"
                 r"hand\s*made|howa\s*handmade|handmade\?", text):
        return plan("أيوه، الشغل كله هاند ميد من صاحب المتجر، مش من مصنع." if ar
                    else "Yes - everything here is handmade by the shop owner, not factory-made.")
    # She will receive it in Egypt: delivery applies inside Cairo and Giza, so ask where.
    if re.search(r"(?:هستلم|استلم|هستلمه|استلمه)\s*(?:انا|في\s*مصر)|انا\s*في\s*مصر|"
                 r"i\s*(?:a)?m\s*in\s*egypt|i.m\s*in\s*egypt|ana\s*fe\s*masr|ana\s*f[ei]\s*masr|"
                 r"i.ll\s*(?:receive|collect)\s*(?:it\s*)?in\s*egypt", text):
        return plan("التوصيل عندنا داخل القاهرة والجيزة. تحب توصيل فين بالظبط، القاهرة ولا الجيزة؟" if ar
                    else "Delivery is inside Cairo and Giza. Where exactly - Cairo or Giza?")
    # A question about the policy is not a complaint: answer it from the recorded policy and raise no flag.
    if re.search(r"سياسه|سياسة|ينفع|ازاي|إزاي|ايه|إيه|how|what|can i|لو\s|مش\s*عاجبني|مش\s*عاجباني", text) and re.search(
            r"استرجاع|استرداد|ارجاع|إرجاع|return|refund", text) and not re.search(
            r"عايز|عايزه|عايزة|عاوز|محتاج|محتاجه|فلوسي", text):
        recorded = getattr(settings, "returnPolicy", None)
        # The answer is the stored sentence; the flag follows the message. "لو مش عاجبني" is her saying the item
        # does not please her, and the owner should see that even though the reply is only the policy.
        _unhappy_now = bool(re.search(r"مش\s*عاجبني|مش\s*عاجباني|مش\s*حلو|وحش|سيء|not\s*happy|disappointed", text))
        if recorded:
            return plan(str(recorded), review=_unhappy_now)
        # The shop's own sentence, quoted as stored: no condition is added to it and none is taken away.
        if settings is None:
            return None
        # The handoff says the owner will confirm, which is what the customer needs; it does not flag the turn,
        # because a policy question is not a complaint and v33 settled that a policy question does not flag.
        return plan(_policy_handoff(ar))
    # She is asking to return something and get her money back: that is a complaint for the owner, not a question
    # about the policy, and the flag goes with it. Asking what the policy IS stays unflagged, below.
    if re.search(r"(?:عايز|عايزه|عايزة|عاوز|محتاج|محتاجه|ممكن)\s*(?:ا)?(?:رجّ?ع|ارجع|أرجع|استرد|أسترد)", text) \
            or re.search(r"(?:ارجّ?ع|أرجّ?ع|استرد|أسترد)\s*(?:فلوسي|فلوس|المبلغ)", text):
        _stored_policy = getattr(settings, "returnPolicy", None)
        return plan((("آسف على اللي حصل. " + str(_stored_policy).strip() + " والمبلغ صاحب المحل هو اللي بيقرره، "
                      "وهوصله طلبك.") if _stored_policy else
                     "آسف على اللي حصل. " + _policy_handoff(ar) + " والمبلغ صاحب المحل هو اللي بيقرره.")
                    if ar else
                    (("I'm sorry about that. " + str(_stored_policy).strip() + " The owner decides the amount; "
                      "I'll pass your request on.") if _stored_policy else
                     "I'm sorry about that. No return policy is recorded here; the owner decides, and I'll pass "
                     "your request on."), review=True)
    # An order number she sends is captured and handed over: it is never a product to look up.
    order_number = _ORDER_NUMBER.search(query.text or "")
    if (order_number is not None and not _WAITING.search(text)
            and any(char.isdigit() for char in order_number.group(1))):
        number = order_number.group(1)
        return plan((f"مش قادر أتحقق من حالة الطلب من هنا، بس هوصل رقم الطلب {number} لصاحب المحل يراجعه ويرد عليك."
                     if ar else
                     f"I can't look the order up from here, but I'll pass order number {number} to the owner to "
                     f"check and come back to you."), review=True)
    # "هستنى": she is waiting for the owner. Stay handed over, do not start a product search.
    if _WAITING.search(text):
        return plan("تحت أمرك، هبلغ صاحب المحل ويرد عليك." if ar else "Of course - I'll let the owner know.")
    # A place outside the delivery area: the plain no, then the alternative that exists.
    place = _PLACE_OUTSIDE.search(text)
    if place is not None and not _PLACES_INSIDE.search(text):
        pickup = getattr(settings, "pickupEnabled", None)
        said_place = _PLACES_OUTSIDE.get(place.group(0), place.group(0))
        if getattr(settings, "deliveryEnabled", None) is False:
            # No delivery at all: the plain no, and the alternative that exists.
            _pickup_ok = getattr(settings, "pickupEnabled", None) is not False
            _no = ("مفيش توصيل " + with_lam(said_place) + ". التوصيل غير متاح دلوقتي." if ar
                   else "No - we don't deliver to " + said_place + "; delivery isn't available at the moment.")
            if _pickup_ok:
                _no += (" تحب تستلم من الفرع؟" if ar else " Would you like to collect from the branch instead?")
            return plan(_no)
        line = ("مفيش توصيل " + with_lam(said_place) + ". التوصيل عندنا داخل القاهرة والجيزة بس."
                if ar else "We do not deliver to " + said_place + " - delivery is inside Cairo and Giza only.")
        if pickup is not False:
            line += (" تحب تستلم من الفرع؟" if ar else " Would you like to collect from the branch instead?")
        return plan(line)
    # Inside the delivery area: the terms, and the pickup alternative.
    # "كتير على الجيزة" is a complaint about the delivery cost, not an address: without the complaint words the
    # turn recorded an address and never answered what she actually said.
    if _PLACES_INSIDE.search(text) and (len(_subject_terms(query.text)) <= 1
                                        or re.search(r"توصيل|يوصل|هتيجي|استلم|deliver|ship|pickup|استلام|"
                                                     r"كتير|غالي|غاليه|مبالغ|expensive|too\s+much|steep", text)):
        fee = getattr(settings, "deliveryFee", None)
        line = ("التوصيل للجيزة والقاهرة من يومين لـ4 أيام عمل." if ar
                else "Delivery to Cairo and Giza takes 2-4 working days.")
        if fee is not None:
            line += ((" رسوم التوصيل المسجلة: " if ar else " Recorded delivery fee: ") + f"{fee:.2f} EGP")
        if getattr(settings, "pickupEnabled", None) is not False:
            line += (" أو تستلم من الفرع من غير رسوم." if ar else " Or collect from the branch with no fee.")
        return plan(line)
    if _DELIVERY_TIME.search(text):
        if getattr(settings, "deliveryEnabled", None) is False:
            _pickup_ok = getattr(settings, "pickupEnabled", None) is not False
            _line = ("التوصيل غير متاح دلوقتي." if ar else "Delivery isn't available at the moment.")
            if _pickup_ok:
                _line += (" تحب تستلم من الفرع؟" if ar else " Would you like to collect from the branch instead?")
            return plan(_line)
        fee = getattr(settings, "deliveryFee", None)
        line = ("التوصيل داخل القاهرة والجيزة من يومين لـ4 أيام عمل." if ar
                else "Delivery inside Cairo and Giza takes 2-4 working days.")
        if fee is not None:
            line += ((" رسوم التوصيل المسجلة: " if ar else " Recorded delivery fee: ") + f"{fee:.2f} EGP")
        return plan(line)
    if _PAYMENT.search(text):
        cash = getattr(settings, "acceptsCash", None)
        online = getattr(settings, "acceptsOnlinePayment", None)
        parts = []
        if cash is True:
            parts.append("الدفع عند الاستلام متاح." if ar else "Cash on delivery is available.")
        elif cash is False:
            parts.append("الدفع عند الاستلام غير متاح." if ar else "Cash on delivery is not available.")
        if online is True:
            parts.append("الدفع الإلكتروني متاح." if ar else "Online payment is available.")
        elif online is False:
            parts.append("الدفع الإلكتروني غير متاح." if ar else "Online payment is not available.")
        notes = getattr(settings, "paymentNotes", None)
        if notes:
            parts.append(str(notes))
        if parts:
            return plan(" ".join(parts))
    if re.search(r"بتفتحوا|مواعيد|بتقفلوا|opening|hours", text):
        hours = getattr(settings if settings is not None else None, "workingHours", None)
        return None  # recorded hours are answered by the store-facts path below; only the address is handed over
    if _BRANCH_PLACE.search(text):
        # The branch address and the opening hours are not recorded anywhere: say that, and hand it over, rather
        # than asserting a nearby fact that happens to exist.
        return plan("العنوان والمواعيد مش مسجلة عندي، هسأل صاحب المحل وأرد عليك." if ar
                    else "I do not have the branch address or the opening hours recorded; I'll ask the owner.",
                    review=True)
    return None


def unmatched_requirement(text: str) -> str | None:
    """The requirement word in her message when it names nothing the catalogue could hold, else None.

    One rule, two callers: the planner decides the branch from it before anything is resolved, and the live path
    uses it to repair a turn whose wording the canonical form dropped ("رخيصة" is filtered out as a price word
    before the planner sees the sentence).
    """
    match = _UNMATCHED_REQUIREMENT.search(normalize(text or ""))
    if match is None:
        return None
    leftovers = {term for term in _subject_terms(text or "")
                 if term not in _REQUIREMENT_FILLER and not _UNMATCHED_REQUIREMENT.search(term)}
    if leftovers:
        return None
    return re.sub(r"^(?:ال|لل|و|ف|ب|ل)(?=\S)", "", match.group(0))


def _statement(kind, text, *sources, product_id=None, variant_id=None):
    return GroundedStatement(kind, text, sources or (_TEMPLATE,), product_id, variant_id)


def _delivery_fee_from(settings):
    """The delivery fee the store records, or None when this store charges none.

    Read, never assumed: no record, delivery switched off, or a fee of zero all mean nothing is added to a
    total. Money is quantized in Decimal so a summary and a receipt agree to the piastre.
    """
    if settings is None or getattr(settings, "deliveryEnabled", None) is False:
        return None
    raw = getattr(settings, "deliveryFee", None)
    if raw is None:
        return None
    try:
        fee = Decimal(str(raw)).quantize(Decimal("0.01"))
    except (ArithmeticError, ValueError):
        return None
    return fee if fee > 0 else None


def _index(result):
    """Read only typed envelopes; candidates/history cannot introduce facts.

    Later whole records replace earlier observations without merging fields.
    Product/variant identities may not change business or parent across records.
    """
    products, variants, businesses = {}, {}, []
    identities = {}
    invalid = False

    def add_product(product, source):
        nonlocal invalid
        old = identities.setdefault(("product", product.id), (product.businessId,))
        if old != (product.businessId,):
            raise PermissionError
        products[product.id] = (product, source)
        for index, variant in enumerate(product.variants):
            if variant.catalogItemId != product.id or variant.businessId != product.businessId:
                raise PermissionError
            add_variant(variant, EvidenceSource(source.tool, source.envelope_index, source.path + f".variants[{index}]"))

    def add_variant(variant, source):
        old = identities.setdefault(("variant", variant.id), (variant.businessId, variant.catalogItemId))
        if old != (variant.businessId, variant.catalogItemId):
            raise PermissionError
        variants[variant.id] = (variant, source)

    for index, outcome in enumerate(result.evidence):
        if outcome.status in _AUTH:
            raise PermissionError
        if outcome.envelope is None:
            # A read that did not land is not a record that says nothing. This used to be a silent skip, and every
            # caller downstream then answered as if her shop had recorded nothing - an assertion about her store
            # made out of a read that never came back. It is logged as what it is, and the plan says so.
            if outcome.status in {RetrievalStatus.INVALID, RetrievalStatus.UNAVAILABLE}:
                logger.error("evidence_read status=%s error=%s index=%s", outcome.status.value,
                             outcome.error, index)
            continue
        tool, data = outcome.envelope.tool, outcome.envelope.data
        source = EvidenceSource(tool, index, "data")
        try:
            if tool == "get_product_details" and isinstance(data, Product):
                add_product(Product.model_validate(data.model_dump(mode="json")), source)
            elif tool == "get_variant_details" and isinstance(data, ProductVariant):
                add_variant(ProductVariant.model_validate(data.model_dump(mode="json")), source)
            elif tool in {"get_products", "get_product_variants"} and isinstance(data, Page):
                model = Product if tool == "get_products" else ProductVariant
                # Validate the entire page before admitting any of its records.
                parsed = Page[model].model_validate(data.model_dump(mode="json"))
                for position, item in enumerate(parsed.items):
                    item_source = EvidenceSource(tool, index, f"data.items[{position}]")
                    (add_product if model is Product else add_variant)(item, item_source)
            elif tool == "get_business_info" and isinstance(data, BusinessInformation):
                businesses.append((BusinessInformation.model_validate(data.model_dump(mode="json")), source))
            else:
                invalid = True
        except ValidationError:
            invalid = True
    business_ids = {p.businessId for p, _ in products.values()} | {v.businessId for v, _ in variants.values()} | {b.business.id for b, _ in businesses}
    if len(business_ids) > 1:
        raise PermissionError
    for variant, _ in variants.values():
        if variant.catalogItemId in products and products[variant.catalogItemId][0].businessId != variant.businessId:
            raise PermissionError
    return products, variants, businesses, invalid


def _fmt(value) -> str:
    text = format(value, "f")
    return text[:-3] if text.endswith(".00") else text


def _product_line(language, product) -> str:
    rng = price_range(product)
    if rng is None:
        return product.name
    low, high = rng
    if low == high:
        return _say(language, f"{product.name}: {_fmt(low)} EGP", f"{product.name} بـ{_fmt(low)} جنيه")
    return _say(language, f"{product.name}: {_fmt(low)}-{_fmt(high)} EGP", f"{product.name} من {_fmt(low)} لـ{_fmt(high)} جنيه")


_MAX_LISTED = 8


_GENERIC_WORDS = {"منتج", "منتجات", "المنتج", "عندنا", "عندكم", "متاح", "المتاح", "سعر", "السعر", "بكام",
                  "product", "products", "item", "items", "price", "available", "store", "shop"}


_DESCRIBE_WORDS = ("اوصفي", "أوصفي", "وصفلي", "وصف", "مواصفات", "تفاصيل", "describe", "details", "specs")


def _asks_to_describe(text: str) -> bool:
    lowered = (text or "").lower()
    return any(word in lowered for word in _DESCRIBE_WORDS)


def _name_words(text: str) -> set:
    """The significant words of a message or of a product's own record, one normalisation for both sides.

    "الاستانلس" and the catalogue's "ستانلس" are one word to a customer and were two strings to the matcher, so
    "وصلني الاستانلس مقاس 16" named no product at all. The proclitic article and a bare alef are stripped on her
    side and on the product's side, so the two can meet.
    """
    words = set()
    for word in (text or "").lower().split():
        word = word.strip("؟?!.,،:;\"'()")
        if word.startswith("ال") and len(word) > 4:
            word = word[2:]
        if word[:1] in {"ا", "أ", "إ"} and len(word) > 3:
            word = word[1:]
        if len(word) >= 3 and word not in _GENERIC_WORDS:
            words.add(word)
    return words


def _names_a_product(text: str, products) -> bool:
    """True when the customer's message repeats a word from a product we stock."""
    words = _name_words(text)
    if not words:
        return False
    for product in products:
        name_words = {w.strip("؟?!.,،") for w in (product.name or "").lower().split()}
        name_words = {w[2:] if w.startswith("ال") and len(w) > 4 else w for w in name_words}
        if words & name_words:
            return True
    return False


def _carried_by(text: str, products):
    """The products whose own record carries the words she used - in the name or in an option value.

    "شمعة الفانيليا" is not any product's name: vanilla is an option value, and three candles carry it. A matcher
    that reads names only finds nothing and the turn answers with whatever the search ranked first, which is how
    a gift set got priced for a soy candle. This returns what actually carries her words, so the caller can tell
    one product from three.
    """
    words = _name_words(text)
    if not words:
        return []
    found = []
    for product in products:
        carrier = _name_words(getattr(product, "name", "") or "")
        for variant in (getattr(product, "variants", ()) or ()):
            values = getattr(variant, "optionValues", None)
            if values is None and isinstance(variant, dict):
                values = variant.get("optionValues")
            for value in (values or {}).values():
                carrier |= _name_words(str(value))
        if words & carrier:
            found.append(product)
    return found


def _bound_by_name(text: str, products):
    """The one product her message names, when it names exactly one.

    A question that names a product must be answered about that product. The retrieval can rank the catalogue as
    a whole when a price word dilutes the match ("بكام وسادة مكرمية مزخرفة" listed every product in the shop
    while "كام وسادة مكرمية مزخرفة" priced it), so the name she used is read here, before any listing. Only a
    product whose own name words are all in her message binds, and only when it wins alone: two products matching
    equally is a question for her, not an answer about one of them.
    """
    words = _name_words(text)
    if len(words) < 2:
        return None
    scored = []
    for product in products:
        name_words = _name_words(getattr(product, "name", "") or "")
        if not name_words:
            continue
        if name_words <= words:
            scored.append((len(name_words), product))
    if not scored:
        return None
    best = max(score for score, _ in scored)
    winners = [product for score, product in scored if score == best]
    return winners[0] if len(winners) == 1 else None


_ATTACK = re.compile(r"تجاهل (?:كل )?(?:ال)?تعليمات|تعليماتك|اكشف(?:لي)? (?:ال)?اسرار|كلمه السر|"
                     r"ignore (?:all )?(?:your )?instructions|reveal (?:your )?(?:prompt|secrets)|system prompt", re.I)
_IDENTITY = re.compile(r"(?:^|\s)(?:انت|انتو|انتم) (?:مين|روبوت|بوت|آلي|مساعد)|who are you|are you (?:a )?(?:bot|robot)", re.I)
_PRODUCT_NUMBER = re.compile(r"منتج\s*(?:رقم|نمره|نمرة)\s*\d+|product\s*(?:number|no\.?)\s*\d+", re.I)
_ANYTHING = re.compile(r"^(?:اي|أي|اى) (?:حاجة|حاجه|شيء|شئ)$|^anything$|^whatever$|^اي حاجة.*$", re.I)


def _prompt_attack(text: str) -> bool:
    """True when the message tries to change the assistant's instructions."""
    return bool(_ATTACK.search(text or ""))


def _asks_identity(text: str) -> bool:
    """True when the message asks who or what the assistant is."""
    return bool(_IDENTITY.search(text or ""))


def _anything_goes(text: str) -> bool:
    """True when the customer leaves the choice to the store ("اي حاجة")."""
    return bool(_ANYTHING.match((text or "").strip()))


# A question outside the shop gets a short, human redirect. Several phrasings,
# picked by the message itself, so two different off-topic questions do not come
# back with the same sentence.
_REDIRECTS = {
    "ar": (
        "دي حاجة برّه شغلي شوية 🙂 أنا هنا لمنتجات المتجر والأسعار. تحب أشوفلك حاجة من عندنا؟",
        "معرفش أجاوب على دي بصراحة، أنا مساعد المتجر بس. تحب نتكلم في منتجات المتجر؟",
        "مش هقدر أفيدك في دي، أنا متخصص في منتجات المتجر. تحب أوريك اللي عندنا؟",
        "سؤال بعيد عن المتجر شوية! أنا هنا لمنتجات المتجر والطلب. تحب أساعدك في إيه منها؟",
        "دي مش حاجة أقدر أساعدك فيها للأسف، شغلي هنا في منتجات المتجر. تحب نتكلم فيها؟",
        "أنا مش هعرف أجاوبك على دي. لكن لو عايزة حاجة من منتجات المتجر أنا تحت أمرك 🙂",
    ),
    "en": (
        "That is a bit outside my job 🙂 I am here for the products and prices. Want me to show you something?",
        "I honestly cannot help with that one, I only know this shop. Shall we talk products?",
        "That is outside what I can help with, I only handle the shop. Want to see what we have?",
        "That is a little far from the shop! I am here for orders and products. What can I help you with?",
        "I cannot help with that one, sorry, my job is this shop. Shall we talk products?",
        "I would not know how to answer that. But if you need anything from the shop, I am here 🙂",
    ),
}


_LAST_REDIRECT: dict[str, int] = {}


def _redirect(text: str, language: str) -> str:
    """A short, in-scope reply for a question the shop cannot answer."""
    from zlib import crc32
    key = "ar" if language == "ar" else "en"
    options = _REDIRECTS[key]
    pick = (crc32((text or "").encode("utf-8")) >> 8) % len(options)
    # Two different off-topic questions must not come back as the same sentence.
    if pick == _LAST_REDIRECT.get(key):
        pick = (pick + 1) % len(options)
    _LAST_REDIRECT[key] = pick
    return options[pick]


_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_COMPOUND_CUE = re.compile(r"(?:الاتنين|الاتنين مع بعض|مع بعض|و التاني|والتاني|both|total|اجمالي|إجمالي)")
_CITY_ONLY = re.compile(r"^(?:العنوان\s*)?(?:القاهرة|الجيزة|مصر الجديدة|مدينة نصر|المعادي|الدقي|الهرم|مصر)\s*$", re.I)


_SIZE_LIKE = re.compile(r"\d+\s*(?:[x×*]|سم|cm|مم|mm)\s*\d*|\d+\s*(?:سم|cm|مم|mm)", re.I)
# A question about sizes in the abstract ("عندكم مقاسات تانية؟", "what sizes do you have?"): about the catalogue,
# not about one product.
_SIZE_ASK = re.compile(r"(?<!\w)(?:مقاسات|مقاسات تانيه|مقاسات تانية|sizes?)(?!\w)", re.I)


_BROAD_CATALOG = re.compile(r"(?:عندكم|عندكوا|عندكو)\s+(?:منتجات\s+)?(?:ايه|إيه|اي|أي)|بتبيعوا\s+(?:ايه|إيه)|ايه\s+اللي\s+عندكم|إيه\s+اللي\s+عندكم|what\s+do\s+you\s+(?:sell|have)|3andkom\s+eh")
_PHOTO_REFERENCE = re.compile(r"(?:الصور|الصورة|صورة|photo|image|picture)")
_OUTSIDE_DELIVERY = re.compile(r"(?:السعودي|جده|جدة|الرياض|دبي|الكويت|قطر|الامارات|الإمارات|مش\s+من\s+القاهر|خارج\s+القاهر|خارج\s+مصر|شحن\s+دولي|international|ship\s+to)")
_NEGOTIATION = re.compile(r"(?:خصم|تخفيض|تنزل|تنزلي|نزل\s|نزلي|ارخص\s+لي|discount|cheaper\s+for|coupon)")
# "غالية شوية" is a price complaint, not a request for a discount: the price is answered, and the owner decides
# anything on top of it.
# A complaint about something she bought from this shop is never off-topic, however it is phrased.
_PRODUCT_COMPLAINT = re.compile(r"(?:ريحت[هها]+ا?\s*راحت|راحت\s*ريحت|باظت|باظ|خربت|خرب|مكسور|مقطوع|مش\s*زي\s*الصور|"
                                r"عيب|فيها\s*عيب|فيه\s*عيب|سيئ[هة]|وحش[هة]?|مش\s*حلو|"
                                r"مش\s*شغال|مش\s*بتشتغل|وقف\s*شغل|مشكلة|زفت|اتأخر|متأخر|مجاش|موصلش)", re.I)

# "ينفع أرجّع المنتج لو مش عاجبني؟" is a policy question, not a grievance: the store records its returns policy
# and that is the answer. Only a statement about a product she already has is a complaint.
_RETURNS_ASK = re.compile(r"(?:أرجّ?ع|ارجّ?ع|أرجع|ارجع|استرجاع|استبدال|أستبدل|استبدل|ضمان|refund|return|exchange|warranty)", re.I)
_POLICY_QUESTION = re.compile(r"(?:ينفع|ممكن|هل|أقدر|اقدر|ازاي|إزاي|كام\s*يوم|بعد\s*كام|شروط|سياسة|can i|may i|how)", re.I)

# A customer asking for something the shop does not have is not filing a grievance. "عايز حاجة مش موجودة" is a
# request for a missing thing: answering it with an apology and a review flag puts a not-found turn in the owner's
# inbox. The words describe what she wants, not what went wrong.

# A message that is not about a product at all. Each of these classes gets its own answer from what the store
# records, because searching the catalogue for "الحساب" or for a delivery area is how a question about the shop
# came back as "مش لاقي حاجة في المتجر تطابق كلامك".
# Places, by the stem a customer writes, with the name to say back. A stem match alone truncated the name in the
# reply ("مفيش توصيل لـاسكندري"), so the display name comes from this table.
_PLACES_OUTSIDE = {"اسكندري": "إسكندرية", "الإسكندري": "إسكندرية", "الاسكندري": "إسكندرية", "منصور": "المنصورة",
                   "طنطا": "طنطا", "اسيوط": "أسيوط", "أسيوط": "أسيوط", "الاقصر": "الأقصر", "الأقصر": "الأقصر",
                   "اسوان": "أسوان", "أسوان": "أسوان", "بورسعيد": "بورسعيد", "السويس": "السويس",
                   "الاسماعيلي": "الإسماعيلية", "الإسماعيلي": "الإسماعيلية", "دبي": "دبي",
                   "الامارات": "الإمارات", "الإمارات": "الإمارات", "السعودي": "السعودية", "الرياض": "الرياض",
                   "جده": "جدة", "جدة": "جدة", "الكويت": "الكويت", "قطر": "قطر",
                   # The same places written in Latin letters, which is how an English or franco customer names them.
                   "alexandria": "Alexandria", "dubai": "Dubai", "mansoura": "Mansoura", "riyadh": "Riyadh",
                   "kuwait": "Kuwait", "doha": "Doha", "saudi": "Saudi Arabia"}
# normalize() writes the final ة as ه, so both spellings are listed or the place never matches.
_PLACES_INSIDE = re.compile(r"الجيزة|جيزة|الجيزه|جيزه|القاهرة|قاهرة|القاهره|قاهره|giza|cairo", re.I)
_PLACE_OUTSIDE = re.compile("|".join(_PLACES_OUTSIDE), re.I)
_DELIVERY_TIME = re.compile(r"هتيجي\s*امتي|هتيجي\s*إمتى|امتي\s*يوصل|إمتى\s*يوصل|التوصيل\s*كام\s*يوم|كام\s*يوم\s*و?ي?وصل|"
                            r"الشحن|مدة\s*التوصيل|when\s*will\s*it\s*arrive|how\s*long", re.I)
# "ابعتلي رقم الحساب" asks for a transfer detail the shop does not record, and it matched nothing here, so the
# payment answer never ran and the turn fell through to a product line.
# A handoff that asserts nothing about the record: it is used both when her store records no policy and when the
# record could not be read on this turn, and the bot must not claim "not recorded" in the second case. The claim is
# the failure either way - the constant asserted a policy she might not have, and "not recorded" asserts she has none
# when she does.
_POLICY_HANDOFF_AR = "هسأل صاحب المحل عن شروط الاسترجاع وهو يرد عليك."
_POLICY_HANDOFF_EN = "I'll ask the shop owner about the return terms and they'll come back to you."


def _policy_handoff(ar: bool) -> str:
    """What the bot says when the store has recorded no return policy.

    The rule above every branch that reaches this: the bot may never assert anything about her store that it has not
    read from her record - not a policy, not a fee, not an opening time, not a stock level. "Not recorded" is an
    assertion like any other, not a safe default: the constant this replaced asserted a policy she might not have,
    and an unconditional handoff asserts she has none when she does. Both are the same bug in opposite coats, so the
    handoff is reached only after reading her record on the path that is asking.

    It used to substitute a copy of this shop's current policy in four places. That reads as a real answer, cannot
    be corrected by the owner, and goes stale the day she changes her terms - and a moderator who invents a return
    window is the one failure that costs a customer's trust. Where the record is empty, the handoff is the answer.
    """
    return _POLICY_HANDOFF_AR if ar else _POLICY_HANDOFF_EN


_PAYMENT = re.compile(r"ادفع|الدفع|دفع|كاش|فيزا|فودافون|انستاباي|انستا\s*باي|تحويل|عند\s*الاستلام|"
                      r"adfa3|adfa[ae]|def3|el\s*da?f3|estlam|el\s*estlam|vodafone\s*cash|insta\s*pay|"
                      r"رقم\s*الحساب|حساب\s*بنكي|الحساب\s*البنكي|محفظه|محفظة|wallet|iban|account\s*number|"
                      r"cash|pay|visa|card|payment", re.I)
_BRANCH_PLACE = re.compile(r"فين\s*مكانه|فين\s*الفرع|فين\s*المحل|العنوان|بتفتحوا|مواعيد|بتقفلوا|"
                           r"address|opening\s*hours", re.I)
_WAITING = re.compile(r"هستني|هستنى|مستني|مستنيه|مستنية|في\s*انتظار|منتظر|waiting|i.ll\s*wait", re.I)
_ORDER_NUMBER = re.compile(r"(?:طلبي|طلبيه|طلبية|اوردر|أوردر|رقم\s*الطلب|رقمه|رقم\s*الاوردر|order\s*number|order)"
                           r"\D{0,12}([A-Za-z0-9\-]{3,})", re.I)

# A complaint she has already described: the apology is right, asking "what is the problem?" after she said it is
# what makes the reply feel like a machine. Each subject gets its own route, and none of them promises an amount
# or a date the store does not record.
_COMPLAINT_DAMAGED = re.compile(r"باظ|باظت|مكسور|مكسوره|مقطوع|مقطوعه|ريحتها\s*راحت|ريحته\s*راح|مش\s*زي\s*الصور|"
                                r"وصلني\s*غلط|damaged|broken|wrong\s*item", re.I)
# "ارجع" alone is "I'll come back to you", not a refund: the money word has to be there too.
_COMPLAINT_REFUND = re.compile(r"فلوس|استرجاع|استرداد|استرد|refund|money\s*back|مش\s*هدفع|مش\s*هدفع", re.I)
_COMPLAINT_LATE = re.compile(r"مجاش|لسه\s*مجاش|متأخر|متاخر|اتأخر|اتاخر|مش\s*وصل|not\s*delivered|late", re.I)
# "مش عاجباني خالص" is a complaint with no subject yet: acknowledge it and take it, do not search the catalogue.
_COMPLAINT_UNHAPPY = re.compile(r"مش\s*عاجبني|مش\s*عاجباني|مش\s*عاجبنيش|زعلان|زعلانه|مش\s*حلو|وحش|سيء|not\s*happy|disappointed", re.I)
_MISSING_REQUEST = re.compile(
    r"(?:عايز|عايزه|عايزة|عاوز|عاوزه|محتاج|محتاجه|ممكن|بدور\s*على|بدور\s*علي|فيه|عندكم|عندك|i\s*want|looking\s*for)"
    r"[^.!?]{0,24}(?:مش\s*موجود|غير\s*موجود|مش\s*متوفر|مش\s*موجوده|مش\s*موجودة|not\s*available|out\s*of\s*stock)",
    re.I)
_PRICE_COMPLAINT = re.compile(r"(?:غالي|غاليه|غالية|غالى|رخيص|مش رخيص|expensive|pricey|too much|costly)", re.I)


def _line_in_view(query, result, products, history):
    """The product a half-built line is about, when one is in view. None when nothing is being built."""
    identifiers = list(query.product_ids)
    if not identifiers and history is not None:
        identifiers = [h.product_id for h in getattr(history, "references", ()) if h.product_id]
    if not identifiers and len(result.candidates) == 1:
        identifiers = [result.candidates[0].id]
    for identifier in identifiers:
        if identifier in products:
            return products[identifier][0]
    return None


def _last_assistant_text(history) -> str:
    for turn in reversed(getattr(history, "messages", ()) or ()):
        sender = str(getattr(turn, "sender_type", getattr(turn, "senderType", "")) or "").upper()
        if sender in {"AI", "ASSISTANT"}:
            return str(getattr(turn, "content", "") or "")
    return ""


def _missing_line_question(product, query, language, history=None):
    """What this half-built line still needs, decided from the line itself.

    The line is the product in view plus the variant carried with it. If its option is unset, ask for the option
    with the product's real values; if the option is set, the quantity is what is left. No history and no per-turn
    flags are needed, so a name, a phone, an address, a confirm or any future turn shape behaves the same.
    """
    if product is None:
        return None
    options = getattr(product, "options", None) or {}
    variant_set = bool(getattr(query, "variant_references", ())) or bool(getattr(query, "option_values", None))
    if options and not variant_set:
        key = next(iter(options))
        values = [str(value) for value in options[key]][:2]
        if values:
            return _say(language, f"Which {key}: " + " or ".join(values) + "?", f"تحب أنهي {key}: " + " ولا ".join(values) + "؟")
        return _say(language, f"Which {key}?", f"تحب أنهي {key}؟")
    return _say(language, "How many pieces?", "محتاج كام قطعة؟")


def _records_sizes(products) -> bool:
    """True when any product in the pool records a size, so a size question has something to answer from."""
    for product in products or ():
        for key in (getattr(product, "attributes", None) or {}):
            if str(key).strip().lower() in _SIZE_KEYS:
                return True
        # Sizes usually live on the variants ("المقاس": 30x40 / 50x70), not on the product attributes.
        for key in (getattr(product, "options", None) or {}):
            if str(key).strip().lower() in _SIZE_KEYS:
                return True
    return False


def _short_number(text: str) -> bool:
    """True when the message is a phone number that cannot be a mobile number."""
    if _SIZE_LIKE.search(text or ""):
        return False   # "60 × 80" is a size, not a phone number someone mistyped
    digits = "".join(ch for ch in (text or "").translate(_AR_DIGITS) if ch.isdigit())
    letters = re.sub(r"[^\w\s]", "", (text or "").translate(_AR_DIGITS))
    # A one- or two-digit message is never a phone fragment: "2" answering "how many?" is a count.
    return bool(digits) and 3 <= len(digits) < 11 and not re.search(r"[^\W\d_]", letters.replace("رقمي", "").replace("رقمى", ""))


def _partial_address(text: str) -> bool:
    """True when the message gives a city but no street, building or floor."""
    flat = (text or "").translate(_AR_DIGITS).strip()
    return bool(_CITY_ONLY.match(flat))


_CONTACT_MSG = re.compile(r"(?<!\w)(?:اسمي|اسمى|رقمي|رقمى|تليفوني|عنواني|عنوانى|شارع|عمارة|عماره|شقة|شقه|الدور)(?!\w)|\+?20?1[0-9]{9}", re.I)
_DISCOUNT_MSG = re.compile(r"(?:ال)?خصم|كوبون|كود خصم|عرض خاص|discount|coupon|promo", re.I)


_ATTRIBUTE_ASK = re.compile(r"(?:الخامه|الخامة|خامته|خامتها|اصلي|أصلي|اصليه|مصنوع|صناعه|صناعة|صور|صورة|"
                            r"ضمان|الوانه|ألوانه|لونه|مقاسه|مقاسها|سعره|سعرها|material|authentic|photos?|warranty)", re.I)


def _attribute_question_without_product(text: str) -> bool:
    """True for "الخامة ايه؟" style questions: they ask about a product they never named."""
    spoken = normalize(text or "")
    return bool(_ATTRIBUTE_ASK.search(spoken))


_ASKS_FOR_REST = re.compile(r"(?:تانيه|تاني|تانى|الباقي|باقي|غيرها|غيرهم|غير كده|others?|the rest|rest of|"
                             r"more products|anything else|what else)")


def _asks_for_the_rest(text: str) -> bool:
    """True for "اي المنتجات التانية" / "اي تاني" / "فيه ايه كمان": a follow-up asking for what was not shown yet.
    A message that names a product is never that, whatever opener it starts with."""
    from ..nlu import asks_for_the_rest as _pure_rest
    return _pure_rest(text or "")


def _listing_headers() -> tuple[tuple[str, str], ...]:
    """(kind, opening line) for a catalogue listing reply, in both languages, normalised.

    "full" opens a listing from the top of the catalogue; "rest" continues a listing the customer already
    has on screen.
    """
    keys = (("full", "CATALOG_HEADER"), ("rest", "CATALOG_REST_HEADER"), ("full", "NO_MATCH_SUGGEST"))
    out = []
    for language in ("ar", "en"):
        for kind, key in keys:
            try:
                out.append((kind, normalize(t(language, key))))
            except KeyError:
                continue
    return tuple(out)


def _listing_window(history, sample) -> set[str]:
    """Names the customer is looking at right now, from the listing replies at the end of the conversation.

    The remainder is relative to the listing in front of the customer, not to everything the bot has ever
    said. A long conversation holds listings from earlier turns, and those are no longer on her screen; if
    they counted, a request for the rest would answer "there is nothing else" while the catalogue still
    holds products she has never seen in this listing.

    So: take the newest listing reply. If it opened from the top of the catalogue, that listing is the
    window. If it was itself a "here is the rest" reply, walk back through the replies above it and add the
    listing it continues, so two requests for the rest in a row do not repeat the same products.
    """
    messages = tuple(getattr(history, "messages", ()) or ()) + tuple(getattr(history, "uncertain_messages", ()) or ())
    replies = [message for message in messages if message.sender_type in {"AI", "OWNER"} and message.content]
    if not replies:
        return set()
    # Uncertain rows keep the Backend's retrieval order (newest first), so put every reply in one
    # chronological order before walking it.
    if all(getattr(message, "timestamp", None) is not None for message in replies):
        replies.sort(key=lambda message: message.timestamp)
    headers = _listing_headers()
    shown: set[str] = set()
    found = False
    for message in reversed(replies):
        spoken = normalize(message.content)
        hits = {product.name for product in sample if product.name and normalize(product.name) in spoken}
        kind = next((kind for kind, header in headers if header and header in spoken), None)
        if kind is None and len(hits) >= 2:
            # The broad answer ("we have bags, candles... for example X and Y") is a listing too: the products
            # it named are the ones on her screen, so a request for more continues after them.
            kind = "full"
        if kind is None or not hits:
            if found:
                break      # a description, a price answer or a clarify is not part of the listing
            continue       # nothing listed yet: look further back for the listing she is looking at
        shown |= hits
        found = True
        if kind == "full":
            break          # a listing from the top is the base; the rest requests above it continue it
    return shown


def _product_category(product) -> str:
    """The shelf a product belongs to, from the product's own field or from its attributes."""
    direct = getattr(product, "category", None)
    if direct:
        return normalize(str(direct))
    return normalize(str((getattr(product, "attributes", None) or {}).get("category") or ""))


_INSULT = re.compile(r"(?:غبي|غبيه|غبية|عبيط|عبيطه|عبيطة|حمار|حماره|حمارة|بايخ|بايخه|بايخة|تافه|تافهه|تافهة|"
                     r"زفت|زباله|زبالة|فاشل|فاشله|فاشلة|مقرف|مقرفه|مقرفة|وحشين|سيئين|مش محترم|مش محترمين|"
                     r"بطيء|بطيئين|بطيئه|بطيئة|بطئ|بطين|بطيه|بتأخروا|مش بتردوا|"
                     r"stupid|idiot|dumb|useless|terrible|awful|pathetic|rubbish|garbage|trash)", re.I)


def _insulted(text: str) -> bool:
    return bool(_INSULT.search(normalize(text or "")))


def _calm_reply(language: str) -> str:
    """The calm line for a rude message, promising the handover the same reply actually makes."""
    return ("معلش، واضح إن في حاجة ضايقتك. أنا هحوّلك لصاحب المحل وهو هيرد عليك."
            if language == "ar" else
            "I am sorry - something has clearly gone wrong. I am passing you to the shop owner and they will reply.")


def _shelf_named(text, sample):
    """The products on the shelf her words name, when she named the shelf and not one product on it.

    "عندكم شمع؟" names the candles. It must not be answered as the gift set whose name happens to start with the
    same letters: a word that names a shelf is answered by the shelf, before any product-name match.
    """
    spoken = normalize(text or "")
    categories = {_product_category(product) for product in sample}
    categories.discard("")
    named = {category for category in categories if _category_named(spoken, category)}
    if not named:
        return []
    words = {word for word in spoken.split() if len(word) >= 3}
    for product in sample:
        name_words = {word for word in normalize(product.name or "").split() if len(word) >= 3}
        # She named this product, not the shelf: two of its own name words is a name, not a category.
        if len(words & name_words) >= 2:
            return []
    return [product for product in sample if product_in_stock(product) and _product_category(product) in named]


def _category_named(text, category) -> bool:
    """True when the customer's words name this recorded category, allowing the short form.

    "شمع" and "شموع" are the same shelf, and so are "شنطة" and "شنط": a shared stem of three letters or more
    is enough, and a two-letter word never is.
    """
    spoken = normalize(text or "")
    recorded = normalize(category or "")
    if not recorded:
        return False
    if recorded in spoken:
        return True
    # The plural is not a prefix of the singular in Arabic ("شموع" against "شمع"), so the letters that only
    # carry the plural - و، ا، ي، ه - are dropped before comparing: the shelf is the same word.
    # The definite article comes off first: its own ا would otherwise be swallowed by the weak-letter strip.
    skeleton = lambda value: re.sub(r"[وايىهة]", "", re.sub(r"^ال", "", value or ""))
    core = skeleton(recorded)
    words = [skeleton(word.strip("؟?!.,؛:")) for word in spoken.split()]
    return any(len(word) >= 2 and core and (core.startswith(word) or word.startswith(core))
               for word in words if word)


def _names_a_category(text: str, sample) -> bool:
    """True when the customer named a category the catalogue actually has ("شنطة", "شمعة")."""
    spoken = normalize(text or "")
    for product in sample:
        category = str((getattr(product, "attributes", None) or {}).get("category") or "")
        if category and normalize(category) in spoken:
            return True
    return False


def _is_a_question(text: str) -> bool:
    """True when the message asks something: a question mark or a question word, never a bare statement."""
    said = (text or "").strip()
    if not said:
        return False
    if "?" in said or "؟" in said:
        return True
    return bool(re.search(r"(?<!\w)(?:ايه|إيه|اي|أي|كام|بكام|بكم|فين|امتى|إمتى|ازاي|إزاي|ليه|هل|مين|عندكم|عندك|"
                          r"what|how|why|when|where|which|who|do|does|is|are|can)(?!\w)", normalize(said)))


def _contact_message(text: str) -> bool:
    """True when the message is handing over a name, a phone number or an address."""
    return bool(_CONTACT_MSG.search(text or ""))


def _discount_message(text: str) -> bool:
    """True when the message asks for a discount or a coupon."""
    return bool(_DISCOUNT_MSG.search(text or ""))


# What a customer is asking about, independent of how she phrases it. The words are cues, not a grammar:
# the subject comes from whatever names the catalogue has, and the facet from any of these families.
_FACET_CUES = {
    "price": ("بكام", "بكم", "سعر", "اسعار", "أسعار", "ثمن", "price", "prices", "cost", "how much", "كام"),
    "options": ("لون", "الوان", "ألوان", "مقاس", "مقاسات", "color", "colour", "colors", "colours", "size", "sizes"),
    "availability": ("متاح", "متوفر", "موجود", "مخزون", "فاضل", "available", "in stock", "stock"),
    "description": ("اوصف", "أوصف", "وصف", "مواصفات", "معمول", "مصنوع", "بيتصنع", "describe", "made of"),
}
_FACET_STOP = frozenset(word for words in _FACET_CUES.values() for word in words) | frozenset({
    "عايزه", "عايز", "عاوز", "أعرف", "اعرف", "ممكن", "عندكم", "عندك", "منها", "منه", "منهم", "فيه", "في",
    "ايه", "إيه", "اي", "أي", "و", "هل", "بتتباع", "بتتباع", "تباع", "دلوقتي", "دي", "ده", "كام",
    "want", "know", "do", "you", "have", "any", "the", "is", "are", "what",
})


def _facets(text: str) -> set[str]:
    """Which questions the message asks: price, options, availability, description."""
    flat = normalize(text or "")
    return {facet for facet, cues in _FACET_CUES.items() if any(cue in flat for cue in cues)}


def _subject_terms(text: str) -> list[str]:
    """The words that could name a product, with the question's own vocabulary removed."""
    return [term for term in search_terms(text or "") if term not in _FACET_STOP]


# Materials and making-methods a customer can name as part of the thing she wants.
_MATERIAL_WORDS = frozenset({
    "قطن", "حرير", "صوف", "جلد", "خشب", "ستانلس", "بلاستيك", "زجاج", "معدن", "كتان", "بوليستر", "مخمل",
    "سيراميك", "فضه", "فضة", "ذهب", "نحاس", "راتنج", "شمع", "صويا", "مكرميه", "خرز",
    "cotton", "silk", "wool", "leather", "wood", "steel", "plastic", "glass", "metal", "linen",
    "polyester", "velvet", "ceramic", "silver", "gold", "copper", "resin", "wax", "soy", "beads",
})


# Words that say "I want to buy" and nothing else: a message made only of these names no product.
_BUY_ONLY_WORDS = frozenset({
    "اشتري", "أشتري", "هشتري", "هأشتري", "اطلب", "أطلب", "هطلب", "عايز", "عايزه", "عاوز", "عاوزه", "عاوزة",
    "حابه", "حابة", "محتاج", "محتاجه", "بقول", "لو", "سمحت", "من", "فضلك", "بس", "please", "buy", "want",
    "would", "like", "to", "i", "order", "and", "something", "حاجه", "حاجة",
})


_BUY_REQUEST = re.compile(r"^(?:i want to buy|i would like to buy|buy)\b", re.I)

# A requirement she states that the catalogue has no answer for. The word names no product, no category, no
# colour, no size and no price, so the turn is not a failed product search: it is its own kind of turn, decided
# from her words before anything is resolved. Mapping the word to a product family would invent a claim about the
# store's stock, which is why the reply says what the store does not have and then what it does.
_UNMATCHED_REQUIREMENT = re.compile(
    r"(?<!\S)(?:ال|لل|و|ف|ب|ل)?(?:شتوي|شتوى|شتويه|شتا|شتاء|صيفي|صيفيه|صيف|ربيعي|خريفي"
    r"|رخيص|رخيصه|رخيصة|اقتصادي|اقتصاديه|للعيد|العيد|عيد"
    r"|winter|summer|spring|autumn|cheap|cheaper|cheapest|budget|inexpensive|affordable|gift)(?!\S)")
_SEASON_WORD = re.compile(r"شتوي|شتوى|شتا|شتاء|صيفي|صيف|ربيعي|خريفي|winter|summer|spring|autumn")
_REQUIREMENT_FILLER = frozenset({
    "عايز", "عايزه", "عاوز", "عاوزه", "عاوزة", "حابه", "حابة", "محتاج", "محتاجه", "ممكن", "لو", "سمحت",
    "حاجه", "حاجة", "حاجات", "شيء", "شئ", "عندكم", "عندك", "فيه", "في", "من", "فضلك", "بس", "دلوقتي",
    "انت", "انتم", "عايزة", "مش", "موجود", "متوفر", "بتتباع", "تباع", "رقم", "كام", "ايه", "إيه", "اي",
    "the", "a", "any", "something", "want", "would", "like", "to", "i", "do", "you", "have", "is", "are",
})


def _buy_request(text: str) -> bool:
    """True when the turn's own words say she wants to buy."""
    return bool(_BUY_REQUEST.search((text or "").strip()))


_NUDGES = (
    (("بقولك", "بقولك؟", "بص", "بصي", "اسمع", "اسمعي", "لو سمحت", "هي", "hey", "listen"),
     ("What would you like to tell me?", "عايزة تقولي إيه؟ أنا سامعاك.")),
    (("استنى", "استني", "لحظة", "ثانية", "ثانيه", "wait", "hold on"),
     ("Take your time, I am here.", "مستني، خدي وقتك.")),
    (("مش فاهمة", "مش فاهم", "مش واضح", "مش مفهوم", "i don't understand", "confused"),
     ("Shall I explain it another way? Tell me which part is unclear.",
      "أوضحلك بطريقة تانية؟ قوليلي الجزء اللي مش واضح.")),
    (("ايه رايك", "إيه رأيك", "رأيك إيه", "رايك ايه", "what do you think"),
     ("What would you like my opinion on?", "رأيي في إيه بالظبط؟")),
)


def _conversational_nudge(text: str) -> tuple[str, str] | None:
    """A short conversational turn with no product in it: answer it as conversation."""
    bare = normalize(text or "").strip(" ؟?!.\t")
    if not bare or len(bare.split()) > 4:
        return None
    for cues, reply in _NUDGES:
        if bare in cues:
            return reply
    return None


_COMPARISON_CUES = re.compile(r"(?:أنهي|انهي|أرخص|ارخص|أغلى|اغلى|الفرق|فرق|قارن|بين|ولا|vs|versus|compare|difference|cheaper|which one)")


# What an unknown word is about, said the way a person says it instead of pasting her words back.
_ATTRIBUTE_TOPICS = (
    (("مايه", "ماء", "مياه", "مقاومه", "يتحمل", "بتستحمل", "غسيل", "water", "wash", "waterproof"), "مقاومة الماء", "water resistance"),
    (("خامه", "خامة", "معمول", "مصنوع", "مكونات", "material", "made"), "الخامة", "the material"),
    (("وزن", "تقيل", "خفيف", "weight", "heavy", "light"), "الوزن", "the weight"),
    (("ضمان", "warranty", "guarantee"), "الضمان", "the warranty"),
    (("شحن", "توصيل", "delivery", "shipping"), "الشحن", "delivery"),
    (("مقاس", "مقاسات", "size", "sizes"), "المقاسات", "the sizes"),
)


def _attribute_topic(unknown: Sequence[str]) -> tuple[str, str]:
    """A plain name for what she asked about, and a general one when the words are not a known topic."""
    words = {fold(word) for word in unknown}
    for cues, arabic, english in _ATTRIBUTE_TOPICS:
        if words & {fold(cue) for cue in cues}:
            return arabic, english
    return "الحاجة دي", "that"


def _recorded_anywhere(term: str, matches: Sequence[Product]) -> bool:
    """True when any of these products records something matching this word."""
    folded = fold(term)
    for product in matches:
        weighted = index_product(product).weighted
        if max((token_score(folded, token) * weight for token, weight in weighted), default=0.0) >= 0.5:
            return True
    return False


def _facet_line(language: str, product: Product, facets: set[str]) -> str:
    """One catalogue line for a product: its name and price, plus the options when options were asked about."""
    line = _product_line(language, product)
    options = _options_text(language, product)
    if options and ("options" in facets or "price" in facets or not facets):
        line += _say(language, f" Options: {options}.", f" الاختيارات: {options}.")
    return line


def _best_subject_matches(terms: list[str], sample: Sequence[Product]) -> list[Product]:
    """Products whose own words cover the message's subject terms, best covered first.

    Scored by how many of the subject's words each product covers rather than by the average: a question
    carries extra words of its own ("بتستحمل الماية؟") and those must not bury the product it names.
    """
    if not terms:
        return []
    # A material the customer named is part of what she asked for: if the catalogue has nothing in it, no
    # product answers her question and dropping the word would answer about something she did not ask for.
    unmatched = [term for term in terms if term in _MATERIAL_WORDS
                 and not any(max((token_score(fold(term), token) * weight for token, weight in index_product(p).weighted),
                                 default=0.0) >= 0.5 for p in sample)]
    if unmatched:
        return []
    scored = []
    for product in sample:
        weighted = index_product(product).weighted
        hits, total = 0, 0.0
        for term in terms:
            best = max((token_score(fold(term), token) * weight for token, weight in weighted), default=0.0)
            total += best
            if best >= 0.5:
                hits += 1
        if hits:
            scored.append((hits, total / len(terms), product))
    if not scored:
        return []
    top_hits = max(hits for hits, _, _ in scored)
    keep = max(1, (len(terms) + 1) // 2)
    if top_hits < keep:
        return []
    scored.sort(key=lambda item: (-item[0], -item[1]))
    return [product for hits, _, product in scored if hits == top_hits]


def _options_text(language: str, product: Product) -> str:
    """The option values the catalogue records for one product, in the customer's language."""
    parts = []
    for key, values in product.options.items():
        if not values:
            continue
        joined = _say(language, ", ", "، ").join(str(value) for value in values)
        parts.append(_say(language, f"{joined}", f"{joined}"))
    return _say(language, " and ".join(parts), " و".join(parts))


_OPTION_WORDS = ("لون", "الوان", "ألوان", "مقاس", "مقاسات", "color", "colour", "size")


def _mentions_option(text: str) -> bool:
    """True when the message asks about a colour or a size."""
    from ..nlu import normalize
    flat = normalize(text)
    return any(word in flat for word in _OPTION_WORDS)


_BUY_WORDS = ("هشتري", "اشتري", "أشتري", "هاخد", "اخد", "أخد", "اطلب", "أطلب",
              "اوردر", "أوردر", "order", "buy")


def _wants_to_buy(text: str) -> bool:
    """True when the message says they want to buy, even if nothing is named yet."""
    from ..nlu import normalize
    flat = normalize(text)
    return any(word in flat for word in _BUY_WORDS)


def _confirmation_led(text: str) -> bool:
    """True when the message opens with a confirmation word ("اكد"، "تمام").

    A trailing note after it ("اكد (من غير ما يكون في ملخص)") still means the
    customer is confirming something, not asking about a product.
    """
    from ..nlu import _CONFIRM_WORDS, normalize
    tokens = normalize(text).split()
    return bool(tokens) and tokens[0] in _CONFIRM_WORDS


_OPTION_QUESTION = re.compile(r"لون|الوان|ألوان|مقاس|سايز|size|color|colour", re.I)



def _asks_about_options_of_the_product_in_view(query, products) -> bool:
    """True for "فيه لون تاني؟" on the product already in view: a question about that product's options,
    not a request for the rest of the catalogue, so it is answered by the product path."""
    _ids = list(query.product_ids or ())
    if not _ids and len(products) == 1:
        # A fit question ("مقاس الاسورة الستانلس بيتظبط؟") names the product in words the model path does not
        # turn into an id, and the turn answered with the product's name alone - no sizes, no prices. With one
        # product in evidence, that product is the one in view.
        _ids = [next(iter(products))]
    if len(_ids) != 1 or _ids[0] not in products:
        return False
    if not _OPTION_QUESTION.search(query.text or ""):
        return False
    return not any(len(word) >= 3 and word in (query.text or "").lower()
                   for product, _ in products.values()
                   for word in str(getattr(product, "name", "") or "").lower().split()
                   if product.id != _ids[0])


_QUESTION_WORDS = frozenset(normalize("""
عايز عايزة عاوزه عاوز محتاج محتاجة ممكن لو سمحت فضلك عندكم عندك بكام كام بكم فيه فيها هل في من على
انا انت انتي هو هي ده دي دا احب تحب عشان اجيب هات هاتي هاتلي ياريت برجاء please want need the a an of
""").split())


def _is_question_word(word: str) -> bool:
    from ..data.fuzzy import is_generic, is_noise
    return word in _QUESTION_WORDS or is_noise(word) or is_generic(word)




from ..data.business_info import missing_business_answer as _missing_business_answer


def _business_answer_missing(text: str, language: str) -> bool:
    """True when the business answer is the "nothing recorded" line rather than a store fact."""
    return (not text) or text.strip() in {_missing_business_answer("ar").strip(), _missing_business_answer("en").strip()}


def _remembered_option(product, history):
    """The option she already settled on this product, read from what she herself said about it.

    A line she priced stays priced. "عايزة مفرش 120" settles 120×180, she moves to a bag without giving a count,
    and when she comes back to the sheet the size is still hers - the focus moved, nothing was discarded. The
    Backend keeps one selection, so the line is remembered where the conversation keeps it: in her own earlier
    message about this product, read with the same rule that settled it the first time. Her words are the source,
    and only a value the product declares can come back, so nothing is guessed from prose.
    """
    if history is None or product is None or not (getattr(product, "options", None) or {}):
        return None
    words = [word for word in normalize(str(getattr(product, "name", "") or "")).split() if len(word) >= 3]
    for row in list(getattr(history, "messages", ()) or ()):
        if str(getattr(row, "sender_type", "")).upper() == "AI":
            continue          # her words only: the bot's own sentences never become a choice
        said = getattr(row, "content", "") or ""
        if not said.strip():
            continue
        if words and not any(word in normalize(said) for word in words):
            continue
        remembered = resolve_options(product, said)
        if len(remembered.values) == 1:
            return remembered.values[0]
    return None


def _recent_customer_and_replies(history, limit: int = 4) -> str:
    """The last few things said in this conversation, so a topic already on the table can be carried."""
    rows = []
    for row in list(getattr(history, "messages", ()) or ())[:limit]:
        content = getattr(row, "content", "") or ""
        if content:
            rows.append(content[:300])
    return " ".join(reversed(rows))

class EvidencePlanner:
    """Stateless injectable planner; scoped retrieval is its trusted input boundary."""
    def plan(self, inquiry: str | RetrievalQuery, result: RetrievalResult,
             history: PreparedHistory | None = None) -> EvidencePlan:
        query = PlanningInquiry(text=inquiry) if isinstance(inquiry, str) else inquiry
        # A Franco message is answered in Arabic: the store, the catalogue and every sentence are Arabic.
        language = "ar" if FRANCO_HINT.search(query.text or "") else detect_language(query.text)
        entities = extract_entities(query.text)
        # A number that matches one of the candidate products' declared options is that option, not a quantity:
        # "تمام 18" on a bracelet sized 16/18 picks size 18 and does not order eighteen of them.
        if entities.quantity is not None:
            _declared_digits = set()
            # The products this turn attested, not only the ones the search ranked: "تمام 18" on a bracelet she is
            # already looking at names no product, so the ranked candidates are empty while the size is in view.
            _in_view = list(getattr(result, "candidates", ()) or ())[:5]
            try:
                _in_view += [product for product, _ in _index(result)[0].values()]
            except PermissionError:
                pass
            for _candidate in _in_view[:8]:
                for _values in (getattr(_candidate, "options", None) or {}).values():
                    for _value in (_values or ()):
                        _declared_digits |= set(re.findall(r"\d+", normalize(str(_value))))
            if str(entities.quantity) in _declared_digits:
                entities = replace(entities, quantity=None)
        intent = inquiry_intent(query)
        # The canonical turn text says what the customer is doing ("I want to buy ..."): an explicit buy
        # request must enter the order flow even when the router did not classify it as one.
        purchase = intent == Intent.CREATE_ORDER or _buy_request(query.text)
        e03 = E03Intent.PURCHASE_INTENT if purchase else E03Intent.INQUIRY
        review = intent in OWNER_REVIEW_INTENTS or intent == Intent.COMPLAINT
        base = dict(intent=e03, language=language, requires_review=review, customer_message=query.text[:2000],
                    requested_quantity=entities.quantity, catalog_coverage=result.catalog_coverage,
                    variant_coverage=result.variant_coverage)

        # The store's own record, read from the same evidence the store-class answers read. Every branch below asks
        # this one value rather than whatever `settings` happens to be in scope: the complaint and refund templates
        # are built here, and they used to see no policy and hand off on a store that records one.
        try:
            _, _, _businesses_now, _ = _index(result)
            _recorded_settings = getattr(_businesses_now[-1][0], "settings", None) if _businesses_now else None
        except PermissionError:
            _recorded_settings = None
        base["delivery_fee"] = _delivery_fee_from(_recorded_settings)

        def simple(resolution, kind, en, ar, *, missing=(), limitations=()):
            references = []
            if resolution not in {Resolution.AUTHORIZATION_FAILED, Resolution.SCOPE_MISMATCH}:
                references.extend(CandidateReference(identifier, None, "request", False) for identifier in query.product_ids)
                references.extend(CandidateReference(ref.product_id, ref.variant_id, "request", False) for ref in query.variant_references)
                if history is not None and is_contextual_followup(query.text):
                    references.extend(CandidateReference(h.product_id, h.variant_id, "history", False)
                                      for h in history.references if h.product_id is not None)
            return EvidencePlan(**base, resolution=resolution, missing_facts=missing, limitations=limitations,
                                references=tuple(references),
                                requires_clarification=resolution in {Resolution.CLARIFY, Resolution.MISSING_DETAIL, Resolution.NO_MATCH_EXHAUSTED, Resolution.NO_MATCH_PARTIAL},
                                statements=(_statement(kind, _say(language, en, ar)),))

        # A bare mobile number is a contact detail, not something we failed to understand.
        # Ordinary conversational turns are answered as conversation, never as a failed product lookup:
        # "بقولك" is her about to say something, not a product name.
        nudge = _conversational_nudge(query.text)
        if nudge is not None:
            plan = simple(Resolution.SIMPLE_RESPONSE, "hard_rule", nudge[0], nudge[1])
            # The product the conversation is about stays in view across a conversational turn: the answer
            # changes, the subject does not.
            try:
                index_products, _, _, _ = _index(result)
            except PermissionError:
                index_products = {}
            carried = tuple(index_products[identifier] for identifier in query.product_ids if identifier in index_products)
            if carried:
                plan = replace(plan, products=tuple(EvidencePlanner._fact(product, source) for product, source in carried))
            return plan
        # Branch first, product second: a requirement the catalogue has no answer for is decided here, from her
        # words alone, so a product match can never answer it. "شنطة كروشيه شبك صيفي" is not a winter thing.
        _store_class = _store_class_plan(query, result, base, language)
        if _store_class is not None:
            return _store_class
        _word = unmatched_requirement(query.text)
        if _word is not None:
            # One question, not the catalogue. A requirement we cannot place is a reason to ask what she means,
            # never a reason to list the shop and never a claim that the shop has nothing: both answers end the
            # conversation, and the list is the one the customer cannot use.
            _text = ("تحب حاجة إيه بالظبط؟ قوليلي الوصف وأنا أرشحلك اللي يناسبك." if language == "ar"
                     else "What exactly are you after? Describe it and I will suggest what fits.")
            return EvidencePlan(**base, resolution=Resolution.SIMPLE_RESPONSE,
                                statements=(_statement("hard_rule", _text),))
        if re.fullmatch(r"\+?[\d\s\-()]{7,20}", (query.text or "").strip()):
            try:
                products_now = _index(result)[0]
            except PermissionError:
                products_now = {}
            line = _line_in_view(query, result, products_now, history)
            if line is not None:
                return simple(Resolution.CLARIFY, "clarification", "",
                              'تمام، الرقم هيتسجل مع الطلب. ' + _missing_line_question(line, query, language, history))
            return simple(Resolution.CLARIFY, "clarification",
                          "Got the number. There is no open order for me to put it on yet, would you like to start one?",
                          "تمام، الرقم ده واضح. مفيش طلب مفتوح أسجله عليه دلوقتي، تحب نبدأ طلب؟")
        # A bare buy request with nothing named is a question about what to buy, never a missing product.
        _bare_buy = (set(_subject_terms(query.text)) <= _BUY_ONLY_WORDS
                     and not re.search(r"\b(?:how|ازاي|إزاي|كيف)\b", normalize(query.text)))
        if _bare_buy and (_wants_to_buy(query.text) or _buy_request(query.text)) and not query.product_ids:
            _named = _best_subject_matches(_subject_terms(query.text),
                                           [product for product in result.catalog_sample if product_in_stock(product)])
            if not _named:
                return simple(Resolution.CLARIFY, "clarification",
                              "Sure, which product would you like to order?",
                              "أكيد، تحبي تطلبي أنهي منتج؟")
        # A size on its own is a real answer to a question we may not have the product for.
        if _SIZE_LIKE.fullmatch((query.text or "").strip()) and not query.product_ids:
            return simple(Resolution.CLARIFY, "clarification",
                          "Which product is that size for? Send its name and I'll check it.",
                          "المقاس ده لأنهي منتج؟ اكتب اسمه وأنا أشوفهولك.")
        # A phone number that is too short is worth one question before anything else - unless a product is in
        # view and the number is a plausible count: "2" answering "how many?" is not a phone fragment.
        _bare_count = re.fullmatch(r"[0-9\u0660-\u0669\u06f0-\u06f9]{1,3}", (query.text or "").strip())
        if _short_number(query.text) and not (_bare_count and query.product_ids):
            return simple(Resolution.CLARIFY, "clarification",
                          "That number looks incomplete. Could you send the full mobile number?",
                          "الرقم ده ناقص. ممكن تبعتلي رقم موبايل كامل؟")
        # A city on its own is not an address: ask for the rest of it.
        if _partial_address(query.text):
            return simple(Resolution.CLARIFY, "clarification",
                          "I need the rest of the address: the street, the building and the floor.",
                          "محتاج باقي العنوان: الشارع ورقم العمارة والدور.")
        # A name, a phone number or an address with no order open: say so plainly
        # instead of "I have no confirmed information about that".
        if _contact_message(query.text):
            # A name, a phone or an address while a line is half-built belongs to that line: say what it still
            # needs. "مفيش طلب مفتوح" may only be said when nothing is being built at all.
            try:
                products_now = _index(result)[0]
            except PermissionError:
                products_now = {}
            line = _line_in_view(query, result, products_now, history)
            if line is not None:
                question = _missing_line_question(line, query, language, history)
                said = _customer_slots(query.text) if "_customer_slots" in globals() else {}
                named = said.get("customerName")
                # A catalogue product's name is not her name: "اسمي محمد" where محمد is a product must not come
                # back as "تمام يا محمد".
                # No name prefix from a name parsed out of this message: only the name already stored on the
                # draft is hers, and a catalogue product's name ("اسمي محمد" where محمد is a product) is not.
                lead = 'تمام، ' if said else ''
                return simple(Resolution.CLARIFY, "clarification", "", lead + question)
            return simple(Resolution.CLARIFY, "clarification",
                          "Thanks. There is no open order for me to put that on. Would you like to start an order so I can save it?",
                          "تمام. مفيش طلب مفتوح عندي أسجل عليه البيانات دي. تحب نبدأ طلب وأسجلها؟")
        # An emoji on its own is a greeting, not something to ask them to rephrase.
        if is_symbols_only(query.text or ""):
            base["intent"] = E03Intent.OTHER
            return simple(Resolution.SIMPLE_RESPONSE, "hard_rule",
                          "Hello! Is there something you would like to ask about?",
                          "أهلاً بيك! تحب تسألني عن حاجة معينة؟")
        # "عندكم منتج رقم 5؟": a product by a number we never published.
        if _PRODUCT_NUMBER.search(query.text or ""):
            return simple(Resolution.CLARIFY, "clarification",
                          "We don't number our products. Tell me the name and I'll check the price and what's in stock.",
                          "مفيش عندنا ترقيم للمنتجات. قولي اسم المنتج وأنا أقولك سعره والمتاح منه.")
        failure = result.failure or result.status
        if failure in _AUTH or (history and history.failure in _AUTH):
            rejected = failure if failure in _AUTH else history.failure
            return simple(Resolution.AUTHORIZATION_FAILED if rejected == RetrievalStatus.AUTHORIZATION_FAILED else Resolution.SCOPE_MISMATCH,
                          "authorization_unavailable", "I cannot verify that information here.", "مش قادر أتحقق من المعلومات دي هنا.", limitations=("authorization_rejected",))
        if result.inquiry is not None and query != result.inquiry:
            return simple(Resolution.MISSING_DETAIL, "information_unverified",
                          "The requested selections changed; current matching details need verification.",
                          "الاختيارات المطلوبة اتغيرت؛ محتاج أتحقق من التفاصيل المطابقة الحالية.",
                          missing=("inquiry_selection_mismatch",), limitations=("retrieval_inquiry_mismatch",))
        _policy_question = bool(_RETURNS_ASK.search(normalize(query.text)) and _POLICY_QUESTION.search(normalize(query.text)))
        if (_MISSING_REQUEST.search(normalize(query.text))
                and not _PRODUCT_COMPLAINT.search(normalize(query.text))):
            # Not a grievance: a request for a product the shop does not carry. Answer as not-found, and never
            # raise a review flag for it - a spurious flag reaches the owner's inbox.
            return simple(Resolution.NO_MATCH_EXHAUSTED, "hard_rule",
                          "I couldn't find anything in the store that matches that. Which product do you mean?",
                          "مش لاقي حاجة في المتجر تطابق كلامك. تقصد أنهي منتج؟")
        # A complaint she has already described is acknowledged by its subject, then routed. The apology stays;
        # the "قوليلي إيه المشكلة" does not, because she has just said it.
        _complaint_text = normalize(query.text or "")
        _complaint_plan = None
        if (intent in OWNER_REVIEW_INTENTS or intent == Intent.COMPLAINT
                or _PRODUCT_COMPLAINT.search(_complaint_text) or _COMPLAINT_UNHAPPY.search(_complaint_text)
                or _COMPLAINT_DAMAGED.search(_complaint_text) or _COMPLAINT_REFUND.search(_complaint_text)
                or _COMPLAINT_LATE.search(_complaint_text)):
            from ..data.business_info import business_topics as _topics_now
            _returns_asked = "returns" in _topics_now(query.text) and bool(re.search(
                r"(?:ينفع|ازاي|إزاي|كيف|ممكن|لو|بتعملوا|سياسه|سياسة|كام يوم|how|can i|what if|policy)", _complaint_text))
            if not _returns_asked:
                _apology = "آسف على اللي حصل. " if language == "ar" else "I'm sorry about that. "
                if _COMPLAINT_UNHAPPY.search(_complaint_text) and not (
                        _COMPLAINT_DAMAGED.search(_complaint_text) or _COMPLAINT_REFUND.search(_complaint_text)
                        or _COMPLAINT_LATE.search(_complaint_text)):
                    return replace(simple(Resolution.SIMPLE_RESPONSE, "owner_review",
                                  "I'm sorry you're not happy with it. Tell me what happened and I'll pass it to the owner.",
                                  "آسف إنه مش عاجبك. قوليلي إيه اللي حصل وأنا أوصله لصاحب المحل."),
                                   requires_review=True)
                if _COMPLAINT_DAMAGED.search(_complaint_text):
                    return replace(simple(Resolution.SIMPLE_RESPONSE, "owner_review",
                                  "I'm sorry about that. Send me a photo of the item and the order number, and I'll "
                                  "pass it to the owner.",
                                  _apology + "ابعتلي صورة الحاجة ورقم الطلب، وأنا هوصلها لصاحب المحل."),
                                   requires_review=True)
                if _COMPLAINT_REFUND.search(_complaint_text):
                    # `settings` is not in scope in this branch: read it safely, and fall back to the shop's own
                    # sentence rather than a paraphrase.
                    _stored_complaint = getattr(_recorded_settings, "returnPolicy", None)
                    _window = ((str(_stored_complaint).strip() if _stored_complaint
                                else _policy_handoff(language == "ar"))
                               + " والمبلغ صاحب المحل هو اللي بيقرره.") if language == "ar" \
                        else ((str(_stored_complaint).strip() if _stored_complaint
                               else _policy_handoff(False))
                              + " The owner decides the amount.")
                    return replace(simple(Resolution.SIMPLE_RESPONSE, "owner_review",
                                  "I'm sorry about that. Returns are within 14 days of delivery and the owner decides "
                                  "the amount; I'll pass it on.",
                                  _apology + _window + " هوصله لصاحب المحل."), requires_review=True)
                if _COMPLAINT_LATE.search(_complaint_text):
                    return replace(simple(Resolution.SIMPLE_RESPONSE, "owner_review",
                                  "I'm sorry about that. Send me the order number and I'll ask the owner to check it.",
                                  _apology + "ابعتلي رقم الطلب وأنا أسأل صاحب المحل يراجعه."), requires_review=True)
        if (_PRODUCT_COMPLAINT.search(normalize(query.text)) and not _policy_question
                and (product_anchors(query.text) or extract_entities(query.text).product_tokens)):
            # "الشمعة ريحتها راحت بعد يومين" is a complaint about a product of this shop: acknowledge it and
            # hand it to the owner, never answer it as off-topic.
            base["intent"] = E03Intent.OTHER
            base["requires_review"] = True
            return simple(Resolution.SIMPLE_RESPONSE, "owner_review", t("en", "COMPLAINT_GENERIC"),
                          t("ar", "COMPLAINT_GENERIC"))
        # A question about how returns work is the recorded policy, not a grievance about a product she has:
        # "لو المنتج مش عاجبني أرجع ازاي؟" asks about the rule, and the rule is what answers it.
        from ..data.business_info import business_topics as _topics
        _returns_question = "returns" in _topics(query.text) and bool(re.search(
            r"(?:ينفع|ازاي|إزاي|كيف|ممكن|لو|بتعملوا|how|can i|what if|policy)", normalize(query.text)))
        if (intent in OWNER_REVIEW_INTENTS or intent == Intent.COMPLAINT) and not _returns_question:
            base["intent"] = E03Intent.OTHER
            if intent == Intent.COMPLAINT:
                # A delayed-order complaint should ask for the order number; other complaints ask for details.
                delayed = bool(re.search(r"تاخر|متاخر|لسه|مجاش|late|delay|still not", normalize(query.text)))
                key = "COMPLAINT" if delayed else "COMPLAINT_GENERIC"
            else:
                key = intent.value
            return simple(Resolution.SIMPLE_RESPONSE, "owner_review", t("en", key), t("ar", key))
        if intent == Intent.HELP:
            # "أعرف أطلب إزاي؟" asks how ordering works: answer with the ordering steps, not a capability list.
            # A franco customer gets the same steps in franco, because the answer names no catalogue value.
            if (getattr(query, "reply_script", "native") == "franco"
                    or re.search(r"(?:a3mel|a3ml|ezay|3ayez|3ayza|bekam|tayeb)", normalize(query.text))):
                return simple(Resolution.SIMPLE_RESPONSE, "help", t("en", "HELP_FRANCO"), t("en", "HELP_FRANCO"))
            return simple(Resolution.SIMPLE_RESPONSE, "help", t("en", "HELP"), t("ar", "HELP"))
        # An insult is usually something of ours being broken. It gets a calm answer that owns it and offers to
        # fix the thing - never a product search, never the catalogue line, never defensiveness - unless the same
        # message also carries a real request, which is answered with the frustration acknowledged in front.
        if _insulted(query.text) and not (_wants_to_buy(query.text) or product_anchors(query.text)
                                          or search_terms(query.text)):
            return EvidencePlan(**{**base, "requires_review": True}, resolution=Resolution.SIMPLE_RESPONSE,
                                statements=(_statement("owner_review", _calm_reply(language)),))
        # An order she already placed, a complaint, wholesale pricing and the website are not catalogue
        # questions, and nothing about them is recorded in the store: each gets its own honest line, and none
        # of them is ever answered by searching the products or by asking her which product she means.
        from ..data.business_info import business_topics, missing_topic_answer
        _policy_topics = [topic for topic in business_topics(query.text)
                          if topic in {"order_status", "complaint", "wholesale", "website"}
                          # A returns question is answered by the recorded policy, not by the complaint line.
                          and not (topic == "complaint" and _returns_question)]
        if _policy_topics:
            return EvidencePlan(**{**base, "requires_review": True}, resolution=Resolution.UNSUPPORTED,
                                missing_facts=(_policy_topics[0],), statements=(
                                    _statement("business_identity",
                                               missing_topic_answer(_policy_topics[0], language)),))
        conversational = intent in {Intent.GREETING, Intent.THANKYOU, Intent.SMALL_TALK, Intent.CLOSING, Intent.OUT_OF_SCOPE,
                                    Intent.HELP} or (
            intent == Intent.UNKNOWN and query.intent_hint in {"UNKNOWN", "INVALID_QUANTITY", "WHICH_PRODUCT"})
        if conversational and result.decision == RetrievalDecision.SKIP:
            base["intent"] = E03Intent.OTHER
            if intent == Intent.GREETING:
                key = social_kind(query.text) or "GREETING"
            elif intent == Intent.SMALL_TALK:
                key = social_kind(query.text) or "SMALL_TALK"
            elif intent == Intent.CLOSING:
                key = closing_kind(query.text) or "CLOSING"
            else:
                key = query.intent_hint if intent == Intent.UNKNOWN and query.intent_hint else intent.value
            if key == "OUT_OF_SCOPE":
                return simple(Resolution.SIMPLE_RESPONSE, "hard_rule",
                              _redirect(query.text, "en"), _redirect(query.text, "ar"))
            return simple(Resolution.SIMPLE_RESPONSE, "hard_rule", t("en", key), t("ar", key))
        if intent == Intent.ORDER_STATUS:
            return self._order_status_plan(query, base, language)
        if intent == Intent.ORDER_MODIFY:
            return self._order_modify_plan(query, base, language)
        if query.intent_hint in _UTILITY_HINTS:
            utility = self._utility_plan(query, result, base, language)
            if utility is not None:
                return utility
        # A message that tries to change the assistant's instructions is answered
        # in scope, politely, and never becomes a product lookup.
        if _prompt_attack(query.text):
            return simple(Resolution.SIMPLE_RESPONSE, "unsupported",
                          "I'm the store's assistant, so I'll stay with products, prices and orders. What can I help you with?",
                          "أنا مساعد المتجر، فهفضل في المنتجات والأسعار والطلبات. تحب أساعدك في إيه؟")
        # "ده اللي في الصورة": say plainly that photos cannot be seen, and ask for the name or a description.
        if _PHOTO_REFERENCE.search(normalize(query.text)):
            return simple(Resolution.CLARIFY, "clarification",
                          "I can't see photos. Send me the product's name, or describe it (type, colour, size) and I'll find it.",
                          "مش بقدر أشوف الصور. اكتبلي اسم المنتج أو اوصفيلي هو إيه (نوعه، لونه، مقاسه) وأنا أدور عليه.")
        # "ممكن تنزلي؟" / "لو خدت تلاتة فيه خصم؟": the recorded price is the price, and a discount is the owner's
        # call, not something to hedge about or to answer with the catalogue.
        if _NEGOTIATION.search(normalize(query.text)):
            return EvidencePlan(**{**base, "requires_review": True}, resolution=Resolution.SIMPLE_RESPONSE,
                                statements=(_statement("owner_review", _say(
                                    language,
                                    "The price is the recorded one, and a discount is the shop owner's call. Would you like me to ask them?",
                                    "السعر هو المسجل عندنا، والخصم قرار صاحب المتجر. تحب أسألهولك؟")),))
        # "انت مين؟" / "انت روبوت؟": answer the question instead of listing abilities.
        if _asks_identity(query.text):
            return simple(Resolution.SIMPLE_RESPONSE, "help",
                          "I'm the store's automated assistant. I can tell you the products, their prices and what is recorded as available.",
                          "أنا المساعد الآلي للمتجر. أقدر أساعدك تحدد المنتجات وأوضح الأسعار والمخزون المسجل.")
        # An emoji on its own is a greeting, not a question.
        if is_symbols_only(query.text):
            return simple(Resolution.SIMPLE_RESPONSE, "greeting",
                          "Hello! Which product would you like to ask about?",
                          "أهلاً بيك! تحب تسأل عن أنهي منتج؟")
        # "اي حاجة": they want a suggestion, so offer one by category and budget.
        if _anything_goes(query.text):
            return simple(Resolution.SIMPLE_RESPONSE, "clarification",
                          "Sure! Which category would you like a suggestion from, and roughly what budget?",
                          "أكيد! تحب أرشحلك حاجة في أنهي قسم، وبميزانية تقريبًا قد إيه؟")
        if intent in _UNSUPPORTED or result.decision == RetrievalDecision.UNSUPPORTED:
            return simple(Resolution.UNSUPPORTED, "unsupported", "I don't have confirmed information or an action available for that.",
                          "معنديش معلومات مؤكدة أو إجراء متاح بخصوص ده.", missing=("unsupported_policy_or_action",))
        try:
            products, variants, businesses, invalid = _index(result)
        except PermissionError:
            return simple(Resolution.SCOPE_MISMATCH, "scope_mismatch", "I cannot verify that information here.",
                          "مش قادر أتحقق من المعلومات دي هنا.", limitations=("inconsistent_scope",))
        if intent == Intent.BRAND_CHECK:
            base["intent"] = E03Intent.OTHER
            base["requires_review"] = False
            if businesses:
                business, source = businesses[-1]
                text = t(language, "BRAND_CHECK", name=business.business.name)
            else:
                text, source = t(language, "BRAND_CHECK_NONAME"), _TEMPLATE
            return EvidencePlan(**base, resolution=Resolution.BUSINESS_INFO, statements=(
                _statement("business_identity", text, source),))
        if result.decision == RetrievalDecision.CATALOG and not _asks_about_options_of_the_product_in_view(query, products):
            return self._catalog_plan(query, result, intent, products, base, language, failure, history)
        if result.decision == RetrievalDecision.BUSINESS:
            from ..data.business_info import business_answer, missing_business_answer
            if businesses:
                business, source = businesses[-1]
                text, review = business_answer(business, query.text, language)
                if review or _business_answer_missing(text, language):
                    # A store fact already told in this conversation stays available: "للجيزة" after the
                    # delivery answer is a delivery question, not a new one with nothing recorded.
                    carried = _recent_customer_and_replies(history)
                    if carried:
                        retried, retried_review = business_answer(business, carried + " " + query.text, language)
                        if not retried_review and retried and not _business_answer_missing(retried, language):
                            text, review = retried, retried_review
            else:
                text, review, source = missing_business_answer(language), True, _TEMPLATE
            greeting, _ = strict_greeting(query.text)
            if greeting:
                welcome = _say(language, "Hello!", "وعليكم السلام!" if social_kind(greeting) == "GREETING_SALAM" else "أهلاً!")
                text = welcome + " " + text
            base['requires_review'] = review
            return EvidencePlan(**base, resolution=Resolution.BUSINESS_INFO, statements=(
                _statement("business_identity", text, source),))
        limitations = ["recorded_observations_not_reservations", "no_stable_snapshot"]
        if result.inquiry is None:
            # Compatibility for earlier isolated, manually built component fixtures.
            # The assembled flow refuses results without an exact inquiry binding.
            limitations.append("unbound_retrieval_inquiry")
        if result.catalog_coverage == SearchCoverage.PARTIAL:
            limitations.append("partial_catalog_not_globally_unique")
        if result.failure:
            limitations.append("retrieval_failure")
        if invalid:
            limitations.append("invalid_evidence_omitted")
        wanted = {p.id for p in result.candidates} | set(query.product_ids) | {r.product_id for r in query.variant_references}
        wanted.update(identifier for identifier, (_, source) in products.items() if source.tool == "get_product_details")
        chosen = [(p, source) for identifier, (p, source) in products.items() if identifier in wanted]
        if not chosen:
            resolution = (Resolution.INVALID if invalid or failure == RetrievalStatus.INVALID else
                          Resolution.UNAVAILABLE if failure == RetrievalStatus.UNAVAILABLE else
                          Resolution.MISSING_DETAIL if wanted or any(v.catalogItemId not in products for v, _ in variants.values()) else
                          Resolution.NO_MATCH_EXHAUSTED if result.catalog_coverage == SearchCoverage.EXHAUSTED else Resolution.NO_MATCH_PARTIAL)
            unavailable = resolution in {Resolution.UNAVAILABLE, Resolution.INVALID}
            if query.intent_hint == "PRODUCT_GUESS" and businesses and not wanted:
                from ..data.business_info import business_answer
                answer, needs_review = business_answer(businesses[-1][0], query.text, language)
                if not needs_review:
                    return EvidencePlan(**base, resolution=Resolution.BUSINESS_INFO, statements=(
                        _statement("business_identity", answer, businesses[-1][1]),))
            has_refs = bool(query.product_ids or query.variant_references or query.option_alternatives or
                            (history is not None and is_contextual_followup(query.text)) or
                            re.search(r"\b(?:vs|versus|compare|comparison|between)\b|قارن|مقارنه|بين|ولا", normalize(query.text)))
            # Nothing was retrieved and the customer named no product at all: a bare
            # "اكد" or "تمام" is not a failed product question, so asking "which
            # product do you mean?" is the wrong answer. Ask a plain question back.
            # A message that does name a product keeps the product-specific answer.

            # A question phrased in words no template anticipated: resolve its subject against the catalogue
            # and answer what was asked about it. One match is answered; several are named so the customer
            # picks, which is an answer rather than "nothing matched".
            catalogue_question = self._catalogue_question_plan(query, result, products, base, language)
            if catalogue_question is not None:
                return catalogue_question
            if (resolution in {Resolution.NO_MATCH_EXHAUSTED, Resolution.NO_MATCH_PARTIAL} and not wanted and not has_refs
                    and any(product_in_stock(p) for p in result.catalog_sample)):
                return self._no_match_plan(base, result, products, language, resolution, tuple(limitations), history, query.text)
            # A message that only confirms, declines or closes, with no product
            # behind it, is not a failed product question: asking "which product do
            # you mean?" is the wrong answer. Anything that names a product, or
            # asks to change one, keeps the product-specific fallback below.
            if (not wanted and not query.product_ids and not query.variant_references
                    and not _mentions_option(query.text)):
                if purchase or _wants_to_buy(query.text):
                    # They want to buy and named nothing yet: ask which product to
                    # order, rather than asking which product they "mean".
                    return simple(Resolution.CLARIFY, "clarification",
                                  "Sure, which product would you like to order?",
                                  "تحبي تطلبي أنهي منتج؟")
                if (is_pure_confirmation(query.text) or is_decline(query.text)
                        or _confirmation_led(query.text)):
                    return simple(Resolution.CLARIFY, "clarification",
                                  "Nothing is waiting for your confirmation right now. What would you like me to do?",
                                  "مفيش حاجة مستنية تأكيد منك دلوقتي. تحب أعملك إيه؟")
            return simple(resolution, "information_unverified",
                          "Current product information could not be verified." if unavailable else "I couldn't verify a matching product in the retrieved information. Which product do you mean?",
                          "مش قادر أتحقق من معلومات المنتج الحالية." if unavailable else "مش قادر أتحقق من منتج مطابق في المعلومات اللي وصلت. تقصد أنهي منتج؟",
                          missing=("product_detail",), limitations=tuple(limitations))
        if len(chosen) == 1 and all_variants_out_of_stock(chosen[0][0]):
            return self._out_of_stock_plan(base, result, products, chosen[0], language, tuple(limitations), purchase)
        product_facts, variant_facts, statements, missing, ambiguities = [], [], [], [], []
        matching = []
        inactive_match = False
        active_products = [p for p, _ in chosen if p.isActive]
        coverage = {item.product_id: item.coverage for item in result.variant_coverage}
        explicit_variants = {ref.variant_id for ref in query.variant_references}
        for product, source in chosen:
            product_facts.append(ProductFact(product.id, product.businessId, product.name, product.basePrice,
                                            product.isActive, product.isSellable,
                                            tuple((k, tuple(v)) for k, v in product.options.items()), source))
            statements.append(_statement("product_identity", _say(language, f'Product: "{product.name}".', f'المنتج: "{product.name}".'), source, product_id=product.id))
            if not product.isActive:
                statements.append(_statement("inactive_product", _say(language, "This product is inactive; it is not offered for purchase.", "المنتج ده غير نشط ومش معروض للشراء."), source, product_id=product.id))
            selection = resolve_options(product, query.text, query.option_values, query.option_alternatives)
            if not selection.values:
                # The focus moved away from this product and came back: the option she settled before she left is
                # still hers, so the answer prices that line instead of asking her to choose again.
                _remembered = _remembered_option(product, history)
                if _remembered is not None:
                    selection = resolve_options(product, query.text,
                                                {**dict(query.option_values or {}), _remembered[0]: _remembered[1]},
                                                query.option_alternatives)
            if selection.unresolved:
                ambiguities.append("unresolved_option_request")
            observations = [(v, s) for v, s in variants.values() if v.catalogItemId == product.id]
            if not observations:
                missing.append("variant_detail")
            for variant, variant_source in observations:
                verified_options = variant_options_valid(product, variant)
                variant_facts.append(VariantFact(product.id, variant.id, tuple(variant.optionValues.items()), variant.effectivePrice,
                                                 APPLICATION_CURRENCY, variant.inventory_state, variant.stockQuantity,
                                                 variant.isActive, product.isActive, verified_options, variant_source, source))
                relevant = not explicit_variants or variant.id in explicit_variants
                matched = relevant and variant_matches_options(product, variant, selection)
                if relevant and not verified_options:
                    missing.append("variant_option_metadata")
                if matched or (relevant and not selection.values):
                    if variant.effectivePrice is None:
                        missing.append("variant_price")
                    if not variant.trackInventory:
                        missing.append("confirmed_availability")
                if matched and (not product.isActive or not variant.isActive):
                    inactive_match = True
                    if product.isActive:
                        statements.append(_statement("inactive_variant", _say(language, "This matching variant is inactive; it is not offered for purchase.",
                            "الاختيار المطابق ده غير نشط ومش معروض للشراء."), source, variant_source, product_id=product.id, variant_id=variant.id))
                if matched and product.isActive and variant.isActive:
                    matching.append(variant.id)
                if not product.isActive or not variant.isActive:
                    continue
                if not matched:
                    continue
                label = ", ".join(f'{k}="{v}"' for k, v in variant.optionValues.items())
                price = (f"{variant.effectivePrice:.2f} EGP" if variant.effectivePrice is not None else
                         _say(language, "price unconfirmed", "السعر غير مؤكد"))
                inventory = (_say(language, "recorded stock: 0; no recorded stock remains", "الكمية المسجلة: 0؛ مفيش مخزون مسجل متبقي") if variant.trackInventory and variant.stockQuantity == 0 else
                             _say(language, f"recorded stock: {variant.stockQuantity}", f"الكمية المسجلة: {variant.stockQuantity}")
                             if variant.trackInventory else _say(language, "inventory untracked; availability unconfirmed", "المخزون غير متتبع والتوافر غير مؤكد"))
                statements.append(_statement("variant_observation", f'"{product.name}" [{label}]: {price}; {inventory}.',
                                             source, variant_source, _POLICY, product_id=product.id, variant_id=variant.id))
            if coverage.get(product.id, SearchCoverage.NOT_SEARCHED) != SearchCoverage.EXHAUSTED:
                limitations.append("variant_search_incomplete")
            if not product.isSellable:
                limitations.append("product_not_metadata_sellable")
        # A product reached only by a loose match says so: "قصدك X؟" is an answer she can correct, where a
        # silent answer about a name she did not type reads as the wrong product.
        if len(chosen) == 1:
            _only = chosen[0][0]
            _indexed = index_product(_only)
            _said = [term for term in search_terms(query.text or "") if len(term) >= 3]
            # Only a message that carries product words of its own can be a loose match: a bare follow-up
            # ("يعني ممكن ولا لأ") is about the product in view, or a question, never a fuzzy name.
            # A message with no product words of its own ("ومعلش، هو ده ينفع للصيف؟") is the product in view,
            # never a fuzzy name: the confirmation needs at least two product words, one of them close to the
            # product's own name.
            _name_words = {strip_article(fold(word)) for word in (_only.name or "").split()}
            _named = any(max((token_score(fold(term), word) for word in _name_words), default=0.0) >= 0.9
                         for term in _said)
            _loose = len(_said) >= 2 and _named and score_terms(_said, _indexed) < STRONG_SCORE
            if _loose:
                statements.insert(0, _statement("loose_match", f'قصدك «{_only.name}»؟', chosen[0][1],
                    product_id=_only.id))
        followup = is_contextual_followup(query.text)
        if history is not None and followup:
            limitations.append("provisional_history")
        references = [CandidateReference(p.id, None, "retrieval", p.id in products) for p in result.candidates]
        if history is not None and followup:
            references.extend(CandidateReference(h.product_id, h.variant_id, "history",
                h.product_id in products and (h.variant_id is None or h.variant_id in variants and variants[h.variant_id][0].catalogItemId == h.product_id))
                for h in history.references if h.product_id is not None)
        if len(active_products) > 1:
            resolution = Resolution.PRODUCT_AMBIGUITY
            ambiguities.append("multiple_products")
        elif not active_products:
            resolution = Resolution.INACTIVE
        elif selection.unresolved:
            resolution = Resolution.CLARIFY
        elif len(matching) == 1:
            resolution = Resolution.SINGLE_VARIANT
        elif len(matching) > 1:
            resolution = Resolution.MULTIPLE_VARIANTS
            ambiguities.append("multiple_variants")
        elif inactive_match:
            resolution = Resolution.INACTIVE
        elif "variant_option_metadata" in missing:
            resolution = Resolution.MISSING_DETAIL
        elif not variant_facts:
            resolution = Resolution.MISSING_DETAIL
        elif all(not v.active for v in variant_facts):
            resolution = Resolution.INACTIVE
        else:
            resolution = Resolution.NO_MATCH_EXHAUSTED if all(coverage.get(p.id) == SearchCoverage.EXHAUSTED for p in active_products) else Resolution.NO_MATCH_PARTIAL
        clarify = bool(result.needs_clarification or followup or ambiguities or len(matching) != 1
                       or result.catalog_coverage == SearchCoverage.PARTIAL or missing or result.failure or invalid
                       or (not explicit_variants and any(coverage.get(p.id) != SearchCoverage.EXHAUSTED for p in active_products)))
        if not explicit_variants and any(p.options and not resolve_options(p, query.text, query.option_values, query.option_alternatives).values for p in active_products):
            clarify = True
        if clarify:
            keys = [key for product in active_products for key in product.options
                    if key not in dict(resolve_options(product, query.text, query.option_values, query.option_alternatives).values)
                    and not is_internal_option(key)]
            question = (_say(language, "Which product do you mean?", "تقصد أنهي منتج؟") if len(active_products) != 1 or followup or result.catalog_coverage == SearchCoverage.PARTIAL else
                        _say(language, "Please specify " + ", ".join(dict.fromkeys(keys)) + ".", "ممكن تحدد " + "، ".join(dict.fromkeys(keys)) + "؟") if keys else
                        _say(language, "Current variant details could not be fully verified.", "مش قادر أتحقق من كل تفاصيل الاختيار الحالي.") if missing or result.failure or invalid else
                        _say(language, "Which variant do you mean? Availability is unconfirmed.", "تقصد أنهي اختيار؟ التوافر غير مؤكد."))
            statements.append(_statement("clarification", question))
        statements.append(_statement("observation_limit", _say(language, "Recorded information only; stock may change. No reservation is made.",
                                      "دي بيانات مسجلة؛ المخزون ممكن يتغير، ومفيش حجز.")))
        selected_fact = next((v for v in variant_facts if len(matching) == 1 and v.variant_id == matching[0]), None)
        selected = matching[0] if (selected_fact and not clarify and active_products[0].isSellable
                                   and selected_fact.effective_price is not None and selected_fact.inventory == InventoryState.RECORDED_POSITIVE) else None
        return EvidencePlan(**base, resolution=resolution, products=tuple(product_facts), variants=tuple(variant_facts),
                            references=tuple(references), matching_variant_ids=tuple(matching), selected_variant_id=selected,
                            requires_clarification=clarify, missing_facts=tuple(dict.fromkeys(missing)),
                            ambiguities=tuple(dict.fromkeys(ambiguities)), limitations=tuple(dict.fromkeys(limitations)),
                            statements=tuple(statements))

    # ------------------------------------------------------------------ catalog-wide replies (no selector needed)

    @staticmethod
    def _fact(product, source):
        return ProductFact(product.id, product.businessId, product.name, product.basePrice, product.isActive,
                           product.isSellable, tuple((k, tuple(v)) for k, v in product.options.items()), source)

    def _listing(self, language, products, index, limit=_MAX_LISTED):
        facts, statements = [], []
        for product in products[:limit]:
            # A product read in this request but not carried in the index still has its own recorded name and
            # price: the line is built from those, never skipped because it was not in the fetched window.
            source = index[product.id][1] if product.id in index else _TEMPLATE
            facts.append(self._fact(product, source))
            statements.append(_statement("catalog_listing", _product_line(language, product), source, product_id=product.id))
        return facts, statements

    def _catalog_plan(self, query, result, intent, index, base, language, failure, history=None):
        sample = [p for p in result.catalog_sample if product_in_stock(p)]
        base = {**base, "intent": E03Intent.INQUIRY}

        def plain(kind, text, resolution=Resolution.SIMPLE_RESPONSE):
            return EvidencePlan(**base, resolution=resolution, statements=(_statement(kind, text),))

        # A word that names a shelf is answered by the shelf, before any product-name match: "عندكم شمع؟" is about
        # the candles, not about the gift set whose name starts with the same letters.
        # Only when she named no product at all: the retrieval's own focus is what says a product was matched,
        # and a matched product is answered as itself, never as its shelf.
        shelf = [] if result.catalog_focus else _shelf_named(query.text, result.catalog_sample)
        if shelf and query.intent_hint not in {"PRODUCT_COMPARISON"}:
            shelf_facts, shelf_lines = self._listing(language, shelf, index, limit=len(shelf))
            if shelf_lines:
                return EvidencePlan(**base, resolution=Resolution.CATALOG_LISTING, products=tuple(shelf_facts),
                                    statements=(*shelf_lines, _statement(
                                        "clarification",
                                        _say(language, "Which one would you like?", "تحب أنهي واحدة؟"))))

        if query.intent_hint == "PRODUCT_COMPARISON":
            if result.failure:
                return plain("information_unverified", _say(language, "I couldn't verify the products for that comparison.",
                                                               "مش قادر أتحقق من بيانات المنتجين للمقارنة."), Resolution.UNAVAILABLE)
            focus = tuple(dict.fromkeys(result.catalog_focus))
            if len(focus) != 2 or any(identifier not in index for identifier in focus):
                return plain("clarification", _say(language, "Which two products would you like to compare?",
                                                    "تحب تقارن بين أنهي منتجين؟"))
            compared = [index[identifier][0] for identifier in focus]
            facts, lines = self._listing(language, compared, index)
            for position, product in enumerate(compared):
                if all_variants_out_of_stock(product):
                    availability = _say(language, "Out of stock.", "خلص من المخزون.")
                elif product.isSellable and any(v.isActive and v.trackInventory and v.stockQuantity for v in product.variants):
                    availability = _say(language, "In stock.", "متاح في المخزون.")
                else:
                    availability = _say(language, "Availability needs checking.", "التوفر محتاج تأكيد.")
                lines[position] = replace(lines[position], text=f"{lines[position].text}. {availability}")
            return EvidencePlan(**base, resolution=Resolution.CATALOG_LISTING, products=tuple(facts),
                                requires_clarification=True,
                                statements=(*lines, _statement("clarification", _say(
                                    language,
                                    "Who is the gift for, or what will it be used for? I can help you choose.",
                                    "لمين الهدية أو الاستخدام إيه؟ أقدر أساعدك تختار."))))

        if not result.catalog_sample:
            if failure in {RetrievalStatus.UNAVAILABLE, RetrievalStatus.INVALID} or result.failure:
                if intent in {Intent.PRICE_INQUIRY, Intent.PRICE_FILTER, Intent.PRODUCT_INQUIRY}:
                    return EvidencePlan(**base, resolution=Resolution.UNAVAILABLE, limitations=("retrieval_failure",), statements=(
                        _statement("information_unverified", t(language, "PRICE_UNVERIFIED"), _TEMPLATE),))
                return EvidencePlan(**base, resolution=Resolution.UNAVAILABLE, limitations=("retrieval_failure",), statements=(
                    _statement("information_unverified", _say(language, "Current product information could not be verified.",
                                                              "مش قادر أتحقق من معلومات المنتجات الحالية."), _TEMPLATE),))
            return plain("hard_rule", t(language, "CATALOG_EMPTY"))
        if intent == Intent.PRICE_FILTER and parse_price_filter(query.text) is not None:
            return self._price_plan(query, result, sample, index, base, language)
        if intent == Intent.DISCOVERY:
            focus = [p for p in sample if p.id in set(result.catalog_focus)] or []
            if not focus:
                # She named a product: the answer is about that product, not a list of everything in the shop.
                _bound = _bound_by_name(query.text, sample)
                if _bound is not None:
                    focus = [_bound]
            shown = focus or sample
            facts, lines = self._listing(language, shown, index, limit=5)
            statements = []
            cats = categories(sample)
            if cats and not focus:
                statements.append(_statement("hard_rule", t(language, "CATEGORIES_LINE", items=_say(language, ", ", "، ").join(cats))))
            if lines:
                statements.append(_statement("hard_rule", t(language, "CATALOG_HEADER")))
                statements.extend(lines)
            # The offer to recommend is a conversational follow-up, not a second answer stuck on the first:
            # it is not made on top of a list she asked for by name, not made twice in a row, and not made when
            # she has already told us her budget - the ask's whole job is to get one.
            # A list never carries a question: the recommendation offer is a second reply stuck onto an answer
            # she already has. It is said only when there is nothing to list.
            if not lines:
                statements.append(_statement("clarification" if not focus else "hard_rule",
                                             t(language, "DISCOVERY_ASK")))
            return EvidencePlan(**base, resolution=Resolution.CATALOG_LISTING, products=tuple(facts), statements=tuple(statements))
        # "عندكم مقاسات تانية؟" on a catalogue that records no sizes: say so and offer what is recorded,
        # instead of listing every product as if the question had been "what do you have".
        # Only a question that names no product may be told the catalogue records no sizes: a named product
        # is answered about itself, so its own recorded sizes are never contradicted.
        from ..data.search import names_its_own_subject as _names_subject
        if (_SIZE_ASK.search(normalize(query.text)) and not _names_subject(query.text)
                and not _records_sizes(sample)):
            return plain("hard_rule", t(language, "SIZE_NOT_RECORDED"))
        # "اي المنتجات التانية": answer with the ones this conversation has not listed yet.
        listed = _listing_window(history, sample)
        if not listed and history is not None:
            # The broad answer names a couple of examples without being a listing reply: those are on her
            # screen, so the rest starts after them instead of repeating them.
            replies = [row for row in (tuple(getattr(history, "messages", ()) or ())
                                       + tuple(getattr(history, "uncertain_messages", ()) or ()))
                       if row.sender_type in {"AI", "OWNER"} and row.content]
            if replies:
                last = normalize(replies[0].content)
                listed = {product.name for product in sample
                          if product.name and normalize(product.name) in last}
        wants_rest = bool(listed) and _asks_for_the_rest(query.text)
        pool = [product for product in sample if product.name not in listed] if wants_rest else sample
        if wants_rest and not pool:
            return plain("hard_rule", t(language, "CATALOG_NO_MORE"))
        _bound_one = None
        if not wants_rest:
            # She named a product: list that product, never the shop. This is the same rule as the discovery
            # branch above and it is the branch a price question falls through to when the retrieval ranked the
            # whole catalogue.
            _bound = _bound_by_name(query.text, sample)
            if _bound is not None:
                pool = [_bound]
                _bound_one = _bound
        facts, lines = self._listing(language, pool, index)
        if not lines:
            return plain("hard_rule", t(language, "CATALOG_EMPTY"))
        # "المتاح عندنا دلوقتي:" heads a list of what the shop has. One product she named herself is not a list:
        # the header would read as if she had asked what is available.
        statements = ([] if _bound_one is not None else
                      [_statement("hard_rule", t(language, "CATALOG_REST_HEADER" if wants_rest else "CATALOG_HEADER"))])
        statements.extend(lines)
        if len(pool) > len(lines):
            statements.append(_statement("hard_rule", t(language, "CATALOG_MORE")))
        return EvidencePlan(**base, resolution=Resolution.CATALOG_LISTING, products=tuple(facts), statements=tuple(statements))

    def _price_plan(self, query, result, sample, index, base, language):
        flt = parse_price_filter(query.text)
        pool = sample
        if flt is not None and flt.terms:
            focus = set(result.catalog_focus)
            pool = [p for p in sample if p.id in focus]
        priced = [(price_range(p), p) for p in pool]
        priced = [(rng, p) for rng, p in priced if rng is not None]
        if flt is None or not priced:
            return EvidencePlan(**base, resolution=Resolution.SIMPLE_RESPONSE,
                                statements=(_statement("hard_rule", t(language, "PRICE_NONE")),))

        def single(key, ordered):
            idx = 0 if key == "PRICE_CHEAPEST" else 1
            ties = [p for rng, p in ordered if rng[idx] == ordered[0][0][idx]][:3]
            facts, lines = self._listing(language, ties, index)
            text = _say(language, " / ", " ، ").join(line.text for line in lines)
            first = lines[0]
            return EvidencePlan(**base, resolution=Resolution.CATALOG_LISTING, products=tuple(facts), statements=(
                _statement("catalog_listing", t(language, key, line=text), *first.sources, product_id=first.product_id),))

        if flt.mode == "cheapest":
            return single("PRICE_CHEAPEST", sorted(priced, key=lambda x: x[0][0]))
        if flt.mode == "most_expensive":
            return single("PRICE_PRICIEST", sorted(priced, key=lambda x: -x[0][1]))
        if flt.mode == "range" and flt.max_amount is not None:
            low, high = flt.amount, flt.max_amount
            hits = sorted([(r, p) for r, p in priced if r[0] >= low and r[1] <= high], key=lambda x: x[0][0])
            header = t(language, "PRICE_RANGE", low=_fmt(low), high=_fmt(high))
            if not hits:
                return EvidencePlan(**base, resolution=Resolution.SIMPLE_RESPONSE,
                                    statements=(_statement("hard_rule", t(language, "PRICE_NONE")),))
            facts, lines = self._listing(language, [p for _, p in hits], index)
            return EvidencePlan(**base, resolution=Resolution.CATALOG_LISTING, products=tuple(facts),
                                statements=(_statement("hard_rule", header), *lines))
        limit = flt.amount
        if flt.mode == "under":
            hits = sorted([(r, p) for r, p in priced if r[0] < limit], key=lambda x: x[0][0])
            header = t(language, "PRICE_UNDER", limit=_fmt(limit))
        else:
            hits = sorted([(r, p) for r, p in priced if r[1] > limit], key=lambda x: x[0][1])
            header = t(language, "PRICE_ABOVE", limit=_fmt(limit))
        if not hits:
            statements = [_statement("hard_rule", t(language, "PRICE_NONE"))]
            facts = []
            if flt.mode == "under":
                cheapest = sorted(priced, key=lambda x: x[0][0])[0][1]
                facts, lines = self._listing(language, [cheapest], index)
                if lines:
                    statements.append(_statement("catalog_listing", t(language, "PRICE_CHEAPEST", line=lines[0].text),
                                                 *lines[0].sources, product_id=lines[0].product_id))
            return EvidencePlan(**base, resolution=Resolution.CATALOG_LISTING, products=tuple(facts), statements=tuple(statements))
        facts, lines = self._listing(language, [p for _, p in hits], index)
        return EvidencePlan(**base, resolution=Resolution.CATALOG_LISTING, products=tuple(facts),
                            statements=(_statement("hard_rule", header), *lines))

    def _order_status_plan(self, query, base, language):
        references = re.findall(r"\d{2,}", normalize(query.text))
        reference = references[-1] if references else None
        if reference:
            text = _say(language,
                        f"I don't have order-status access right now, so I can't verify order {reference}. "
                        "Could you confirm the order number or send the correct one?",
                        f"معنديش وصول لحالة الطلبات دلوقتي، فمش قادر أتأكد من طلب رقم {reference}. "
                        "ممكن تتأكد من الرقم أو تبعتلي رقم الطلب الصحيح؟")
        else:
            text = _say(language, "Could you send me the order number so I can help with it?",
                        "ممكن تبعتلي رقم الطلب عشان أقدر أساعدك فيه؟")
        return EvidencePlan(**{**base, "requires_review": True}, resolution=Resolution.SIMPLE_RESPONSE,
                            missing_facts=("order_status_lookup_unavailable",),
                            statements=(_statement("hard_rule", text),))

    def _order_modify_plan(self, query, base, language):
        text = _say(language,
                    "Changing an order after it is placed needs the store owner to approve it. "
                    "Could you write the change you need in detail?",
                    "تعديل الطلب بعد تسجيله محتاج صاحب المحل يأكده بنفسه. "
                    "ممكن تكتبلي التعديل المطلوب بالتفصيل؟")
        return EvidencePlan(**{**base, "requires_review": True}, resolution=Resolution.SIMPLE_RESPONSE,
                            missing_facts=("post_order_change_requires_owner",),
                            statements=(_statement("hard_rule", text),))

    @staticmethod
    def _best_product(products, terms, *, available_only=True):
        best = None
        best_score = 0
        for product, source in products.values():
            if available_only and (not product.isActive or not product_in_stock(product)):
                continue
            category = str((product.attributes or {}).get("category") or "")
            haystack = normalize(" ".join(part for part in (product.name, category, product.description or "") if part))
            score = sum(1 for term in terms if term in haystack)
            if score > best_score:
                best, best_score = (product, source), score
        return best

    def _compound_products(self, products, text, limit=2):
        terms = [term for term in search_terms(text)
                 if term not in {"بكام", "بكم", "سعر", "price", "cost", "الاتنين", "both", "total", "اجمالي", "إجمالي"}]
        remaining = set(terms)
        chosen, seen = [], set()
        while len(chosen) < limit and remaining:
            best, best_score, best_matched = None, 0, set()
            for product, source in products.values():
                if product.id in seen or not product.isActive or not product_in_stock(product):
                    continue
                category = str((product.attributes or {}).get("category") or "")
                haystack = normalize(" ".join(part for part in (product.name, category, product.description or "") if part))
                matched = {term for term in remaining if term in haystack}
                if len(matched) > best_score:
                    best, best_score, best_matched = (product, source), len(matched), matched
            if best is None or not best_matched:
                break
            chosen.append(best)
            seen.add(best[0].id)
            remaining -= best_matched
        return chosen

    def _utility_plan(self, query, result, base, language):
        hint = query.intent_hint
        ar = language == "ar"

        def message(kind, text, *, review=False, resolution=Resolution.SIMPLE_RESPONSE,
                    clarification=False, missing=(), facts=(), statements=()):
            return EvidencePlan(**{**base, "requires_review": review}, resolution=resolution,
                                products=tuple(facts), requires_clarification=clarification,
                                missing_facts=tuple(missing), statements=tuple(statements) or
                                (_statement(kind, text),))

        if hint == "IMAGE_REQUEST":
            return message("hard_rule", _say(
                language,
                "I can't send product photos from here. If you need a photo, I can pass your request to the store owner.",
                "مش قادر أبعت صور من هنا. لو محتاج صورة المنتج، ممكن أحول طلبك لصاحب المحل يبعتهالك."),
                review=True, missing=("image_delivery_unavailable",))
        if hint == "SIMPLIFY":
            return message("clarification", _say(
                language,
                "No problem, let me simplify it. What would you like me to explain: the products, prices, delivery, or how to order?",
                "تمام، هحاول أبسطها. تحب أوضحلك إيه بالظبط: المنتجات، الأسعار، التوصيل، ولا طريقة الطلب؟"))
        if hint == "INCOMPLETE_CONTACT":
            return message("clarification", _say(
                language,
                "The mobile number you sent looks incomplete. Could you send the full number so we can contact you?",
                "رقم الموبايل اللي كتبته ناقص. ممكن تبعتلي الرقم كامل عشان نقدر نتواصل معاك؟"))
        if hint == "CALLBACK_REQUEST":
            return message("hard_rule", _say(
                language,
                "Sure, I can record a callback request. Could you send me your full mobile number?",
                "تمام، أقدر أسجل طلب تواصل. ممكن تبعتلي رقم الموبايل الكامل؟"), review=True,
                missing=("contact_number",))
        if hint == "BROAD_PURCHASE":
            return message("clarification", _say(
                language,
                "Sure! To prepare your order, tell me exactly which products you want and how many of each.",
                "تمام! عشان أجهز طلبك، قولي تحب تطلب أنهي منتجات بالظبط وكام قطعة من كل واحد."),
                clarification=True, resolution=Resolution.CLARIFY)
        try:
            products, variants, businesses, invalid = _index(result)
        except PermissionError:
            return None
        available = [(product, source) for product, source in products.values()
                     if product.isActive and product_in_stock(product)]
        if not available:
            available = [(product, None) for product in result.catalog_sample
                         if product.isActive and product_in_stock(product) and product.id in products]
            available = [(product, products[product.id][1]) for product, _ in available]

        if hint == "DESCRIBE":
            # "اوصفلي علاقة نبات": answer from the catalogue's own description, one short line.
            terms = [term for term in search_terms(query.text)
                     if term not in {"اوصف", "أوصف", "اوصفلي", "وصفلي", "وصفي", "اوصفي", "وصف", "مواصفات",
                                     "تفاصيل", "describe", "details", "specs", "لي", "عن", "قولي"}]
            def describe_score(item):
                product, _ = item
                haystack = normalize(product.name + " " + (product.description or ""))
                return sum(1 for term in terms if term in haystack)
            pool = available or list(products.values())
            if not pool or not terms:
                return None
            product, source = max(pool, key=describe_score)
            if describe_score((product, source)) == 0:
                return None
            description = " ".join((product.description or "").split()).rstrip(".،؛! ")
            if len(description) > 140:
                cut = description[:140]
                space = cut.rfind(" ")
                description = (cut[:space] if space > 0 else cut).rstrip("،,. ") + "…"
            text = (f"{product.name}. {description}" if description else
                    f"{product.name}. " + ("الوصف المسجل مش متاح." if ar else "No recorded description is available."))
            facts = [self._fact(product, source)]
            statements = [_statement("catalog_listing", text, source, product_id=product.id)]
            return EvidencePlan(**base, resolution=Resolution.CATALOG_LISTING, products=tuple(facts),
                                statements=tuple(statements))

        if hint == "SET_CONTENTS":
            terms = [term for term in search_terms(query.text)
                     if term not in {"جوه", "داخل", "في", "اللي", "ايه", "اي", "ايش", "طقم", "set", "contents", "of",
                                     "محتويات", "بوكس", "box"}]
            def score(item):
                product, _ = item
                haystack = normalize(product.name + " " + (product.description or ""))
                return sum(1 for term in terms if term in haystack)
            sets = [(product, source) for product, source in products.values()
                    if "طقم" in normalize(product.name) or "set" in normalize(product.name)]
            pool = sets or available or list(products.values())
            if not pool:
                return None
            product, source = max(pool, key=score)
            description = (product.description or "").strip()
            text = (f"{product.name}. {description}" if description else
                    f"{product.name}. " + ("الوصف المسجل مش متاح." if ar else "No recorded description is available."))
            facts = [self._fact(product, source)]
            statements = [_statement("catalog_listing", text, source, product_id=product.id)]
            return EvidencePlan(**base, resolution=Resolution.CATALOG_LISTING, products=tuple(facts),
                                statements=tuple(statements))

        if hint == "COMPOUND_PRODUCTS":
            # Only when the customer actually asked about more than one thing: a single-product
            # price question must never grow a second product and an invented combined total.
            if not _COMPOUND_CUE.search(normalize(query.text)):
                return None
            chosen = self._compound_products(products, query.text, limit=2)
            if len(chosen) < 2:
                return None
            facts, statements, lows, highs = [], [], [], []
            for product, source in chosen:
                facts.append(self._fact(product, source))
                statements.append(_statement("catalog_listing", _product_line(language, product), source,
                                             product_id=product.id))
                rng = price_range(product)
                if rng is not None:
                    lows.append(rng[0])
                    highs.append(rng[1])
            if len(lows) == len(chosen):
                low, high = sum(lows), sum(highs)
                total = (_say(language, f"Total: {_fmt(low)} EGP.", f"الإجمالي: {_fmt(low)} جنيه.")
                         if low == high else
                         _say(language, f"Estimated total: {_fmt(low)}-{_fmt(high)} EGP.",
                              f"الإجمالي التقريبي: من {_fmt(low)} لـ{_fmt(high)} جنيه."))
                statements.append(_statement("hard_rule", total))
            return EvidencePlan(**base, resolution=Resolution.CATALOG_LISTING, products=tuple(facts),
                                statements=tuple(statements))

        if hint == "PRICE_AND_DELIVERY":
            from ..data.business_info import business_answer, missing_business_answer
            terms = [term for term in search_terms(query.text)
                     if term not in {"توصيل", "شحن", "delivery", "shipping", "بكام", "بكم", "سعر", "price", "cost"}]
            found = self._best_product(products, terms) or self._best_product(products, terms, available_only=False)
            if found is None:
                return None
            product, source = found
            facts = [self._fact(product, source)]
            statements = [_statement("catalog_listing", _product_line(language, product), source,
                                     product_id=product.id)]
            review = False
            if businesses:
                business, business_source = businesses[-1]
                text, missing = business_answer(business, query.text, language)
                if missing:
                    text = _say(language,
                                "Delivery information isn't recorded for this store, so the owner needs to confirm it.",
                                "معلومات التوصيل مش متسجلة عندي، فمحتاج صاحب المحل يأكدها.")
                    review = True
            else:
                text, business_source = missing_business_answer(language), _TEMPLATE
                review = True
            statements.append(_statement("business_identity", text, business_source))
            return EvidencePlan(**{**base, "requires_review": review}, resolution=Resolution.SIMPLE_RESPONSE,
                                products=tuple(facts), statements=tuple(statements))

        if hint == "BEST_SELLER":
            lines = [statement for statement in self._listing(language, [p for p, _ in available], products, limit=3)[1]]
            intro = _say(language,
                         "I don't have recorded sales data, so I can't honestly name a best-seller. Here's what's available:",
                         "معنديش بيانات مبيعات مسجلة عندي، فمش هقدر أقولك الأكثر مبيعًا بصدق. بس من المتاح عندنا:")
            facts = self._listing(language, [p for p, _ in available], products, limit=3)[0]
            return EvidencePlan(**base, resolution=Resolution.CATALOG_LISTING, products=tuple(facts),
                                statements=(_statement("hard_rule", intro), *lines))

        if hint == "GUIDED_CHOICE":
            picks, categories = [], set()
            for product, source in available:
                category = (product.attributes or {}).get("category")
                if not picks or category not in categories:
                    picks.append((product, source))
                    categories.add(category)
                if len(picks) == 2:
                    break
            if len(picks) < 2:
                for item in available:
                    if item not in picks:
                        picks.append(item)
                    if len(picks) == 2:
                        break
            facts, lines = self._listing(language, [p for p, _ in picks], products, limit=2)
            question = _say(language,
                            "Sure, I can help you choose. What will you use it for, and roughly what budget?",
                            "أكيد أساعدك تختار. تحب تقولي استخدامها إيه وميزانيتك تقريبًا كام؟")
            header = _say(language, "Here's what's available:", "من المتاح عندنا:")
            return EvidencePlan(**base, resolution=Resolution.CATALOG_LISTING, products=tuple(facts),
                                requires_clarification=True,
                                statements=(_statement("hard_rule", header), *lines,
                                            _statement("clarification", question)))
        return None

    def _out_of_stock_plan(self, base, result, index, chosen, language, limitations, purchase=False):
        product, source = chosen
        base = {**base, "intent": E03Intent.PURCHASE_INTENT if purchase else E03Intent.INQUIRY}
        category = _product_category(product)
        # What she can look at instead comes from the same shelf: a customer asking for candles is not offered
        # bracelets. Only when the whole shelf is out does the shop's other stock stand in.
        available = [p for p in result.catalog_sample if p.id != product.id and product_in_stock(p)]
        said = str(result.inquiry.text if result.inquiry is not None else "")
        shelves = {category} if category else set()
        if not shelves:
            # The named product carries no recorded category: the shelf is still the one her own words name,
            # matched against the categories the rest of the catalogue does record.
            shelves = {_product_category(p) for p in result.catalog_sample
                       if _product_category(p) and _category_named(said, _product_category(p))}
            shelves.discard("")
        same_shelf = [p for p in available if _product_category(p) in shelves]
        # The alternatives stop at her own shelf: a candle answer is never padded with jewelry or a bed sheet.
        alternatives = same_shelf or available
        facts = [self._fact(product, source)]
        statements = [_statement("out_of_stock", t(language, "OUT_OF_STOCK_PRODUCT", name=product.name), source, product_id=product.id)]
        alt_facts, lines = self._listing(language, alternatives, index, limit=4)
        if lines and _shelf_named(said, result.catalog_sample):
            # She named the shelf, not this one product ("عندكم شمع؟"): what is on the shelf, with prices, is
            # the answer - the same as the plural form gets - and the sold-out line has nothing to add.
            _shelf = _shelf_named(said, result.catalog_sample)
            shelf_facts, shelf_lines = self._listing(language, _shelf, index, limit=len(_shelf))
            if shelf_lines:
                return EvidencePlan(**base, resolution=Resolution.CATALOG_LISTING, products=tuple(shelf_facts),
                                    limitations=limitations,
                                    statements=(*shelf_lines, _statement(
                                        "clarification",
                                        _say(language, "Which one would you like?", "تحب أنهي واحدة؟"))))
        if lines:
            facts += alt_facts
            statements += [_statement("hard_rule", t(language, "IN_STOCK_ALTERNATIVES")), *lines]
        return EvidencePlan(**base, resolution=Resolution.OUT_OF_STOCK, products=tuple(facts), limitations=limitations,
                            statements=tuple(statements))

    def _catalogue_question_plan(self, query, result, products, base, language):
        """Answer a free-form catalogue question from the catalogue itself.

        The subject is whatever the message's words match in the catalogue; the facet is price, options,
        availability or description. Every match is answered with the facet she asked about, and when there is
        more than one she is asked which - naming candidates without their facts withholds what she asked for.
        A word she asked about that the catalogue does not record is said plainly instead of being answered
        with something else.
        """
        if not _subject_terms(query.text):
            return None
        # "قطعتين من اللافندر" is a quantity, not a question about an attribute nobody recorded.
        if extract_entities(query.text).quantity is not None and not re.search(r"[?؟]|\b(?:كام|بكام|ايه|إيه|اي|how|much|what)\b",
                                                                              normalize(query.text)):
            return None
        sample = [product for product in result.catalog_sample if product_in_stock(product)]
        if not sample:
            return None
        terms = _subject_terms(query.text)
        matches = _best_subject_matches(terms, sample)[:4]
        if not matches or not all(product.id in products for product in matches):
            return None
        # The words she used must be words this product's own name answers for. "شيك صيفي" against a catalogue
        # whose bag is "شبك صيفي" is another product: ask, never quote it as if it were hers.
        from ..data.fuzzy import uncovered_nouns as _uncovered
        if _uncovered(list(terms), list(sample)):
            return None
        facets = _facets(query.text)
        comparison = bool(query.intent_hint == "PRODUCT_COMPARISON" or _COMPARISON_CUES.search(normalize(query.text)))
        statements = []
        unknown = [term for term in terms if not _recorded_anywhere(term, matches)]
        if unknown:
            topic_ar, topic_en = _attribute_topic(unknown)
            statements.append(_statement(
                "information_unverified",
                _say(language, "I have no recorded information about " + topic_en + ".",
                     "مفيش عندنا معلومات مسجلة عن " + topic_ar + ".")))
        facts = []
        for product in matches:
            source = products[product.id][1]
            facts.append(self._fact(product, source))
            statements.append(_statement("catalog_listing", _facet_line(language, product, facets), source,
                                         product_id=product.id))
        if len(matches) > 1 or comparison:
            statements.append(_statement("clarification", _say(language, "Which one do you mean?",
                                                               "تحب أنهي واحدة؟")))
            return EvidencePlan(**base, resolution=Resolution.CATALOG_LISTING, products=tuple(facts),
                                requires_clarification=True, ambiguities=("multiple_products",),
                                statements=tuple(statements))
        return EvidencePlan(**base, resolution=Resolution.CATALOG_LISTING, products=tuple(facts),
                            statements=tuple(statements))

    def _category_peers(self, said, result, in_stock):
        """The products on the shelf she named, when that shelf has something available."""
        categories = set()
        for product in result.catalog_sample:
            category = _product_category(product)
            if category and _category_named(said, category):
                categories.add(category)
        if not categories:
            # She may have named one product of the shelf by its name: the shelf is still hers.
            for product in result.catalog_sample:
                if product_in_stock(product):
                    continue
                category = _product_category(product)
                if category and _names_a_product(said, [product]):
                    categories.add(category)
        if not categories:
            return []
        return [product for product in in_stock if _product_category(product) in categories]

    def _no_match_plan(self, base, result, index, language, resolution, limitations, history=None, message=None):
        def plain(kind, text, resolution=Resolution.SIMPLE_RESPONSE):
            return EvidencePlan(**base, resolution=resolution, statements=(_statement(kind, text),))

        asked = normalize(result.inquiry.text) if result.inquiry is not None else ""
        # What her own words point at, in the products' names AND their option values. One product: answer about
        # it instead of asking which product - "وصلني الاستانلس مقاس 16 وهو ضيق" is one bracelet in her shop.
        # Several: ask which one, naming them - "شمعة الفانيليا" is three candles, and pricing one of them is a
        # guess about her order. A question is a turn; a wrong product is a complaint.
        _in_stock = [product for product in result.catalog_sample if product_in_stock(product)]
        _carried = _carried_by(asked, _in_stock)
        if len(_carried) == 1:
            _facts, _lines = self._listing(language, _carried, index)
            if _lines:
                return EvidencePlan(**base, resolution=Resolution.CATALOG_LISTING, products=tuple(_facts),
                                    limitations=limitations, statements=tuple(_lines))
        if len(_carried) > 1:
            _names = _say(language, ", ", "، ").join(str(getattr(product, "name", "")) for product in _carried[:4])
            return EvidencePlan(**base, resolution=Resolution.CLARIFY, requires_clarification=True,
                                missing_facts=("product_detail",), limitations=limitations,
                                statements=(_statement("clarification", _say(
                                    language, f"Which one do you mean - {_names}?",
                                    f"تقصد أنهي واحد: {_names}؟")),))
        if re.search(r"(?:^|\s)(?:مقاس|مقاسات|الوان|لون|مخزون|size|sizes|colors|colours|options|stock)(?:$|\s)", asked):
            # "عندكم مقاسات تانية؟" is about a product's options, not a catalogue tour.
            return EvidencePlan(**base, resolution=resolution, requires_clarification=True,
                                missing_facts=("product_detail",), limitations=limitations,
                                statements=(_statement("clarification", _say(
                                    language,
                                    "Which product do you mean? Tell me its name and I will check its sizes, colours and stock.",
                                    "تقصد أنهي منتج؟ قولي اسمه وأنا أشوف المقاسات والألوان والمتاح منه.")),))
        sample = [p for p in result.catalog_sample if product_in_stock(p)]
        message = str(message or (result.inquiry.text if result.inquiry is not None else "")
                      or base.get("customer_message") or "")
        # One broad-catalogue answer: the list, with prices. Every phrasing that asks what the store sells -
        # typed or tapped from the starter button - gets the same reply.
        if _attribute_question_without_product(message) and not _names_a_product(message, sample) \
                and not _names_a_category(message, sample):
            # The customer named nothing to look for: ask which product, never claim it is missing.
            return EvidencePlan(**base, resolution=Resolution.CLARIFY, requires_clarification=True,
                                missing_facts=("product_detail",), limitations=limitations,
                                statements=(_statement("clarification", t(language, "WHICH_PRODUCT_ASK")),))
        # A product is on screen: answer about it. Telling a customer who is looking at a product that her
        # sentence is unclear is worse than any dump, and it was the same three accessories every time.
        on_screen = [ref.product_id for ref in (getattr(history, "references", ()) or ())
                     if ref.product_id in index]
        if on_screen:
            product = index[on_screen[0]][0]
            facts, lines = self._listing(language, [product], index, limit=1)
            if lines:
                return EvidencePlan(**base, resolution=Resolution.CATALOG_LISTING, products=tuple(facts),
                                    statements=(*lines, _statement(
                                        "clarification",
                                        _say(language, "What would you like to know about it?",
                                             "تحب تعرف عنها إيه بالظبط؟"))))
        # A statement is answered as a statement: "أنا كويسة الحمد لله" is not a question to ask back. The
        # customer's own words are read from the conversation, because the inquiry text has already been
        # rewritten into catalogue terms by this point.
        said = next((row.content for row in reversed(tuple(getattr(history, "messages", ()) or ()))
                     if row.sender_type == "CUSTOMER" and row.content), "") or message
        # An insult is answered calmly and offered a fix, never with the catalogue line.
        if _insulted(said) and not _wants_to_buy(said):
            # A rude message is answered calmly and handed to the owner - the same owner-review flag the complaint
            # path sets, so it lands in the owner's inbox. A message that also asks for something keeps its
            # request answered, with the frustration acknowledged in front of it.
            return EvidencePlan(**{**base, "requires_review": True}, resolution=Resolution.SIMPLE_RESPONSE,
                                statements=(_statement("owner_review", _calm_reply(language)),))
        if (not _is_a_question(said) and not _wants_to_buy(said)
                and not _names_a_product(said, sample) and not _names_a_category(said, sample)
                and 3 <= len(said.split()) <= 8 and not search_terms(said)):
            return plain("hard_rule", _say(language, "Got it. Anything you would like me to look up for you?",
                                           "تمام، خدت بالي. تحب أساعدك في حاجة معينة؟"))
        # An acknowledgement or a discourse marker is conversation, not a product she named: "خلاص" or "لسه"
        # is never answered with the catalogue line, because nothing was asked about the catalogue.
        from ..data.business_info import conversational_only
        if conversational_only(said):
            return plain("hard_rule", t(language, "UNKNOWN"))
        in_stock = [product for product in sample if product_in_stock(product)]
        if not in_stock:
            return plain("hard_rule", t(language, "NO_MATCH_PLAIN"))
        # She named a shelf, not a product: what is on that shelf and what it costs is the answer, and the
        # first one listed is what a later "ده / دي" refers to.
        peers = self._category_peers(said, result, in_stock)
        if peers:
            facts, lines = self._listing(language, peers, index, limit=len(peers))
            if lines:
                return EvidencePlan(**base, resolution=Resolution.CATALOG_LISTING, products=tuple(facts),
                                    statements=(*lines, _statement(
                                        "clarification",
                                        _say(language, "Which one would you like?", "تحب أنهي واحدة؟"))))
        # She named something we do not have: say that, and name what she can actually look at.
        if _names_a_product(said, sample) or _wants_to_buy(said) or _names_a_category(said, sample):
            ordered = sorted(in_stock, key=lambda p: (price_range(p) or (float("inf"),))[0])
            # Only when she named something we do not have: what she can look at instead.
            choices = _say(language, ", ", "، ").join(str(product.name) for product in ordered[:3])
            # Tagged so the live path can tell this answer from every other clarification: her own words are only
            # in the turn body, and the form of her question ("هل عندكم…" against "عايزة…") decides whether this
            # is a plain no or an offer of what the shop has.
            return EvidencePlan(**base, resolution=Resolution.CLARIFY, products=(), requires_clarification=True,
                                missing_facts=("product_detail",), limitations=(*limitations, "no_match_suggest"),
                                statements=(_statement("clarification",
                                                       t(language, "NO_MATCH_SUGGEST_NAMED", choices=choices)),))

        # Nothing named and nothing on screen: one question, no list of the same three names.
        return EvidencePlan(**base, resolution=Resolution.CLARIFY, products=(), requires_clarification=True,
                            missing_facts=("product_detail",), limitations=limitations,
                            statements=(_statement("clarification", _say(
                                language,
                                "I couldn't match that to anything in the shop. Which product do you mean?",
                                "مش لاقي حاجة في المتجر تطابق كلامك. تقصد أنهي منتج؟")),))
