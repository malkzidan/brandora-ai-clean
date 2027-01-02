"""On-demand authorized history and request-local selector reconstruction.

Uses ChatSession, never an independent conversation engine or global registry.
Only customer messages reconstruct selectors, using fresh scoped product reads.
"""
from copy import deepcopy
import os
import hmac
import logging
import re
from dataclasses import replace
from decimal import Decimal
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictStr, model_validator, field_validator

from .chat.application import ChatSession
from .chat.understanding import ConversationInterpreter,needs_conversation_history,rules_meaning,Selection
from .chat.understanding import (declines_selection, has_letters, pick_shown_product, ordinal_index, _contact_detail,
                                 _bare_price_question, _option_question)
from .chat.natural import NaturalResponder
from .data.search import (is_price_comparison, mentioned_colors, named_comparison, names_its_own_subject,
                          product_anchors, search_terms)
from .data.routing import route_current_inquiry
from .schemas import Intent
from .layer1 import closing_kind, is_symbols_only, layer1_intent
from .nlu import (with_lam, _GREETING_ONLY, asks_what_the_store_sells, is_pure_confirmation, extract_entities,
                  is_asking_for_the_rest,
                  explicit_quantity, normalize)
from .clients.backend_client import PRODUCT_TOOLS,CONVERSATION_TOOLS
from .data.history import HistoryService,HistoryCoverage,HistoryLimits
from .schemas.backend import (AuthorizedHistoryPage, Identifier, ExpectedScope, RetrievalOutcome, RetrievalStatus,
                              SelectionRef, SelectionRef)
from .pipeline.order_manager import OrderManager
from .schemas.order_draft import (
    OrderDraft, OrderDraftItem, OrderStage, CheckoutConfirmation, ConfirmedOrder,
    missing_checkout_fields,
    is_backend_checkout_confirmation,
)


logger = logging.getLogger("brandora.conversation")

# One HTTP request may legitimately read history pages, the catalog page and a handful of products while it
# rebuilds selector context; every read is cached per request, so this bounds distinct Backend reads only.
REQUEST_CALL_LIMIT = 24
# Real chats pass 60 rows quickly; a PARTIAL history disables selector context, so allow a longer window.
CONVERSATION_HISTORY_LIMITS = HistoryLimits(max_pages=5, max_messages=100, max_characters=24000,
                                            max_elapsed_seconds=8.0)
_BROWSE_SKIP = frozenset({Intent.GREETING, Intent.THANKYOU, Intent.SMALL_TALK, Intent.HUMAN_HANDOFF,
                          Intent.OUT_OF_SCOPE, Intent.HELP})
# A price / availability question is a question, never an answer to "which colour?".
_ANSWER_IS_A_QUESTION = re.compile(r"(?:بكام|بكم|سعر|السعر|متاح|متوفر|مخزون|price|how much|available|cost)", re.I)


def _pending_purchase_text(texts):
    """The last purchase request the customer made that never became a draft, if nothing ended it since."""
    from .chat.suggestions import draft_action
    for text in reversed(list(texts)):
        action = draft_action(text)
        if action in {"set", "add"}:
            return text
        if action in {"abandon", "clear", "confirm", "remove"}:
            return None
    return None


class HistoryEntry(BaseModel):
    model_config = ConfigDict(extra="forbid",frozen=True)
    id: Identifier
    senderType: Literal["CUSTOMER","AI","OWNER"]
    content: StrictStr = Field(min_length=1,max_length=2000,repr=False)

    @field_validator("content")
    @classmethod
    def nonblank(cls,value):
        if not value.strip():
            raise ValueError("History content must not be blank")
        return value


class ConversationFields(BaseModel):
    customerId: Identifier
    conversationId: Identifier
    history: list[HistoryEntry] = Field(default_factory=list,max_length=16,repr=False)
    historyStatus: Literal["complete","partial","unavailable"] = "unavailable"

    @model_validator(mode="after")
    def bounded_history(self):
        if sum(len(row.content) for row in self.history) > 12000:
            raise ValueError("History character budget exceeded")
        if self.historyStatus == "unavailable" and self.history:
            raise ValueError("Unavailable history must be empty")
        seen={}
        for row in self.history:
            value=(row.senderType,row.content)
            if row.id in seen and seen[row.id] != value:
                raise ValueError("Conflicting history message identity")
            seen[row.id]=value
            if row.id == self.messageId and value != ("CUSTOMER",self.message):
                raise ValueError("Current history message conflicts with request")
        return self


class ConversationIdentityFields(BaseModel):
    customerId: Identifier
    conversationId: Identifier
    # The product (and variant, and the products last listed) the bot last put in front of this
    # customer, read by the Backend from its own state. Conversation state, never a fact.
    lastSelection: SelectionRef | None = None
    # The product/variant the bot last put in front of this customer: conversation state the
    # Backend reads deterministically, so a selection never depends on replaying history in order.
    lastSelection: SelectionRef | None = None


class RequestProductData:
    """One HTTP request's budget/cache, shared by bounded selector replay/current turn.

    Cache entries are current Backend observations fetched within this request,
    never facts supplied by historical prose. No credentials in diagnostic repr.
    """
    def __init__(self,data,scope,token,*,allowed_tools=PRODUCT_TOOLS):
        self._data,self._scope,self._token=data,scope,token
        self._cache={}
        self.calls=0
        self.purchase_draft=None
        self.has_purchase_draft=False
        self.order_draft=None
        self.has_order_draft=False
        # The revision the Backend holds, even when the draft has no lines to hydrate. canonical() compares
        # against this, so it is what the next draft's revision has to follow.
        self.stored_revision=None
        # The details a stored draft carries even when it has no lines: the name, phone and address she gave
        # before the count. Not an open order, so it never stands in for the draft - it only seeds the next one.
        self.stored_details=None
        self._allowed_tools=allowed_tools

    def _stored_details(self, stored):
        """The customer details a stored draft holds, as a line-less draft, or None when it holds none."""
        from .schemas.order_draft import OrderDraft, OrderStage
        if stored is None:
            return None
        details = {key: getattr(stored, key, None)
                   for key in ('customerName', 'customerPhone', 'shippingAddress', 'notes')}
        if not any(details.values()):
            return None
        return OrderDraft(items=(), stage=OrderStage.COLLECTING,
                          revision=int(getattr(stored, 'revision', 1) or 1), **details)

    async def _hydrate_order_draft(self, stored):
        """The Backend stores a draft's lines as ids and quantity only.

        The reply needs the product name and the current price, so they are read fresh from the catalog here.
        Nothing is taken from stored prose, and a line that cannot be re-read is not reported as a draft.
        """
        from decimal import Decimal
        from .schemas.order_draft import OrderDraft, OrderDraftItem, OrderStage
        if stored is None:
            return None
        # A draft with no lines is not a draft: treating it as one sends the next answer down the
        # checkout path, where a quantity turn about the product in view has nothing to attach to.
        if not getattr(stored, 'items', ()):
            return None
        try:
            stage = OrderStage(str(stored.stage).upper())
        except ValueError:
            return None
        items = []
        for row in stored.items:
            if row.productName and row.variantLabel is not None and row.unitPrice is not None:
                # The Backend already named and priced this line; use its values exactly as sent.
                items.append(OrderDraftItem(productId=row.productId, variantId=row.variantId,
                                            productName=row.productName, variantLabel=row.variantLabel,
                                            unitPrice=row.unitPrice, quantity=row.quantity))
                continue
            # A line the Backend stored as ids only: read the name and the current price from the catalog.
            if self.calls + 2 > REQUEST_CALL_LIMIT:
                return None
            self.calls += 2
            product = await self._data.get_product_details(row.productId, scope=self._scope, context_token=self._token)
            variant = await self._data.get_variant_details(row.productId, row.variantId, scope=self._scope,
                                                           context_token=self._token)
            if product.envelope is None or variant.envelope is None:
                return None
            parent, selected = product.envelope.data, variant.envelope.data
            if selected.effectivePrice is None:
                return None
            items.append(OrderDraftItem(productId=parent.id, variantId=selected.id, productName=parent.name,
                                        variantLabel=_variant_label(selected.optionValues),
                                        unitPrice=Decimal(str(selected.effectivePrice)), quantity=row.quantity))
        return OrderDraft(stage=stage, items=tuple(items), customerName=stored.customerName,
                          customerPhone=stored.customerPhone, shippingAddress=stored.shippingAddress,
                          notes=stored.notes, revision=stored.revision,
                          confirmationSnapshot=stored.confirmationSnapshot)

    def __getattr__(self,name):
        if name not in self._allowed_tools:
            async def denied(*args,**kwargs):
                return RetrievalOutcome(status=RetrievalStatus.INVALID,error="unsupported_tool")
            return denied
        async def read(*args,scope,context_token,**trusted_arguments):
            if scope != self._scope or not hmac.compare_digest(context_token,self._token):
                return RetrievalOutcome(status=RetrievalStatus.SCOPE_MISMATCH,error="scope_mismatch")
            if name in {'confirm_customer_order', 'cancel_customer_order'}:
                # Writes are not cached or replayed automatically. Backend uniqueness
                # owns idempotency, including an uncertain transport outcome.
                if self.calls >= REQUEST_CALL_LIMIT:
                    return RetrievalOutcome(status=RetrievalStatus.UNAVAILABLE,error="request_call_limit")
                self.calls += 1
                return await getattr(self._data, name)(*args, scope=scope, context_token=context_token)
            key=(name,args,tuple(sorted(trusted_arguments.items())))
            if key in self._cache:
                return deepcopy(self._cache[key])
            if self.calls >= REQUEST_CALL_LIMIT:
                return RetrievalOutcome(status=RetrievalStatus.UNAVAILABLE,error="request_call_limit")
            self.calls+=1
            value=await getattr(self._data,name)(*args,scope=scope,context_token=context_token,**trusted_arguments)
            if value.envelope is not None:
                if name == 'get_conversation_history' and isinstance(value.envelope.data, AuthorizedHistoryPage):
                    # Only the authorized page attests a draft. The reply pipeline's own history page carries
                    # messages only, and must never wipe the draft this request already read.
                    page = value.envelope.data
                    fields = getattr(page, 'model_fields_set', set())
                    self.has_purchase_draft = 'purchaseDraft' in fields
                    self.purchase_draft = getattr(page, 'purchaseDraft', None)
                    self.has_order_draft = 'orderDraft' in fields
                    _stored = getattr(page, 'orderDraft', None)
                    self.stored_revision = getattr(_stored, 'revision', None) if _stored is not None else None
                    self.stored_details = self._stored_details(_stored)
                    self.order_draft = await self._hydrate_order_draft(_stored)
                self._cache[key]=deepcopy(value)
            return value
        return read


# Every caught stage failure is counted as well as logged. A stage that raises on every turn and a stage that
# correctly finds nothing produce the same reply, so the log was the only witness and nobody reads a log that
# long: a shadowed name made the whole total path dead and 78 readout tests plus 399 corpus turns still passed.
STAGE_FAILURES = []


def _log_failure(stage, error):
    """Diagnostics without customer text: exception type and the innermost source line only."""
    tb = error.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    where = f"{tb.tb_frame.f_code.co_filename.rsplit('/',1)[-1]}:{tb.tb_lineno}" if tb else "?"
    STAGE_FAILURES.append((stage, type(error).__name__, where))
    logger.error("conversation stage=%s failed type=%s at=%s", stage, type(error).__name__, where)


def check_authorization(execution):
    if execution.retrieval.failure in {RetrievalStatus.AUTHORIZATION_FAILED,RetrievalStatus.SCOPE_MISMATCH}:
        raise HTTPException(403,"Backend authorization rejected")


# "أنا عايز أطلب" / "انا في شبين" must not become a customer name.
_NOT_NAME_WORDS = frozenset(normalize(w) for w in (
    "عايز عايزه عايزة عاوز عاوزه عاوزة محتاج محتاجه محتاجة هاخد اخد اطلب طلب اوردر في من ف عند مش لسه بس تمام موافق "
    "اكد اشتري اشتريت عاملة عامل ساكن ساكنة بسأل اسأل هل ممكن لو كنت want need order buy from at in live").split())


# "أنا كويسة الحمد لله" is about how she is: these words can never be a name, whatever the marker.
_NOT_A_NAME_AT_ALL = frozenset(normalize(w) for w in (
    "كويس كويسه كويسة بخير الحمد لله تمام مبسوط مبسوطه مبسوطة زعلان زعلانه مشغول مشغوله "
    "هستنى هستني هستناه استنى بستنى مستني مستنيه مستنية هستنا هطلب هروح هبعت هرجع هشوف هكلم هسأل "
    "بسال بسأل بسألك هسال هستفسر هفكر هجرب هقرر هختار هقارن هدور هبص هشوفها "
    "fine good well ok okay great happy busy tired waiting wait "
    # A present-tense verb and the loanwords customers use about the goods, never about themselves: "تكون هاند
    # ميد" was stored as the customer's name - "تكون" - and she was greeted by it before being asked for the
    # bedsheet's size, a detail she never gave.
    "تكون يكون اكون نكون هاند ميد handmade "
    # A request for something, not a name. After an order "أي تاني" was recorded as the customer's name - "أي" -
    # and answered "تمام يا أي، الاسم اتسجل" plus the phone question, and "اوصفلي ساعة اليد" the same way.
    "تاني تانى تانيه تانية اوصفلي وصفلي وصفي قولي قوللي قولى ابعتلي ابعتيلي وريني فرجيني اعرض اعرضي "
    "اشرح اشرحي فهمني عندك عندكم عندكو فين فينك ازاي إزاي كام بكام ايه إيه describe show another more").split())
# Words that are never a name, whatever the message looks like: discourse markers, acknowledgements, verbs,
# pronouns, conjunctions and question words. "خلاص" or "ابعتلي" is what she said, not who she is, and a name
# captured from one of them also hijacks the answer she actually needed.
_NAME_STOPWORDS = frozenset(normalize(w) for w in (
    "خلاص اوكي اوكيه اوكاى أوكي تمام طيب طب ماشي ماشى شكرا وشكرا شكرًا تسلم تسلمي معلش حاضر يلا يالا "
    "الجو جو حر برد مطر طقس النهاردة النهارده امبارح بكرة دلوقتي weather hot cold rain "
    "اي إيه تاني تانى تانية تانيه كمان فيه باقي الباقي "
    "العنوان عنواني الاسم اسمي الرقم رقمي الكمية الكميه المقاس مقاسي العنوان الجديد "
    "ابعت ابعتلي ابعتي ابعتلى ابعتها ابعته ابعتهالي قولي قوليلي وريني شوفي بص دور كلمني اتصل استنى هستنى "
    "لسه لسة الكل كل حاجة حاجه ايه إيه اها آها اه أيوة ايوه لا لأ لاء نعم ممكن لو سمحت برجاء من فضلك "
    "عايز عايزة عاوز عاوزه محتاج محتاجه محتاجة بكام كام امتى فين ازاي ليه ليش سلام مرحبا هاي هلا اهلين "
    "صباح مساء بخير الحمد ربنا يكرمك عظيم جميل حلو كويس مبسوط زعلان بس كمان برضو برضه كذلك ده دي دا "
    # A vocative is how a sentence opens, not how a name is offered: "فل يا صديقي" filed "فل" as his name, and
    # the same shape put "الاخضر" and "ملابس" in the customerName field. None of these words is a name.
    "يا صديقي صديقى باشا حبيبي حبيبى فندم استاذ أستاذ مدام كابتن اخويا اخويه زميلي زميلى "
    "ملابس هدوم هدية هديه شنط شموع اكسسوارات اكسسوار مفروشات مكرمية عطور جزم احذية أحذية "
    "هو هي انا انت انتي حضرتك طبعا اكيد اكييد بالتأكيد يارب ياخد يدوب اسف اسفة اسفه معليش انتظر "
    # A preposition is never part of a name: "في برطمان" was stored as the name "في" and answered
    # "تمام يا في، الاسم اتسجل".
    "في فى على علي من مع عن إلى الى عند عندك عندكم برطمان برطمانه "
    "ok okay fine thanks thank you hi hello hey bye yes no sure please sorry great good cool yeah yep "
    "nope alright awesome perfect noted got it").split())


def _is_a_name_words(text):
    """A name is offered as a name: a marker, an answer to the question that asked for it, and this shape.

    The decision is structural first, so it does not depend on a list of words we happened to see: one or two
    words, no vocative particle, no sentence punctuation. The stopword list is the second line of defence for a
    single word that is plainly not a name ("ملابس", "شموع"). Anything that is neither marked, nor an answer to
    the name question, nor this shape, stays null.
    """
    raw = (text or "").strip()
    if not raw or raw.endswith(("?", "؟", "!", "!", "،", ",", ".")):
        return False
    words = [word.strip("،,.!?؛") for word in raw.split() if word.strip("،,.!?؛")]
    if not words or len(words) > 3:
        return False
    if any(normalize(word) == "يا" for word in words):
        return False
    return not any(normalize(word) in _NAME_STOPWORDS for word in words)


# "غالية شوية" is a complaint about the price, not a request the assistant can grant: the price is answered,
# and the discount is the shop owner's call.
_PRICE_COMPLAINT = re.compile(r"(?:غالي|غاليه|غالية|غالى|رخيص|مش رخيص|expensive|pricey|too much|costly)", re.I)
# "كتير اوي" is how a Cairo customer says "too expensive" about a price she was just told; only the written
# غالي forms were listed, so it reached the unknown-question template.
_PRICE_OBJECTION = re.compile(r"(?:^|\s)(?:كتير|كتيره)\s*(?:اوي|أوي|اوى|عليا|عليّا)|غالي|غاليه|غالية|غالى|"
                              r"مش\s*رخيص|رخيص\s*(?:اوي|أوي)|too\s*much|expensive|pricey|costly|overpriced", re.I)
_NAME_MARKER = re.compile(r"(?<!\w)(?:my name is|اسمي|الاسم|معاك|معاكم|معاكي)(?!\w)\s*[:：-]?\s*(?:اسمي\s*)?(.+)", re.I)
# "أنا X" is how people give a name in this dialect, but "أنا كويسة الحمد لله" is a sentence about how she is,
# not a name: the implicit form is only read while an order is open and only for one or two plain words.
_NAME_IMPLICIT = re.compile(r"(?<!\w)(?:i am|i'm|أنا|انا|أنى|انى)(?!\w)\s*[:：-]?\s*(?:اسمي\s*)?(.+)", re.I)


_ADDRESS_PREAMBLE = {
    "لا", "لأ", "لاء", "غلط", "الغلط", "مش", "قصدي", "أنا", "انا", "في", "ساكنة", "ساكن", "ساكنه",
    "هو", "الصح", "الصحيح", "عنواني", "العنوان", "بيتي", "البيت", "بقى", "كمان", "يعني", "طب", "طيب",
    # "وعنواني الجيزة، الدقي": the conjunction on the front of the lead-in word, which is how it was stored and
    # echoed back to her inside the address itself.
    "وعنواني", "والعنوان", "وعنوانى",
}


def _strip_address_preamble(value):
    """The address slot holds the address, not how she corrected it.

    "لا العنوان غلط، انا في المهندسين الجيزة" is "المهندسين الجيزة": the correction words are a discourse
    opener, stripped the same way a leading "لا" is stripped from any other answer.
    """
    words = (value or "").split()
    while words:
        token = normalize(words[0]).strip("،,.:؛")
        if token == "":
            words.pop(0)          # a bare comma is not a word: "لا، انا في المهندسين" keeps going
            continue
        if token in _ADDRESS_PREAMBLE:
            words.pop(0)
            continue
        break
    return " ".join(words).strip(" ،,.")


def _customer_slots(texts, *, order_open=False, expecting=None):
    """Extract only customer-provided slots; catalog facts never come from text.

    A name or an address becomes order data only when the customer says so outright or when an order is already
    open and waiting for it: small talk and a sentence about her shop are never a checkout.
    """
    slots = {"customerName": None, "customerPhone": None, "shippingAddress": None, "notes": None}
    # An order number is not a phone number: "رقم الطلب 1234" is about an order she already placed, so nothing
    # in it is a checkout detail.
    if any(re.search(r"(?:رقم\s*(?:ال)?(?:طلب|أوردر|اوردر)|order\s*(?:number|no|#)|أوردر\s*(?:رقم|نمرة))",
                     text, re.I) for text in texts):
        return slots
    for text in texts:
        text = re.sub(r"\d", lambda match: str(int(match.group())), text)
        phone = re.search(r"(?<!\d)(?:\+?20|0)1[0125]\d{8}(?!\d)", text.replace(" ", ""))
        if phone:
            digits = phone.group(0).lstrip('+')
            slots["customerPhone"] = '20' + digits[1:] if digits.startswith('01') else digits
        else:
            international = re.search(r"(?:phone|رقمي|رقم الهاتف)\s*(?:is|هو)?\s*[:：-]?\s*\+?([1-9][0-9 ]{7,20})", text, re.I)
            if international:
                digits = international.group(1).replace(' ', '')
                if re.fullmatch(r'[1-9][0-9]{7,14}', digits):
                    slots['customerPhone'] = digits
        # An implicit "أنا X" is a name only while the name is what the order is waiting for; otherwise
        # "أنا هستنى" (I'll wait) is a sentence, not a name. An explicit "اسمي X" always counts.
        name = _NAME_MARKER.search(text) or (_NAME_IMPLICIT.search(text)
                                            if order_open and expecting == "customerName" else None)
        if (name is None and order_open and expecting == "customerName"
                and (re.search(r"(?<!\d)(?:\+?20|0)1[0125]\d{8}", text.replace(" ", ""))
                     or re.search(r"(?:العنوان|عنواني|address)", text, re.I))):
            # "ملك أحمد 01000000000 شارع الهرم": the name is the plain words before the phone and the
            # address, so the whole line is read at once instead of asking for the name it already has.
            lead = re.split(r"(?<!\d)(?:\+?20|0)1[0125]\d{8}|(?:العنوان|عنواني|address)\b", text)[0]
            words = [word for word in lead.replace(",", " ").split() if word]
            taken = []
            _blocked = _NOT_NAME_WORDS | _NOT_A_NAME_AT_ALL | {
                normalize(w) for w in ("طب", "طيب", "يعني", "تمام", "ماشي", "هاخد", "اخد", "أخد", "لو", "بس")}
            for word in words[:3]:
                if not re.fullmatch(r"[^\W\d_]{2,}", word) or normalize(word) in _blocked:
                    break
                taken.append(word)
            if taken:
                slots["customerName"] = " ".join(taken)[:120]
        if name and not _NOT_NAME_WORDS & set(normalize(name.group(1)).split()):
            value = re.split(r"\s+(?:و?(?:العنوان|عنواني|رقمي|تليفوني)|(?:my )?(?:address|phone)\b)|[,،\n]", name.group(1), maxsplit=1, flags=re.I)[0]
            plain = bool(re.fullmatch(r"[^\W\d_]+(?:[ '\-]+[^\W\d_]+){0,3}", value.strip()))
            # The implicit "أنا X" form is a name only when it is the whole message: "أنا ملك" yes, "أنا كويسة
            # الحمد لله" is a sentence and stays one.
            short = (len(value.split()) <= 3 and not _NOT_A_NAME_AT_ALL & set(normalize(value).split()))
            if plain and (_NAME_MARKER.search(text) is not None or short):
                slots["customerName"] = value.strip()
        address = re.search(r"(?<!\w)(?:address is|و?(?:العنوان|عنواني))(?!\w)\s*[:：-]?\s*(.+)$", text, re.I)
        if address:
            value = _strip_address_preamble(re.split(r"\s+(?:و?(?:رقمي|تليفوني|رقم الهاتف|ملاحظات)|(?:my )?phone\b)", address.group(1), maxsplit=1, flags=re.I)[0].strip(" ،,"))
            if len(value.split()) >= 2 and not value.endswith(("?", "؟")):
                slots["shippingAddress"] = value[:1000]
        # A bare answer to the name question is her name and nothing else: the same words are never also the
        # address, which is what put her name on the delivery line of the summary.
        if (address is None and order_open and slots["shippingAddress"] is None
                and (expecting == "shippingAddress"
                     # A name, a phone and an address in one message is still one message with three fields:
                     # what follows the phone is the address, never the name again.
                     or (expecting == "customerName"
                         and re.search(r"(?<!\d)(?:\+?20|0)1[0125]\d{8}", text.replace(" ", ""))))):
            # "ملك أحمد 01000000000 شارع الهرم الجيزة": what follows the phone is the address.
            tail = text
            phone_match = re.search(r"(?<!\d)(?:\+?20|0)1[0125]\d{8}(?!\d)", text.replace(" ", ""))
            if phone_match:
                tail = re.split(r"(?<!\d)(?:\+?20|0)1[0125]\d{8}(?!\d)", text)[-1]
            elif slots["customerName"]:
                # The name was the whole message: the words that gave the name are not an address too. One
                # message gives one field, so "اسمي منة محمد" stores the name and nothing else.
                tail = re.sub(r"(?<!\w)(?:اسمي|اسمى|أنا|انا|my name is|name is)(?!\w)", " ", tail, flags=re.I)
                tail = tail.replace(slots["customerName"], " ")
            tail = _strip_address_preamble(tail.strip(" ،,"))
            if len(tail.split()) >= 2 and not tail.endswith(("?", "؟")) and _looks_like_address(tail):
                slots["shippingAddress"] = tail[:1000]
        if (order_open and slots["shippingAddress"] is None and slots["customerName"] is None
                and slots["customerPhone"] is None and _contact_detail(text)):
            # A bare address ("شارع الهرم، الجيزة") is a checkout detail like a name or a phone, not a store
            # question: it fills the address slot so the line asks for whatever it is actually missing.
            bare = _strip_address_preamble(text.strip(" ،,"))
            if _looks_like_address(bare) and len(bare.split()) >= 2 and not bare.endswith(("?", "؟")):
                slots["shippingAddress"] = bare[:1000]
        notes = re.search(r"(?:note|notes|ملحوظة|ملاحظات)\s*[:：-]?\s*(.+)$", text, re.I)
        if notes:
            slots["notes"] = notes.group(1).strip()[:500]
    # Whatever path captured the address, the slot holds the address and not how she introduced it: the summary
    # echoed "وعنواني الجيزة، الدقي" back to her with her own word inside the delivery line.
    if slots.get("shippingAddress"):
        slots["shippingAddress"] = _strip_address_preamble(slots["shippingAddress"]) or slots["shippingAddress"]
    return slots


_EMPTY_OPTION_VALUES = frozenset({"unspecified", "غير محدد", "غيرمحدد", "none", "null", "-", ""})


def _variant_label(option_values, *, with_keys: bool = True) -> str:
    """A variant's options as a customer should read them: no empty row, never "Unspecified".

    A variant row carries "Unspecified" for an option it does not set (the candle's Colour next to its Scent), and
    that raw value reached a customer three times: in the stock-refusal line, in a product line and in a summary.
    One filter, used by every place that prints an option.
    """
    pairs = [(str(key), str(value).strip()) for key, value in (option_values or {}).items()]
    pairs = [(key, value) for key, value in pairs if value.lower() not in _EMPTY_OPTION_VALUES]
    if not pairs:
        return ""
    if with_keys:
        return ", ".join(f"{key}: {value}" for key, value in pairs)
    return " ".join(value for _, value in pairs)


_option_label_for = _variant_label


def _draft_from_cart(cart, texts, previous=None):
    items = []
    for item in cart.items.values():
        product = cart.products.get(item.productId)
        variant = next((v for v in getattr(product, "variants", ()) if v.id == item.variantId), None) if product else None
        if product is None or variant is None or variant.effectivePrice is None:
            return None
        label = _variant_label(variant.optionValues)
        items.append(OrderDraftItem(productId=product.id, variantId=variant.id, productName=product.name,
                                    variantLabel=label, unitPrice=Decimal(str(variant.effectivePrice)),
                                    quantity=item.quantity))
    fields = {key: getattr(previous, key) for key in ("customerName", "customerPhone", "shippingAddress", "notes")} if previous else {}
    fields.update({key: value for key, value in _customer_slots(texts, order_open=bool(cart.items) or previous is not None).items() if value is not None})
    # Stage selection follows validation of incomplete data; do not instantiate
    # a CONFIRMING model until the required customer fields have been checked.
    draft = OrderDraft(items=tuple(items), revision=(previous.revision + 1 if previous else 1), **fields)
    return OrderManager.collecting_or_confirming(draft)


_SLOT_ORDER = ("customerName", "customerPhone", "shippingAddress")
_SLOT_QUESTION = {
    "customerName": ("ممكن اسمك بالكامل؟", "May I have your full name?"),
    "customerPhone": ("رقم موبايلك للتواصل؟", "What phone number can we reach you on?"),
    "shippingAddress": ("عنوان التوصيل بالتفصيل (المحافظة، المدينة، الشارع)؟",
                        "What is the full delivery address (governorate, city, street)?"),
}
# While a draft is open, a reference to the conversation is answered from that draft, and an
# undecided customer gets one plain question instead of a product search.
_REFERENCE_CUE = re.compile(r"(?:زي ما قلت|زى ما قلت|اللي اخترت|اللى اخترت|اللي عرضت|اللى عرضت|"
                            r"اللي عرضته|اللى عرضته|اللي فوق|اللى فوق|اللي قلتيه|اللى قلتيه|"
                            r"نفس اللي|نفس اللى|ورجعنا|رجعنا|نرجع|كنا بنقوله|كنا بنتكلم)")
# A bare pronoun is a reference too: "ده" on its own means the thing we were just talking about.
_BARE_PRONOUN = {"ده", "دي", "دا", "ده كده", "نفسه", "نفسها"}
# Words that point at the conversation rather than naming a product. A message made only of these is a reference
# to the order on screen; one that carries anything else is about the product it names.
_REFERENCE_WORDS = frozenset(normalize(word) for word in (
    "نرجع", "رجعت", "ارجع", "أرجع", "تاني", "كام", "كان", "كانت", "اللي", "اخترتيه", "اخترته", "ده", "دي",
    "منه", "منها", "نفسه", "كده", "طيب", "طب", "يعني", "بكام", "سعره", "سعرها", "لونه", "لونها", "مقاسه",
    "مقاسها", "هو", "هي", "الطلب", "الأوردر", "الاوردر", "ملخص", "عايزة", "عايز", "لو", "سمحت", "please",
    "back", "the", "it", "to", "order", "summary"))
_VAGUE_CUE = re.compile(r"(?:مش عارف|مش عارفه|مش عارفة|مش متأكد|مش متأكده|مش متأكدة|"
                        r"زي ما تحب|زى ما تحب|زي ما تحبي|أي حاجة|اي حاجه|مش فارقة|مش مهم)")

def _last_question(history):
    """The question the assistant asked last, verbatim, or None."""
    if history is None:
        return None
    turns = tuple(getattr(history, "messages", ()) or ()) + tuple(getattr(history, "uncertain_messages", ()) or ())
    replies = [turn for turn in turns if getattr(turn, "sender_type", None) in {"AI", "OWNER"} and turn.content]
    if not replies:
        return None
    replies.sort(key=lambda turn: (turn.timestamp is None, turn.timestamp))
    last = (replies[-1].content or "").strip()
    return last if last.endswith(("?", "؟")) else None


_COUNT_WORD = re.compile(r"(?:واحدة|واحده|واحد|اتنين|اثنين|تلاتة|تلاته|ثلاثة|اربعة|أربعة|خمسة|ستة|"
                         r"سبعة|تمانية|ثمانية|تسعة|عشرة|قطعة|قطعه|قطع|قطعتين|قطعتان|حبة|حبه|حبتين|حبتان)")


_GREETING = _GREETING_ONLY


_QUANTITY_CUE = re.compile(r"(?:كميه|الكميه|خلي|خليها|خليه|خليهم|غير|بدل|اجعل|اعمل|عدل|make|change|set|update|quantity)")


def _expected_field(draft):
    """The checkout field the AI asked for last: the first missing one, in asking order."""
    if draft is None or draft.stage != OrderStage.COLLECTING:
        return None
    missing = draft.missing_fields()
    return next((key for key in _SLOT_ORDER if key in missing), None)


def _is_other_intent(text):
    """Greetings, orders, questions and decisions are never a bare checkout answer."""
    return bool(layer1_intent(text) is not None or declines_selection(text) or is_pure_confirmation(text)
                or draft_action_safe(text) in {"confirm", "abandon", "clear", "remove", "add", "replace", "discount"}
                or rules_meaning_act(text) in {"purchase", "price", "compare"} or product_anchors(text))


def draft_action_safe(text):
    from .chat.suggestions import draft_action
    return draft_action(text)


def rules_meaning_act(text):
    from .chat.understanding import rules_meaning, Selection as _Selection
    return rules_meaning(text, _Selection()).act


# A question about the running total ("كام بقى الإجمالي") is a question, never a checkout detail.
# ONE definition, imported: the cart's composition reads the same object, so the phrase she uses most cannot
# match one branch and miss the other again.
from .chat.suggestions import TOTAL_ASK as _TOTAL_ASK


_BILL_ASK = re.compile(r"(?:اكتبلي|اكتبلى|اكتب|اعملي|اعمللي|هات|وريني|عايز|محتاج|فين|ايه)\s*(?:لي|لى|ليا)?\s*"
                       r"(?:ال)?(?:حساب|حسابه|حسابة|الحساب|فاتوره|فاتورة|bill|invoice)|(?:ال)?(?:حساب|فاتوره|فاتورة)"
                       r"\s*(?:كام|لو سمحت|من فضلك)?\s*$", re.I)
_ASKS_FOR_SOMETHING = re.compile(r"تقدر|ممكن|ينفع|عايز|عايزه|عاوز|محتاج|محتاجه|قولي|قوللي|قولى|وصف|اوصف|اشرح|وضح|اعرف|"
                                 r"بتاع|تبع|ازاي|إزاي|ليه|فين|امتي|كام|هل|ايه|إيه|اي|ولا|describe|tell me|what|how|"
                                 r"can you|could you|i want|i need|i d like|اكتبلي|اكتبلى|اعملي|اعمللي|حساب|فاتورة")


_GENERIC_PRODUCT_WORDS = frozenset({"منتج", "منتجات", "حاجه", "حاجة", "حاجات", "شيء", "شىء", "حاجاتي", "طلبي",
                                    "حاجه تانيه", "اي حاجه", "أي حاجة", "product", "products", "something", "item"})


_DISCOURSE_WORDS = frozenset({"اتكلم", "اتكلمي", "خلاص", "تاني", "تانيه", "تانيين", "كمان", "بقى", "كده", "كدا",
                              "عايز", "عايزه", "عاوز", "محتاج", "محتاجه", "قولي", "قوللي", "وريني", "شوف", "شوفي",
                              "مش", "موجود", "موجوده", "مفيش", "لسه", "برضو", "يعني", "طب", "طيب", "يعجبني"})


def _has_product_noun(message) -> bool:
    """True when the message names something a catalogue could hold - not "منتج", "حاجة" or a discourse word."""
    from .data.search import search_terms
    from .nlu import STOP_WORDS
    terms = {term for term in search_terms(message or "") if len(term) >= 3}
    return bool(terms - _GENERIC_PRODUCT_WORDS - _DISCOURSE_WORDS - set(STOP_WORDS))



def _number_is_a_declared_option(text, products):
    """True when the number she said is a declared option of any product in view."""
    return any(_matches_declared_option(text, product) for product in (products or ()))


def _matches_declared_option(text, product):
    """True when the number she said is one of the product's declared option values.

    "يعني 16 ينفع لايد كبيرة" was read as a quantity of 16 and compared against a stock of 3, which produced a
    false out-of-stock on a size the catalogue records. A bare number that matches a declared size or value is
    that option, never a count: a count arrives as a count ("عايزة 2", "هاخد تلاتة", "اتنين من ده").
    """
    if product is None:
        return False
    spoken = normalize(text or "")
    digits = re.findall(r"\d+", spoken)
    if not digits:
        return False
    declared = set()
    for values in ((product.get("options") if isinstance(product, dict)
                    else getattr(product, "options", None)) or {}).values():
        for value in (values or ()):
            declared |= set(re.findall(r"\d+", normalize(str(value))))
    # The declared options are not always on the product row: this store keeps them on its variants, and a guard
    # that read only `options` missed every size. "18" on a bracelet with sizes 16 and 18 was read as eighteen
    # pieces, and the reply said she had asked for a count she never gave.
    for variant in (((product.get("variants") if isinstance(product, dict)
                     else getattr(product, "variants", ())) or ())):
        values = ((variant.get("optionValues") if isinstance(variant, dict)
                   else getattr(variant, "optionValues", {})) or {})
        for value in values.values():
            declared |= set(re.findall(r"\d+", normalize(str(value))))
    return any(number in declared for number in digits)


def _invented_size(reply, product):
    """True when the reply names a size the product does not declare.

    "المقاس 18 مش متاحة" was invented about a product whose sizes are 40×60 and 60×80: an unavailable size is
    answered from the declared list, never from a number we made up.
    """
    if product is None or not reply:
        return False
    declared = set()
    options = product.get("options") if isinstance(product, dict) else getattr(product, "options", None)
    for key, values in (options or {}).items():
        if normalize(str(key)) in {normalize("المقاس"), normalize("مقاس"), "size"}:
            declared |= {normalize(str(value)) for value in (values or ())}
    if not declared:
        return False
    for mention in re.findall(r"(?:المقاس|مقاس|size)\s*[:：]?\s*([0-9\u0660-\u0669]+(?:\s*[x×*]\s*[0-9\u0660-\u0669]+)?)", reply):
        said = normalize(mention).replace(" ", "")
        if not any(said and said in value.replace(" ", "") for value in declared):
            return True
    return False


def _invented_stock_count(reply, product):
    """True when the reply quotes a stock count the catalogue does not record for this product."""
    if product is None or not reply:
        return False
    if not re.search(r"المتاح\s*(?:منها|منه)?\s*\d+|\d+\s*(?:بس|فقط)\s*(?:متاح|متاحة)", reply):
        return False
    def _variant_field(variant, key, default=None):
        if isinstance(variant, dict):
            return variant.get(key, default)
        return getattr(variant, key, default)

    recorded = {int(_variant_field(variant, "stockQuantity", 0) or 0)
                for variant in (_variant_field(product, "variants", ()) or ())
                if _variant_field(variant, "trackInventory", False)}
    quoted = {int(number) for number in re.findall(r"(\d+)\s*(?:بس|فقط)", reply)}
    quoted |= {int(number) for number in re.findall(r"المتاح\s*(?:منها|منه)?\s*(\d+)", reply)}
    return bool(quoted) and not quoted <= recorded


def _guard_catalogue_stock(turn, product):
    """A stock count in a reply must be a number the catalogue actually holds for that product.

    "المتاح منها 3 بس" was asserted about a product whose variants record no such count, and it contradicted the
    size answer two turns later. A count we were not given is a promise the shop cannot keep, so the sentence is
    rewritten to the availability the catalogue does record.
    Returns (turn, rejected).
    """
    if product is None:
        return turn, False
    reply = str(getattr(turn.response, "reply", "") or "")
    if not (_invented_stock_count(reply, product) or _invented_size(reply, product)):
        return turn, False
    name = str(getattr(product, "name", "") or "")
    ar = bool(re.search(r"[\u0600-\u06FF]", reply))
    if _invented_size(reply, product) and not _invented_stock_count(reply, product):
        declared = []
        for key, values in ((product.get("options") if isinstance(product, dict)
                             else getattr(product, "options", None)) or {}).items():
            if normalize(str(key)) in {normalize("المقاس"), normalize("مقاس"), "size"}:
                declared = [str(value) for value in (values or ())]
        replacement = ((f"{name}: المقاسات المسجلة عندنا: " + "، ".join(declared) + ". تحب أنهي واحد؟") if ar
                       else (f"{name}: the sizes we have recorded: " + ", ".join(declared) + ". Which one?"))
        turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
            update={"reply": replacement, "requiresReview": True})))
        return turn, True
    replacement = ((f"{name}: الكمية المتاحة مش مسجلة عندي بالرقم، بس أقدر أقولك إنها متاحة." if ar
                    else f"{name}: the exact quantity isn't recorded here, but it is available."))
    turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
        update={"reply": replacement, "requiresReview": True})))
    return turn, True


def _guard_reply_product(turn, in_view, catalogue, message, *, named_now, list_answer, listing_turn):
    """A model may reword the sentence, never choose the product.

    When she named no product this turn, the product in view is the only product the reply may be about: a reply
    whose selection is another product, or whose words name another product, is rebuilt about the product in view.
    This is the guard for model-written sentences - it reads the sentence and the selection, not the rule that
    produced them, because a reply the model wrote carries no rule.
    Returns (turn, rejected).
    """
    if in_view is None or named_now is not None or list_answer or listing_turn:
        return turn, False
    if getattr(turn.response, "requiresReview", False):
        # A handover or a review turn is not a product answer, and must never be rewritten into one.
        return turn, False
    reply = getattr(turn.response, "reply", "") or ""
    # A list, a give-up or a handover is not a product answer either: two or more prices mean the reply is about
    # several products on purpose.
    if _unproductive_reply(reply) or len(re.findall(r"جنيه", reply)) >= 2:
        return turn, False
    # A total, a bill or a count is an answer about the order, not about one product: it must never be rewritten
    # into a colour or a size line.
    _said_message = normalize(message or "")
    if _TOTAL_ASK.search(_said_message) or _BILL_ASK.search(_said_message):
        return turn, False
    # A price question about the catalogue ("إيه أرخص حاجة عندكم؟") is about several products on purpose.
    if re.search(r"أغلى|اغلى|أغلي|اغلي|أرخص|ارخص|ارخض|أقل من|اقل من|أكثر من|اكثر من|cheapest|most expensive",
                 _said_message):
        return turn, False
    in_view_id = str(_field(in_view, "id", ""))
    in_view_name = str(_field(in_view, "name", "") or "")
    selection = getattr(turn.response, "selection", None)
    selection_id = getattr(selection, "productId", None)
    other = None
    for candidate in catalogue or ():
        name = str(_field(candidate, "name", "") or "")
        if not name or str(_field(candidate, "id", "")) == in_view_id:
            continue
        head = name.split()[0]
        if head and head in reply and head not in in_view_name:
            other = candidate
            break
    if (selection_id is not None and str(selection_id) != in_view_id) or other is not None:
        return replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
            update={"reply": _product_answer(in_view, message, _reply_language(message)),
                    "selection": SelectionRef(productId=in_view_id, variantId=None)}))), True
    return turn, False


_DIGITS = {ord(a): ord(b) for a, b in zip("٠١٢٣٤٥٦٧٨٩", "0123456789")}
_DIGITS.update({ord(a): ord(b) for a, b in zip("۰۱۲۳۴۵۶۷۸۹", "0123456789")})


def _ascii_digits(text):
    """A size typed in Arabic-Indic or Persian digits is the same size: ٦٠×٨٠ has to match the recorded 60×80."""
    return str(text or "").translate(_DIGITS)


def _option_values(product, key_part):
    """The distinct values of the product's option whose key contains this word (لون / مقاس), in order."""
    values = []
    for variant in (_field(product, "variants", ()) or ()):
        options = _field(variant, "optionValues", {}) or {}
        for key, value in options.items():
            if key_part in str(key) and str(value) not in values:
                values.append(str(value))
    return values


_FRANCO_MARKERS = re.compile(r"(?:^|\s)(?:el|de|fe|eh|eih|maqas|maqasat|3ayez|3ayza|3andok|3andkom|bel|b|w|ya|"
                             r"khalas|tayeb|law|menha|menhum|kam|bekam|ana|enta|howa|ezay|kteer|ktir|ketir|"
                             r"awy|awi|3alaya|ghaly|ghali|betghalfo|hadaya|rawaye7|sh7n|masr|hakhod|hatleb|"
                             r"m3rfsh|armyha)(?:\s|$|[?.])", re.I)


def _reply_language(message):
    """The language she wrote in, which is the language the answer is written in: an English or franco question
    answered with an Arabic template is the most machine-like thing this bot does.

    Franco is its own register: it is Arabic written in Latin letters, so it is answered in Arabic, never in
    English, whatever script the words happen to use.
    """
    text = message or ""
    try:
        from .nlu import detect_language
        language = detect_language(text)
    except Exception:
        return "ar"
    if language == "en" and _FRANCO_MARKERS.search(text):
        return "ar"
    return language


def _answers_the_line_in_view(text, product=None):
    """One definition, imported: whether a message is about the product in view rather than a subject of its own."""
    from .chat.suggestions import answers_the_line_in_view
    return answers_the_line_in_view(text, product)


def _product_answer(product, message, language="ar"):
    """The sentence that answers the question she asked about this product: colour for a colour question, size
    for a size question, in the language she wrote in. A colour question is never answered with a size list."""
    said = normalize(message or "")
    name = str(_field(product, "name", "") or "")
    colours = _option_values(product, "لون") or _option_values(product, "color") or _option_values(product, "colour")
    sizes = _option_values(product, "مقاس") or _option_values(product, "size")
    asks_colour = bool(re.search(r"لون|لونه|لونها|الوان|ألوان|color|colour|white|black|beige|brown|grey|gray|"
                                 r"blue|red|green|gold|silver|abyad|eswed|bony|lonha", said))
    asks_size = bool(re.search(r"مقاس|مقاسه|مقاسها|size|sizes|maqas|maqasat|ma2as", said))
    ar = language == "ar"
    if asks_colour:
        if colours:
            return (f"{name}: الألوان المتاحة: " + "، ".join(colours[:5]) + ". تحب أنهي لون يناسبك أكتر؟" if ar
                    else f"{name}: available colours: " + ", ".join(colours[:5]) + ". Which one would you like?")
        description = str(_field(product, "description", "") or "").strip()
        colour_in_description = re.search(r"(أبيض|ابيض|أسود|اسود|بيج|بني|رمادي|أزرق|ازرق|أحمر|احمر|أخضر|اخضر|ذهبي|فضي|"
                                          r"white|black|beige|brown|grey|gray|blue|red|green|gold|silver)",
                                          description, re.I)
        if colour_in_description:
            return (f"{name}: اللون المسجل عنده {colour_in_description.group(1)}. تحب أعرفك تفاصيل تانية عنه؟" if ar
                    else f"{name}: the recorded colour is {colour_in_description.group(1)}. Anything else you want to know?")
        if sizes:
            return (f"{name}: مفيش منه ألوان مختلفة، بيجي في المقاسات دي: " + "، ".join(sizes[:5])
                    + ". تحب أنهي مقاس يناسبك أكتر؟" if ar else
                    f"{name}: no colour choice on this one, it comes in these sizes: " + ", ".join(sizes[:5])
                    + ". Which size would you like?")
        return (f"{name}: مفيش ألوان مسجلة للمنتج ده. تحب أعرفك تفاصيل تانية عنه؟" if ar
                else f"{name}: no colours are recorded for it. Anything else you want to know?")
    if asks_size:
        if sizes:
            _priced_sizes = []
            for _value in sizes[:5]:
                _variant = next((v for v in (_field(product, "variants", ()) or ())
                                 if _value in [str(x) for x in (_field(v, "optionValues", {}) or {}).values()]), None)
                _price = _field(_variant, "effectivePrice", None) if _variant is not None else None
                _priced_sizes.append(f"{_value} بـ{float(_price):.0f} جنيه" if _price is not None else _value)
            if ar:
                return (f"{name}: المقاسات المتاحة: " + "، ".join(_priced_sizes)
                        + ". تحب أنهي مقاس يناسبك أكتر؟")
            return (f"{name}: available sizes: " + ", ".join(_priced_sizes) + ". Which size would you like?")
        if False:
            return (f"{name}: المقاسات المتاحة: " + "، ".join(sizes[:5]) + ". تحب أنهي مقاس يناسبك أكتر؟" if ar
                    else f"{name}: available sizes: " + ", ".join(sizes[:5]) + ". Which size would you like?")
        if colours:
            return (f"{name}: مفيش مقاسات مسجلة، والألوان المتاحة: " + "، ".join(colours[:5]) + ". تحب أنهي لون؟" if ar
                    else f"{name}: no sizes recorded; the colours are: " + ", ".join(colours[:5]) + ". Which colour?")
        return (f"{name}: مفيش مقاسات مسجلة للمنتج ده. تحب أعرفك تفاصيل تانية عنه؟" if ar
                else f"{name}: no sizes are recorded for it. Anything else you want to know?")
    if colours:
        return (f"{name}: الألوان المتاحة: " + "، ".join(colours[:5]) + ". تحب أنهي لون يناسبك أكتر؟" if ar
                else f"{name}: available colours: " + ", ".join(colours[:5]) + ". Which one would you like?")
    if sizes:
        return (f"{name}: المقاسات المتاحة: " + "، ".join(sizes[:5]) + ". تحب أنهي مقاس يناسبك أكتر؟" if ar
                else f"{name}: available sizes: " + ", ".join(sizes[:5]) + ". Which size would you like?")
    return (f"{name}: تحب أعرفك تفاصيل أكتر عنه؟" if ar else f"{name}: would you like more details about it?")


def _option_values(product, key_part):
    """The distinct values of the product's option whose key contains this word (لون / مقاس), in order."""
    values = []
    for variant in (_field(product, "variants", ()) or ()):
        options = _field(variant, "optionValues", {}) or {}
        for key, value in options.items():
            if key_part in str(key) and str(value) not in values:
                values.append(str(value))
    return values


def _named_product_in(message, products):
    """The catalogue product this message names, resolved with the same terms the search uses.

    "المفرش" must resolve to "مفرش سرير كروشيه قطن": the definite article is stripped, and a shared stem is enough
    for a product to be the one she means.
    """
    from .data.search import search_terms
    said = {term for term in search_terms(message or "") if len(term) >= 3} - _GENERIC_PRODUCT_WORDS
    if not said:
        return None
    def _name_of(product):
        name = getattr(product, "name", None)
        if name is None and isinstance(product, dict):
            name = product.get("name")
        return str(name or "")

    best, best_score, best_exact = None, 0, 0
    for product in products or ():
        name_terms = {term for term in search_terms(_name_of(product)) if len(term) >= 3}
        if not name_terms:
            continue
        score = exact = 0
        for term in said:
            for other in name_terms:
                if term == other:
                    score += 1
                    exact += 1
                    break
                # A shared stem counts only when both words are long enough for the overlap to mean something:
                # a three-letter fragment matches half the catalogue and hands back a product she never named.
                if min(len(term), len(other)) >= 4 and (term in other or other in term):
                    score += 1
                    break
        if (score, exact) > (best_score, best_exact):
            best, best_score, best_exact = product, score, exact
    # A product is the one she named only when at least one of her words is the product's own word. Otherwise the
    # answer is "no product", which the caller can resolve against the store instead of answering about a guess.
    if not best_exact:
        return None
    # A word shared by more than one product names the category, not a product: "مكرمية بكام" is five macramé
    # products, and picking the first of them is how "طيب في منها الوان؟" came to be answered about a keychain
    # she never named. A tie at the best score means the message did not single one out.
    ties = 0
    for product in products or ():
        name_terms = {term for term in search_terms(_name_of(product)) if len(term) >= 3}
        score = exact = 0
        for term in said:
            for other in name_terms:
                if term == other:
                    score += 1
                    exact += 1
                    break
                if min(len(term), len(other)) >= 4 and (term in other or other in term):
                    score += 1
                    break
        if (score, exact) == (best_score, best_exact):
            ties += 1
    if best is None or ties != 1:
        return None
    # A one-word product name is also an ordinary word: the catalogue row called "محمد" made any message that
    # merely contains "محمد" - his own name, a sentence about him - resolve to that row and answer "المنتج ده غير
    # متوفر حالياً.". Such a name counts only when the message asks about a product and carries the name as a whole.
    name = _name_of(best)
    if len([part for part in name.split() if part]) <= 1:
        if not _PRODUCT_QUERY_SHAPE.search(normalize(message or "")):
            return None
        if normalize(name) not in normalize(message or ""):
            return None
    return best


def _is_catalog_name(name, products=None):
    """True when the "name" is really a catalogue product's name: it belongs in a reply, never in a greeting."""
    said = normalize(name or "").strip()
    if not said:
        return False
    for product in (products or ()):
        if normalize(getattr(product, "name", "") or "").strip() == said:
            return True
    return False


def _looks_like_name(text):
    value = text.strip()
    spoken = normalize(value)
    # A name is short and carries no discourse marker: "خلاص" or "ابعتلي" is not who she is.
    if not _is_a_name_words(value) or value.endswith(("?", "؟")):
        return False
    # A sentence is not a name: "انا هستنى" says what she is doing, whatever the order is waiting for.
    if any(word in _NOT_A_NAME_AT_ALL for word in spoken.split()):
        return False
    if re.match(r"^(?:أنا|انا|أنى|انى|i am|i'm)\b", spoken) and len(spoken.split()) > 1:
        return False
    # "ورجعنا للي كنا بنقوله" is a sentence, not a name.
    if (_REFERENCE_CUE.search(spoken) or _VAGUE_CUE.search(spoken) or spoken in _BARE_PRONOUN
            or _TOTAL_ASK.search(spoken)):
        return False
    # Nothing that asks for something is a name: "تقدر توصفهولي" and "عايز اعرف" are requests, and storing one
    # as customerName both greets her by it and skips the answer she asked for.
    if _ASKS_FOR_SOMETHING.search(spoken) or layer1_intent(value) is not None:
        return False
    if _quantity_word(value) is not None:
        return False
    return (bool(re.fullmatch(r"[^\W\d_]+(?:[ '\-]+[^\W\d_]+){0,3}", value))
            and not value.endswith(("?", "؟")) and not _is_other_intent(value))


_A_NAME_STATEMENT = re.compile(r"(?:^|\s)(?:اسمي|اسمى|أنا اسمي|انا اسمي|my name is)(?:\s|$)", re.I)


def _looks_like_address(text):
    value = text.strip()
    # "اسمي مش ملابس" is a name statement, not a delivery address: it was stored as the shipping address and then
    # submitted with the order. A sentence that says what her name is never says where she lives.
    if _A_NAME_STATEMENT.search(normalize(value)):
        return False
    return (len(value) >= 10 and len(value.split()) >= 2 and not value.endswith(("?", "؟"))
            and has_letters(value) and not _is_other_intent(value))


# A colour is not a person's name: "الاسم: الاخضر" put a colour in the name slot, and the summary then read
# "الاسم: الاخضر" while the customer's own name was never asked for again.
_COLOUR_NAMES = frozenset(normalize(word) for word in (
    "اسود أسود ابيض أبيض احمر أحمر ازرق أزرق اخضر أخضر اصفر أصفر بني بيج رمادي وردي ذهبي فضي برتقالي "
    "لافندر موف بنفسجي كحلي تركواز").split())


def _without_article(word):
    """The word without a leading "ال": "الاخضر" and "اخضر" are the same colour."""
    text = normalize(str(word or ""))
    return text[2:] if text.startswith("ال") and len(text) > 3 else text


def _product_option_values(products):
    """Every option value the products in view record, normalised: a colour or a size is never a name."""
    values = set()
    for product in (products or ()):
        for variant in (getattr(product, "variants", ()) or ()):
            for value in (getattr(variant, "optionValues", {}) or {}).values():
                text = normalize(str(value))
                if text:
                    values.add(text)
                    values.add(_without_article(text))
    return values


def _the_name_slot_needs_a_name(draft, products):
    """True when the order's name slot is empty, or holds something that is not a person's name."""
    stored = str(getattr(draft, "customerName", "") or "").strip()
    if not stored:
        return True
    if (_is_catalog_name(stored, products) or _without_article(stored) in _COLOUR_NAMES
            or _without_article(stored) in _product_option_values(products)):
        return True
    return not _looks_like_name(stored)


def _a_phone_number_is_acknowledged(turn, body, bounded):
    """A turn that is nothing but a phone number on an open order is acknowledged, whatever composed the reply.

    "01011112222" at the confirming stage was answered with the order summary alone: the number was stored, and
    the sentence that says so never reached the customer because the model composed that turn over the draft. The
    reply is written here from the draft the turn holds - the one it produced when it stored the number, else the
    one the Backend serves - and nothing is rewritten on the draft itself, so an unchanged number cannot move its
    revision or its confirmation snapshot. A message carrying anything besides the number is not this turn.
    """
    said = (body.message or "").strip()
    if not said:
        return turn
    phone = _customer_slots([said], order_open=True).get("customerPhone")
    if not phone or not _only_a_phone(said, phone):
        return turn
    response = getattr(getattr(turn, "execution", None), "response", None)
    if response is None:
        return turn
    draft = getattr(response, "orderDraft", None) or getattr(bounded, "order_draft", None)
    if draft is None or not getattr(draft, "items", None):
        return turn
    arabic = getattr(getattr(getattr(turn, "understanding", None), "meaning", None), "language", "ar") != "en"
    acknowledgement = "تمام، الرقم اتسجل." if arabic else "Got it, your number is saved."
    field = next((key for key in _SLOT_ORDER if key in draft.missing_fields()), None)
    if field is None:
        reply = acknowledgement + "\n" + _review_reply(draft, arabic)
    else:
        reply = acknowledgement + " " + _SLOT_QUESTION[field][0 if arabic else 1]
    return replace(turn, execution=replace(turn.execution, response=response.model_copy(
        update={"reply": reply, "requiresReview": False, "orderCandidate": None})))


def _only_a_phone(text, phone):
    """True when the message is nothing but the number: no name, no address, no product beside it."""
    if not phone:
        return False
    said = re.sub(r"[\d\s+\-()]", " ", normalize(text or ""))
    words = [word for word in said.split() if word not in
             {"رقمي", "رقم", "موبايل", "تليفون", "هاتف", "phone", "number", "هو", "ده", "دا", "هي",
              "على", "علي", "بتاعي", "الجديد", "جديد", "كمان"}]
    return not words


def _a_name_statement_offers_a_name(text, products):
    """(name, said_outright): the name this message offers, and whether it said outright that it is a name.

    "اسمي مش ملابس" is a name statement the shop cannot keep: it offers no name, and it is not a product either.
    A bare "محمد عصام محمد" offers a name. A product's own name, a colour or a size offers none: those belong to
    the line, not to the customer, and reading one as a name is how "لا خليها لافندر" greeted her as "لا".
    """
    said = (text or "").strip()
    if not said or said.endswith(("?", "؟")):
        return None, False
    options = _product_option_values(products)
    if _A_NAME_STATEMENT.search(normalize(said)):
        marker = _NAME_MARKER.search(said)
        value = (marker.group(1) if marker else "").strip(" ،,.:؛!")
        value = re.split(r"\s+(?:و?(?:العنوان|عنواني|رقمي|تليفوني)|(?:my )?(?:address|phone)\b)|[,،\n]",
                         value, maxsplit=1, flags=re.I)[0].strip(" ،,.:؛!")
        if (value and _looks_like_name(value) and not _is_catalog_name(value, products)
                and normalize(value) not in options and _without_article(value) not in _COLOUR_NAMES):
            return value[:120], True
        return None, True
    if (_looks_like_name(said) and not _is_catalog_name(said, products)
            and normalize(said) not in options and _without_article(said) not in _COLOUR_NAMES):
        return said[:120], False
    return None, False


def slot_update(draft, text):
    """Checkout details the customer just gave for an active draft, or None when it is another kind of message.

    Returns (updates, invalid_field). Driven by which field the AI is waiting for, so a bare name, phone or
    address is a checkout answer, not a product search and not a handoff request.
    """
    expected = _expected_field(draft)
    from .chat.suggestions import draft_action
    if draft_action(text) in {'remove', 'replace', 'clear', 'abandon'}:
        # An edit of the order is never a customer detail: "لا استنى 120 احسن" and "والشنطة شيلها" change
        # the draft, they do not hand over a name, a phone or an address.
        return None
    updates = {key: value for key, value in _customer_slots([text], order_open=draft is not None,
                                                            expecting=expected).items() if value is not None}
    invalid = None
    value = text.strip()
    if expected and expected not in updates:
        # One message gives one field. A message that already parsed as an address is not also her name:
        # "شارع الهرم الجيزة" recorded as both made the gate pass with no name ever given.
        if expected == "customerName" and _looks_like_name(value) and not updates \
                and _quantity_word(value) is None:
            updates[expected] = value
        elif expected == "shippingAddress":
            # A message that already gave her name is not also her address: one message, one field.
            if _looks_like_address(value) and "customerName" not in updates:
                updates[expected] = value[:1000]
            elif not updates and has_letters(value) and len(value.split()) <= 2 and not value.endswith(("?", "؟")) \
                    and not _is_other_intent(value):
                invalid = expected
        elif expected == "customerPhone" and not updates and not has_letters(value) and re.search(r"\d{3,}", value):
            invalid = expected
    if not updates and invalid is None:
        return None
    return updates, invalid


def quantity_update(draft, text):
    """("quantity", items) for "خلي الكمية واحدة"; ("ambiguous", None) if several lines; None otherwise."""
    if draft is None or draft.stage not in {OrderStage.COLLECTING, OrderStage.CONFIRMING} or not draft.items:
        return None
    # "عدل الكمية لـ3": the tatweel after the ل hides the number from the parser.
    cleaned = re.sub(r"ل[ـ\s]*(\d)", r"\1", text)
    quantity = extract_entities(cleaned).quantity
    if quantity is None:
        quantity = extract_entities(text).quantity
    normalized = normalize(text)
    if quantity is None or not 1 <= quantity <= 100 or not _QUANTITY_CUE.search(normalized):
        return None
    if draft_action_safe(text) in {"confirm", "abandon", "clear", "remove", "add"}:
        return None
    terms = set(search_terms(text)) - {"كميه", "quantity", "الكميه"}
    if len(draft.items) == 1:
        target = draft.items[0]
        if product_anchors(text) and not product_anchors(text) <= set(search_terms(target.productName)):
            return None   # it names a different product: the normal cart flow handles that
    else:
        named = [item for item in draft.items if terms & set(search_terms(item.productName))]
        if len(named) != 1:
            return ("ambiguous", None)
        target = named[0]
    return ("quantity", tuple(item.model_copy(update={"quantity": quantity}) if item is target else item
                              for item in draft.items))


def _items_recap(draft, arabic):
    from .pipeline.evidence_planner import human_option_label
    lines = []
    for item in draft.items:
        label = (" " + human_option_label(item.variantLabel, arabic)) if item.variantLabel else ""
        lines.append(f"{item.quantity} × {item.productName}{label} = {item.unitPrice * item.quantity:.2f}")
    total = f"{draft.subtotal():.2f}"
    text = "؛ ".join(lines) if arabic else "; ".join(lines)
    if len(draft.items) > 1:
        text += (f" — الإجمالي {total} جنيه" if arabic else f" — total {total} EGP")
    elif arabic:
        text += " جنيه"
    else:
        text += " EGP"
    return text


def _checkout_reply(draft, arabic, *, recap=False, lead=None):
    """AI-led checkout: always ask for exactly the next missing detail, then the summary."""
    field = next((key for key in _SLOT_ORDER if key in draft.missing_fields()), None)
    if field is None:
        review = _review_reply(draft, arabic)
        return f"{lead}.\n{review}" if lead else review
    question = _SLOT_QUESTION[field][0 if arabic else 1]
    first = (lead or ("تمام" if arabic else "Great"))
    if recap and lead:
        # The customer just gave a detail: say it back, then ask only for the next one.
        return f"{first}. " + question
    if recap:
        return f"{first}: {_items_recap(draft, arabic)}. " + ("عشان نسجل الطلب، " if arabic else "To place the order, ") + question
    return f"{first}. {question}"


def humanise_variant_parens(text: str, draft) -> str:
    """Rewrite a bracketed variant value the way the chat writes it: "(16)" -> "بمقاس 16".

    The key lives in the attested draft line, not in the prose, so the reply is read against the draft rather
    than guessed from the number.
    """
    from .pipeline.evidence_planner import human_option_label
    said = text or ""
    if draft is None:
        return said
    for item in getattr(draft, "items", ()) or ():
        label = getattr(item, "variantLabel", None) or ""
        for part in re.split(r"\s*[,،]\s*", label):
            if ":" not in part and "：" not in part:
                continue
            key, value = re.split(r"[:：]", part, maxsplit=1)
            value = value.strip()
            if not value:
                continue
            phrase = human_option_label(f"{key.strip()}: {value}", True)
            for shape in (f"({value})", f"（{value}）"):
                said = said.replace(shape, phrase)
    return said


def _line_at_one(cart, line=None):
    """Put the line in flight into the order at one piece, or leave it alone.

    Called when the bot proposes the one piece it is about to record ("هسجلها قطعة واحدة، تمام؟"), and when the
    customer agrees to it: a proposal the draft never receives is an order she can never finish, and the
    sentence is written in the first person because the bot does it. A number she did not agree to never enters
    a draft. It also applies only when closing the line discards nothing: one product, one variant with a price
    and stock, and no second line half-built or deferred behind this one.
    """
    # The line in flight is the cart's pending slot on the turn that builds it, and the carried selection on the
    # turn that answers it: both are the same line, so the caller may hand it in.
    line = line if isinstance(line, dict) else getattr(cart, "pending", None)
    if not isinstance(line, dict) or line.get("quantity") is not None:
        return False
    if getattr(cart, "deferred", None):
        return False
    product_id, variant_id = line.get("productId"), line.get("variantId")
    waiting = [other for other in (getattr(cart, "pending_lines", None) or ())
               if not isinstance(other, dict)
               or str(other.get("productId")) != str(product_id)
               or str(other.get("variantId")) != str(variant_id)]
    if waiting:
        return False
    product = None
    for key, candidate in (getattr(cart, "products", None) or {}).items():
        if str(key) == str(product_id) or str(getattr(candidate, "id", "")) == str(product_id):
            product = candidate
            break
    if product is None or variant_id is None or not getattr(product, "isActive", True):
        return False
    variant = next((candidate for candidate in (getattr(product, "variants", ()) or ())
                    if str(getattr(candidate, "id", "")) == str(variant_id)), None)
    if variant is None or getattr(variant, "effectivePrice", None) is None:
        return False
    if not getattr(variant, "isActive", True):
        return False
    stock = getattr(variant, "stockQuantity", None)
    try:
        stock = None if stock is None else int(stock)
    except (TypeError, ValueError):
        stock = None
    if getattr(variant, "trackInventory", False) and stock is not None and stock < 1:
        return False
    from .chat.suggestions import SuggestedItem
    cart.items[str(variant_id)] = SuggestedItem(productId=str(product_id), variantId=str(variant_id), quantity=1)
    cart.pending = None
    cart.pending_lines = [other for other in (getattr(cart, "pending_lines", None) or ())
                          if not isinstance(other, dict)
                          or str(other.get("productId")) != str(product_id)
                          or str(other.get("variantId")) != str(variant_id)]
    return True


_ONE_PIECE_PROPOSAL = "قطعة واحدة"


def _proposed_one_piece(history):
    """Whether the last thing the bot said was a one-piece proposal waiting on her answer."""
    return _ONE_PIECE_PROPOSAL in (_last_ai_reply(history) or "")


_READ_BACK_WORDS = frozenset({"تمام", "كده", "كدا", "صح", "مظبوط", "مضبوط", "أكد", "اكد", "الطلب",
                              "الأوردر", "الاوردر", "الاوردر", "ملخص", "الملخص", "summary", "order",
                              "confirm", "right", "ok", "okay", "طب", "طيب", "يعني", "هو", "كله", "كل"})
_READ_BACK_REQUEST = re.compile(r"(?:ابعتلي|ابعتهولي|وريني|قوليلي|عايزة اشوف|عايز اشوف|send me|show me)\b", re.I)
# A direct request for the confirmation itself ("ابعتلي تأكيد الطلب"), as opposed to a question about the order
# ("تمام كده؟"). It is the one message that must reach the confirmation instead of another summary.
_CONFIRM_REQUEST = re.compile(
    r"(?:ابعتلي|ابعتلى|ابعتهولي|هات|عايز|عاوز|عايزه|عاوزة|send me|give me)\s*(?:لي|لى)?\s*"
    r"(?:تأكيد|تاكيد|تأكيده|تاكيده|confirmation)\b", re.I)


def _direct_confirmation_request(text):
    """Whether this message asks for the order confirmation to be sent, not whether it is one.

    "ابعتلي تأكيد الطلب" is not a confirming phrase - the Backend's check does not read a send-verb and the
    word "تأكيد" as a yes - but it is unambiguously a request to confirm the order, so it is answered by the
    confirmation path, which asks her for the one word the Backend does accept when it refuses her phrasing.
    """
    said = (text or "").strip()
    if not said or said.endswith(("?", "؟")):
        return False
    return bool(_CONFIRM_REQUEST.search(normalize(said)))


def _asks_to_read_back(text):
    """Whether this message asks to see the order it already has, rather than asking about a product.

    Two shapes: a short question about the order itself ("تمام كده؟", "صح؟"), and a request for the summary or
    the confirmation ("ابعتلي تأكيد الطلب"). Neither is a product search, and a checkout that answers one of them
    with a price and a fresh count question reads as if the order it just summarised had been forgotten.
    """
    said = (text or "").strip()
    if not said:
        return False
    from .data.search import product_anchors
    if product_anchors(said):
        return False
    words = {word.strip("؟?!.،,") for word in normalize(said).split()}
    words = {word for word in words if word}
    if not words:
        return False
    if (said.endswith(("?", "؟")) and len(words) <= 5 and words <= _READ_BACK_WORDS):
        return True
    return bool(_READ_BACK_REQUEST.search(said)) and bool(words & {"تأكيد", "تاكيد", "الطلب", "الأوردر", "الاوردر",
                                                                   "ملخص", "الملخص", "summary", "order"})


_BLOCK_SHAPE = re.compile(r"ملخص طلبك|الإجمالي:|المجموع:|Order summary|Total:", re.I)


# The field acknowledgement the checkout composition writes in front of the summary ("تمام، الرقم متسجل."):
# it is the turn's own sentence about what it just recorded, and the block behind it is the order's.
_FIELD_ACKNOWLEDGED = re.compile(
    r"^تمام(?: يا [\u0600-\u06FF]{1,20})?، "
    r"(?:الاسم|الرقم|العنوان|الاسم و الرقم|الاسم و العنوان|الرقم و العنوان) اتسجل\.?$")


def _finalise_reply_text(said, draft, arabic, *, order_block=True):
    """The reply a turn delivers, finished in one place.

    A complete draft in hand is the order's own text, so the block is rendered from the draft - every time, with
    no test on the wording of the sentence already there. Three builds tried to recognise the block by the
    strings it contained and three builds missed it, because a model can write the same block in its own words.
    The state decides: a complete draft means the customer gets the block rendered from that draft.

    Two cases keep the prose: a turn that answers something the block does not (a discount request, a price
    complaint), and a turn with no complete draft. The second is logged, so a block-shaped reply with no draft
    behind it is a visible failure of that turn rather than a silent one.
    """
    said = said or ""
    if order_block and draft is not None and not draft.missing_fields():
        block = _review_reply(draft, arabic)
        head = said.strip()
        if head.endswith(block):
            # The turn already rendered this draft's block, so the sentence in front of it is the turn's own
            # acknowledgement of a field it just recorded: the customer must hear it, not lose it to the block.
            lead = head[: -len(block)].strip()
            if lead and _FIELD_ACKNOWLEDGED.match(lead):
                return lead + "\n" + block
        return block
    if _BLOCK_SHAPE.search(said) and (draft is None or draft.missing_fields()):
        _log_failure('block_without_complete_draft',
                     RuntimeError(f"revision={getattr(draft, 'revision', None)} "
                                  f"missing={getattr(draft, 'missing_fields', lambda: ())()} "
                                  f"reply={said[:160]!r}"))
    return said


def _finalise_turn(turn, draft, arabic):
    """The turn with its reply finished in one place: the same finaliser, on the exit that had none.

    A field recorded on this turn is on the draft the turn produced, not on the one the caller read before it: when
    the reply already ends with that draft's block, that is the draft the block is about. Rendering from the older
    draft showed the phone she had just given as still missing and dropped the acknowledgement in front of it.
    """
    said = getattr(turn.execution.response, "reply", "") or ""
    produced = getattr(turn.execution.response, "orderDraft", None)
    if (produced is not None and getattr(produced, "items", None)
            and not produced.missing_fields()
            and draft is not None and not draft.missing_fields()
            and said.strip().endswith(_review_reply(produced, arabic))):
        # The turn already rendered its own block from the draft it just produced, acknowledgement and all:
        # finishing it from the draft the caller read before the turn would undo what this turn recorded.
        return turn
    _registered = (turn.execution.response.confirmedOrder is not None
                   or getattr(draft, "stage", None) == OrderStage.CONFIRMED)
    fixed = _finalise_reply_text(said, draft, arabic, order_block=not _registered)
    if fixed == said:
        return turn
    return replace(turn, execution=replace(turn.execution,
                                           response=turn.execution.response.model_copy(update={"reply": fixed})))


def _preview_one_piece(details, product, variant):
    """The order as it would read with the proposed piece in it: for showing, never for sending.

    It is a copy of the details with one line added at one piece, so a customer who asks for the confirmation
    gets the confirmation she asked for. It is never attached to the response as the order draft: the proposal
    itself now writes the line, so this only has a draft with no lines to work from.
    """
    from .schemas.order_draft import OrderDraft, OrderDraftItem
    price = getattr(variant, "effectivePrice", None)
    if price is None:
        return None
    label = _variant_label(getattr(variant, "optionValues", {}) or {})
    item = OrderDraftItem(productId=product.id, variantId=variant.id, productName=product.name,
                          variantLabel=label, unitPrice=Decimal(str(price)), quantity=1)
    base = details if details is not None else OrderDraft()
    # No revision is minted for a preview: this draft is never sent, so a number counted here is a number the
    # Backend does not hold. A preview that added one of its own is how a summary said "نسخة 4" while the
    # Backend held revision 3.
    return base.model_copy(update={"items": (item,), "stage": OrderStage.CONFIRMING,
                                   "confirmationSnapshot": None})


_DELIVERY_NOTE_AR = "الإجمالي ده للمنتجات، ومصاريف التوصيل بتتأكد مع صاحب المحل."
_DELIVERY_NOTE_EN = "That total is for the products; the shop owner confirms the delivery cost."


def _review_reply(draft: OrderDraft, arabic: bool) -> str:
    """Readable order review rendered only from the Backend-attested draft."""
    from .pipeline.evidence_planner import human_option_label
    labels = {'customerName': 'الاسم' if arabic else 'name',
              'customerPhone': 'رقم التواصل' if arabic else 'phone',
              'shippingAddress': 'العنوان الكامل' if arabic else 'complete address'}
    missing = [labels[key] for key in draft.missing_fields() if key in labels]
    if missing:
        joined = '، '.join(missing) if arabic else ', '.join(missing)
        return (f'لسه محتاج {joined} قبل ما أقدر أعرض ملخص الطلب الكامل.' if arabic
                else f'I still need {joined} before I can show the complete order summary.')
    # The revision number is an internal counter between the AI and the Backend: the customer's summary names
    # the order, never the draft version it was rendered from ("ملخص طلبك (نسخة 6)" reached a customer).
    lines = ['ملخص طلبك:' if arabic else 'Your order summary:']
    subtotal = Decimal('0.00')
    for item in draft.items:
        line = item.unitPrice * item.quantity
        subtotal += line
        # The variant is written the way the chat writes it: "بمقاس 16", never the field form "(16)".
        label = (' ' + human_option_label(item.variantLabel, arabic)) if item.variantLabel else ''
        lines.append(f'{item.productName}{label} × {item.quantity} = {line:.2f}'
                     + (' جنيه' if arabic else ' EGP'))
    total = subtotal.quantize(Decimal('0.01'))
    # No fee line and no total that includes one. The order row has subtotal, total, address and notes and no
    # delivery column, so the shop cannot charge a fee: a summary that adds one quotes a number the shop will not
    # bill, which is worse than the under-charge it would be warning about. The summary shows what the row carries.
    lines.append(('الإجمالي: ' if arabic else 'Total: ') + f'{total:.2f}' + (' جنيه' if arabic else ' EGP'))
    if getattr(draft, "shippingAddress", None):
        # One or the other, never both. With no delivery line the total above is the products' total, and saying
        # so is the only true version of that number: it invents no fee and does not leave her to find one out
        # later. The order row has no delivery column, so no block can carry a fee and this sentence can never
        # contradict the total above it.
        lines.append(_DELIVERY_NOTE_AR if arabic else _DELIVERY_NOTE_EN)
    lines.append(('الاسم: ' if arabic else 'Name: ') + str(draft.customerName))
    lines.append(('رقم التواصل: ' if arabic else 'Phone: ') + str(draft.customerPhone))
    lines.append(('العنوان: ' if arabic else 'Address: ') + str(draft.shippingAddress))
    if draft.notes:
        lines.append(('ملاحظات: ' if arabic else 'Notes: ') + draft.notes)
    lines.append('لو كل التفاصيل صح، ابعت «أكد» لتأكيد الطلب.' if arabic
                 else 'If everything is correct, reply “confirm” to place the order.')
    return '\n'.join(lines)


EMPTY_REPLY_FALLBACK = {
    "ar": "ممكن توضحيلي أكتر؟ مش وصلني اللي تقصديه.",
    "en": "Could you say that again? I did not catch what you meant.",
}


def empty_reply_fallback(language):
    """The floor under every branch: a turn never answers with nothing.

    A plan that produced no statement used to reach the customer as an empty message, which reads as a broken
    bot. This is not a guess at meaning: it asks for the message again, and it is logged so the branch that
    produced the empty plan can be found.
    """
    logger.warning("empty_reply_fallback language=%s", language)
    return EMPTY_REPLY_FALLBACK["ar" if language == "ar" else "en"]


def _removal_target(previous, text, carried_product=None):
    """Which line a removal names: the product it says, or the line in view. None when it is unclear."""
    if previous is None or not previous.items or not text:
        return None
    from .chat.suggestions import draft_action
    if draft_action(text) != 'remove':
        return None
    spoken = normalize(text)
    hits, named_anything = [], False
    for item in previous.items:
        words = {word for word in re.findall(r"[\w\u0600-\u06FF]+", normalize(item.productName or ""))
                 if len(word) >= 3}
        # Substring, not whole word: "والشنطة" carries the product's word with a prefix attached.
        if any(word in spoken for word in words):
            hits.append(item)
    if len(hits) == 1:
        return str(hits[0].variantId)
    if hits:
        return None                      # two lines named at once: ask, never guess
    # A product was named and it is not in the order: ask which line, never remove the only other one.
    _generic = set(search_terms("remove drop it that one please make change quantity "
                                "شيل شيله شيلها شيلهم شيلوها امسح امسحه امسحها احذف احذفها دي ده ده_product"))
    _spoken_words = {word for word in search_terms(text) if len(word) >= 3}
    if _spoken_words - _generic:
        return None
    if carried_product is not None:
        match = [item for item in previous.items
                 if str(item.productId) == str(getattr(carried_product, "id", ""))]
        if len(match) == 1:
            return str(match[0].variantId)
    if len(previous.items) == 1:
        return str(previous.items[0].variantId)     # "شيلها" on the only line
    return None


def _option_swap(previous, cart, text, carried_product=None):
    """A different option named for a line already in the draft: the line is rewritten, not replaced.

    Only the same product as the draft's line can be swapped, and only to one variant the message names -
    by its value ("أوف وايت") or by its numbers ("لا استنى 120 احسن" on a 160 size). Returns (items, new_item).
    """
    if previous is None or not previous.items or not text:
        return None
    from .data.options import resolve_options, variant_matches_options
    for index, item in enumerate(previous.items):
        product = None
        if getattr(cart, "products", None):
            product = cart.products.get(item.productId) or cart.products.get(str(item.productId))
        if product is None and carried_product is not None \
                and str(getattr(carried_product, "id", "")) == str(item.productId):
            product = carried_product
        if product is None or not getattr(product, "options", None):
            continue
        variants = [v for v in (getattr(product, "variants", ()) or ())
                    if str(v.id) != str(item.variantId) and getattr(v, "effectivePrice", None) is not None]
        selection = resolve_options(product, text)
        if selection.values and not selection.unresolved:
            candidates = [v for v in variants if variant_matches_options(product, v, selection)]
        else:
            # The option value said as a number: the variant whose own value carries exactly those numbers.
            numbers = set(re.findall(r"\d+", normalize(text)))
            candidates = [v for v in variants
                          if numbers and numbers <= set(re.findall(
                              r"\d+", normalize(" ".join(str(value) for value in v.optionValues.values()))))]
        if len(candidates) != 1:
            continue
        variant = candidates[0]
        label = _variant_label(variant.optionValues)
        new_item = item.model_copy(update={"variantId": variant.id, "variantLabel": label,
                                           "unitPrice": Decimal(str(variant.effectivePrice))})
        items = tuple(new_item if position == index else other
                      for position, other in enumerate(previous.items))
        return items, new_item
    return None


def _multi_purchase(text):
    """A message that asks to buy (not to price) can name more than one product."""
    spoken = normalize(text or "")
    if re.search(r"(?:بكام|بكم|كام سعر|price|how much)", spoken):
        return False
    return bool(re.search(r"(?:عايز|عاوز|هاخد|هطلب|اطلب|أطلب|محتاج|i want|i'd like|give me)", spoken))


async def _line_products(active, cart, bounded, scope, token):
    """One product read per draft line whose product is not already in view.

    The line carries its productId; this is the option metadata the swap, the option change and the removal
    match all need. Reads stay inside the request budget and are skipped when the plan already read it.
    """
    if active is None:
        return
    for item in active.items:
        key = str(item.productId)
        if key in cart.products:
            continue
        try:
            outcome = await bounded.get_product_details(item.productId, scope=scope, context_token=token)
        except Exception:
            continue
        if outcome.envelope is not None:
            # Keyed by the product's own id, the way every other reader of cart.products looks it up.
            cart.products[outcome.envelope.data.id] = outcome.envelope.data


async def _read_catalogue(bounded, scope, token, *, pages: int = 3, page_size: int = 20,
                          include_inactive: bool = False):
    """The store's products, read the way the backend serves them: one page at a time.

    Returns (items, status). The status is reported on the turn's capture line, because a catalogue read that
    fails silently is what pointed a turn at the wrong product: the caller falls back to whatever it had, and
    nothing in the record says the read never landed. "ok" and "empty" are answers; anything else names the
    failure (request_call_limit, unavailable, invalid) with its error.
    """
    items: list = []
    for index in range(pages):
        try:
            outcome = await bounded.get_products(page_size, index * page_size, scope=scope, context_token=token,
                                                 isActive=None if not include_inactive else False)
        except Exception as error:
            return items, f"failed:exception:{type(error).__name__}"
        if getattr(outcome, "envelope", None) is None:
            status = getattr(getattr(outcome, "status", None), "value", getattr(outcome, "status", "none"))
            return items, f"failed:{status}:{getattr(outcome, 'error', '') or 'no_envelope'}"
        chunk = list(getattr(outcome.envelope.data, "items", ()) or ())
        items.extend(chunk)
        if len(chunk) < page_size:
            break
    return items, ("ok" if items else "empty")


async def _product_named(name, bounded, scope, token):
    """The catalogue product a piece of her own wording names, or None.

    One scoped read, matched with the same word rules the catalogue search uses. It is what lets a reply point
    the next turn at a product she named earlier without inventing an id or relying on state nothing carries.
    """
    from .data.search import search_terms
    try:
        items, _status = await _read_catalogue(bounded, scope, token)
        if not items:
            return None
        wanted = set(search_terms(name or ""))
        if not wanted:
            return None
        best, best_score = None, 0
        for product in items:
            score = len(wanted & set(search_terms(getattr(product, "name", "") or "")))
            if score > best_score:
                best, best_score = product, score
        return best
    except Exception as error:
        _log_failure('product_named', error)
        return None


def _unchanged_draft(draft, stored):
    """Whether a draft says exactly what the Backend already holds, so it does not need writing again.

    A write is a new revision, and the revision is the Backend's number. Re-sending an unchanged draft every
    turn walked that number away from the one the Backend held - a summary read "نسخة 4" while the stored draft
    was revision 3 - and a customer watching the number climb has been shown a draft that does not exist.
    """
    if draft is None or stored is None:
        return False
    # Same revision as well: a draft anchored to the next revision is a write the pipeline has already decided
    # to make, and holding it back here would take it off the wire on the turn that produced it.
    if getattr(draft, 'revision', None) != getattr(stored, 'revision', None):
        return False
    if str(getattr(draft, 'stage', '')) != str(getattr(stored, 'stage', '')):
        return False
    for field in ('customerName', 'customerPhone', 'shippingAddress', 'notes'):
        if getattr(draft, field, None) != getattr(stored, field, None):
            return False
    mine = [(str(item.productId), str(item.variantId), item.quantity) for item in (getattr(draft, 'items', ()) or ())]
    theirs = [(str(item.productId), str(item.variantId), item.quantity) for item in (getattr(stored, 'items', ()) or ())]
    return mine == theirs


def _first_revision(draft, base_revision):
    """The revision a draft sent on this turn must carry: exactly the one the Backend holds plus one.

    canonical() accepts nothing else, and the AI cannot read the stored revision from the request: the body
    never carries a draft, and the history page may serve none. So the revision comes from the Backend's own
    number when it is known, and a draft built from nothing starts at 1. Anything else comes back as
    STALE_CONFIRMATION and its failure text replaces the answer.
    """
    if draft is None or not hasattr(draft, 'revision'):
        return draft
    base = int(base_revision or 0)
    if draft.revision == base + 1:
        return draft
    return draft.model_copy(update={'revision': base + 1})


_CORRECTION_WORD = re.compile(r"(?:غلط|غلط في|مش صح|مش مظبوط|مش صح|عايزة أغير|عايز أغير|أغير|اغير|صحح|تصحيح|"
                               r"wrong|incorrect|not right|change)", re.I)
_FIELD_WORDS = (
    ("shippingAddress", re.compile(r"(?:ال)?(?:عنوان|عنواني|address)", re.I)),
    ("customerName", re.compile(r"(?:ال)?(?:اسم|اسمي|name)", re.I)),
    ("customerPhone", re.compile(r"(?:ال)?(?:رقم|رقمي|تليفون|موبايل|phone|number)", re.I)),
    ("quantity", re.compile(r"(?:ال)?(?:كمية|كميه|عدد|quantity)", re.I)),
)


def _field_correction(text):
    """The order field a message is correcting, and the new value when it carries one.

    "العنوان غلط" at the summary stage is an edit of the address on the draft, never a complaint: a customer
    fixing a wrong address at the moment of confirming is the last place the bot may answer with an apology.
    """
    said = (text or "").strip()
    if not said:
        return None
    for field, pattern in _FIELD_WORDS:
        if not pattern.search(said):
            continue
        if not _CORRECTION_WORD.search(said):
            continue
        # The value is what follows the field word once the correction words are taken out.
        rest = pattern.sub(" ", said, count=1)
        rest = _CORRECTION_WORD.sub(" ", rest)
        rest = re.sub(r"(?:^|\s)(?:ال)?(?:صح|الصح|الجديد|الجديدة|بقى|هو|هي)(?:\s|$)", " ", rest)
        value = rest.strip(" ،,.؟?!؛:-")
        if field == 'shippingAddress':
            value = _strip_address_preamble(value)
        else:
            value = re.sub(r"^(?:لا|لأ|لاء|مش|هو|هي|بقى|يعني|طب|طيب)\s+", "", value).strip(" ،,.؟?!؛:-")
        return field, (value if value else None)
    return None


async def _apply_checkout_state(turn, cart, customer_texts, bounded, scope, token, *, complete, direct=None,
                                option_answer=False, history=None, carried_variant=None, carried_product=None,
                                settings=None):
    from .chat.suggestions import draft_action
    from .schemas.suggestions import CanonicalAiResponse
    # Legacy Backends may still offer owner suggestions, but cannot attest a
    # customer checkout snapshot. Never manufacture authority from old prose.
    previous = bounded.order_draft

    # The details she gave before the count live on a draft with no lines: they are not an open order, so they
    # never stand in for the draft, but the next draft this turn builds starts from them.
    _seed = getattr(bounded, 'stored_details', None) if previous is None else None
    # The request never carries the stored draft. When the history shows no draft either, the Backend holds
    # none, so the draft this turn sends must be revision 1 - anything else is refused as stale and its
    # failure text replaces the answer.
    _had_draft = previous is not None
    _stored_revision = (previous.revision if previous is not None
                        else int(getattr(bounded, 'stored_revision', None) or 0))
    # A greeting in the middle of an order acknowledges her and continues that order: the draft and the
    # question it is waiting on stay exactly where they were. With no order open, the same greeting is a
    # fresh start and nothing is pitched at her.
    # A greeting continues an order only when there is an order to continue: a draft, a line in the cart, or a
    # line still being built. A product the request merely carries is not an order, and on a fresh conversation a
    # greeting priced it and asked for a count instead of saying hello.
    _greeting_continues_an_order = (previous is not None or bool(cart.items) or bool(cart.pending_lines))
    if _greeting_continues_an_order and _GREETING.match(normalize(customer_texts[-1] if customer_texts else "")):
        pending = _expected_field(previous) if previous is not None else None
        if previous is not None and previous.stage == OrderStage.CONFIRMING:
            pending = "confirm"        # everything is collected; the order is waiting on her confirmation
        if pending is None and previous is None and cart.items:
            pending = "customerName"   # an order is open but its draft was not served: the first thing it needs
        repeated = None
        if pending is None and previous is None and cart.pending:
            repeated = "quantity"      # a line is chosen but not yet counted
        chosen = carried_variant if carried_variant is not None else getattr(turn.response.selection, "variantId", None)
        if pending is None and previous is None and repeated is None and chosen:
            repeated = "quantity"      # a variant is chosen and the order has not been counted yet
        if pending is None and previous is None and repeated is None:
            repeated = _last_question(history)
        if repeated is not None and repeated != "quantity":
            # Repeat the question the assistant asked last, so a greeting mid-conversation does not lose it.
            greeting_arabic = turn.understanding.meaning.language == 'ar'
            lead = 'وعليكم السلام! إحنا لسه في نفس الطلب. ' if greeting_arabic else "Hello again! We are still with your order. "
            model = CanonicalAiResponse.model_validate({
                **turn.response.model_dump(mode='json'), 'reply': lead + repeated, 'requiresReview': False,
                'orderCandidate': None, 'confirmedOrder': None, 'selection': turn.response.selection})
            return replace(turn, execution=replace(turn.execution, response=model))
        if repeated == "quantity":
            pending = "quantity"
        if pending:
            greeting_arabic = turn.understanding.meaning.language == 'ar'
            lead = 'وعليكم السلام ورحمة الله! إحنا لسه في طلبك. ' if greeting_arabic else "Hello again! We are still with your order. "
            question = ("تحب تأكد الطلب؟" if greeting_arabic else "Would you like to confirm the order?") \
                if pending == "confirm" else ("تحب كام قطعة؟" if greeting_arabic else "What quantity would you like?") \
                if pending == "quantity" else _SLOT_QUESTION[pending][0 if greeting_arabic else 1]
            reply = lead + question
            kept = turn.response.selection
            if kept is None and len(cart.items) == 1:
                item = next(iter(cart.items.values()))
                kept = SelectionRef(productId=str(item.productId), variantId=str(item.variantId))
            model = CanonicalAiResponse.model_validate({
                **turn.response.model_dump(mode='json'), 'reply': reply, 'requiresReview': False,
                'orderCandidate': None, 'confirmedOrder': None, 'selection': kept,
                **({'orderDraft': previous.model_dump(mode='json')} if previous is not None else {})})
            return replace(turn, execution=replace(turn.execution, response=model))
    action = draft_action(customer_texts[-1]) if customer_texts else None
    # A confirmation is answered from the draft the Backend attests, never from the local cart: an
    # incomplete product read in this request must not stop the customer confirming a valid order.
    confirming = action == 'confirm' and previous is not None and previous.confirmationSnapshot is not None
    if previous is None:
            # A line is being built but the Backend holds no usable draft yet: the chosen product still has no size
            # or no quantity, so the line sits in the cart's pending slot. An order IS in progress: never answer
            # "مفيش طلب مفتوح", never fall through to a bare "تمام". Ask for the one piece the line is missing.
            line = next(iter(cart.items.values()), None) if cart.items else getattr(cart, "pending", None)
            if line is None and carried_product is not None:
                # The line in progress is the one the Backend says is in view: a confirm or a detail turn on it
                # must be answered for it, not as if no order existed.
                line = {"productId": getattr(carried_product, "id", None),
                        "variantId": getattr(carried_variant, "id", None),
                        "quantity": None}
            if line is not None:
                pending_variant = line.get("variantId") if isinstance(line, dict) else getattr(line, 'variantId', None)
                pending_quantity = line.get("quantity") if isinstance(line, dict) else getattr(line, 'quantity', None)
                pending_product = line.get("productId") if isinstance(line, dict) else getattr(line, 'productId', None)
                has_variant = pending_variant is not None or carried_variant is not None
                product_now = cart.products.get(pending_product) if pending_product else None
                option_key = next(iter(getattr(product_now, "options", {}) or {}), None) if product_now else None
                # The missing piece comes from the product's own recorded option keys. A product with no
                # options has nothing to ask but the count, and a colour-only product is never asked a size.
                missing = (str(option_key) if (not has_variant and option_key)
                           else 'الكمية' if not pending_quantity else None)
                said_now = _customer_slots(customer_texts[-1:], order_open=True,
                                           expecting=missing) if customer_texts else {}
                # What counts as a customer detail is the interpreter's call, not the cart's: a message that
                # reached a catalogue product is a product question, whatever shape it has.
                _plan = getattr(getattr(turn, "execution", None), "plan", None)
                _said_text = (customer_texts[-1].strip() if customer_texts else "")
                _is_detail = (bool(_said_text) and not _said_text.endswith(("?", "؟"))
                              and not getattr(_plan, "products", ())
                              and not product_anchors(_said_text))
                if _is_detail and not any(said_now.values()):
                    _place_hint = any(word in normalize(_said_text) for word in (
                        "شارع", "مدينه", "مدينة", "محافظه", "محافظة", "الجيزه", "الجيزة", "القاهره", "القاهرة",
                        "المعادي", "المعادى", "نصر", "الهرم", "شبرا", "الزمالك", "المهندسين", "عماره", "عمارة",
                        "بلوك", "street", "city"))
                    if _place_hint and len(_said_text.split()) >= 2 and _looks_like_address(_said_text):
                        said_now["shippingAddress"] = _strip_address_preamble(_said_text)[:1000]
                    elif (_looks_like_name(_said_text) and _quantity_word(_said_text) is None
                          # A name is only what the order is waiting for once the line itself is settled. While
                          # the size or the count is still missing, a phrase that merely looks name-shaped is not
                          # her name: "تكون هاند ميد" was stored as the customer's name ("تكون"), greeted her by
                          # it, and then asked for the bedsheet's size - a detail she never gave, in a field the
                          # order was not asking about.
                          and not _is_catalog_name(_said_text,
                                                   list(getattr(getattr(turn.execution, "retrieval", None),
                                                                "candidates", ()) or ()))):
                        said_now["customerName"] = _said_text[:120]
                _held_piece = False
                if any(said_now.values()) and previous is None:
                    # A detail given before the count has nowhere else to live: hold the line as one piece so
                    # the detail is kept, and say so - the quantity change then updates it.
                    _qv0 = pending_variant if pending_variant is not None else getattr(carried_variant, "id", None)
                    _qp0 = pending_product if pending_product is not None else getattr(carried_product, "id", None)
                    if _qv0 is not None and _qp0 is not None:
                        if carried_product is not None and str(getattr(carried_product, "id", "")) == str(_qp0):
                            # The line's product is what prices and names it: keep it beside the line so the
                            # draft can be built without another read.
                            cart.products[carried_product.id] = carried_product
                        # The count is hers to give. The chosen product waits in the cart's pending slot with
                        # no quantity, so the detail is kept and nothing downstream can read a number she never
                        # said - no line, no summary, no order until she states one.
                        cart.pending = {"productId": _qp0, "variantId": _qv0, "quantity": None}
                        _held = _draft_from_cart(cart, customer_texts, previous if previous is not None else _seed)
                        if _held is not None:
                            previous = OrderManager.modify(_held, **{k: v for k, v in said_now.items() if v})
                            _held_piece = True
                            # The Backend holds no draft on this turn, so the one sent here starts at revision 1.
                            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                                update={"orderDraft": _first_revision(previous, _stored_revision)})))
                if any(said_now.values()) and previous is not None:
                    # One source for what the reply says and what is stored: the same recognised details are
                    # written to the draft, and the reply is built from that draft.
                    previous = OrderManager.modify(previous, **{k: v for k, v in said_now.items() if v})
                    turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                        update={"orderDraft": previous})))
                slot_answer = any(said_now.values())
                confirming_now = bool(customer_texts) and draft_action(customer_texts[-1]) == 'confirm'
                _qv = pending_variant if pending_variant is not None else getattr(carried_variant, "id", None)
                _qp = pending_product if pending_product is not None else getattr(carried_product, "id", None)
                _chosen = getattr(getattr(turn.response, "selection", None), "variantId", None)
                if (missing == 'الكمية' and _qv is not None and _chosen is not None
                        and str(_chosen) != str(_qv) and not slot_answer and not confirming_now
                        and str(getattr(getattr(turn.response, "selection", None), "productId", "")) == str(_qp)):
                    # A different size or colour for the line in flight: no draft exists yet, so the line
                    # itself follows the customer and the count is the next question.
                    cart.pending = {**(line if isinstance(line, dict) else {}), "productId": _qp,
                                    "variantId": _chosen, "quantity": None}
                    _reply = (turn.response.reply or "").strip()
                    if "كام قطعة" not in _reply:
                        _reply = (_reply + " محتاج كام قطعة؟").strip()
                    return replace(turn, execution=replace(turn.execution, response=CanonicalAiResponse.model_validate(
                        {**turn.response.model_dump(mode='json'), 'reply': _reply, 'requiresReview': False,
                         'orderCandidate': None, 'confirmedOrder': None,
                         'selection': {'productId': str(_qp), 'variantId': str(_chosen)}})))
                if missing is not None and (slot_answer or confirming_now):
                    heard = [label for key, label in (('customerName', 'الاسم'), ('customerPhone', 'الرقم'),
                                                      ('shippingAddress', 'العنوان')) if said_now.get(key)]
                    name_said = said_now.get('customerName')
                    # Say back the detail just recorded: she should never wonder whether it landed, and the
                    # count she still owes is asked after it, not instead of it.
                    _recorded = [label for label in heard if label != 'الاسم']
                    _ack = (' و'.join(_recorded) + ' اتسجل. ') if _recorded else ''
                    # The prefix only fires on the turn that actually gave the name, and never for a catalogue
                    # product's name: "تمام يا محمد" came from a product name stored as a customer name.
                    _known_now = list(getattr(getattr(turn.execution, "retrieval", None), "candidates", ()) or ())
                    _known_now += [cart.products[key] for key in list(getattr(cart, "products", {}) or {})]
                    _name_ok = (bool(name_said) and re.fullmatch(r"[\u0600-\u06FF ]+", name_said or "")
                                and not _is_catalog_name(name_said, _known_now))
                    lead = (f'تمام يا {name_said.split()[0]}، ' + _ack if _name_ok
                            else ('تمام، ' + _ack) if heard else '')
                    _ar_now = (turn.understanding.meaning.language == 'ar'
                               or any(re.search(r"[\u0600-\u06FF]", said) for said in customer_texts))
                    _proposal_confirmed = False
                    # She has been giving her details while the line waited for a count, so the bot has proposed
                    # the one piece and her yes answers it. That is the count she gave. With no details on the
                    # order nothing has been proposed, and a bare confirm still gets the count question.
                    _details_held = bool(_seed is not None and any(
                        getattr(_seed, key, None) for key in ('customerName', 'customerPhone', 'shippingAddress')))
                    if missing == 'الكمية' and confirming_now and _details_held:
                        # Her yes answers the proposal she was shown, and that is the count she gave: one piece.
                        if carried_product is not None and str(getattr(carried_product, "id", "")) == str(_qp):
                            cart.products[carried_product.id] = carried_product
                        if _line_at_one(cart, line):
                            _closed = _draft_from_cart(cart, customer_texts,
                                                       previous if previous is not None else _seed)
                            if _closed is not None:
                                previous, missing, _proposal_confirmed = _closed, None, True
                    _read_back_open = (missing == 'الكمية' and not _proposal_confirmed
                                       and _proposed_one_piece(history)
                                       and _asks_to_read_back(customer_texts[-1] if customer_texts else ""))
                    # The count is the last thing asked, never a loop: while the order is still missing her name,
                    # her phone or her address, a detail turn asks for the next one. The one-piece proposal is
                    # made once, when the count is the only thing left, so a customer giving her details hears
                    # the next field instead of the same proposal four times.
                    _pending_slot = next((key for key in _SLOT_ORDER
                                          if previous is None or not getattr(previous, key, None)), None)
                    _proposing = (missing == 'الكمية' and slot_answer and not _proposal_confirmed
                                  and _pending_slot is None)
                    _asking_next = (missing == 'الكمية' and slot_answer and not _proposal_confirmed
                                    and _pending_slot is not None)
                    question = (f'لسه محتاجين {missing} الأول. ' if missing else '')
                    product_now = cart.products.get(pending_product) if pending_product else None
                    option_key = next(iter(getattr(product_now, "options", {}) or {}), None) if product_now else None
                    values = []
                    if missing != 'الكمية' and option_key and product_now is not None:
                        for variant in getattr(product_now, "variants", ()) or ():
                            value = str(variant.optionValues.get(option_key) or "")
                            if value and value not in values:
                                values.append(value)
                    more = (("تحب أنهي " + str(option_key) + ": " + " ولا ".join(values[:2]) + "؟") if values
                            else ("ممكن تكتب " + str(missing) + "؟") if missing != "الكمية"
                            else "محتاج كام قطعة؟")
                    if _read_back_open:
                        # She is asking whether the order is right, not agreeing to it: the details that are
                        # recorded are read back, and the one piece is proposed again where she can answer it.
                        _held_labels = [label for key, label in (('customerName', 'الاسم'), ('customerPhone', 'الرقم'),
                                                                 ('shippingAddress', 'العنوان'))
                                        if previous is not None and getattr(previous, key, None)]
                        _lead_rb = (('اللي اتسجل: ' + '، '.join(_held_labels) + '. ') if _held_labels else '')
                        reply = _lead_rb + ('هسجلها قطعة واحدة، تمام؟' if _ar_now
                                            else 'I will put it down as one piece - is that right?')
                    elif _proposal_confirmed and previous is not None:
                        # The line is in the draft at the one piece she agreed to: carry on with whatever the
                        # order still needs, or show her the summary it now deserves.
                        reply = _checkout_reply(previous, _ar_now,
                                                lead=((lead + ('هسجلها قطعة واحدة. ' if _ar_now else
                                                               'One piece it is. ')).strip().rstrip(' .') or None))
                    elif _asking_next:
                        reply = (lead + _SLOT_QUESTION[_pending_slot][0 if _ar_now else 1]).strip()
                    elif _proposing:
                        # She gave a detail instead of a count. Take the detail, propose the one piece and let
                        # her answer with one word: the count is hers to give, so it is offered, never assumed.
                        reply = ((lead + ('هسجلها قطعة واحدة، تمام؟' if _ar_now else
                                          'Shall I put it down as one piece?')).strip())
                    else:
                        reply = (lead + question + more).strip() or 'محتاج أكمل بيانات الطلب الأول.'
                    if _proposing or _read_back_open:
                        # THE PROPOSAL WRITES THE LINE. The bot's own sentence is "هسجلها قطعة واحدة، تمام؟" -
                        # I will put it down as one piece, right? - so it puts it down and then asks. A proposal
                        # the draft never received is why a customer could never finish an order: with no line
                        # the draft stays in COLLECTING, the Backend mints no snapshot, and confirm() can only
                        # answer "not ready" however many times she agrees. The count is still hers - the line
                        # goes in at the one piece the sentence names, and her answer keeps it or changes it.
                        _proposed = {"productId": _qp, "variantId": _qv, "quantity": None}
                        if _qv is not None and _qp is not None and _line_at_one(cart, _proposed):
                            _written = _draft_from_cart(cart, customer_texts,
                                                        previous if previous is not None else _seed)
                            if _written is not None:
                                previous = _written
                    kept = turn.response.selection
                    if carried_product is not None and carried_variant is not None:
                        # The line is still open: keep the chosen product and variant in view for the next turn.
                        kept = SelectionRef(productId=str(getattr(carried_product, "id", "")),
                                            variantId=str(getattr(carried_variant, "id", "")))
                    response = {**turn.response.model_dump(mode='json'), 'reply': reply, 'requiresReview': False,
                                'orderCandidate': None, 'confirmedOrder': None, 'selection': kept}
                    if previous is not None:
                        # A detail recorded on a line that has no draft yet is still stored: the held piece is
                        # sent with this answer, so the name and the phone survive the outstanding quantity.
                        response['orderDraft'] = _first_revision(previous, _stored_revision).model_dump(mode='json')
                    model = CanonicalAiResponse.model_validate(response)
                    return replace(turn, execution=replace(turn.execution, response=model))
    # A colour or a size of the product in view answers "which one?", not "what is your name": it is never
    # recorded as contact data.
    slot_texts = [] if option_answer else customer_texts
    current_slots = _customer_slots(slot_texts[-1:], order_open=True)
    # Sticky language: a Latin-letter name or address inside an Arabic conversation must not flip the prompt to English.
    arabic = turn.understanding.meaning.language == 'ar' or any(re.search(r'[\u0600-\u06FF]', text) for text in customer_texts)
    # Conversation state, not part of the E0-3 body: carry the selection across the re-validation.
    response = {**turn.response.model_dump(mode='json'), 'selection': turn.response.selection}
    def finish(**updates):
        # The line being built is the product this conversation is about, so the next turn keeps it in view
        # even when this answer was a checkout question rather than a product answer.
        # The plan's own selection wins: a line added on this turn is the product the bot just asked about, and
        # the cart's older single line must not replace it.
        if 'selection' not in updates and not response.get('selection'):
            if len(cart.items) == 1:
                item = next(iter(cart.items.values()))
                updates['selection'] = SelectionRef(productId=str(item.productId), variantId=str(item.variantId))
            elif cart.pending_lines and cart.pending_lines[0].get("productId"):
                # A line still being built is the product this conversation is about. Without this the Backend
                # stores no selection on an option answer, the next request carries no lastSelection, and the
                # colour she just chose is lost: on a two-product turn that meant the colour was asked twice.
                line = cart.pending_lines[0]
                updates['selection'] = SelectionRef(
                    productId=str(line["productId"]),
                    variantId=(str(line["variantId"]) if line.get("variantId") else None))
        # The Backend only stores a draft whose revision advances on the one it holds: a draft re-sent at the
        # same revision is rejected as stale, and the customer gets a failure instead of an answer. Every draft
        # that leaves here and changes something advances - and a draft that changes nothing is not sent at all,
        # so the revision she is shown is the Backend's own number and never a count of the AI's own writes.
        _out = updates.get('orderDraft')
        if (_out is not None and hasattr(_out, 'revision')
                # A confirmed order is not a draft edit: the Backend matches the confirmation against the
                # revision it already holds, so renumbering it here turns the customer's order into a stale one.
                and getattr(_out, 'stage', None) != OrderStage.CONFIRMED
                and updates.get('confirmedOrder') is None):
            # Only a complete draft is ever held back: an incomplete one is the line being built, and the wire is
            # where the rest of the pipeline reads it.
            if (not _out.missing_fields()
                    and _unchanged_draft(_out, getattr(bounded, 'order_draft', None))):
                updates['orderDraft'] = None
            else:
                updates['orderDraft'] = _first_revision(_out, _stored_revision)
        # Revalidate updates: model_copy bypasses Pydantic validation.
        model = CanonicalAiResponse.model_validate({**response, **updates})
        if not (model.reply or "").strip():
            model = model.model_copy(update={
                "reply": empty_reply_fallback(turn.understanding.meaning.language)})
        return replace(turn, execution=replace(turn.execution, response=model))
    # A name statement is the name, whatever the order was waiting for. It is read and answered here, in the
    # checkout composition, because this is where the turn knows which field it is waiting for and because the
    # reply composed after the stage chain is the one the customer reads: a stage that writes the name loses it.
    try:
        _said_name_turn = customer_texts[-1] if customer_texts else ""
        _said_other_slots = (_customer_slots([_said_name_turn], order_open=True) if _said_name_turn else {})
        _an_order_is_open = (bool(getattr(previous, "items", None)) or bool(cart.items)
                             or bool(getattr(cart, "pending", None)))
        _phone_now = _said_other_slots.get("customerPhone")
        # One message that already carries a phone or an address is the existing detail turn, not a name turn.
        if (_an_order_is_open and _said_name_turn and not option_answer
                and not _said_other_slots.get("customerPhone") and not _said_other_slots.get("shippingAddress")):
            _name_products = list(getattr(getattr(turn.execution, "retrieval", None), "candidates", ()) or ())
            _name_products += [cart.products[key] for key in list(getattr(cart, "products", {}) or {})]
            if carried_product is not None and carried_product not in _name_products:
                _name_products.append(carried_product)
            _offered_name, _said_outright = _a_name_statement_offers_a_name(_said_name_turn, _name_products)
            _name_base = previous if (previous is not None and getattr(previous, "items", None)) else None
            if _name_base is None and cart.items:
                try:
                    _name_base = _draft_from_cart(cart, customer_texts, _seed)
                except Exception:
                    _name_base = None
            _quiet_name = {'requiresReview': False, 'orderCandidate': None, 'confirmedOrder': None}
            if (_said_outright and not _offered_name
                    and (_name_base is None or _the_name_slot_needs_a_name(_name_base, _name_products))):
                # "اسمي مش ملابس": a name statement the shop cannot keep. Nothing is stored; the name is asked for.
                return finish(intent='PURCHASE_INTENT', orderDraft=previous,
                              reply=_SLOT_QUESTION["customerName"][0 if arabic else 1], **_quiet_name)
            if (_offered_name and _name_base is not None
                    and _the_name_slot_needs_a_name(_name_base, _name_products)):
                _name_updates = {"customerName": _offered_name}
                _stored_address = str(getattr(_name_base, "shippingAddress", "") or "").strip()
                if _stored_address and (_A_NAME_STATEMENT.search(normalize(_stored_address))
                                        or normalize(_stored_address) == normalize(_offered_name)):
                    # The same words went into the address slot once. A name is not a delivery address: it comes
                    # out, so the address that is still needed is asked for instead of being submitted as a name.
                    _name_updates["shippingAddress"] = None
                _named = OrderManager.modify(_name_base, **_name_updates)
                return finish(intent='PURCHASE_INTENT', orderDraft=_named,
                              reply=_checkout_reply(_named, arabic,
                                                    lead=f"تمام يا {_offered_name.split()[0]}، الاسم اتسجل"),
                              **_quiet_name)
    except Exception as error:
        _log_failure('name_statement_is_the_name', error)
    # A phone number is a field value in every stage, the confirming stage included. It is acknowledged here, in
    # the composition, so the sentence the customer reads is about the turn that recorded it: a reply finished
    # later from the draft read before the turn loses both the sentence and the number.
    try:
        if (_phone_now and _an_order_is_open and not option_answer and _only_a_phone(_said_name_turn, _phone_now)
                and not _said_other_slots.get("shippingAddress") and not _said_other_slots.get("customerName")
                and not product_anchors(_said_name_turn)
                and previous is not None and getattr(previous, "items", None)):
            _same_phone = str(getattr(previous, "customerPhone", "") or "") == str(_phone_now)
            # A number the order already holds is not a rewrite: the draft keeps its revision and its snapshot.
            _phone_draft = previous if _same_phone else OrderManager.modify(previous, customerPhone=_phone_now)
            return finish(intent='PURCHASE_INTENT', orderDraft=_phone_draft,
                          reply=_checkout_reply(_phone_draft, arabic, lead="تمام، الرقم اتسجل"),
                          requiresReview=False, orderCandidate=None, confirmedOrder=None)
    except Exception as error:
        _log_failure('phone_in_every_stage', error)
    # A correction of a field on the order is an edit of that field, never a complaint: it is answered by taking
    # the new value, or by asking for it, and then the order carries on exactly where it was.
    _correction = _field_correction(customer_texts[-1] if customer_texts else "")
    if previous is not None and _correction is not None:
        field, value = _correction
        from .nlu import detect_language as _detect
        _ar = bool(customer_texts) and _detect(customer_texts[-1]) == 'ar'
        quiet = {'requiresReview': False, 'orderCandidate': None, 'confirmedOrder': None}
        if field == 'quantity':
            return finish(intent='PURCHASE_INTENT', orderDraft=previous, **quiet,
                          reply=('تحب الكمية تبقى كام؟' if _ar else 'How many would you like?'))
        if value:
            _label = {'shippingAddress': 'العنوان', 'customerName': 'الاسم', 'customerPhone': 'الرقم'}[field]
            _enough = (field == 'customerName' and len(value) >= 2) or (field == 'customerPhone' and len(re.sub(r"\D", "", value)) >= 8) or (field == 'shippingAddress' and len(value) >= 10)
            if _enough:
                updated = OrderManager.modify(previous, **{field: value})
                return finish(intent='PURCHASE_INTENT', orderDraft=updated, **quiet,
                               reply=('تم تعديل ' + _label + '.\n' + _checkout_reply(updated, _ar)) if _ar
                               else ('Updated the ' + _label.lower() + '.\n' + _checkout_reply(updated, _ar)))
            return finish(intent='PURCHASE_INTENT', orderDraft=previous, **quiet,
                          reply=({'shippingAddress': 'ابعتلي العنوان بالتفاصيل (المحافظة، المدينة، الشارع).',
                                  'customerName': 'ابعتلي الاسم بالكامل.', 'customerPhone': 'ابعتلي رقم الموبايل كامل.'}[field])
                          if _ar else 'Send me the full value, please.')
        cleared = previous.model_copy(update={field: None, 'stage': OrderStage.COLLECTING,
                                              'confirmationSnapshot': None})
        question = _SLOT_QUESTION[field][0 if _ar else 1]
        return finish(intent='PURCHASE_INTENT', orderDraft=cleared, **quiet,
                      reply=('تمام، هعدل الطلب. ' + question) if _ar else ('Sure, let us fix it. ' + question))

    # A yes to the one-piece proposal is the count she gave: the line enters the draft at the piece she agreed
    # to, and the order carries on with whatever it still needs. Nothing is assumed - she was asked, and she
    # answered - and a confirm with no proposal on the table still asks for the count, because then she has not
    # been asked anything she could agree to.
    # "تمام كده؟" is a yes with a question mark on it. The draft is not always served on that turn - the Backend
    # sends none and the details she gave live only in the conversation - so the line is rebuilt from the cart and
    # her own messages, which is what `_draft_from_cart` already does with no previous draft.
    _accept_base = previous if previous is not None else _seed
    _last_is_a_yes = (draft_action(customer_texts[-1] if customer_texts else "") == 'confirm'
                      or is_pure_confirmation(customer_texts[-1] if customer_texts else ""))
    if (_last_is_a_yes
            and _proposed_one_piece(history)
            and carried_product is not None and carried_variant is not None
            and not getattr(_accept_base, 'items', None)):
        from .chat.suggestions import SuggestedItem
        _line_product = str(getattr(carried_product, "id"))
        _line_variant = str(getattr(carried_variant, "id"))
        cart.products[getattr(carried_product, "id")] = carried_product
        # One line per variant, at the piece she agreed to: the same variant already in the cart is the line she
        # is answering, so it is replaced rather than duplicated - two entries for it is a draft the order model
        # refuses ("Duplicate order variant"), and the accept then failed silently behind the cart's own confirm
        # sentence. A stray count read off another message ("15 شارع التحرير") is not the piece she agreed to.
        for _key in [key for key, item in cart.items.items() if str(item.variantId) == _line_variant]:
            cart.items.pop(_key, None)
        cart.items[_line_variant] = SuggestedItem(productId=_line_product, variantId=_line_variant, quantity=1)
        _closed = _draft_from_cart(cart, customer_texts, _accept_base)
        if _closed is not None:
            _one_lead = 'تمام، هسجلها قطعة واحدة' if arabic else 'One piece it is'
            # The accepted confirmation is composed LAST, in execute_conversation: the cart's own confirm branch
            # runs after this stage and overwrote it with a generic "I will check the details" sentence.
            cart.accepted_reply = _checkout_reply(_closed, arabic, lead=_one_lead)
            cart.accepted_draft = _closed
            return finish(intent='PURCHASE_INTENT', orderDraft=_closed, requiresReview=False,
                          orderCandidate=None, confirmedOrder=None,
                          reply=cart.accepted_reply)
    # The order is not finished - the count is still open - and she is asking whether it is right. The details
    # that are recorded are read back and the one piece is proposed again where she can answer it, instead of
    # answering her question with a price for one line and a fresh count question.
    if ((previous is None or not previous.items) and _proposed_one_piece(history)
            and _asks_to_read_back(customer_texts[-1] if customer_texts else "")):
        _details_so_far = previous if previous is not None else _seed
        _held_labels = [label for key, label in (('customerName', 'الاسم'), ('customerPhone', 'الرقم'),
                                                 ('shippingAddress', 'العنوان'))
                        if _details_so_far is not None and getattr(_details_so_far, key, None)]
        _lead_rb = (('اللي اتسجل: ' + '، '.join(_held_labels) + '. ') if _held_labels else '')
        _last_said = (customer_texts[-1] if customer_texts else "") or ""
        # A direct request for the confirmation is answered with the confirmation, not with the proposal again:
        # she asked to see it, so she sees it, with the one piece marked as proposed and nothing registered.
        if (bool(_READ_BACK_REQUEST.search(_last_said)) and not _last_said.strip().endswith(("?", "؟"))
                and carried_product is not None and carried_variant is not None):
            _preview = _preview_one_piece(_details_so_far, carried_product, carried_variant)
            if _preview is not None:
                _shown = _review_reply(_preview, arabic)
                _proposed_note = ("\nالكمية المقترحة قطعة واحدة، ومش مسجلة لحد ما تأكديها." if arabic
                                  else "\n(Quantity: one piece proposed, not recorded until you confirm it.)")
                return finish(intent='PURCHASE_INTENT', orderDraft=previous, requiresReview=False,
                              orderCandidate=None, confirmedOrder=None, reply=_shown + _proposed_note)
        return finish(intent='PURCHASE_INTENT', orderDraft=previous, requiresReview=False,
                      orderCandidate=None, confirmedOrder=None,
                      reply=_lead_rb + ('هسجلها قطعة واحدة، تمام؟' if arabic
                                        else 'I will put it down as one piece - is that right?'))
    # The order is complete and she is asking about the order itself: read it back. A summary she asked to see
    # again is the summary, never a price for one line and a fresh count question. A direct request for the
    # confirmation is the one message this does not answer: she asked for the order to be confirmed, and the
    # Backend owns whether her words are a confirmation - so the turn goes to the confirmation instead of to a
    # second copy of the summary with no next step.
    if (previous is not None and not previous.missing_fields()
            and not _direct_confirmation_request(customer_texts[-1] if customer_texts else "")
            and _asks_to_read_back(customer_texts[-1] if customer_texts else "")):
        # The number she is shown is the number the Backend holds: the draft is not rewritten on a turn that
        # changed nothing, so the summary is rendered from the stored draft exactly as it came back.
        return finish(intent='PURCHASE_INTENT', orderDraft=previous, requiresReview=False,
                      orderCandidate=None, confirmedOrder=None,
                      reply=_review_reply(previous, arabic))
    # A line the customer finished in this turn (product, variant and count all known) is assembled into a draft
    # from the cart and the catalogue alone: nothing in it needs the rest of the conversation. Gating that on a
    # complete history is what left a partial history with a candidate but no draft, so the next turn asked for a
    # quantity she had already given.
    _cart_line_ready = (bool(cart.items)
                        and all(getattr(item, "quantity", None) for item in cart.items.values())
                        and carried_product is not None
                        and _only_a_count(customer_texts[-1] if customer_texts else "",
                                          _option_words(carried_product)))
    if ((not bounded.has_order_draft and not _cart_line_ready)
            or (not complete and direct is None and not confirming and not _cart_line_ready)):
        return turn
    if direct is not None and previous is not None:
        # The customer is answering the checkout question the AI asked (or editing the quantity). This never
        # goes through product search or handoff; only the persisted draft changes, one question at a time.
        quiet = {'requiresReview': False, 'orderCandidate': None, 'confirmedOrder': None}
        kind = direct[0]
        if kind == 'ambiguous':
            return finish(intent='PURCHASE_INTENT', orderDraft=None, **quiet,
                          reply='أنهي منتج تحب أغير كميته؟ اكتب اسمه مع الكمية الجديدة.' if arabic
                          else 'Which product should I change the quantity of? Send its name and the new quantity.')
        if kind == 'slots':
            updates, invalid = direct[1], direct[2]
            # A catalogue product's name is not her name: storing it greets her with a product on the next reply.
            _known_products = list(getattr(getattr(turn.execution, "retrieval", None), "candidates", ()) or ())
            _known_products += [cart.products[key] for key in list(getattr(cart, "products", {}) or {})]
            if updates.get('customerName') and _is_catalog_name(updates['customerName'], _known_products):
                updates = {key: value for key, value in updates.items() if key != 'customerName'}
                invalid = invalid or 'customerName'
            if not updates:
                reply = {'customerPhone': ('الرقم ده مش واضح. ممكن تكتب رقم الموبايل كامل؟' if arabic
                                           else "That phone number doesn't look complete. Could you send the full number?"),
                         'shippingAddress': ('محتاج العنوان بتفاصيل أكتر (المحافظة، المدينة، الشارع).' if arabic
                                             else 'I need a more detailed address (governorate, city, street).')}[invalid]
                return finish(intent='PURCHASE_INTENT', orderDraft=None, reply=reply, **quiet)
            updated = OrderManager.modify(previous, **updates)
            # Say back the detail just recorded; the customer should never wonder whether it landed.
            recorded = [label for key, label in (('customerName', 'الاسم'), ('customerPhone', 'الرقم'),
                                                 ('shippingAddress', 'العنوان')) if key in updates]
            lead = ('تمام، ' + ' و'.join(recorded) + ' اتسجل') if arabic and recorded else None
            name = updates.get('customerName')
            if lead and name and re.fullmatch(r'[\u0600-\u06FF ]+', name):
                _known = list(getattr(getattr(turn.execution, "retrieval", None), "candidates", ()) or ())
                _known += [cart.products[key] for key in list(getattr(cart, "products", {}) or {})]
                if name and not _is_catalog_name(name, _known):
                    lead = f'تمام يا {name.split()[0]}، {lead[len("تمام، "):]}' 
            return finish(intent='PURCHASE_INTENT', orderDraft=updated, reply=_checkout_reply(updated, arabic, lead=lead), **quiet)
        if kind in {'reference', 'vague'}:
            # Re-stating the stored draft is a new revision of it, never a fresh search and never a stale write.
            restated = previous.model_copy(update={'revision': previous.revision + 1, 'confirmationSnapshot': None})
            if kind == 'reference':
                # "the one you showed above": answer with the stored draft.
                reply = (('اللي اخترتيه: ' + _items_recap(restated, arabic) + '.\n' if arabic
                          else 'Your selection: ' + _items_recap(restated, arabic) + '.\n')
                         + _review_reply(restated, arabic))
            else:
                reply = ('تحب نكمل بـ' + _items_recap(restated, arabic) + '؟ لو مش متأكد أقدر أسيب الاختيار زي ما هو.'
                         if arabic else 'Shall we keep ' + _items_recap(restated, arabic) + '? If you are unsure, the choice can stay as it is.')
            return finish(intent='PURCHASE_INTENT', orderDraft=restated, reply=reply, **quiet)
        if kind == 'remove':
            if direct[1] is None:
                # Nothing on the order matches what she named: keep the order and ask, listing what is in it.
                from .pipeline.evidence_planner import human_option_label as _label_of
                _lines = []
                for item in previous.items:
                    _l = (" " + _label_of(item.variantLabel, arabic)) if item.variantLabel else ""
                    _lines.append(f"{item.quantity} × {item.productName}{_l}")
                return finish(intent='PURCHASE_INTENT', orderDraft=previous, requiresReview=False,
                              orderCandidate=None, confirmedOrder=None,
                              reply=('مش لاقي الحاجة دي في الطلب. اللي في طلبك دلوقتي: ' + '، '.join(_lines)
                                     + '. تحبي أشيل أنهي واحدة؟' if arabic else
                                     "That is not in your order. Your order has: " + "; ".join(_lines)
                                     + ". Which one should I remove?"))
            # One line leaves the order; every other line, its count and the total stay as they were.
            _gone = next((item for item in previous.items if str(item.variantId) == str(direct[1])), None)
            _kept = tuple(item for item in previous.items if str(item.variantId) != str(direct[1]))
            if _gone is None:
                return finish(intent='PURCHASE_INTENT', orderDraft=previous, **quiet,
                              reply=('السطر ده مش في الطلب دلوقتي.' if arabic
                                     else "That line is not in the order right now."))
            if not _kept:
                # The order is empty, but a product she named alongside this one may still be waiting: it is in
                # the conversation, never in the draft, so it is re-derived here instead of remembered. Asking
                # about it by name is the whole fix - she should not have to name it again from scratch.
                from .chat.suggestions import split_items as _split_items
                _waiting = None
                for _said in reversed(list(customer_texts[:-1])):
                    _parts = _split_items(_said)
                    if len(_parts) < 2:
                        continue
                    for _part in _parts[1:]:
                        _name = (_part or "").strip()
                        if _name and normalize(_name) not in normalize(getattr(_gone, "productName", "") or ""):
                            _waiting = _name
                            break
                    if _waiting:
                        break
                if _waiting:
                    # Point the next turn at the product she named, so "أيوة" continues with it instead of
                    # falling back to the line she just removed.
                    _waiting_product = await _product_named(_waiting, bounded, scope, token)
                    if _waiting_product is not None:
                        cart.hold(str(_waiting_product.id), None, None, getattr(_waiting_product, "name", "") or _waiting)
                        cart.products[_waiting_product.id] = _waiting_product
                    # The line is gone, the draft is not: an empty COLLECTING draft is a shape the Backend
                    # already holds (it keeps one between turns), and cancelling it made the Backend substitute
                    # its own "order cancelled" sentence for the reply, which is how a correct answer to her
                    # reached her as "تم إلغاء مسودة الطلب." instead.
                    return finish(intent='PURCHASE_INTENT', orderDraft=OrderManager.modify(previous, items=()),
                                  orderCandidate=None, confirmedOrder=None, requiresReview=False,
                                  selection=(SelectionRef(productId=str(_waiting_product.id), variantId=None)
                                             if _waiting_product is not None else None),
                                  reply=(f"شيلتها: {_gone.productName}. لسه فاضل {_waiting} اللي طلبتيه معاها - "
                                         f"نكملها؟ لو أيوة قوليلي وأنا أكمّلها." if arabic else
                                         f"Removed: {_gone.productName}. {_waiting} is still on your list from "
                                         f"that message - shall we continue with it?"))
                return finish(intent='PURCHASE_INTENT', orderDraft=OrderManager.modify(previous, items=()),
                              orderCandidate=None, confirmedOrder=None, requiresReview=False,
                              selection=None,
                              reply=('شيلتها. مفيش حاجة في الطلب دلوقتي، قوليلي تحبي تطلبي إيه.' if arabic
                                     else "Removed. The order is empty now - tell me what you would like."))
            updated = OrderManager.modify(previous, items=_kept)
            from .pipeline.evidence_planner import human_option_label
            _label = (" " + human_option_label(_gone.variantLabel, arabic)) if _gone.variantLabel else ""
            removed = (f'شيلتها: {_gone.productName}{_label}. ' if arabic
                       else f'Removed: {_gone.productName}{_label}. ')
            lines = []
            for item in updated.items:
                _l = (" " + human_option_label(item.variantLabel, arabic)) if item.variantLabel else ""
                lines.append(f"{item.quantity} × {item.productName}{_l} = {item.unitPrice * item.quantity:.2f} جنيه")
            rest = (('الباقي: ' + '، '.join(lines) + f' — الإجمالي {updated.subtotal():.2f} جنيه.')
                    if arabic else
                    ('Left: ' + '; '.join(lines) + f' - total {updated.subtotal():.2f}.'))
            _pending = OrderManager.missing(updated)
            more = (' ' + _SLOT_QUESTION[_pending[0]][0 if arabic else 1]
                    if _pending and _pending[0] in _SLOT_QUESTION else '')
            return finish(intent='PURCHASE_INTENT', orderDraft=updated, requiresReview=False,
                          orderCandidate=None, confirmedOrder=None,
                          reply=removed + rest + more)
        if kind == 'swap':
            # The same product, a different option: the line is rewritten in place and keeps its count.
            _items, _new = direct[1], direct[2]
            # "و3" attaches the conjunction to the digit, and a count in the same sentence belongs to the line.
            _qty = explicit_quantity(re.sub(r"و\s*(\d)", r"\1", customer_texts[-1])) if customer_texts else None
            if type(_qty) is int and 1 <= _qty <= 100 and _qty != _new.quantity:
                # "خليها أوف وايت و3": the count in the same sentence belongs to the line being changed.
                _new = _new.model_copy(update={"quantity": _qty})
                _items = tuple(_new if str(other.variantId) == str(_new.variantId) else other for other in _items)
            updated = OrderManager.modify(previous, items=_items)
            from .pipeline.evidence_planner import human_option_label
            label = (" " + human_option_label(_new.variantLabel, arabic)) if _new.variantLabel else ""
            changed = (f'خليتها: {_new.quantity} × {_new.productName}{label} = {_new.unitPrice * _new.quantity:.2f} جنيه'
                       if arabic else
                       f'Updated: {_new.quantity} × {_new.productName}{label} = {_new.unitPrice * _new.quantity:.2f}')
            rest = _checkout_reply(updated, arabic)
            if rest.startswith('تمام'):
                _pending = OrderManager.missing(updated)
                rest = (' ' + _SLOT_QUESTION[_pending[0]][0] if _pending and _pending[0] in _SLOT_QUESTION
                        else (' باقي الكمية لو تحب.' if arabic else ' Tell me the quantity if you like.'))
            reply = changed + ('. ' if rest.strip() else '') + rest.strip()
            if getattr(cart, "items", None):
                # Keep the held line on the option the draft now carries, so the next turn reads the same line.
                from .chat.suggestions import SuggestedItem
                for _variant_id, _line in list(cart.items.items()):
                    if str(_line.variantId) in {str(item.variantId) for item in previous.items}:
                        del cart.items[_variant_id]
                        cart.items[str(_new.variantId)] = SuggestedItem(
                            productId=str(_new.productId), variantId=str(_new.variantId), quantity=_new.quantity)
            from .chat.suggestions import SuggestedItem as _Item, SuggestedOrder
            # The full snapshot travels with the answer: a swap restates the order, it does not drop the
            # other lines or look like an empty candidate.
            _candidate = SuggestedOrder(items=[_Item(productId=str(item.productId), variantId=str(item.variantId),
                                                     quantity=item.quantity) for item in updated.items],
                                        discountRequest=None).model_dump(mode='json')
            return finish(intent='PURCHASE_INTENT', orderDraft=updated, reply=reply, requiresReview=False,
                          orderCandidate=_candidate, confirmedOrder=None,
                          selection=SelectionRef(productId=str(_new.productId), variantId=str(_new.variantId)))
        if kind == 'quantity':
            updated = OrderManager.modify(previous, items=direct[1])
            # Say the new line and its total back: "خليتها 3 شنطة شبك بيج = 825 جنيه" is the answer she asked for.
            from .pipeline.evidence_planner import human_option_label
            lines = []
            for item in updated.items:
                label = (" " + human_option_label(item.variantLabel, arabic)) if item.variantLabel else ""
                lines.append(f"{item.quantity} × {item.productName}{label} = {item.unitPrice * item.quantity:.2f} جنيه")
            changed = ('خليتها: ' if arabic else 'Updated: ') + '، '.join(lines)
            rest = _checkout_reply(updated, arabic)
            # State the change, then keep the conversation moving with whatever is still missing.
            if rest.startswith('تمام'):
                pending = OrderManager.missing(updated)
                rest = (' ' + _SLOT_QUESTION[pending[0]][0] if pending and pending[0] in _SLOT_QUESTION
                        else ' باقي المقاس أو الكمية لو تحب.') if arabic else ' ' + (
                        _SLOT_QUESTION[pending[0]][1] if pending and pending[0] in _SLOT_QUESTION else '')
            reply = changed + ('. ' if rest.strip() else '') + rest.strip()
            return finish(intent='PURCHASE_INTENT', orderDraft=updated, **quiet, reply=reply)

    if action == 'review':
        if previous and previous.stage in {OrderStage.COLLECTING, OrderStage.CONFIRMING} and previous.items:
            return finish(reply=_review_reply(previous, arabic), orderCandidate=None,
                          orderDraft=previous, confirmedOrder=None)
        return finish(reply=('مفيش طلب نشط أراجعه دلوقتي. اختار المنتجات الأول.' if arabic
                             else 'There is no active order to review yet. Select products first.'),
                      orderCandidate=None, orderDraft=previous, confirmedOrder=None)

    if action == 'confirm' and previous is not None:
        # The draft that matters is the one the Backend holds: merge it in before deciding anything, so a
        # field the page already has is never treated as missing and a missing one is never assumed present.
        _page = getattr(bounded, "order_draft", None)
        if _page is not None and _page.items:
            _fill = {key: getattr(_page, key) for key in
                     ("customerName", "customerPhone", "shippingAddress", "notes", "confirmationSnapshot")
                     if getattr(_page, key, None) and not getattr(previous, key, None)}
            if _fill:
                previous = previous.model_copy(update=_fill)

    # On a confirmation turn the draft the Backend holds is readable from the history this turn fetched, and it
    # carries the revision and the confirmationSnapshot the Backend will compare against. Read it here - after the
    # accept has written the draft, and only for the confirmation - and pass it verbatim: a rebuilt draft can
    # never match those two, which is why every confirmation was refused as CONFIRMATION_REQUIRED.
    if action == 'confirm' and previous is None and getattr(bounded, "purchase_draft", None):
        try:
            _read_draft = OrderDraft.model_validate(bounded.purchase_draft)
            if getattr(_read_draft, "items", None):
                previous = _read_draft
        except Exception as error:
            _log_failure('purchase_draft_read', error)
    if action == 'confirm' and previous is not None and not OrderManager.missing(previous):
        # One confirmation path for every accepted phrase: a complete draft is promoted to CONFIRMING with the
        # Backend's snapshot (from this turn's page draft when the stored one has none), so the phrase itself
        # never decides whether the order is registered.
        _snapshot = previous.confirmationSnapshot
        _page_draft = getattr(bounded, "order_draft", None)
        if not _snapshot and _page_draft is not None and _page_draft.confirmationSnapshot \
                and not OrderManager.missing(_page_draft):
            _snapshot = _page_draft.confirmationSnapshot
        if _snapshot:
            previous = previous.model_copy(update={"stage": OrderStage.CONFIRMING,
                                                   "confirmationSnapshot": _snapshot})

    if (action == 'confirm' and (previous is not None or cart.items)
            and not (previous and previous.stage in {OrderStage.CONFIRMING, OrderStage.CONFIRMED}
                     and previous.confirmationSnapshot)):
        # A confirmation on a draft that still misses a field asks for that field, never "not ready": the
        # customer answered, and the next question is the one piece still missing.
        _pending = OrderManager.missing(previous) if previous is not None else ()
        if _pending and _pending[0] in _SLOT_QUESTION:
            return finish(intent='PURCHASE_INTENT', orderDraft=previous,
                          reply=('تمام، فاضل بس: ' + _SLOT_QUESTION[_pending[0]][0] if arabic
                                 else 'Almost there. ' + _SLOT_QUESTION[_pending[0]][1]))
        # Nothing to confirm against: the draft the Backend holds is either absent or not readable this turn.
        # Say so and touch nothing - a failed confirmation must never cost the customer their details.
        return finish(reply=('ملخص الطلب مش جاهز عندي للتأكيد دلوقتي. راجعه تاني وأنا أسجله أول ما يبان كامل.'
                             if arabic else
                             "I can't confirm the order summary just yet. Let me show it again before I register it."),
                      orderCandidate=None, orderDraft=None, confirmedOrder=None)
    if action == 'confirm' and previous and previous.stage in {OrderStage.CONFIRMING, OrderStage.CONFIRMED} and previous.confirmationSnapshot:
        # The Backend owns the check on her words, and a direct request for the confirmation goes to it: if it
        # refuses the phrasing it says so in its own code, and the answer below asks her for the one word it
        # accepts. Blocking the attempt here on the AI's own copy of that phrase list is how a customer who
        # asked for her order to be confirmed was answered with the same summary again.
        if (not is_backend_checkout_confirmation(customer_texts[-1])
                and not _direct_confirmation_request(customer_texts[-1])):
            reply = ('لو موافق على ملخص الطلب، ابعت «أكد».' if arabic
                     else 'If the order summary looks right, please reply “confirm”.')
            # The draft is not lost on a word the Backend will not accept: it goes back exactly as it is, still
            # CONFIRMING with its snapshot, so the one word she sends next is the one that registers it.
            return finish(reply=reply, orderCandidate=None,
                          orderDraft=_first_revision(previous, _stored_revision), confirmedOrder=None)
        _still_missing = OrderManager.missing(previous)
        if _still_missing:
            # Structural rule: the checkout tool is never called while a required field is missing, whatever
            # the phrasing and whatever stage the draft is in. The customer is asked for that field instead.
            _ask = _still_missing[0]
            return finish(intent='PURCHASE_INTENT', orderDraft=previous,
                          reply=('تمام، فاضل بس: ' + _SLOT_QUESTION[_ask][0]) if _ask in _SLOT_QUESTION and arabic
                          else ('تمام، فاضل بس: ' + _SLOT_QUESTION[_ask][0]) if _ask in _SLOT_QUESTION
                          else ('محتاج أكمل بيانات الطلب الأول.' if arabic else 'I still need the rest of the order details.'))
        payload = {key: getattr(previous, key) for key in ('customerName', 'customerPhone', 'shippingAddress', 'notes', 'confirmationSnapshot')}
        payload['items'] = [{'productId': str(item.productId), 'variantId': str(item.variantId), 'quantity': item.quantity} for item in previous.items]
        confirmation = CheckoutConfirmation.model_validate({**payload, 'draftRevision': previous.revision})
        # One checkout attempt per turn, whatever path reached this point. A second attempt on the same turn
        # is refused by the Backend as stale, and its failure text would replace the success the customer
        # already earned - a customer who is told "not created" after the order exists orders again.
        # Read the instance dictionary directly: this wrapper's __getattr__ answers unknown names with a
        # tool stub, so getattr() here would hand back a function instead of "no attempt yet".
        _attempted = vars(bounded).get("_checkout_outcome") if hasattr(bounded, "__dict__") else None
        if _attempted is not None:
            outcome = _attempted
        else:
            try:
                outcome = await bounded.confirm_customer_order(confirmation.model_dump(mode='json'), scope=scope, context_token=token)
            except Exception:
                raise
            if outcome.envelope is not None and getattr(outcome.envelope.data, "created", False):
                # Only a created order is remembered: it is the one a second attempt would turn into a
                # "not created" lie. A refusal stays uncached so the customer can try again.
                try:
                    bounded._checkout_outcome = outcome
                except Exception:
                    pass
        if outcome.status in {RetrievalStatus.AUTHORIZATION_FAILED, RetrievalStatus.SCOPE_MISMATCH}:
            raise HTTPException(403, 'Backend checkout authorization rejected')
        if outcome.status == RetrievalStatus.INVALID and outcome.error == 'invalid_arguments':
            # The client refused the payload, so nothing was posted: a refusal is not an unknown result.
            # Nothing is handed to Backend persistence - a confirmation for a draft the Backend holds as
            # incomplete comes straight back as a stale one. Ask for the piece the payload was missing.
            _missing = missing_checkout_fields(previous.items, previous.customerName,
                                               previous.customerPhone, previous.shippingAddress)
            _ask = next((field for field in _missing if field in _SLOT_QUESTION), None)
            draft = previous.model_copy(update={'stage': OrderStage.COLLECTING, 'confirmationSnapshot': None})
            reply = (('تمام، فاضل بس: ' + _SLOT_QUESTION[_ask][0]) if arabic else
                     ('تمام، فاضل بس: ' + _SLOT_QUESTION[_ask][1])) if _ask else (
                     'محتاج أكمل بيانات الطلب الأول.' if arabic else 'I still need the rest of the order details.')
            return finish(intent='PURCHASE_INTENT', reply=reply, orderCandidate=None,
                          orderDraft=draft, confirmedOrder=None)
        if outcome.envelope is not None and outcome.envelope.data.created:
            result = outcome.envelope.data
            draft = previous.model_copy(update={'stage': OrderStage.CONFIRMED})
            # No order number in the customer's reply: the order is in the shop's app, and a raw reference
            # in a chat message is noise at best and a leak at worst.
            reply = ('تم تسجيل طلبك، وصاحب المحل هيراجعه ويأكدلك.' if arabic
                     else 'Your order is registered and the shop owner will review and confirm it.') \
                if result.status == 'PENDING_APPROVAL' else (
                     'طلبك مسجل بالفعل، وصاحب المحل بيتابعه.' if arabic
                     else 'Your order is already registered and the shop owner is following it up.')
            # One registration per turn. The tool call above is the confirmation the Backend acted on, so the
            # reply must not carry a second one: saveReply() would replay it against the draft that same call
            # already moved, fail it as stale, and overwrite this success text with a refusal. The draft goes
            # back in CONFIRMING - never CONFIRMED, which is the other trigger for that replay - and finish()
            # advances its revision so the Backend stores it as the next draft.
            return finish(intent='PURCHASE_INTENT', reply=reply, orderCandidate=None,
                          orderDraft=previous.model_copy(update={'stage': OrderStage.CONFIRMING}),
                          confirmedOrder=None)
        if outcome.envelope is not None:
            # A definite business failure requires a new summary and confirmation.
            # Never mark a failed attempt CONFIRMED or silently retry a changed quote.
            if getattr(outcome.envelope.data, 'code', None) == 'CONFIRMATION_REQUIRED':
                # The Backend did not accept her words as a confirmation. It keeps the draft exactly as it holds
                # it, with the revision and the snapshot it will compare against: nothing is rewritten here, and
                # the word it does accept is the one she is asked for.
                _ask = ('ابعت «أكد» لتأكيد الطلب.' if arabic else 'Reply “confirm” to place the order.')
                # The draft stays CONFIRMING and keeps the Backend's own snapshot; the number it carries is the
                # Backend's plus the one this write is, and the summary is rendered from that same draft, so the
                # number she reads is the number the Backend will hold.
                _anchored = _first_revision(previous, _stored_revision)
                # A message that asked for the confirmation gets the one word it needs, not the summary she has
                # just been shown again.
                reply = (_ask if _direct_confirmation_request(customer_texts[-1] if customer_texts else "")
                         else _review_reply(_anchored, arabic) + '\n' + _ask)
                return finish(intent='PURCHASE_INTENT', reply=reply, orderCandidate=None, orderDraft=_anchored, confirmedOrder=None)
            draft = previous.model_copy(update={'stage': OrderStage.COLLECTING, 'revision': previous.revision + 1, 'confirmationSnapshot': None})
            reply = ('محتاجين نراجع المنتجات والأسعار والمخزون ونعرض ملخص جديد قبل تأكيد الطلب.' if arabic else
                     'Please review the products, prices and stock, then confirm a new summary.')
            return finish(reply=reply, orderCandidate=None, orderDraft=draft, confirmedOrder=None)
        if outcome.status != RetrievalStatus.UNAVAILABLE:
            # Any other definite answer is not an unknown result either: never hand a confirmation to
            # persistence on the strength of an answer that already says the order was not created.
            return finish(reply=('لسه مش قادر أتأكد من تسجيل الطلب.' if arabic else 'Order registration is not confirmed yet.'),
                          orderCandidate=None, orderDraft=previous, confirmedOrder=None)
        # Timeout/unknown result: hand the same idempotent confirmation to Backend
        # persistence for a definitive result. Do not claim success or mint a new key.
        return finish(reply=('لسه مش قادر أتأكد من تسجيل الطلب.' if arabic else 'Order registration is not confirmed yet.'),
                      orderCandidate=None, orderDraft=previous,
                      confirmedOrder=ConfirmedOrder.model_validate(payload))

    active = previous if previous and previous.stage in {OrderStage.COLLECTING, OrderStage.CONFIRMING} else None
    if action == 'abandon' and previous is not None and previous.stage == OrderStage.CONFIRMED:
        # The customer may cancel their own order, but only while it is still awaiting the owner.
        # Every word in the reply comes from the status the Backend returned.
        try:
            outcome = await bounded.cancel_customer_order({}, scope=scope, context_token=token)
        except Exception as error:
            _log_failure('cancel_customer_order', error)
            outcome = None
        cancelled = getattr(getattr(outcome, 'envelope', None), 'data', None) if outcome is not None else None
        if cancelled is None:
            return finish(intent='PURCHASE_INTENT', reply=('مش قادر أتأكد من حالة الطلب دلوقتي. هبعت طلب الإلغاء لصاحب المحل وأكدلك أول ما يرد.'
                                                           if arabic else
                                                           'I cannot confirm the order status right now. I am passing your cancellation to the owner and will confirm as soon as they reply.'),
                          requiresReview=True, orderCandidate=None, orderDraft=None, confirmedOrder=None)
        if cancelled.status == 'CANCELLED' and not cancelled.alreadyCancelled:
            reply = ('اتلغى طلبك. لو حابة تبدأ طلب تاني أنا موجود.' if arabic
                     else 'Your order is cancelled. If you want to start another one, I am here.')
        elif cancelled.alreadyCancelled:
            reply = ('طلبك ملغي بالفعل، مفيش حاجة تانية محتاجة تتعمل.' if arabic
                     else 'Your order is already cancelled, nothing else is needed.')
        elif cancelled.found and cancelled.refused is None and cancelled.cancellable is False:
            # Already approved or beyond: the bot does not touch it, the owner hears the request.
            reply = ('طلبك بقى قيد التنفيذ عند صاحب المحل، ومش أقدر ألغيه من هنا. هبعتله طلب الإلغاء دلوقتي وأكدلك أول ما يرد.'
                     if arabic else
                     'Your order is already being handled by the owner, so I cannot cancel it from here. I am passing your cancellation to the owner now and will confirm as soon as they reply.')
            return finish(intent='PURCHASE_INTENT', reply=reply, requiresReview=True,
                          orderCandidate=None, orderDraft=None, confirmedOrder=None)
        else:
            reply = ('مش قادر ألغي الطلب ده من المحادثة دي. هبعت طلبك لصاحب المحل يبص عليه.' if arabic
                     else 'I cannot cancel that order from this conversation. I am passing your request to the owner.')
            return finish(intent='PURCHASE_INTENT', reply=reply, requiresReview=True,
                          orderCandidate=None, orderDraft=None, confirmedOrder=None)
        return finish(intent='PURCHASE_INTENT', reply=reply, orderCandidate=None,
                      orderDraft=None, confirmedOrder=None)
    if action == 'abandon' and (not active or not active.items):
        # Nothing to cancel is said plainly: cancelling a registered order is the owner's call, not ours.
        return finish(intent='PURCHASE_INTENT', reply=('مفيش طلب مفتوح عندي ألغيه. لو فيه طلب مسجل وعايزة تلغيه، ابعتيلي رقمه وأنا أراجعه مع صاحب المحل.'
                                                       if arabic else
                                                       'There is no open order here for me to cancel. If you have a registered order you want cancelled, send me its number and I will check it with the owner.'),
                      orderCandidate=None, orderDraft=None, confirmedOrder=None)
    if action in {'abandon', 'clear'}:
        if active:
            cancelled = OrderManager.cancel(active)
            reply = ('تم إلغاء الطلب. مفيش أي طلب اتسجل ومش هيتعمل أي خصم من المخزون.' if action == 'abandon' and arabic
                     else 'The order was cancelled. Nothing was registered and no inventory was changed.' if action == 'abandon'
                     else turn.response.reply)
            return finish(reply=reply, orderCandidate=None, orderDraft=cancelled, confirmedOrder=None)
        return turn
    if cart.invalid or cart.ambiguous:
        return turn
    # A count above the line's own recorded stock: say which product it was and what is actually available, then
    # keep the rest of the order exactly as it was.
    if getattr(cart, "stock_short", None) and _stock_refusal_fits(body.message, cart.stock_short):
        _short = cart.stock_short
        if _short.get("requested") is None:
            # No count was ever stated, so there is nothing to be short of. The answer is the count question, said
            # plainly, and nothing about availability: asserting "المتاح أقل من كده" about a number she never gave
            # is a false statement about the shop's stock. No draft goes back with a line either, because the only
            # number this turn could write is one she never said.
            cart.stock_short = None
            return finish(intent='PURCHASE_INTENT', requiresReview=False,
                          reply=('محتاج كام قطعة؟' if arabic else 'How many would you like?'),
                          orderDraft=(previous if (previous is not None and getattr(previous, "items", None)) else None),
                          orderCandidate=None, confirmedOrder=None)
        # Only the options she actually chose: a variant row carries "Unspecified" for the ones it does not set, and
        # "لون: Unspecified" reached a customer in the stock refusal.
        _label = _variant_label(_short["variant"].optionValues or {}, with_keys=False)
        _name = getattr(_short["product"], "name", "")
        _line = _name + (f" ({_label})" if _label else "")
        _reply = ((f"الكمية اللي طلبتيها من {_line} المتاح منها {_short['available']} بس، تحبي أقللها؟")
                  if arabic else
                  (f"Only {_short['available']} of {_line} are recorded, and you asked for {_short['requested']}. "
                   f"Would you like me to lower it?"))
        # The draft holds at what the shop has, never at the count it has just called unavailable: this reply said
        # "المتاح منها 1 بس" and the order still went through for 2 at 2100.00. The count she asked for is replaced
        # in the cart itself, so no later turn builds a draft from a number the shop cannot send.
        _available = int(_short["available"] or 0)
        _short_id = getattr(_short["variant"], "id", None)
        _held = cart.items.get(_short_id) if _short_id is not None else None
        if _held is not None and 0 < _available < int(getattr(_held, "quantity", 0) or 0):
            cart.items[_short_id] = _held.model_copy(update={"quantity": _available})
        _kept = _draft_from_cart(cart, slot_texts[-1:] if previous else slot_texts, active if active is not None else _seed)
        # The draft that goes back on the wire holds at what the shop has, never at the count this reply just
        # called unavailable: it said "المتاح منها 1 بس" and the order was still created for 2 at 2100.00.
        if (_kept is None or not _kept.items) and 0 < _available:
            # The short line is never written to the cart, so there is no draft to build from it - and the draft
            # the Backend holds still carries the count this reply has just rejected. The line goes back on the
            # wire holding what the shop can actually send, which is the only number an order may be created from.
            _line_product = _short["product"]
            _line_variant = _short["variant"]
            _line_label = _variant_label(_line_variant.optionValues or {})
            _held_draft = OrderDraft(
                items=(OrderDraftItem(productId=_line_product.id, variantId=_line_variant.id,
                                      productName=_line_product.name, variantLabel=_line_label,
                                      unitPrice=Decimal(str(_line_variant.effectivePrice)), quantity=_available),),
                revision=(getattr(previous, "revision", 0) or 0) + 1,
                customerName=getattr(previous, "customerName", None),
                customerPhone=getattr(previous, "customerPhone", None),
                shippingAddress=getattr(previous, "shippingAddress", None),
                notes=getattr(previous, "notes", None))
            _kept = OrderManager.collecting_or_confirming(_held_draft)
        cart.stock_short = None
        from .chat.suggestions import SuggestedOrder
        # No orderCandidate on a refused quantity: its reviewReasons force requiresReview=True in the response
        # validator, and that put the chat in the owner's review list for an ordinary "قطعتين". The clamped line
        # goes back as the draft, which is all the checkout needs.
        return finish(intent='PURCHASE_INTENT', requiresReview=False, reply=_reply,
                      orderDraft=_kept if (_kept is not None and _kept.items) else None,
                      orderCandidate=None,
                      confirmedOrder=None)
    # "كام بقى الإجمالي": total what the lines add up to, then carry on with the one detail still missing.
    if _TOTAL_ASK.search(normalize(customer_texts[-1] if customer_texts else "")):
        _totalled = _draft_from_cart(cart, slot_texts[-1:] if previous else slot_texts, active if active is not None else _seed)
        if _totalled is not None and _totalled.items:
            _total = sum((item.unitPrice or Decimal('0.00')) * item.quantity for item in _totalled.items)
            _field = next((key for key in _SLOT_ORDER if key in _totalled.missing_fields()), None)
            _tail = (_SLOT_QUESTION[_field][0 if arabic else 1] if _field is not None
                     else _review_reply(_totalled, arabic))
            _recap = _items_recap(_totalled, arabic)
            # A second line that still has no option has no price yet, so the total cannot be final: say what is
            # known and ask for the one thing that is missing on that line.
            # The line is still itemised: her candle's own recorded price belongs in the bill even before its
            # scent is chosen, or the total looks like it forgot a product she asked for.
            _open_product = None
            if carried_product is not None and str(carried_product.id) not in {str(item.productId)
                                                                              for item in cart.items.values()}:
                # The product on screen is not a line yet: its price cannot be part of the total.
                _open_product = carried_product
            if _open_product is not None or (cart.pending and cart.pending.get('variantId') is None and cart.pending.get('productId')):
                _pending_product = _open_product or cart.products.get(cart.pending['productId'])
                _key = next(iter(getattr(_pending_product, "options", {}) or {}), 'المقاس')
                _name = getattr(_pending_product, "name", "") or ""
                _tail = (f"بس لسه محتاج أعرف {_key} {_name} قبل ما أقدر أقولك الإجمالي النهائي." if arabic
                         else f"I still need the {_key} for {_name} before I can give you the final total.")
            # "بكام الاتنين" over a single line is two of it: the total is twice that line's price, not the
            # quantity already in the draft.
            if (len(_totalled.items) == 1
                    and re.search(r"(?:الاتنين|الاثنين|اتنين)\b", normalize(customer_texts[-1] if customer_texts else ""))
                    and _totalled.items[0].quantity <= 1):
                _line_item = _totalled.items[0]
                _two = (_line_item.unitPrice or Decimal('0.00')) * 2
                _sum = (f"الاتنين: {_two:.2f} جنيه" if arabic else f"Two: {_two:.2f} EGP")
            else:
                _sum = (f"الإجمالي {_total:.2f} جنيه" if arabic else f"Total {_total:.2f} EGP")
            # The recap already closes with the total; say it once.
            # Every half-built line is itemised and counted: a total that names only the last product is a wrong
            # number with a confident face. Lines with a chosen variant are priced exactly; a line still missing its
            # option is shown as the range the catalogue records, and the tail says what it still needs.
            _pending_parts = []
            _pending_total = 0.0
            for _pending_line in list(getattr(cart, "pending_lines", ()) or ()):
                _pl_product = (getattr(cart, "products", {}) or {}).get(_pending_line.get("productId"))
                if _pl_product is None:
                    _pl_product = next((x for x in list(_catalogue_now)
                                        if str(_field(x, "id", "")) == str(_pending_line.get("productId"))), None)
                if _pl_product is None:
                    continue
                if str(_field(_pl_product, "id", "")) in {str(item.productId) for item in _totalled.items}:
                    continue
                _pl_name = str(_field(_pl_product, "name", "") or "")
                _pl_qty = int(_pending_line.get("quantity") or 1)
                _pl_price = None
                if _pending_line.get("variantId"):
                    _pl_variant = next((v for v in (_field(_pl_product, "variants", ()) or ())
                                        if str(_field(v, "id", "")) == str(_pending_line.get("variantId"))), None)
                    if _pl_variant is not None:
                        _pl_price = _field(_pl_variant, "effectivePrice", None)
                if _pl_price is not None:
                    _pending_total += float(_pl_price) * _pl_qty
                    _pending_parts.append((f"{_pl_name} {float(_pl_price):.0f} × {_pl_qty} = "
                                           f"{float(_pl_price) * _pl_qty:.0f} جنيه" if _pl_qty > 1 else
                                           f"{_pl_name} {float(_pl_price):.0f} جنيه") if arabic else
                                          (f"{_pl_name} {float(_pl_price):.0f} × {_pl_qty} = "
                                           f"{float(_pl_price) * _pl_qty:.0f} EGP" if _pl_qty > 1 else
                                           f"{_pl_name} {float(_pl_price):.0f} EGP"))
                    continue
                _pl_prices = [float(v.effectivePrice) for v in (_field(_pl_product, "variants", ()) or ())
                              if _field(v, "effectivePrice", None) is not None
                              and _field(v, "isActive", True) is not False]
                if _pl_prices:
                    _low, _high = min(_pl_prices), max(_pl_prices)
                    _pending_parts.append(((f"{_pl_name} من {_low:.0f} لـ{_high:.0f} جنيه" if _low != _high
                                            else f"{_pl_name} بـ{_low:.0f} جنيه") if arabic else
                                           (f"{_pl_name} from {_low:.0f} to {_high:.0f} EGP" if _low != _high
                                            else f"{_pl_name} at {_low:.0f} EGP")))
            if _pending_parts:
                _recap = _recap + (" و" if arabic else " and ") + (" و".join(_pending_parts) if arabic
                                                                   else " and ".join(_pending_parts))
                _total = _total + Decimal(str(_pending_total))
            reply = f"{_recap}. {_tail}" if _sum.split()[0] in _recap else f"{_recap} — {_sum}. {_tail}"
            from .chat.suggestions import SuggestedOrder
            # The selection the Backend stores must be the product this total is about. Left to the reply it can
            # carry whatever the previous list left there, and a later turn answers from a product she never chose.
            _total_selection = None
            if carried_product is not None:
                _total_selection = SelectionRef(productId=str(getattr(carried_product, "id", "")),
                                                variantId=(str(getattr(carried_variant, "id", ""))
                                                           if carried_variant is not None else None))
            elif len(_totalled.items) == 1:
                _only = _totalled.items[0]
                _total_selection = SelectionRef(productId=str(_only.productId), variantId=str(_only.variantId))
            return finish(intent='PURCHASE_INTENT', requiresReview=False, reply=reply, orderDraft=_totalled,
                          orderCandidate=SuggestedOrder(items=list(cart.items.values()), discountRequest=None).model_dump(mode='json'),
                          confirmedOrder=None, selection=_total_selection)
        return turn
    # A line whose option was just answered has everything but its count: say the price and ask for it.
    if (cart.pending and cart.pending.get('variantId') is not None and cart.pending.get('quantity') is None
            and explicit_quantity(customer_texts[-1] if customer_texts else '') is None):
        _asked = (turn.execution.response.reply or "").strip()
        # The line's own option is out of stock on its record, and the sentence already says so. Asking how many
        # of it she wants asks her to order what the shop cannot send: "شنطة كروشيه شبك صيفي: تمام، الأسود بـ275
        # جنيه (مش متاح دلوقتي) محتاج كام قطعة؟". The question is dropped, not reworded - naming the colour that
        # IS available instead is a sentence in the shop's own voice, and the bot does not write new ones.
        _pending_product = cart.products.get(cart.pending.get('productId'))
        _pending_variant = next((variant for variant in (getattr(_pending_product, "variants", ()) or ())
                                 if str(getattr(variant, "id", "")) == str(cart.pending.get('variantId'))), None)
        # The option that is unavailable is the one SHE asked for this turn, never any line that happens to have
        # a zero-stock variant: "و شنطة شبك بيج" names beige, beige is in stock, and the reply told her beige was
        # gone and then listed beige as available. The named variant decides, and a value she named is never
        # offered back to her as the available one.
        _spoken_choice = normalize(customer_texts[-1] if customer_texts else "")
        _named_choice = next((variant for variant in (getattr(_pending_product, "variants", ()) or ())
                              if getattr(variant, "optionValues", None)
                              and all(normalize(str(value)) in _spoken_choice
                                      for value in variant.optionValues.values())), None)
        _named_stock = getattr(_named_choice, "stockQuantity", None)
        _refused = _named_choice if (_named_stock is not None and _named_stock <= 0) else None
        _unavailable = (_refused is not None
                        or (_named_choice is None and _pending_variant is not None
                            and (getattr(_pending_variant, "stockQuantity", None) or 0) <= 0
                            and any(phrase in _asked for phrase in ("مش متاح دلوقتي", "currently out of stock"))))
        # Only when this turn answered the option question for the line: a message that names another product
        # is that product's turn, and the sentence about this line's options would answer the wrong question
        # ("و شنطة شبك" after a bedsheet size must answer about the bag, not about the sheet's sizes).
        # A closing or a no-match answer is not a half-finished line: "العفو! لو عايز حاجة تانية أنا موجود" with
        # "محتاج كام قطعة؟" welded on it asks her for a count she just said goodbye to.
        _closing = any(phrase in _asked for phrase in ("العفو", "لو عايز حاجة تانية", "لو حبيت تكمل",
                                                       "مش لاقي", "مفيش عندنا", "تحب أنهي", "اختاري"))
        _choice_line = (_out_of_stock_choice_line(_pending_product, _refused, arabic, _spoken_choice)
                        if (_refused is not None and option_answer) else None)
        _reply = (_choice_line or (_asked + (" محتاج كام قطعة؟" if arabic else " How many would you like?")
                  if _asked and "كام قطعة" not in _asked and not _unavailable and not _closing
                  else (turn.execution.response.reply or "")))
        # The lines already on the draft travel with the answer, so the Backend keeps them next to this one.
        _open = _draft_from_cart(cart, slot_texts[-1:] if previous else slot_texts, active if active is not None else _seed)
        if _open is not None and _open.items:
            from .chat.suggestions import SuggestedOrder
            return finish(intent='PURCHASE_INTENT', requiresReview=False, reply=_reply, orderDraft=_open,
                          orderCandidate=SuggestedOrder(items=list(cart.items.values()), discountRequest=None).model_dump(mode='json'),
                          confirmedOrder=None)
        if _asked:
            return finish(intent='PURCHASE_INTENT', requiresReview=False, reply=_reply,
                          orderCandidate=None, orderDraft=None, confirmedOrder=None)
        return turn
    # A line that was just added and still has no option keeps the question that was asked for it: recapping
    # the lines already complete would repeat the first product and hide the one the customer just named.
    if action in {'add', 'replace'} and cart.pending and cart.pending.get('variantId') is None:
        _added = _draft_from_cart(cart, slot_texts[-1:] if previous else slot_texts, active if active is not None else _seed)
        if _added is not None and _added.items:
            # The lines already complete are still sent, so the Backend keeps them next to the new one.
            from .chat.suggestions import SuggestedOrder
            return finish(intent='PURCHASE_INTENT', requiresReview=False,
                          reply=(turn.execution.response.reply or ""), orderDraft=_added,
                          orderCandidate=SuggestedOrder(items=list(cart.items.values()), discountRequest=None).model_dump(mode='json'),
                          confirmedOrder=None)
        return turn
    # A bare "اتنين" finishes the choice without being a slot or an action, and the draft it
    # produced is what a later "the one I picked" resolves against: persist it too.
    _named_quantity = explicit_quantity(re.sub(r"ل[ـ\s]*(\d)", r"\1", customer_texts[-1])) if customer_texts else None
    if (action is None and not any(value is not None for value in current_slots.values())
            and not (cart.items and _named_quantity is not None)):
        return turn
    draft = _draft_from_cart(cart, slot_texts[-1:] if previous else slot_texts, active if active is not None else _seed)
    if draft is None or not draft.items:
        return turn
    # Even a new order after completion/cancellation must advance the watermark.
    if previous:
        draft = draft.model_copy(update={'revision': previous.revision + 1})
    # AI-led checkout: recap what was chosen, then ask for exactly the next missing detail.
    recorded = [label for key, label in (('customerName', 'الاسم'), ('customerPhone', 'الرقم'),
                                         ('shippingAddress', 'العنوان')) if current_slots.get(key)]
    lead = ('تمام، ' + ' و'.join(recorded) + ' اتسجل') if arabic and recorded else None
    reply = _checkout_reply(draft, arabic, recap=True, lead=lead)
    # The line was completed by the count itself (no draft action this turn), so the candidate the Backend
    # persists has to be sent here: it is the same selection, not a new one.
    from .chat.suggestions import SuggestedOrder
    candidate = SuggestedOrder(items=list(cart.items.values()), discountRequest=None).model_dump(mode='json')
    return finish(intent='PURCHASE_INTENT', requiresReview=False, reply=reply, orderDraft=draft,
                  orderCandidate=candidate, confirmedOrder=None)


async def execute_supplied_conversation(body,token,data,interpreter,responder,settings):
    scope=ExpectedScope(business_id=body.businessId,customer_id=body.customerId,conversation_id=body.conversationId)
    bounded=RequestProductData(data,scope,token)
    # Deterministic replay reuses exactly the existing selection/cancel/topic
    # behavior. No historical assistant claims, prompts or model IDs are replayed.
    replay=ChatSession(bounded,scope,ConversationInterpreter(settings=settings),NaturalResponder(None,settings))
    seen=set()
    hard_rule=declines_selection(body.message) or is_pure_confirmation(body.message) or any(
        intent in {Intent.GREETING,Intent.THANKYOU} for intent in route_current_inquiry(body.message).intents)
    if body.historyStatus == "complete" and not hard_rule and not product_anchors(body.message):
        for row in body.history:
            if row.senderType != "CUSTOMER" or row.id == body.messageId or row.id in seen:
                continue
            seen.add(row.id)
            turn=await replay.send(row.content,context_token=token,message_id=row.id)
            check_authorization(turn.execution)
    # Earlier prices are deliberately absent from supplied history semantics.
    # Always show the current price on canonical purchase enquiries rather than
    # implying the customer's previous quote still applies.
    session=ChatSession(bounded,scope,interpreter,responder,initial_selection=replay.selection,repeat_current_price=True)
    turn=await session.send(body.message,context_token=token,message_id=body.messageId)
    check_authorization(turn.execution)
    return turn


_SIZE_ANSWER=re.compile(r"^(?:مقاس\s*)?(?:\d{1,3}\s*[x×*]\s*\d{1,3}|xs|s|m|l|xl|xxl|\d{2,3}|صغير|وسط|كبير|صغيرة|كبيرة|وسطاني)$",re.I)


def _explicit_instruction(text):
    """A message that already says what it wants: an add, a quantity, a colour or a size answer.

    Such a turn is answered from the customer's own words; turning it into "which product do you mean?"
    is the one thing that loses the order they were building.
    """
    from .chat.suggestions import draft_action
    from .data.search import mentioned_colors
    if draft_action(text) in {'add','set','replace','remove','confirm','abandon','clear','review'}:
        return True
    spoken=normalize(text)
    # An explicit quantity edit ("خليهم 3", "set it to 2") rather than a number that happens to be a word
    # ("that one"): the customer is naming the change they want.
    if _QUANTITY_CUE.search(spoken) and extract_entities(re.sub(r"ل[ـ\s]*(\d)", r"\1", text)).quantity is not None:
        return True
    if mentioned_colors(text):
        return True
    return bool(_SIZE_ANSWER.fullmatch(spoken.strip()))


# The catalogue's option values are Arabic and a franco or English customer answers in Latin letters: "vanilla"
# to "which scent?" is an answer, not a new product search. Only the values this shop actually records are listed.
_OPTION_ALIASES = {"vanilla": "فانيليا", "cinnamon": "قرفة", "lavender": "لافندر", "lavander": "لافندر",
                   "beige": "بيج", "black": "أسود", "aswad": "أسود", "white": "أبيض", "abyad": "أبيض",
                   "yellow": "أصفر", "asfar": "أصفر", "green": "أخضر", "akhdar": "أخضر", "brown": "بني",
                   "bony": "بني", "off white": "أوف وايت", "offwhite": "أوف وايت"}
# Size words are deliberately absent: a size is answered by the size path, which knows the declared dimensions,
# and mapping "large" to a size value here turned a size answer into a quantity answer.


def _with_option_aliases(text):
    """The message plus the Arabic option values any Latin option word in it stands for."""
    spoken = normalize(text)
    extra = [arabic for latin, arabic in _OPTION_ALIASES.items() if latin in spoken.lower()]
    return spoken + (" " + " ".join(extra) if extra else "")


def _names_an_option(text, product):
    """The message names one of the option values the product in view actually declares."""
    if product is None:
        return False
    spoken=_with_option_aliases(text)
    return any(normalize(value) and normalize(value) in spoken
               for values in (product.options or {}).values() for value in values)


def _variant_matching(selection):
    """The one variant of the product in view whose options the customer named, else None."""
    product = selection.products[0] if selection.products else None
    if product is None or not selection.options:
        return None
    wanted = {str(key): str(value) for key, value in selection.options}
    found = [variant for variant in getattr(product, "variants", ())
             if {str(k): str(v) for k, v in variant.optionValues.items()} == wanted]
    return found[0] if len(found) == 1 else None


# A quantity word is a quantity: "قطعة" is one piece, "قطعتين" is two, and "حبة" is how she says a piece.
_QUANTITY_WORD_COUNT = {"قطعة": 1, "قطعه": 1, "قطع": 1, "حبة": 1, "حبه": 1, "واحدة": 1, "واحده": 1, "واحد": 1,
                        "قطعتين": 2, "قطعتان": 2, "حبتين": 2, "حبتان": 2, "اتنين": 2, "اثنين": 2, "تنين": 2,
                        "تلاتة": 3, "تلاته": 3, "ثلاثة": 3, "اربعة": 4, "أربعة": 4, "خمسة": 5, "خمسه": 5,
                        "ستة": 6, "سته": 6, "سبعة": 7, "سبعه": 7, "تمانية": 8, "ثمانية": 8, "تسعة": 9, "تسعه": 9,
                        "عشرة": 10, "عشره": 10}


def _quantity_word(text):
    """The count a bare quantity word carries, ignoring an option word beside it ("قطعتين بيج" is two)."""
    spoken = normalize(text or "").strip()
    if not spoken or re.search(r"[^\w\s\u0600-\u06FF]", spoken):
        return None
    for word in spoken.split():
        if word in _QUANTITY_WORD_COUNT:
            return _QUANTITY_WORD_COUNT[word]
    return None


def _bare_quantity(text):
    """The quantity in a message that is only a quantity ("3", "اتنين", "قطعة", "قطعتين بيج"), else None."""
    spoken=normalize(text).strip()
    if not spoken or re.search(r"[^\w\s\u0600-\u06FF]", spoken):
        return None
    words=spoken.split()
    if len(words) > 3:
        return None
    named=extract_entities(re.sub(r"ل[ـ\s]*(\d)", r"\1", text)).quantity
    if named is None:
        # "قطعة" and "حبة" are pieces, not product names: a count word the number reader does not know yet.
        named = _quantity_word(text)
    if named is None or not 1 <= named <= 100:
        return None
    # A number that is part of a phone number or a size is not a quantity.
    if re.fullmatch(r"\+?[\d\s\-()]{7,20}", text.strip()) or _SIZE_ANSWER.fullmatch(spoken):
        return None
    return named


_COUNT_WORDS_ONLY = frozenset({"واحد", "واحده", "واحدة", "اتنين", "اثنين", "تنين", "تلاته", "ثلاثه", "ثلاثة",
                                "اربعه", "أربعة", "خمسه", "خمسة", "سته", "ستة", "سبعه", "سبعة", "تمانيه",
                                "ثمانية", "تسعه", "تسعة", "عشره", "عشرة", "قطعه", "قطعة", "قطع", "حبة", "حبه",
                                "حبتين", "حبتان", "قطعتين", "قطعتان"})


def _option_words(product):
    """Every option value the product's variants carry, so "قطعتين بيج" reads as a count plus a colour."""
    words = set()
    for variant in (getattr(product, "variants", ()) or ()):
        for value in (getattr(variant, "optionValues", {}) or {}).values():
            said = normalize(str(value)).strip()
            if said:
                words.add(said)
    return words


def _only_a_count(text, options=()) -> bool:
    """True when the message carries nothing but a count ("اتنين", "٢", "2 pieces").

    A count is the answer to the quantity question for the line in play. It is never a product search, and it
    must not depend on a provider reading it: "اتنين" cost her a semantic-search rejection and a lost line.
    """
    from .nlu import normalize as _normalize
    said = _normalize(text or "").strip()
    if not said:
        return False
    words = said.split()
    if len(words) > 3:
        return False
    # "قطعتين بيج" is a count and the option she wants, not a product search: the option words of the line in
    # play may sit beside the count.
    _options = {str(option).strip() for option in options if str(option).strip()}
    if all(word.isdigit() or word in _COUNT_WORDS_ONLY or word in _options for word in words):
        return True
    return False


async def _selection_from_request(body,bounded,scope,token):
    """(product, option values, shown products) from the selection the Backend already sent."""
    try:
        from uuid import UUID
        carried=body.lastSelection
        if carried is None:
            return None
        if not isinstance(carried,SelectionRef):
            # A request body that was not validated into the contract type (offline harnesses) still
            # describes the same selection.
            carried=SelectionRef.model_validate(carried)
        # An ordinal ("التاني", "the second one") points at one product in the list the last answer showed.
        # Read that one, not the whole list: one scoped read answers the turn and the request budget stays small.
        wanted=str(carried.productId)
        index=ordinal_index(body.message)
        listed=[str(value) for value in (carried.shownProductIds or [])]
        if index is not None and listed and -len(listed) <= index < len(listed):
            wanted=listed[index]
        product=await bounded.get_product_details(UUID(wanted),scope=scope,context_token=token)
        if product.envelope is None:
            return None
        options=()
        variant_row=None
        if carried.variantId is not None and wanted == str(carried.productId):
            variant=await bounded.get_variant_details(UUID(str(carried.productId)),UUID(str(carried.variantId)),
                                                      scope=scope,context_token=token)
            if variant.envelope is not None:
                variant_row=variant.envelope.data
                options=tuple(variant_row.optionValues.items())
        return product.envelope.data,options,(),variant_row
    except Exception as error:
        _log_failure('selection_from_request',error)
        return None


async def _previous_selection(body, bounded, scope, token):
    """(productId, variantId) the bot itself put in front of her on the previous reply, or None.

    The Backend keeps no selection of its own: what it reports as lastSelection is the selection recorded on the
    previous AI reply. Reading it is therefore the only way to know what she already chose.
    """
    try:
        from uuid import UUID
        page = await bounded.get_conversation_history(UUID(str(body.conversationId)), 1, 0, scope=scope,
                                                      context_token=token,
                                                      before_message_id=UUID(str(body.messageId)))
        if page.status not in {RetrievalStatus.AVAILABLE, RetrievalStatus.EMPTY, RetrievalStatus.PARTIAL}:
            return None
        carried = page.envelope.data.lastSelection if page.envelope is not None else None
        if carried is None:
            return None
        return (str(getattr(carried, "productId", "") or ""),
                str(carried.variantId) if getattr(carried, "variantId", None) else None)
    except Exception as error:
        _log_failure('previous_selection', error)
        return None


async def _carry_the_variant(turn, body, bounded, scope, token):
    """A turn that keeps the product must not drop the size she already chose.

    HO-13: "ليه الكلام ده كله مش فاهمة" answered about the same bed sheet with variantId null, and because the
    Backend only ever reports the previous reply's selection, every bill turn after it had no size at all. The
    variant she picked survives a turn that does not re-resolve it.
    """
    selection = getattr(turn.response, "selection", None)
    if selection is None or getattr(selection, "variantId", None) is not None:
        return turn
    product_id = str(getattr(selection, "productId", "") or "")
    if not product_id:
        return turn
    # A turn that replaces, removes or clears is not continuing the line: she is changing it. "خلاص غيرها خليها
    # الملونة" named a different product, the turn mis-resolved it to the same one, and carrying the brown variant
    # across it confirmed the item she had just rejected. The gate is on her own message, not on an inference.
    # The cost is the safe direction: a replace turn that fails to re-resolve the option loses the size and she is
    # asked for it again, rather than having an option she did not choose confirmed for her.
    if draft_action_safe(getattr(body, "message", "") or "") in {'replace', 'remove', 'clear'}:
        return turn
    previous = await _previous_selection(body, bounded, scope, token)
    if not previous or previous[0] != product_id or not previous[1]:
        return turn
    return replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
        update={"selection": selection.model_copy(update={"variantId": previous[1]})})))


# Turns that need a product they were not given: a total or a bill, an option answer, a detail that belongs to the
# line in view. The carried selection was only read when the message looked like a buy request, so on a bill turn
# it was always None and every answer that depended on it answered as if no product were on the table.
_NEEDS_A_PRODUCT = re.compile(r"(?:ال)?(?:إجمالي|اجمالي)|الحساب|فاتوره|فاتورة|كام\s*(?:بقى|بقي|بقا)|كام الكل|"
                              r"\btotal\b|\bbill\b|(?:ال)?(?:لون|مقاس|الوان|ألوان)|\bsize\b|\bcolou?r\b", re.I)


def _needs_the_product_in_view(text):
    """True when the turn cannot be answered without knowing which product is on the table."""
    said = normalize(text or "")
    return bool(_NEEDS_A_PRODUCT.search(said))


async def _carried_selection(body,bounded,scope,token):
    """(product, option values) the bot last put in front of this customer, or None.

    Persisted conversation state, so the answer never depends on replaying history in order.
    """
    from .pipeline.evidence_planner import _wants_to_buy
    if not (_wants_to_buy(body.message) or _needs_the_product_in_view(body.message)):
        return None
    try:
        from uuid import UUID
        page=await bounded.get_conversation_history(UUID(str(body.conversationId)),1,0,scope=scope,
                                                   context_token=token,before_message_id=UUID(str(body.messageId)))
        if page.status not in {RetrievalStatus.AVAILABLE,RetrievalStatus.EMPTY,RetrievalStatus.PARTIAL}:
            return None
        carried=page.envelope.data.lastSelection if page.envelope is not None else None
        if carried is None:
            return None
        product=await bounded.get_product_details(UUID(str(carried.productId)),scope=scope,context_token=token)
        if product.envelope is None:
            return None
        options=()
        if carried.variantId is not None:
            variant=await bounded.get_variant_details(UUID(str(carried.productId)),UUID(str(carried.variantId)),
                                                      scope=scope,context_token=token)
            if variant.envelope is not None:
                options=tuple(variant.envelope.data.optionValues.items())
        return product.envelope.data,options
    except Exception as error:
        _log_failure('carried_selection',error)
        return None


# A reply that gives up, or asks the same thing again, is an unproductive turn: it moves the conversation
# nowhere. Three of them in a row are not another apology - they are the owner's turn.
# The give-up wordings this shop actually sends, taken from live replies: the off-topic redirect, the
# "I cannot help with that" line, and the "I would not know" line are three different sentences.
_UNPRODUCTIVE_REPLY = re.compile(r"مش لاقي|مش هقدر|مش قادر|مش هعرف|مقدرش|مش حاجه اقدر|اقدر اساعدك"
                                 r"|بره شغلي|شغلي هنا|معرفش اجاوب|مش هقدر افيدك|سؤال بعيد عن المتجر"
                                 r"|مش هعرف اجاوبك|مش هينفع اساعدك"
                                 r"|couldn.t find|can.t find|cannot help|can not help|not find|outside my job"
                                 r"|هحوّلك لصاحب المحل|هحولك لصاحب المحل"
                                 r"|مفيش مشكله|مفيش مشكلة|مفيش حاجه تانيه|مفيش حاجة تانية")
_CLARIFY_REPLY = re.compile(r"تقصد أنهي منتج|ممكن توضحلي|which product|could you clarify"
                            r"|خدت بالي|تحب أساعدك في حاجة معينة|أوصفلك أنهي منتج")
# Complaints about the bot itself: its replies, their consistency, its understanding, its repetition. These are
# about the service, never about a product, so they must not reach a catalogue search.
_BOT_COMPLAINT = re.compile(r"(?:الرد|ردك|ردودك|رسايلك|اجوبتك|أجوبتك|كلامك|ردود)"
                            r"[^.؟?!\n]{0,40}(?:مش|مش|غير|متناسق|مفهوم|واضح|مظبوط|صح|غلط)"
                            r"|مش\s*متناسق|بتكرر|بتعيد|بتتكلم مع نفسك|مش فاهمني|مش فاهمه|مش بتفهم|مش بتفهمني"
                            r"|your replies|you (?:do not|don.t) understand|not consistent|you repeat"
                            # An insult is a complaint: "انت غبي على فكره" was answered with a product search.
                            r"|(?:^|\s)(?:انت|انتي|أنت|أنتي)\s+(?:غبي|غبيه|غبية|عبيط|عبيطه|عبيطة|حمار|فاشل|فاشله|فاشلة|تافه|تافهه|تافهة)"
                            r"|\b(?:stupid|idiot|dumb|useless|moron)\b"
                            # She is asking for the complaint itself: "عايزه اعمل شكوى" got "قوليلي إيه المشكلة".
                            r"|(?:^|\s)(?:شكوي|شكوه|اشتكي|هشتكي|بلاغ|اشكيكم)"
                            # The bot got a detail of her order wrong and she is telling it so.
                            r"|(?:كتبت|كتبتي|حطيت|حطيتي|سجلت|سجلتي|انت\s+كاتب)[^.؟?!\n]{0,25}(?:غلط|مش\s*صح)"
                            r"|(?:الاسم|العنوان|الرقم|الطلب|السعر|الكمية)[^.؟?!\n]{0,15}(?:غلط|مش\s*صح)", re.I)


# The two product classes the owner answers herself: a product the shop does not have, and one whose price is
# not recorded. The composed reply is the signal - these are the shop's own not-found and no-price sentences.
_NOT_IN_CATALOGUE = re.compile(r"مش لاقي حاجة في المتجر|مش لاقي المنتج ده في المتجر|مش لاقي المنتج|"
                               r"مفيش منتج بالاسم ده|مش متاح للبيع|غير متوفر|"
                               r"couldn.t find|could not find|not in the store|not (?:currently )?for sale", re.I)
# The price sentence is about a price: a bare "Unspecified" is a variant's empty option value, not a missing
# price, and matching it turned the stock-refusal line into a handoff.
_NO_PRICE = re.compile(r"سعر[^.؟!\n]{0,30}مش (?:مؤكد|محدد|متوفر)|(?:السعر|سعره|سعرها)[^.؟!\n]{0,20}غير (?:مؤكد|محدد|متوفر)|"
                       r"price[^.؟!\n]{0,25}not (?:confirmed|recorded|specified|available)", re.I)


# The shop's own sentences for the two product classes, and the signal that the customer is pressing on the same
# thing again: a second attempt is a real question about it, never a plain "تمام" or a thank-you.
# The shop's two sentences, and they behave differently: a price that is not recorded is the owner's to confirm,
# so it hands over at once; a product that is not sold is answered once and only hands over if she presses.
_NO_PRICE_LINE = "سعر المنتج ده مش متوفر حالياً، وصاحب المحل هو اللي يأكدلك السعر."
_NOT_SOLD_LINE = "المنتج ده غير متوفر حالياً."
# Replies that answer nothing: a question back, or the shop saying it does not have the information.
_UNCLEAR = re.compile(r"تقصد أنهي منتج|مش لاقي|معنديش معلومة|مش متأكد|Which product|couldn.t find", re.I)
# Substring matching, not word boundaries: Arabic suffixes ("موجودة", "بتاعتها") carry the word and \b does not
# fire inside them, which is why "طيب موجودة؟" was never read as a second attempt.
_SECOND_ATTEMPT = re.compile(r"بكام|كام|السعر|سعره|سعرها|موجود|متاح|متوفر|ليه|ازاي|إزاي|تاني|تانى|برضو|برضه|"
                             r"مش فاهم|مش فاهمة|يعني|price|how much|available|still|again", re.I)


def _a_second_attempt(text) -> bool:
    """A real second attempt at the same thing: a question or a push, never a plain acknowledgement."""
    said = (text or "").strip()
    if not said or len(said.split()) > 12:
        return False
    return bool(_SECOND_ATTEMPT.search(normalize(said)))


def _family_matches(text, catalogue):
    """The catalogue products whose name shares a real term with what she said.

    "إسورة خرز" fits two bracelets and "الشنطة الكروشيه" two bags: those are a family, and the answer is to name
    that family with its prices and ask which one - never to describe the unrelated product in view.
    """
    try:
        from .data.search import search_terms
        said = {term for term in search_terms(text or "") if len(term) >= 3}
        if not said:
            return []
        scored = []
        for product in catalogue or ():
            name = str(getattr(product, "name", "") or "")
            shared = said & {term for term in search_terms(name) if len(term) >= 3}
            if shared:
                scored.append((len(shared), product))
        if not scored:
            return []
        # The family is the products that share the most with what she said: "الشنطة الكروشيه" shares two terms with
        # the bags and only one with the crochet bed sheet, and the bed sheet is not part of that family.
        best = max(score for score, _ in scored)
        return [product for score, product in scored if score == best]
    except Exception:
        return []


def _family_line(products, arabic: bool = True) -> str:
    """Those products with their prices, then the one question that moves the turn on."""
    parts = []
    for product in list(products)[:4]:
        name = str(getattr(product, "name", "") or "")
        price = getattr(product, "basePrice", None)
        if price is not None:
            parts.append(f"{name} بـ{price} جنيه" if arabic else f"{name} at {price} EGP")
        else:
            parts.append(name)
    lead = "عندنا: " if arabic else "We have: "
    ask = " تقصد أنهي واحد؟" if arabic else " Which one do you mean?"
    return lead + " / ".join(parts) + "." + ask


# The shape of a message that is asking about a product, used to keep a one-word catalogue name ("محمد") from
# resolving on a message that merely mentions the word.
_PRODUCT_QUERY_SHAPE = re.compile(r"بكام|كام|السعر|سعر|عندك|عندكم|منتج|منتجات|متاح|متوفر|عايز|عايزة|اشتري|اطلب|price|how much|available|product", re.I)
# A stock refusal answers a quantity statement about that line, never a turn that is filling another slot.
_STOCK_QUANTITY_HINT = re.compile(r"[0-9٠-٩]|قطعة|قطعتين|قطع|كمية|اتنين|واحد|تلات|أربع|خمس|quantity", re.I)


def _stock_refusal_fits(message, short) -> bool:
    """True when the message is a count for that line (or names it), not a name, phone or address being filled."""
    try:
        said = normalize(message or "").strip()
        if not said:
            return False
        name = normalize(str(getattr(short.get("product"), "name", "") or ""))
        if name and name in said:
            return True
        if len(said.split()) > 4:
            return False
        if re.search(r"[0-9٠-٩]{8,}", said):
            return False
        return bool(_STOCK_QUANTITY_HINT.search(said))
    except Exception:
        return True


# A definition question ("ايه هي المكرمية؟") is not a request for the family list: it asks what the craft is.
_DEFINITION_Q = re.compile(r"ايه هي|ايه هو|إيه هي|إيه هو|يعني ايه|يعني إيه|بتتعمل ازاي|ازاي بتتعمل|what is|what are", re.I)
# "في حاجه غيرها" asks for what was not shown yet, and the answer keeps the remainder wording.
_REMAINDER_Q = re.compile(r"حاجه غيرها|حاجة غيرها|حاجه تانية|حاجة تانية|حاجه تانيه|اي تاني|إيه تاني|ايه تاني|فيه غيرها|في غيرها|حاجه كمان|حاجة كمان", re.I)

_AVAILABILITY_CLAIM = re.compile(r"متاح|متاحة|متوفر|متوفرة|موجودة|available", re.I)


def _in_stock(product) -> bool:
    """True when the catalogue records stock for at least one sellable variant of this product."""
    variants = list(getattr(product, "variants", ()) or ())
    if not variants:
        return False
    for variant in variants:
        if getattr(variant, "isActive", True) is False:
            continue
        if not getattr(variant, "trackInventory", False):
            return True
        if (getattr(variant, "stockQuantity", 0) or 0) > 0:
            return True
    return False


# The availability guard at the end of execute_conversation has its own local called _in_stock, which made a call
# to this function raise UnboundLocalError there and the guard never ran: call it through this alias instead.
_product_in_stock = _in_stock


async def _option_value_matches_with_variants(text, products, bounded, scope, token):
    """(product, variant) pairs whose recorded option value she just named, reading the variants first.

    The catalogue sample a turn works from carries the products without their variants, so "عايزه الاوف وايت" had
    nothing to attach to and came back as a list of unrelated products. The variants are read for the products in
    view (at most five) before the value is matched.
    """
    said = normalize(text or "")
    if not said:
        return []
    local = _option_value_matches(text, products)
    if local:
        return local
    hits = []
    for product in list(products or ())[:5]:
        product_id = getattr(product, "id", None)
        if product_id is None:
            continue
        try:
            outcome = await bounded.get_product_variants(product_id, 20, 0, scope=scope, context_token=token)
        except Exception:
            continue
        envelope = getattr(outcome, "envelope", None)
        items = list(getattr(getattr(envelope, "data", None), "items", ()) or ())
        for variant in items:
            for value in (getattr(variant, "optionValues", {}) or {}).values():
                folded = normalize(str(value or ""))
                if len(folded) >= 3 and folded not in _EMPTY_OPTION_VALUES and folded in said:
                    hits.append((product, variant))
                    break
    return hits


def _option_value_matches(text, catalogue):
    """(product, variant) pairs whose recorded option value she just named, best match first."""
    said = normalize(text or "")
    if not said:
        return []
    out = []
    for product in catalogue or ():
        for variant in (getattr(product, "variants", ()) or ()):
            for value in (getattr(variant, "optionValues", {}) or {}).values():
                folded = normalize(str(value or ""))
                if len(folded) >= 3 and folded not in _EMPTY_OPTION_VALUES and folded in said:
                    out.append((product, variant))
                    break
    return out


def _asks_a_price(text) -> bool:
    return bool(re.search(r"بكام|كام|السعر|سعره|سعرها|price|how much", normalize(text or "")))


def _bot_complaint(text) -> bool:
    # A remark about how the bot answers ("الرد مش متناسق مع اخر رساله دايما صح؟") is a question to the assistant,
    # not a complaint about the shop: handing it to the owner is an answer nobody asked for.
    if _BOT_META_REMARK.search(normalize(text or "")):
        return False
    return bool(_BOT_COMPLAINT.search(normalize(text or "")))


_HANDOVER_LINE = "هحوّلك لصاحب المحل، وهو هيرد عليك هنا بنفسه."
# The promise in every form the model writes it: the shop's own line, and the "معلش، عندنا مشكلة صغيرة" one.
_ADDRESS_HINT = re.compile(r"شارع|برج|مدخل|الدور|عمارة|شقة|القاهرة|القاهره|الجيزة|الجيزه|عباسية|عباسيه|المعادي|الدقي|مدينة نصر|الهرم|فيصل|شبرا", re.I)
_ORDER_REQUEST = re.compile(r"اعمل (?:ا|أ)وردر|(?:ا|أ)عمل (?:ا|أ)وردر|اطلب|أطلب|اشتري|أشتري|عايزه أطلب|عايز أطلب", re.I)
_HANDOVER_PROMISE = re.compile(r"هحوّلك|هحولك|هحوّلك لصاحب المحل|هيشوف رسالتك|هيشوف رسالتك ويرد عليك|"
                               r"will transfer you|transfer you to the (?:shop|owner)", re.I)

# The shop owner's own words for the two questions that are about the assistant itself. Used verbatim: she wrote
# them, and the sentence a customer reads about the bot is hers to choose.
_BOT_IDENTITY_LINE = "معنديش اسم، أنا المساعد بتاع المحل. تحب أوريك المنتجات اللي عندنا؟"
_BOT_IDENTITY_OFFER = "معنديش اسم، أنا المساعد بتاع المحل"
_BOT_CAPABILITY_LINE = "أوريك المنتجات والأسعار والمتاح، وأساعدك تختار، وأجهزلك الطلب، وأوصلك لصاحب المحل."
# "اسمي ايه؟" is a question; "اسمي منة" is her giving the name, and that stays a name. The question form is the
# only thing answered with the identity line.
_BOT_IDENTITY_Q = re.compile(r"(?:^|\s)(?:اسمي|اسمى|الاسم بتاعي|اسمك)\s*(?:ايه|ايه\b)|تعرف\s+اسمي|عرف\s+اسمي|"
                             r"انت\s+مين|انتي\s+مين|مين\s+انت")
_BOT_CAPABILITY_Q = re.compile(r"(?:بتعرف|تعرف|بتعرفوا|بتقدرو?|تقدرو?)\s+(?:تعمل|تعملوا|تساعد|تساعدوا|تساعدني)|"
                               r"(?:بتعمل|تعمل)\s+(?:ايه|ايه\b)")


def _field(product, name, default=None):
    """One reader for both shapes a product arrives in: a model from the backend, or the plain dict the
    offline harness serves. Without it a filter reads `isActive` off a dict, gets the default, and lets a
    deactivated product into a list."""
    if isinstance(product, dict):
        return product.get(name, default)
    return getattr(product, name, default)


def _list_source(products) -> list:
    """THE one product source for every list the customer sees.

    A product she cannot buy is never in it: the backend page returns inactive rows (a deactivated product was
    listed to a customer one turn after the same bot said it could not find it), and a list that contradicts the
    search in the same conversation is worse than any wording problem. The budget answer and the "talk about
    another product" answer both read this, so the two can never show different sets.
    """
    kept: list = []
    for product in products or ():
        if not _field(product, "isActive", True):
            continue
        if _field(product, "trackInventory", False) and (_field(product, "stockQuantity", 0) or 0) <= 0:
            continue
        if any(str(_field(product, "id", "")) == str(_field(other, "id", "")) for other in kept):
            continue
        kept.append(product)
    return kept


def _unproductive_reply(text) -> bool:
    """True when the reply gives up on the customer: the give-up wording, or a handover already made."""
    from .nlu import normalize as _normalize
    return bool(_UNPRODUCTIVE_REPLY.search(_normalize(text or "")))


def _clarify_reply(text) -> bool:
    """True when the reply only asks her to say again what she already said."""
    from .nlu import normalize as _normalize
    return bool(_CLARIFY_REPLY.search(_normalize(text or "")))


def _last_ai_reply(prepared) -> str:
    for message in reversed(getattr(prepared, "messages", ()) or ()):
        if str(getattr(message, "sender_type", getattr(message, "senderType", "")) or "").upper() in {"AI", "ASSISTANT", "BOT"}:
            return str(getattr(message, "content", "") or "")
    return ""


def _repeats_the_last_question(current, prepared) -> bool:
    """A clarify that asks exactly what the assistant already asked is a stuck turn, not a new question."""
    from .nlu import normalize as _normalize
    last = _normalize(_last_ai_reply(prepared) or "").strip()
    return bool(last) and _clarify_reply(current) and _normalize(current or "").strip() == last


def _normalize_text(text) -> str:
    from .nlu import normalize as _normalize
    return _normalize(text or "").strip()


def _unproductive_run(prepared) -> int:
    """How many unproductive replies the assistant ended the conversation with, read from the stored history.

    The request carries nothing but the last selection, so this cannot live in memory between turns: the count
    comes from the history the turn already loaded. A handover line keeps the run alive, so a conversation that
    was handed over never slides back to "I cannot help" on the next turn.
    """
    if prepared is None:
        return 0
    run = 0
    previous = ""
    for message in reversed(getattr(prepared, "messages", ()) or ()):
        sender = str(getattr(message, "sender_type", getattr(message, "senderType", "")) or "").upper()
        if sender not in {"AI", "ASSISTANT", "BOT"}:
            continue
        content = str(getattr(message, "content", None) or "")
        if _unproductive_reply(content):
            run += 1
        elif _clarify_reply(content) and previous and _normalize_text(content) == previous:
            # The same question a second time is not progress: she answered it and got it back.
            run += 1
        else:
            break
        previous = _normalize_text(content)
    return run


_INVALID_CHOICE = re.compile(r"الاختيار ده مش موجود|choice is not available|couldn't find that choice")
def _review_reason_now():
    """A review flag always carries a reason: a flag the owner cannot explain is worse than no flag."""
    return None  # replaced below by the closure that reads the turn


# A message that asks for a price and nothing else. Deliberately a closed set: a wider trigger answered a colour
# question ("عندكم ألوان تانية في شنطة عباد الشمس؟") with a price and dropped the colours.
_PRICE_ONLY = re.compile(r"^(?:(?:و|طب|طيب|تمام|خلاص|لا|لأ)\s+)?"
                         r"(?:بكام|بكم|كام|السعر|سعره|سعرها|how\s*much(?:\s*is\s*it)?|price|cost)"
                         r"(?:\s+(?:بقى|بقا|بس|كده|ده|دي|منه|منها|please|it))?$")


def _price_only_answer(turn, body, catalogue):
    """A price question and nothing else answers for the item already chosen, with its price.

    It re-opened the option list instead: after the hanger was confirmed at 450, "بكام" came back with both sizes
    and "تحب أنهي المقاس", asking her to choose again what she had just chosen.
    """
    said = normalize(body.message).strip(" ؟?.")
    if not _PRICE_ONLY.match(said):
        return turn
    response = turn.execution.response
    selection = getattr(response, "selection", None)
    product_id = str(getattr(selection, "productId", "") or "")
    variant_id = str(getattr(selection, "variantId", "") or "")
    if not product_id:
        return turn
    product = next((item for item in (catalogue or ()) if str(getattr(item, "id", "")) == product_id), None)
    if product is None:
        return turn
    name = str(getattr(product, "name", "") or "")
    variant = next((item for item in (getattr(product, "variants", ()) or ())
                    if variant_id and str(getattr(item, "id", "")) == variant_id), None)
    _all_variants = list(getattr(product, "variants", ()) or ())
    if variant is None:
        # A price with no variant chosen is only answerable when there is one choice. On a product with several,
        # quoting the base price states a figure for a size or colour she has not picked - the wrong-price class.
        if len(_all_variants) == 1:
            variant = _all_variants[0]
        elif len(_all_variants) > 1:
            return turn
    price = getattr(variant, "effectivePrice", None) if variant is not None else None
    label = (_variant_label(getattr(variant, "optionValues", {}) or {}, with_keys=False)
             if variant is not None else "")
    if price is None:
        price = getattr(product, "basePrice", None)
    if price is None:
        return turn
    ar = _reply_language(body.message) == "ar"
    line = (f"{name}" + (f" ({label})" if label else "") + f" بـ{float(price):.0f} جنيه." if ar
            else f"{name}" + (f" ({label})" if label else "") + f" is {float(price):.0f} EGP.")
    line += (" محتاج كام قطعة؟" if ar else " How many would you like?")
    return replace(turn, execution=replace(turn.execution, response=response.model_copy(
        update={"reply": line, "requiresReview": False})))


def _out_of_stock_choice_line(product, variant, arabic, said=""):
    """The shop's own sentence for an option it cannot send.

    The words are already in the catalogue answer for a value the product does not declare: "الاختيار ده مش
    موجود عندنا", then "المتاح: ...", then "تحب أنهي واحد؟". An option with no stock left is the same answer in
    the only sense a customer cares about, so the same sentence is reused verbatim - nothing new is written.
    Returns None when it cannot name a value that is actually available: then the sentence the renderer built
    stands, and no question is asked.
    """
    if product is None or variant is None:
        return None
    name = str(_field(product, "name", "") or "")
    settled = dict(_field(variant, "optionValues", {}) or {})
    options = _field(product, "options", {}) or {}
    variants = list(_field(product, "variants", ()) or ())
    shown = []
    for key, values in options.items():
        rest = []
        for value in values:
            if str(value) == str(settled.get(key, "")):
                continue
            # The value she named is the one that is gone: it is never listed as available in the same sentence.
            if said and normalize(str(value)) in said:
                continue
            match = next((candidate for candidate in variants
                          if str((_field(candidate, "optionValues", {}) or {}).get(key, "")) == str(value)), None)
            if (match is None or _field(match, "isActive", True) is False
                    or _field(match, "effectivePrice", None) is None):
                continue
            if _field(match, "trackInventory", False) is True and (_field(match, "stockQuantity", 0) or 0) <= 0:
                continue
            rest.append(str(value))
        if rest:
            shown.append(f"{key}: {'، '.join(rest)}")
    if not shown:
        return None
    if arabic:
        return f"{name}: الاختيار ده مش موجود عندنا. المتاح: {'؛ '.join(shown)}. تحب أنهي واحد؟"
    return (f"{name}: That option isn't available here. Available: {'; '.join(shown)}. "
            f"Which one would you like?")


def _count_question_after_a_choice(turn, body):
    """A chosen variant leaves one thing to ask: the count. A confirmation with no next question leaves her stuck."""
    response = turn.execution.response
    reply = (response.reply or "").strip()
    selection = getattr(response, "selection", None)
    if not reply or not getattr(selection, "variantId", None):
        return turn
    if "؟" in reply or "?" in reply or len(reply) > 220:
        return turn
    if re.search(r"اسمك|رقم موبايلك|الفرع|العنوان|summary|ملخص", reply):
        return turn
    # The option she picked is out of stock on its record, and the sentence already says so. Asking how many of
    # it she wants asks her to order what the shop cannot send: "شنطة كروشيه شبك صيفي: تمام، الأسود بـ275 جنيه
    # (مش متاح دلوقتي) محتاج كام قطعة؟". The question is dropped, not reworded - naming the colour that IS
    # available instead is a sentence in the shop's own voice, and the bot does not write new ones.
    _unavailable = any(phrase in reply for phrase in ("مش متاح دلوقتي", "currently out of stock"))
    if _unavailable:
        return turn
    # Not every reply that stops without a question is a confirmation of the line. A no-match answer, a closing,
    # and a reply that still asks her to choose an option are not: the count question welded onto them asks her to
    # order the product the shop just said it does not have, or to give a count before she has picked a colour.
    # A registered order and the one word that registers it are answers of their own: appending "how many?"
    # to "your order is registered" or to "reply «confirm»" re-opens an order she has already placed.
    _not_a_confirmation = ("مش لاقي", "مفيش عندنا", "مش قادر أتحقق", "تقصد أنهي منتج", "اختاري منتج",
                           "العفو", "لو عايز حاجة تانية", "لو حبيت تكمل",
                           "اختاري", "تحب أنهي", "يناسبك", "اللون اللي", "المقاس اللي",
                           "تم تسجيل طلبك", "طلبك مسجل", "ابعت «أكد»", "Reply “confirm”",
                           "your order is registered", "order is already registered",
                           # A sign-off is answered with a sign-off, never with a question about the line that
                           # happened to be on screen: "فل يا صديقي" got "في أمان الله! نورتنا. محتاج كام قطعة؟"
                           "في أمان الله", "نورتنا", "مع السلامة", "تحت أمرك", "take care")
    if any(phrase in reply for phrase in _not_a_confirmation):
        return turn
    ar = _reply_language(body.message) == "ar"
    return replace(turn, execution=replace(turn.execution, response=response.model_copy(
        update={"reply": reply.rstrip(" .") + (" محتاج كام قطعة؟" if ar else " How many would you like?")})))


# The shop's own line for "I am not sure which product you mean", the same one the planner uses for that case.
_WHICH_PRODUCT_ASK = "مش واضح لي تقصد أنهي منتج. اكتب اسمه وأنا أشوفهولك."
# A reference to the whole listed set, not to one item on it: "في منها الوان؟" asks about the five, "دي بكام؟"
# points at the one on screen.
_COLLECTIVE_REFERENCE = re.compile(r"(?:^|\s)(?:منها|منهم|فيهم|فيها|فيه منها|كلهم|الاتنين|المنتجات دي|المنتجات ديه|دول)(?:\s|$)")


def _the_previous_reply_offered_a_choice(previous_reply):
    """True when the bot's last reply listed products and asked her which one she meant.

    The signal is the reply itself, not the stored selection: the ids we send outbound are written to the Backend's
    row but are not echoed back on the next request, so a guard keyed on them never sees a listing live. A reply
    that merely names two products - an order summary with two lines - asks no such question and is not a listing.
    """
    return bool(_LISTING_ASK.search(previous_reply or ""))


def _a_collective_question_needs_a_product(turn, body, previous_reply):
    """A question about the listed set is not a question about the first product on it.

    "مكرمية بكام" listed five macramé products and asked which one she meant; "طيب في منها الوان؟" ("do any of
    them have colours?") was answered about "سلسلة مفاتيح مكرمية صغيرة", a product she never named, because the
    catalogue's first row had been carried as if she had chosen it. "دي" in "دي بكام؟" points at the one item on
    screen and is still answered as that item (C128); "منها" refers to the set, and there is no single honest
    sentence about colours across five products, so she is asked which one in the shop's own existing words.
    """
    if not _the_previous_reply_offered_a_choice(previous_reply):
        return turn
    try:
        if not _COLLECTIVE_REFERENCE.search(normalize(body.message)):
            return turn
    except Exception:
        return turn
    response = getattr(getattr(turn, "execution", None), "response", None)
    if response is None or getattr(response, "selection", None) is None:
        return turn
    if _WHICH_PRODUCT_ASK in (getattr(response, "reply", "") or ""):
        return turn
    return replace(turn, execution=replace(turn.execution, response=response.model_copy(
        update={"reply": _WHICH_PRODUCT_ASK, "selection": None})))


_LISTING_ASK = re.compile(r"تقصد أنهي منتج|ممكن تحدد المنتج|Which product do you mean|Which of these products")
_POINTS_AT_ONE = re.compile(r"(?:^|\s)(?:دي|ده|ديه|هو|هي)(?:\s|$)")
_DESCRIBE_OR_ATTRIBUTE = re.compile(r"اوصف|توصف|وصف|تفاصيل|عباره عن|عبارة عن|اشرح|اشرحي|يعني ايه|ايه هو|لون|الوان|مقاس|مقاسات|متاح|مخزون|موجود")


def _a_listing_is_not_a_description(turn, body, catalogue, previous_reply):
    """A description or attribute answer needs a product she chose, not one the list happened to put first.

    After "مكرمية بكام" listed five products and asked which one, "اوصفهالي" described
    "سلسلة مفاتيح مكرمية صغيرة" - the first row of the list, which she never named. A product that arrived from a
    category word is not a choice, so the description and attribute path asks which one in the shop's own words
    until she names a product herself.
    """
    if not _the_previous_reply_offered_a_choice(previous_reply):
        return turn
    response = getattr(getattr(turn, "execution", None), "response", None)
    if response is None or getattr(response, "selection", None) is None:
        return turn
    reply = getattr(response, "reply", "") or ""
    if not reply.strip() or _WHICH_PRODUCT_ASK in reply or _LISTING_ASK.search(reply):
        return turn
    # "دي بكام؟" points at the one item on screen and is answered as that item (C128); "اوصفهالي" and "لونه ايه"
    # do not point at anything, and after a list of five they cannot mean the first row on it.
    if _POINTS_AT_ONE.search(normalize(body.message)):
        return turn
    # Only a description or an attribute question: "كام بقى" is a price follow-up that the price path answers,
    # and hijacking it would take a plain question about the bill and turn it into "which product?".
    if not _DESCRIBE_OR_ATTRIBUTE.search(normalize(body.message)):
        return turn
    try:
        if _named_product_in(body.message, catalogue or ()) is not None:
            return turn
    except Exception:
        return turn
    return replace(turn, execution=replace(turn.execution, response=response.model_copy(
        update={"reply": _WHICH_PRODUCT_ASK, "selection": None})))


# The shop's own line for contact data with no order to put it on, the same one the planner uses.
_NO_ORDER_CONTACT_REPLY = "تمام. مفيش طلب مفتوح عندي أسجل عليه البيانات دي. تحب نبدأ طلب وأسجلها؟"


def _a_bare_name(text):
    """Two to four plain Arabic words with nothing else in them: a name, not a product phrase."""
    words = (text or "").split()
    if not 2 <= len(words) <= 4:
        return False
    if re.search(r"[\d?؟:!،,]", text or ""):
        return False
    if not all(re.fullmatch(r"[\u0600-\u06FF]+", word) for word in words):
        return False
    blocked = _NOT_NAME_WORDS | _NOT_A_NAME_AT_ALL | {
        "العنوان", "عنوان", "الاسم", "اسم", "الرقم", "رقم", "الكميه", "الكمية", "كميه", "كمية",
        "المقاس", "مقاس", "الطلب", "طلب", "السعر", "سعر"}
    if any(normalize(word) in blocked for word in words):
        return False
    # A place is not a name: "شارع الهرم الجيزة" and "برج ٣ مدخل ٥" are two plain Arabic words too.
    if _ADDRESS_STRUCTURE.search(normalize(text or "")) or re.search(
            r"(?:الجيزه|الجيزة|القاهره|القاهرة|الاسكندريه|الإسكندرية|الدقي|الدقى|المهندسين|فيصل|الهرم|مدينه نصر|مدينة نصر)",
            normalize(text or "")):
        return False
    # A question is never a name: "كام بقى" and "يبقى كام" are two plain Arabic words too, and reading them as a
    # name answered a total question with "ممكن اسمك بالكامل؟".
    return not re.search(r"(?:^|\s)(?:كام|بكام|بقى|يبقى|ايه|إيه|فين|امتى|إمتى|هل|ازاي|إزاي|ليه|مين|هو|هي)(?:\s|$)",
                         normalize(text or ""))


def _a_name_statement_that_is_not_a_name(turn, body, draft):
    """When the bot asked for her name, a name statement it cannot use is answered by asking for the name again.

    "اسمي مش ملابس" arrived at the name question and was answered "محتاج كام قطعة؟", with the draft dropped: the
    correction was read as a count question about a line that was already counted. Nothing is stored, the draft
    keeps every field it had, and the question is the shop's own "ممكن اسمك بالكامل؟".
    """
    if draft is None:
        return turn
    try:
        if "customerName" not in (draft.missing_fields() or ()):
            return turn
        if not _A_NAME_STATEMENT.search(normalize(body.message or "")):
            return turn
        if _customer_slots([body.message or ""], order_open=True).get("customerName"):
            return turn
    except Exception:
        return turn
    response = getattr(getattr(turn, "execution", None), "response", None)
    if response is None:
        return turn
    kept = OrderManager.modify(draft)
    return replace(turn, execution=replace(turn.execution, response=response.model_copy(
        update={"reply": "ممكن اسمك بالكامل؟", "orderDraft": kept})))


# "اسمي محمد", "أنا محمد": the message introduces itself as a name, so it is contact data even with no order open.
_NAME_INTRO = re.compile(r"^(?:اسمي|اسمى|أنا|انا|my name is)\s+", re.I)
# The bot asking for a name is what makes the next short phrase an answer to that question.
_ASKS_FOR_A_NAME = re.compile(r"اسمك|اسم حضرتك|your name|البيانات دي|your details", re.I)


def _contact_data_without_an_order(turn, body, draft, previous_reply=""):
    """A phone number or a name with no order open is contact data, not a product search.

    "01000000001" with nothing open was answered "قطعة من أنهي منتج؟ اكتبلي اسم المنتج", and "سارة أحمد محمود" was
    answered "مش لاقي حاجة في المتجر تطابق كلامك. تقصد أنهي منتج؟". Both are the customer handing over his details;
    the answer says they are understood and offers to start the order they belong to, in the shop's own words.
    """
    if draft is not None and getattr(draft, "items", None):
        return turn
    text = (body.message or "").strip()
    if not text:
        return turn
    try:
        said = _customer_slots([text], order_open=False)
    except Exception:
        said = {}
    bare_phone = bool(said.get("customerPhone")) and not re.sub(r"[\d\s+\-()]", "", text)
    # A short Arabic phrase is only contact data when the conversation makes it so: the bot asked for a name, or
    # the phrase introduces itself as one. Without that, "ساعة يد رجال" in a shop that sells no watches was answered
    # "مفيش طلب مفتوح عندي أسجل عليه البيانات دي" instead of "مش لاقي حاجة في المتجر" - a customer asking for
    # something the shop does not sell was told there is no open order.
    introduced = bool(_NAME_INTRO.search(normalize(text)))
    asked_for_name = bool(_ASKS_FOR_A_NAME.search(previous_reply or ""))
    if not (bare_phone or (_a_bare_name(text) and (introduced or asked_for_name))):
        return turn
    response = getattr(getattr(turn, "execution", None), "response", None)
    reply = getattr(response, "reply", "") or ""
    # Only when the turn failed to answer it as anything: a product she really asked about keeps its answer, and a
    # count question means a line was found, so only a number can take that one ("لا خليها لافندر" and "والشنطة
    # شيلها" are product turns, not a name).
    _failed = r"مش لاقي|تقصد أنهي منتج|Which product|couldn.t find"
    if not re.search(_failed if not bare_phone else (_failed + r"|قطعة من أنهي منتج|كام قطعة|How many"), reply):
        return turn
    return replace(turn, execution=replace(turn.execution, response=response.model_copy(
        update={"reply": _NO_ORDER_CONTACT_REPLY})))


# Building, entrance, floor, street: a message shaped like an address keeps its numbers to itself.
_ADDRESS_STRUCTURE = re.compile(r"(?:برج|مدخل|شارع|عماره|عمارة|شقه|شقة|الدور|الطابق|بلوك|فيلا|كمبوند|ميدان|طريق|حي)(?:\s|$)")
# A remark about how the bot answers, not a complaint about the shop: it is answered by the bot, never handed over.
_BOT_META_REMARK = re.compile(r"(?:صح\s*[؟?]|مش متناسق مع|not consistent with|دايما كده|always like that)", re.I)


def _next_checkout_question(updated):
    missing = tuple(updated.missing_fields() or ())
    for key in _SLOT_ORDER:
        if key in missing:
            return _SLOT_QUESTION[key][0]
    return None


def _reads_as_her_name(text, previous_reply="", catalogue=()):
    """Whether this message is the customer handing over her name, rather than asking or naming a product.

    A bare phrase is only an answer when the bot has just asked for the name, or when the message introduces
    itself as one ("اسمي محمد", "أنا سارة"). Everything else that merely looks name-shaped is a question, a
    request or a product: after an order, "أي تاني" was stored as her name - "أي" - and answered "تمام يا أي،
    الاسم اتسجل. رقم موبايلك للتواصل؟", and "اوصفلي ساعة اليد" was answered the same way instead of describing
    the watch she asked about.
    """
    if not (text or "").strip():
        return False
    if _A_NAME_STATEMENT.search(normalize(text)):
        return True
    if not _a_bare_name(text):
        return False
    if not _ASKS_FOR_A_NAME.search(previous_reply or ""):
        return False
    try:
        if _named_product_in(text, catalogue or ()) is not None:
            return False
    except Exception:
        pass
    return True


def _a_name_statement_is_her_name(turn, body, draft, cart=None, previous_reply="", catalogue=()):
    """A name statement fills an empty name slot in any stage, and is never a count or an address.

    "اسمي مش ملابس" was answered "محتاج كام قطعة؟", "محمد عصام محمد" was answered with a size question, and the same
    words were stored as the shipping address and submitted with the order. When the draft still needs her name, a
    message that is a name statement or a bare name is her name; one the shop cannot use is asked for again.

    A bare phrase is her name only when the bot has just asked for the name, or when the message introduces itself
    as one. Anything else that merely looks name-shaped is a question, a request or a product: after an order,
    "أي تاني" was stored as her name ("أي") and answered "تمام يا أي، الاسم اتسجل. رقم موبايلك للتواصل؟", and
    "اوصفلي ساعة اليد" was answered the same way instead of describing the watch.
    """
    text = (body.message or "").strip()
    if not text:
        return turn
    working = draft
    if (working is None or not getattr(working, "items", None)) and cart is not None and getattr(cart, "items", None):
        # A line finished in this conversation but no draft yet: the name still belongs on the order it is for.
        try:
            working = _draft_from_cart(cart, [text])
        except Exception:
            working = None
    if working is None or not getattr(working, "items", None) or getattr(working, "customerName", None):
        return turn
    try:
        said = _customer_slots([text], order_open=True)
    except Exception:
        said = {}
    bare = _a_bare_name(text)
    statement = bool(_A_NAME_STATEMENT.search(normalize(text)))
    value = said.get("customerName") or (text if _reads_as_her_name(text, previous_reply, catalogue) else None)
    if not (value or statement):
        return turn
    response = getattr(getattr(turn, "execution", None), "response", None)
    if response is None:
        return turn
    updates = {}
    # A name-shaped message is never the address: when the same words went into the address slot, they come out.
    if bare and str(getattr(working, "shippingAddress", "") or "").strip() == text:
        updates["shippingAddress"] = None
    if not value:
        kept = OrderManager.modify(working, **updates)
        return replace(turn, execution=replace(turn.execution, response=response.model_copy(
            update={"reply": _SLOT_QUESTION["customerName"][0], "orderDraft": kept})))
    updates["customerName"] = value
    updated = OrderManager.modify(working, **updates)
    acknowledgement = f"تمام يا {value.split()[0]}، الاسم اتسجل."
    question = _next_checkout_question(updated)
    return replace(turn, execution=replace(turn.execution, response=response.model_copy(
        update={"reply": (acknowledgement + (" " + question if question else "")), "orderDraft": updated})))


def _her_phone_is_taken_in_every_stage(turn, body, draft):
    """A phone number is a field value in every stage, CONFIRMING included.

    At the summary stage his number was answered with the summary again, revision unchanged, and the draft never
    took it. The number is recorded and the draft moves to whatever is still missing.
    """
    if draft is None or not getattr(draft, "items", None):
        return turn
    text = body.message or ""
    if not text.strip() or re.sub(r"[\d\s+\-()]", "", text):
        return turn
    try:
        phone = _customer_slots([text], order_open=True).get("customerPhone")
    except Exception:
        phone = None
    if not phone:
        return turn
    response = getattr(getattr(turn, "execution", None), "response", None)
    if response is None:
        return turn
    already = (str(getattr(draft, "customerPhone", "") or "") == str(phone)
               or str(getattr(getattr(response, "orderDraft", None), "customerPhone", "") or "") == str(phone))
    if already:
        # The number is already on the order: say so and move on instead of repeating the summary at her.
        advanced = OrderManager.modify(draft)
        question = _next_checkout_question(advanced)
        return replace(turn, execution=replace(turn.execution, response=response.model_copy(
            update={"reply": ("تمام، الرقم متسجل." + (" " + question if question else "")),
                    "orderDraft": advanced})))
    updated = OrderManager.modify(draft, customerPhone=phone)
    question = _next_checkout_question(updated)
    return replace(turn, execution=replace(turn.execution, response=response.model_copy(
        update={"reply": ("تمام، الرقم اتسجل." + (" " + question if question else "")), "orderDraft": updated})))


def _a_pronoun_describes_the_named_product(turn, body, previous_reply, catalogue):
    """"تقدر توصفهولي" describes the product the bot just named, even when the turn before it found nothing."""
    try:
        if not re.search(r"توصف|اوصف|وصف|عباره عن|عبارة عن|يعني ايه|ايه هو|تفاصيل", normalize(body.message or "")):
            return turn
    except Exception:
        return turn
    response = getattr(getattr(turn, "execution", None), "response", None)
    reply = getattr(response, "reply", "") or ""
    if not re.search(r"تحب أوصفلك أنهي منتج|which product", reply):
        return turn
    said = normalize(previous_reply or "")
    named = [product for product in (catalogue or ())
             if str(getattr(product, "name", "") or "").strip()
             and normalize(str(getattr(product, "name", ""))) in said]
    if len(named) != 1:
        return turn
    return replace(turn, execution=replace(turn.execution, response=response.model_copy(
        update={"reply": _product_answer(named[0], body.message),
                "selection": SelectionRef(productId=str(getattr(named[0], "id")), variantId=None)})))


_COLOUR_WORDS = {"اسود": "اسود", "أسود": "اسود", "ابيض": "ابيض", "أبيض": "ابيض", "احمر": "احمر", "أحمر": "احمر",
                 "ازرق": "ازرق", "أزرق": "ازرق", "اخضر": "اخضر", "أخضر": "اخضر", "بيج": "بيج", "بني": "بني",
                 "رمادي": "رمادي", "وردي": "وردي", "ذهبي": "ذهبي", "فضي": "فضي", "اسمر": "بني"}
_COLOUR_ONLY = re.compile(r"^(?:في|فيه|فيهم|منهم|حاجه|حاجة|واحد|منتج|لونها|لونهم|بلون|لون|عايز|عايزه|عاوز)?\s*"
                          r"([\u0600-\u06FF]+)\s*[؟?]?$")
# The words around the colour in "في حاجه منهم لونها اسود": filler, not part of what she is asking.
_COLOUR_FILLER = {"في", "فيه", "فيهم", "منهم", "حاجه", "حاجة", "واحد", "منتج", "لونها", "لونهم", "بلون", "لون",
                  "عايز", "عايزه", "عاوز", "بقى", "كمان", "طب", "طيب"}


def _a_colour_about_the_list(text):
    """True for "في حاجه منهم لونها اسود": one colour word and a reference to the listed set, nothing else."""
    said = normalize(text or "").strip(" ؟?")
    if not said or not _COLLECTIVE_REFERENCE.search(said):
        return False
    words = [word for word in said.split() if word not in _COLOUR_FILLER]
    return len(words) == 1 and words[0] in _COLOUR_WORDS


def _the_last_reply_that_listed_products(history, catalogue):
    """The most recent assistant reply that listed two or more of the catalogue's products, however far back.

    The list a customer is filtering is the one on her screen, and a turn or two can pass between the list and the
    colour: reading only the last reply misses the list she is actually pointing at.
    """
    rows = [row for row in (getattr(history, "messages", ()) or ())
            if str(getattr(row, "sender_type", "")).upper() == "AI" and getattr(row, "content", None)]
    if not rows:
        return ""
    rows.sort(key=lambda row: (getattr(row, "timestamp", None) is None, getattr(row, "timestamp", None)))
    names = [normalize(str(getattr(product, "name", "") or "")).strip() for product in (catalogue or ())]
    names = [name for name in names if name]
    for row in reversed(rows):
        said = normalize(str(row.content))
        if sum(1 for name in names if name in said) >= 2:
            return str(row.content)
    return ""


def _a_colour_filters_the_list(turn, body, previous_reply, catalogue, history=None):
    """A colour after a list of products filters that list; it is not the name of a product.

    "في حاجه منهم لونها اسود" after a list was answered "مش واضح لي تقصد أنهي منتج" - the one thing that is not in
    doubt is that he means one of the ones just listed. "منهم" points at the set, so the list is the last reply
    that actually listed products, however many turns back it is, not only the reply just before this one.
    """
    said = normalize(body.message or "").strip(" ؟?")
    if not said:
        return turn
    refers_to_the_set = bool(_COLLECTIVE_REFERENCE.search(said))
    if not _the_previous_reply_offered_a_choice(previous_reply) and not refers_to_the_set:
        return turn
    words = [word for word in said.split() if word not in _COLOUR_FILLER]
    if len(words) != 1 or words[0] not in _COLOUR_WORDS:
        return turn
    colour = _COLOUR_WORDS[words[0]]
    response = getattr(getattr(turn, "execution", None), "response", None)
    reply = getattr(response, "reply", "") or ""
    # "منهم" is about the set, so the list answers it whatever the turn composed. A colour word that names no set
    # only replaces a reply that failed to identify the product: one that already named the product she asked
    # about is an answer, and the list would be a worse one.
    if not (refers_to_the_set or _WHICH_PRODUCT_ASK in reply or _LISTING_ASK.search(reply)
            or "مش لاقي" in reply or "مش قادر أتحقق" in reply):
        return turn
    listed = previous_reply if _the_previous_reply_offered_a_choice(previous_reply) \
        else _the_last_reply_that_listed_products(history, catalogue)
    if not listed:
        return turn
    shown = normalize(listed)
    matches = []
    for product in (catalogue or ()):
        name = str(getattr(product, "name", "") or "")
        if not name or normalize(name) not in shown:
            continue
        prices = []
        for variant in (getattr(product, "variants", ()) or ()):
            values = " ".join(str(value) for value in (getattr(variant, "optionValues", {}) or {}).values())
            if colour in normalize(values) or colour in normalize(name):
                price = getattr(variant, "effectivePrice", None)
                if price is not None:
                    prices.append(Decimal(str(price)))
        if prices:
            low, high = min(prices), max(prices)
            matches.append(f"{name} ({low:.0f} جنيه)" if low == high else f"{name} (من {low:.0f} جنيه لـ{high:.0f} جنيه)")
    if not matches:
        return turn
    return replace(turn, execution=replace(turn.execution, response=response.model_copy(
        update={"reply": " / ".join(matches)})))


# Her own words for what macramé is, approved by her on 29 Dec. Used verbatim, and never reworded.
_MACRAME_DEFINITION = "المكرمية حرفة الحبال المعقودة بالإيد، وبنعمل بيها مفارش ومعلقات وشنط."
_ASKS_WHAT_MACRAME_IS = re.compile(r"(?:ايه|إيه|يعني\s*ايه|يعنى\s*ايه|عباره\s*عن|عبارة\s*عن)[^.؟?]{0,20}مكرمي")


def _macrame_is_explained_before_its_products(turn, body):
    """A question about what macramé is gets her sentence, then the products the reply already lists."""
    try:
        if not _ASKS_WHAT_MACRAME_IS.search(normalize(body.message or "")):
            return turn
    except Exception:
        return turn
    response = getattr(getattr(turn, "execution", None), "response", None)
    reply = getattr(response, "reply", "") or ""
    if not reply.strip() or _MACRAME_DEFINITION in reply:
        return turn
    return replace(turn, execution=replace(turn.execution, response=response.model_copy(
        update={"reply": _MACRAME_DEFINITION + "\n" + reply})))


def _a_greeting_is_only_a_greeting(turn, body):
    """A greeting is answered as a greeting, never with a question about a product."""
    try:
        said_greeting = normalize(body.message or "")
        if not _GREETING_ONLY.search(said_greeting):
            return turn
        # Only a greeting on its own: "السلام عليكم عندكم إسور؟" is a question that opens with a greeting, and the
        # greeting must not swallow the answer to it.
        leftover = re.sub(r"(?:السلام عليكم|سلام عليكم|سلام|اهلا|أهلا|هاي|هلا|مرحبا|صباح الخير|مساء الخير|ازيك|إزيك)",
                          " ", said_greeting).strip(" ،,.!؟?")
        if leftover:
            return turn
    except Exception:
        return turn
    response = getattr(getattr(turn, "execution", None), "response", None)
    reply = getattr(response, "reply", "") or ""
    if not re.search(r"تحب نكمل على|تحب أنهي|كام قطعة|which product|How many", reply):
        return turn
    return replace(turn, execution=replace(turn.execution, response=response.model_copy(
        update={"reply": "أهلاً بيك! أقدر أساعدك إزاي؟"})))


def _a_refusal_is_acknowledged(turn, body):
    """A refusal is answered, not searched: "لا مش عليز" went to the catalogue and came back not-found."""
    try:
        if not re.search(r"(?:^|\s)(?:لا|لأ|لاء)\s+(?:مش|مش)\s*(?:عايز|عاوز|عايزه|عاوزه|عليز|عليز)(?:\s|$)",
                         normalize(body.message or "")):
            return turn
    except Exception:
        return turn
    response = getattr(getattr(turn, "execution", None), "response", None)
    reply = getattr(response, "reply", "") or ""
    if not re.search(r"مش لاقي|تقصد أنهي منتج|Which product", reply):
        return turn
    return replace(turn, execution=replace(turn.execution, response=response.model_copy(
        update={"reply": "تمام، تحت أمرك. لو حبيت تسأل عن حاجة أو تبدأ طلب أنا موجود."})))


def _a_meta_remark_is_not_a_complaint(turn, body):
    """A remark about how the bot answers is answered by the bot, never handed to the shop owner."""
    try:
        if not _BOT_META_REMARK.search(normalize(body.message or "")):
            return turn
    except Exception:
        return turn
    response = getattr(getattr(turn, "execution", None), "response", None)
    reply = getattr(response, "reply", "") or ""
    # A remark about the bot's own replies is answered by the bot: never the handover, and never a product search
    # ("الرد مش متناسق مع اخر رساله دايما صح؟" came back as "مش لاقي حاجة في المتجر تطابق كلامك").
    return replace(turn, execution=replace(turn.execution, response=response.model_copy(
        update={"reply": _BOT_CAPABILITY_LINE, "orderCandidate": None})))


def _the_reply_is_in_her_language(turn, body, customer_texts, draft, carried_product=None, carried_variant=None):
    """A customer writing Arabic is answered in Arabic, whatever the model wrote.

    "Gender male" in an Arabic conversation was answered "Got it - ساعه يد (male) at 500 EGP. How many would you
    like?", and choosing collection was answered with an English order summary. The reply is re-rendered from the
    draft the Backend attested, in Arabic, instead of being translated by guesswork.
    """
    try:
        if not any(re.search(r"[\u0600-\u06FF]", text or "") for text in (customer_texts or ())):
            return turn
        if re.search(r"[\u0600-\u06FF]", body.message or "") is None and re.search(r"[A-Za-z]", body.message or ""):
            # She wrote this message in Latin letters: franco is Arabic in Latin script and the conversation is
            # still Arabic, so the rule below still applies - the check is on the conversation, not the message.
            pass
    except Exception:
        return turn
    response = getattr(getattr(turn, "execution", None), "response", None)
    reply = getattr(response, "reply", "") or ""
    if not reply.strip():
        return turn
    arabic_letters = len(re.findall(r"[\u0600-\u06FF]", reply))
    latin_letters = len(re.findall(r"[A-Za-z]", reply))
    if arabic_letters >= latin_letters:
        return turn
    if draft is not None and getattr(draft, "items", None):
        new_reply = _review_reply(draft, True)
    else:
        # The count question still names the line she is looking at, in Arabic: a bare "محتاج كام قطعة؟" under an
        # English sentence about ساعه يد reads as a different bot answering.
        _line = str(getattr(carried_product, "name", "") or "")
        _variant = getattr(carried_variant, "optionValues", None) or {}
        _label = (" (" + " / ".join(str(value) for value in _variant.values()) + ")") if _variant else ""
        new_reply = (f"محتاج كام قطعة من {_line}{_label}؟" if _line else "محتاج كام قطعة؟")
    return replace(turn, execution=replace(turn.execution, response=response.model_copy(
        update={"reply": new_reply})))


def _a_closing_asks_nothing(turn, body):
    """A sign-off is answered with a sign-off: no question rides along with it.

    "فل يا صديقي" with a bedsheet in view was answered "في أمان الله! نورتنا. محتاج كام قطعة؟" - the shop's own
    CLOSING_BYE line with a count question welded on. The customer has just said she is leaving; asking her for a
    count in the same breath is the bot talking past her, and it re-opens the line the closing was answering.
    """
    try:
        if closing_kind(body.message) != "CLOSING_BYE":
            return turn
    except Exception:
        return turn
    execution = getattr(turn, "execution", None)
    response = getattr(execution, "response", None)
    reply = getattr(response, "reply", "") or ""
    if not reply:
        return turn
    cleaned = reply
    for pattern in (r"\s*محتاج كام قطعة(?: من[^.؟?]*)?\؟", r"\s*How many[^.??]*\?",
                    r"\s*تحب(?:ي)? أنهي [^.؟?]*يناسبك أكتر\؟", r"\s*Which [^.??]*would you like\?"):
        cleaned = re.sub(pattern, "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    if cleaned == reply:
        return turn
    return replace(turn, execution=replace(execution, response=response.model_copy(update={"reply": cleaned})))


_POLICY_WORDS = ("استرجاع", "أرجّع", "ارجع", "أرجع", "ترجيع", "استبدال", "أستبدل", "ارجعه", "أرجعه",
                 "return", "refund", "exchange")
_FAULT_WORDS = ("مكسور", "اتكسر", "تالف", "باظ", "خربان", "مقطوع", "مبهدل", "وصل متأخر", "اتأخر", "متأخر",
                "غلط", "مش زي", "ناقص", "مش موجود", "damaged", "broken", "torn", "wrong item", "late",
                "not what i ordered", "missing")
_COMPLAINT_INTAKE = ("آسف على اللي حصل", "اسف على اللي حصل", "ممكن تقولي إيه المشكلة", "قولي إيه المشكلة",
                     "إيه المشكلة بالظبط", "ايه المشكلة بالظبط", "sorry to hear", "what went wrong",
                     "tell me what happened")


# Words that fill a name slot but are not names: verbs, discourse markers and the product vocabulary customers
# answer with when a detail question is open. Small and explicit on purpose - each one was seen doing this.
_NEVER_A_NAME = frozenset(normalize(word) for word in {
    "تكون", "يكون", "اكون", "أكون", "هاند", "ميد", "عايزه", "عايز", "تمام", "ماشي", "ممكن", "تحب", "بكام",
    "كام", "بس", "لا", "ايوه", "أيوه", "اه", "آه", "حاجه", "حاجة", "الشغل", "شغل", "لون", "مقاس", "بيج",
    "اسود", "أبيض", "ابيض", "بني", "سعر", "متاح", "خلاص", "طب", "يعني", "وكمان", "برضه",
})


_HANDMADE_ASK = re.compile(r"هاند ?ميد|hand ?made|بالايد|بالإيد|معمول(?:ه|ة)? بال(?:ي)?د|شغل يدوي|by hand", re.I)
_HANDMADE_SAID = re.compile(r"هاند ?ميد|hand ?made|بالايد|بالإيد|معمول(?:ه|ة)? بال(?:ي)?د|يدوي", re.I)
_RETURN_CONTEXT = re.compile(r"استرجاع|استبدال|ارجاع|إرجاع|مرتجع|ترجيع|return|exchange", re.I)
_HOW_TO = re.compile(r"اجيبه ازاي|أجيبه إزاي|ازاي اجيبه|ابعته ازاي|ارجعه ازاي|أرجعه إزاي|اعمل ايه|أعمل إيه|"
                     r"الخطوات|how do i|how can i", re.I)


def _product_in_view(turn, cart):
    """The product the conversation is actually about, or None."""
    try:
        selection = cart.selection()
        if selection is not None:
            product = getattr(cart, "products", {}).get(getattr(selection, "productId", None))
            if product is not None:
                return product
    except Exception:
        pass
    products = list((getattr(cart, "products", {}) or {}).values())
    if products:
        return products[-1]
    candidates = list(getattr(getattr(turn.execution, "retrieval", None), "candidates", ()) or ())
    return candidates[-1] if candidates else None


def _handmade_from_the_record(turn, body, cart):
    """A question about how the work is made is answered from the product's own description, or handed off.

    Her catalogue is where "handmade" lives: one product says "معمولة بالإيد" and another says nothing about it.
    Quoting the description is reading her record; asserting it from nothing is the invented-fact class.
    """
    said = str(body.message or "")
    product = _product_in_view(turn, cart)
    name = str(getattr(product, "name", "") or "").strip()
    # The word can be in her message only because her product's own name contains it: "بكام إسورة خرز ملون هاند
    # ميد" is a price question about a product called handmade, and it was answered with the description and no
    # price. Naming a product is not asking how it is made, so the ask is read on the words that are not its name.
    ask_text = normalize(said)
    if name:
        ask_text = ask_text.replace(normalize(name), " ")
    if not _HANDMADE_ASK.search(ask_text):
        return turn
    description = str(getattr(product, "description", "") or "")
    if not description or not _HANDMADE_SAID.search(description):
        return turn
    ar = _reply_language(body.message) == "ar"
    line = (f"أيوه، ده مكتوب في وصف المنتج: {description.strip()}" if ar
            else f"Yes - the product description says: {description.strip()}")
    return replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
        update={"reply": line})))


def _return_context_wins(turn, body, prepared):
    """Inside a return conversation a how-to question is about the return, not about the product.

    "اجيبه ازاي" after "ينفع ابدله" was answered with the hanger's sizes and prices. The catalogue answer is not
    wrong about the product, it is an answer to a different question.
    """
    reply = str(getattr(turn.response, "reply", "") or "")
    if not reply or not _HOW_TO.search(normalize(body.message)):
        return turn
    rows = list(getattr(prepared, "messages", ()) or ())[:4]
    said_before = " ".join(str(getattr(row, "content", "") or "") for row in rows
                           if str(getattr(row, "sender_type", "") or "").upper() != "CUSTOMER")
    if not _RETURN_CONTEXT.search(said_before):
        return turn
    if not re.search(r"جنيه|مقاس|متاح|EGP", reply):
        return turn
    ar = _reply_language(body.message) == "ar"
    line = ("الاستبدال والاسترجاع بيتأكدوا من صاحب المحل، وهو هيقولك الخطوات. تحب أوصلك بيه؟" if ar
            else "The owner confirms exchanges and returns and will tell you the steps. Shall I pass it on?")
    return replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
        update={"reply": line})))


_INVENTED_TEAM = re.compile(r"فريق خدمة العملاء|customer service team|customer support team", re.I)
_NAME_GREETING = re.compile(r"تمام يا ([\u0600-\u06FF]+)[،,] ?")
_FULL_NAME_ASK = re.compile(r"ممكن اسمك بالكامل؟|May I have your full name\?")


_HOW_TO_BUY = re.compile(r"(?:اشتري|أشتري|اطلب|أطلب|اعمل اوردر|أعمل أوردر|اطلب ازاي)\b.{0,20}"
                          r"(?:ازاي|إزاي|إزاى|يعني ايه|ايه الطريقه|الطريقة|how)|"
                          r"(?:ازاي|إزاي|إزاى)\s*(?:اشتري|أشتري|اطلب|أطلب)", re.I)


def _how_buying_works(turn, body):
    """She asked how buying works, and the turn must explain it rather than repeat the product question.

    The explanation is the planner's own sentence for this question, used verbatim; on the model path the turn
    was reaching the product question twice in a row instead (HO-12 T1 and T2 both answered "تحبي تطلبي أنهي
    منتج؟"), and that is the one turn in the corpus where the bot tells a customer how to buy.
    """
    said = normalize(body.message or "")
    if not _HOW_TO_BUY.search(said):
        return turn
    reply = str(getattr(turn.response, "reply", "") or "")
    if re.search(r"عشان تطلب|اكتبلي اسم المنتج اللي عاجبك|Simple: tell me which item", reply):
        return turn
    if not re.search(r"تحبي تطلبي|تحب تطلبي|ممكن تحدد المنتج|أنهي منتج|which product|what would you like", reply):
        return turn
    ar = _reply_language(body.message) == "ar"
    line = ("عشان تطلب: اكتبلي اسم المنتج اللي عاجبك، وأنا أقولك سعره والمتاح منه، وبكده يبقى الطلب "
            "ماشي لما نتفق على المقاس أو اللون والكمية، وبعدها اسمك ورقمك، وتستلمي من الفرع أو توصيل "
            "للقاهرة والجيزة، والدفع عند الاستلام." if ar else
            "Simple: tell me which item you want, I'll give you its price and what's in stock, we settle the "
            "size or colour and the quantity, then your name and number - branch pickup or delivery inside "
            "Cairo and Giza, paid on delivery.")
    return replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
        update={"reply": line})))


def _no_invented_support_team(turn, body):
    """Her shop has one owner, not a support team, and a request to ask a question is not a request for a person.

    The handoff template said "سجلت إنك عايز تكلم حد من فريق خدمة العملاء" - a team her record does not hold, and a
    recording that did not happen. And "طب معلش اسأل بس" is her asking to ask, not asking for a person.
    """
    reply = str(getattr(turn.response, "reply", "") or "")
    if not reply:
        return turn
    ar = _reply_language(body.message) == "ar"
    said = normalize(body.message)
    asks_a_person = bool(re.search(r"اكلم|أكلم|كلم حد|حد من|موظف|خدمه العملاء|خدمة العملاء|حد يرد|اتكلم مع|"
                                  r"speak to (?:a |some)?(?:one|person)|talk to (?:a |some)?(?:one|person)", said))
    asks_to_ask = bool(re.search(r"(?<!\w)(?:اسال|أسال|بسال|بسأل|هسال|هسأل)(?!\w)", said))
    handoff_shaped = bool(re.search(r"فريق|خدمة العملاء|حد من|هحوّلك|هحولك|أوصلك بصاحب المحل|اوصلك بصاحب المحل|"
                                    r"pass (?:this|it) (?:on|to)", reply))
    if asks_to_ask and not asks_a_person and handoff_shaped:
        line = ("اتفضلي، اسألي وأنا أجاوبك." if ar else "Go ahead - ask me and I'll answer.")
        return replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
            update={"reply": line})))
    if _INVENTED_TEAM.search(reply):
        line = ("تمام، هوصلك بصاحب المحل وهو هيرد عليك. تحب تكتبلي اللي محتاجه عشان يكون جاهز؟" if ar
                else "I'll pass this to the shop owner, who will get back to you. Want to write what you need "
                     "so it is ready for them?")
        return replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
            update={"reply": line})))
    return turn


_GREETING_GLUED = re.compile(r"^(?:مساء\s*ال?خير|صباح\s*ال?خير|السلام\s*عليكم|سلام\s*عليكم|اهلا|أهلا|هاي|hi|hello)")
_MISSING_BUSINESS_SHAPE = re.compile(r"معنديش معلومة مؤكدة|مفيش عندنا|مش مسجل عندي|مش قادر أتأكد|"
                                     r"I don'?t have confirmed information")


def _greeting_is_not_a_missing_record(turn, body):
    """A greeting is answered with a greeting. On the stack a glued "مساءالخيركنت عايزةاسألعنتكموشكرا" was
    answered "معنديش معلومة مؤكدة عن ده دلوقتي" - the bot told her it had no information about saying hello.
    """
    said = normalize(body.message or "").strip()
    if not said or not _GREETING_GLUED.match(said):
        return turn
    reply = str(getattr(turn.response, "reply", "") or "")
    if reply and not _MISSING_BUSINESS_SHAPE.search(reply):
        return turn
    ar = _reply_language(body.message) == "ar"
    line = ("أهلاً بيك! اسألي وأنا أجاوبك." if ar else "Hello! Ask away and I'll help.")
    return replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
        update={"reply": line})))


_AGREES_TO_BUY = re.compile(r"(?:تمام|طيب|ماشي|خلاص|اوكي|أوكي|ok|okay)?\s*(?:هاخدها|هاخده|هاخدهم|هشتريها|هشتريه|"
                            r"موافقة|موافق|يلا|اتفقنا|i'?ll take (?:it|them|one|\d+)|great,? i'?ll take)")


def _a_yes_to_buy_asks_for_details(turn, body):
    """She agreed to buy. The next thing the order needs is her name, phone and how she wants it - not the same
    quantity question again. HO-01 T5: "تمام هاخدها" was answered with "محتاج كام قطعة من شمعة صويا..." once more.
    """
    said = normalize(body.message or "")
    if not _AGREES_TO_BUY.search(said):
        return turn
    reply = str(getattr(turn.response, "reply", "") or "")
    if not reply or not re.search(r"كام قطعة|how many", reply):
        return turn
    ar = _reply_language(body.message) == "ar"
    line = ("تمام. ابعتلي اسمك ورقم موبايلك، وتحب توصيل للقاهرة أو الجيزة ولا تستلم من الفرع؟" if ar
            else "Done. Send me your name and mobile number - and would you like delivery in Cairo or Giza, "
                 "or collection from the branch?")
    return replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
        update={"reply": line})))


def _no_repeated_proposal(turn, body, prepared):
    """The same proposal is never shown twice. A repeat is a re-ask, and a re-ask stalls the order."""
    reply = str(getattr(turn.response, "reply", "") or "")
    if not reply or "تمام؟" not in reply:
        return turn
    rows = list(getattr(prepared, "messages", ()) or ())[:2]
    previous = [str(getattr(row, "content", "") or "").strip() for row in rows
                if str(getattr(row, "sender_type", "") or "").upper() != "CUSTOMER"]
    if not previous:
        return turn
    # A recap does not make the proposal fresh: re-issuing it while the draft has not moved is a re-ask.
    _proposal_shape = re.compile(r"هسجلها قطعة واحدة|هسجل قطعة واحدة|سأ سجلها|shall I record|record it as one")
    repeated = (previous[0] == reply.strip()
                or (bool(_proposal_shape.search(reply)) and bool(_proposal_shape.search(previous[0]))))
    if not repeated:
        return turn
    ar = _reply_language(body.message) == "ar"
    line = ("تمام، الطلب زي ما هو. تحب أأكد الطلب؟" if ar else "Fine - the order stays as it is. Shall I confirm it?")
    return replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
        update={"reply": line})))


def _open_attribute_before_name(turn, body, cart):
    """The detail the order is actually waiting for is asked first: the colour is open, so the colour is asked.

    "اسمي هبة وعنواني فيصل" on a bag with no colour chosen answered "ممكن اسمك بالكامل؟" - a field she had just
    given, asked instead of the one that was still missing.
    """
    reply = str(getattr(turn.response, "reply", "") or "")
    if not reply or not _FULL_NAME_ASK.search(reply):
        return turn
    # Only when she gave the name on this very turn, and only when nothing else in the reply already asks the
    # open attribute: otherwise the name really is the field the order is waiting for.
    if not re.search(r"(?:اسمي|اسمى|انا اسمي|my name is)\s+[\u0600-\u06FF\w]+", normalize(body.message)):
        return turn
    if re.search(r"أنهي لون|أنهي مقاس|اللون اللي يناسبك|المقاس اللي يناسبك", reply):
        return turn
    product = _product_in_view(turn, cart)
    options = getattr(product, "options", None) or {}
    try:
        selection = cart.selection()
    except Exception:
        selection = None
    chosen = bool(getattr(selection, "variantId", None))
    open_options = [str(label) for label, values in dict(options).items() if values]
    if not open_options or chosen:
        return turn
    ar = _reply_language(body.message) == "ar"
    label = open_options[0]
    line = (f"تحب أنهي {label} يناسبك أكتر؟" if ar else f"Which {label} would you like?")
    kept = _FULL_NAME_ASK.sub("", reply)
    kept = re.sub(r"\s{2,}", " ", kept).strip(" ،,")
    return replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
        update={"reply": ((kept + " " + line).strip() if kept else line)})))


def _no_invented_name(turn, body, customer_texts):
    """A greeting may only use a name she gave as her name.

    "تكون هاند ميد" is a question about the product, and the bot greeted her as "يا تكون": the word was taken as a
    name because the order was waiting for one. The greeting now needs her own name statement behind it, and a
    reply may not ask for a name it was just given.
    """
    reply = str(getattr(turn.response, "reply", "") or "")
    if not reply:
        return turn
    said = normalize(body.message)
    recent = [normalize(text) for text in list(customer_texts or ())[-3:]] + [said]
    new_reply = reply
    greeting = _NAME_GREETING.search(new_reply)
    if greeting:
        word = greeting.group(1)
        # A word that is a verb or a function word is never her name, however the slot was filled: "تكون هاند ميد"
        # is a question about the product, and the greeting read "يا تكون".
        word_n = normalize(word)
        never_a_name = word_n in _NEVER_A_NAME
        marked = any(re.search(r"(?:اسمي|اسمى|انا|my name is)\s+" + re.escape(word_n), text) for text in recent)
        # A bare reply to a name ask is her name: "ملك أحمد" on the turn the bot asked for it.
        bare = len(said.split()) <= 3 and re.search(r"(?<!\w)" + re.escape(word_n) + r"(?!\w)", said) is not None
        introduced = (not never_a_name) and (marked or bare)
        if not introduced:
            new_reply = _NAME_GREETING.sub("تمام، ", new_reply, count=1)
            # The name was not hers, so the name question that came with it was not a real ask either: her
            # message was about the product, and the honest answer is that the owner will confirm it.
            if _FULL_NAME_ASK.search(new_reply):
                new_reply = _FULL_NAME_ASK.sub("", new_reply)
                new_reply = re.sub(r"\s{2,}", " ", new_reply).strip(" ،,")
                new_reply = (new_reply + (" هسأل صاحب المحل عن التفاصيل دي وأرد عليك."
                                          if _reply_language(body.message) == "ar"
                                          else " I'll ask the shop owner about this and come back to you.")).strip()
    given = re.search(r"(?:اسمي|اسمى|انا اسمي|أنا اسمي|my name is)\s+([\u0600-\u06FF\w]+)", said)
    # Only a word that can be a name: "اسمي مش ملابس" says what the name is not, and the name question the
    # reply already asked is the answer to it.
    if given and normalize(given.group(1)) in (_NOT_NAME_WORDS | _NOT_A_NAME_AT_ALL | _NAME_STOPWORDS | _NEVER_A_NAME):
        given = None
    if given and _FULL_NAME_ASK.search(new_reply):
        new_reply = _FULL_NAME_ASK.sub("", new_reply)
        new_reply = re.sub(r"\s{2,}", " ", new_reply).strip(" ،,")
        if not new_reply or new_reply in {"تمام،", "تمام"}:
            new_reply = (f"تمام يا {given.group(1)}، الاسم اتسجل. تحب نكمل الطلب؟" if _reply_language(body.message) == "ar"
                         else f"Thanks {given.group(1)}, your name is saved. Shall we carry on with the order?")
    if new_reply == reply:
        return turn
    return replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
        update={"reply": new_reply})))


async def _policy_is_not_a_complaint(turn, body, bounded=None, scope=None, token=None):
    """A question about how returns work is a policy answer, even when it says استرجاع.

    The complaint intake answers "آسف على اللي حصل. ممكن تقولي إيه المشكلة؟" to a customer who asked whether she can
    return something. Nothing has gone wrong in that turn, so nothing in it may be treated as a complaint: the
    template fires only on damage, delay or a wrong item.
    """
    said = normalize(body.message)
    # Only a question about the policy: "عايزة أرجّع المنتج" is a request to return and belongs to the owner,
    # so it keeps the handoff its own answer carries.
    asks = ("؟" in body.message or "?" in body.message
            or re.match(r"^(?:لو|طب|ينفع|ممكن|هل|ايه|إيه|what|can|could|if)\b", said) is not None)
    if not asks:
        return turn
    if not any(normalize(word) in said for word in _POLICY_WORDS):
        return turn
    if any(normalize(word) in said for word in _FAULT_WORDS):
        return turn
    reply = str(getattr(turn.response, "reply", "") or "")
    if not any(normalize(phrase) in normalize(reply) for phrase in _COMPLAINT_INTAKE):
        return turn
    ar = _reply_language(body.message) == "ar"
    language = "ar" if ar else "en"
    policy, unread = None, False
    if bounded is not None:
        # The record is read here rather than assumed: this branch exists because the complaint template answered a
        # policy question, and the old fallback then said the policy was not recorded on a store that records one.
        try:
            outcome = await bounded.get_business_info(scope=scope, context_token=token)
            unread = _note_business_read('policy_not_complaint', outcome)
            settings = getattr(getattr(getattr(outcome, "envelope", None), "data", None), "settings", None)
            policy = getattr(settings, "returnPolicy", None) or None
        except Exception as error:
            _log_failure('policy_not_complaint_read', error)
            unread = True
    if policy:
        policy = str(policy).strip()
    elif unread:
        # The read did not land, so nothing is known about the record and nothing may be said about it.
        from .data.business_info import unread_business_answer
        policy = unread_business_answer(language)
    else:
        policy = ("هسأل صاحب المحل عن شروط الاسترجاع وهو يرد عليك." if ar
                  else "I'll ask the shop owner about the return terms and come back to you.")
    return replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
        update={"reply": policy, "requiresReview": False})))


def _a_confirmed_line_is_not_an_empty_order(turn, body, cart):
    """A contentless follow-up never resets the conversation and never denies a line the bot itself confirmed.

    "كام بقى" after the beige bracelet was confirmed at 180 answered "مفيش حاجة في الطلب لسه" - the bot denying,
    one turn later, an item it had just priced.
    """
    reply = str(getattr(turn.response, "reply", "") or "")
    flat = normalize(reply)
    denial = ("مفيش حاجة في الطلب" in flat or "الطلب فاضي" in flat or "مفيش حاجة لسه" in flat
              or "nothing in your order" in flat or "your order is empty" in flat)
    if not denial:
        return turn
    lines = list(getattr(cart, "items", {}).values()) if getattr(cart, "items", None) else []
    if not lines and getattr(cart, "pending_lines", None):
        lines = []
    if not lines:
        return turn
    item = lines[-1]
    product = (getattr(cart, "products", None) or {}).get(item.productId)
    name = str(getattr(product, "name", "") or "")
    price = getattr(item, "unitPrice", None)
    ar = _reply_language(body.message) == "ar"
    if not name or price is None:
        return turn
    text = (f"{name} بـ{float(price):.0f} جنيه، وهو في طلبك. محتاج كام قطعة؟" if ar
            else f"{name} is {float(price):.0f} EGP and it is in your order. How many would you like?")
    return replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
        update={"reply": text, "requiresReview": False})))


def _place_outside_refusal(turn, body, settings):
    """An address or a place the store cannot serve is refused, wherever the turn came from.

    This ran only at the end of the conversation function, so a checkout turn - a name, a phone or an address on an
    open draft - returned before it: "مقيم في إسكندرية، سموحة" was recorded as the shipping address and the order was
    summarised for a city the store does not deliver to.
    """
    from .pipeline.evidence_planner import _PLACE_OUTSIDE, _PLACES_OUTSIDE, _PLACES_INSIDE
    said = str(body.message or "")
    text = normalize(said)
    outside = _PLACE_OUTSIDE.search(said) or _PLACE_OUTSIDE.search(text)
    if outside is None or _PLACES_INSIDE.search(text):
        return turn
    if getattr(settings, "deliveryEnabled", None) is False:
        return turn
    reply = getattr(turn.execution.response, "reply", "") or ""
    if re.search(r"مفيش توصيل|مش بنوصل|التوصيل غير متاح|غير متاح دلوقتي|no delivery|do not deliver", reply):
        return turn
    place = _PLACES_OUTSIDE.get(outside.group(0), outside.group(0))
    ar = _reply_language(body.message) == "ar"
    line = (f"مفيش توصيل {with_lam(place)}. التوصيل عندنا داخل القاهرة والجيزة بس. تحب تستلم من الفرع؟" if ar
            else f"We do not deliver to {place} - delivery is inside Cairo and Giza only. Would you like to "
                 f"collect from the branch instead?")
    return replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
        update={"reply": line, "requiresReview": False, "orderCandidate": None, "orderDraft": None})))


def _address_claim(turn, body, settings):
    """What a reply may claim to have recorded, and what it must answer instead.

    Two failures in one place. A complaint about the delivery cost is not an address, so the turn answers the cost -
    the window, the recorded fee and the free pickup - and claims nothing. And when an address really was given, the
    claim names it, the same way the phone claim names the number.
    """
    response = turn.execution.response
    reply = response.reply or ""
    if not reply:
        return turn
    said = normalize(body.message)
    claims_address = bool(re.search(r"العنوان اتسجل|address (?:was |is )?(?:saved|recorded)", reply))
    if not claims_address:
        return turn
    real_address = bool(re.search(r"شارع|ميدان|مقيم|ساكن|عنواني|عنوانى|عماره|عمارة|شقه|شقة|الدقي|الدقى|"
                                  r"المهندسين|المعادي|المعادى|فيصل|الهرم|مدينة نصر", said))
    complaint = bool(re.search(r"كتير|غالي|غاليه|مبالغ|expensive|too\s+much|steep", said))
    if complaint and not real_address:
        ar = _reply_language(body.message) == "ar"
        fee = getattr(settings, "deliveryFee", None)
        line = ("التوصيل للجيزة والقاهرة من يومين لـ4 أيام عمل." if ar
                else "Delivery to Cairo and Giza takes 2-4 working days.")
        if fee is not None:
            line += (f" رسوم التوصيل المسجلة: {float(fee):.0f} جنيه" if ar
                     else f" Recorded delivery fee: {float(fee):.0f} EGP")
        line += (" أو تستلم من الفرع من غير رسوم." if ar else " Or collect from the branch with no fee.")
        rest = re.sub(r"^\s*(?:تمام،?\s*)?(?:الاسم|الرقم|العنوان|و|\s)*\s*اتسجل\.?\s*", "", reply).strip()
        return replace(turn, execution=replace(turn.execution, response=response.model_copy(
            update={"reply": (line + (" " + rest if rest else "")).strip(), "requiresReview": False})))
    if real_address:
        # Name the address that arrived, from her own words, so the claim can be checked by the person reading it.
        said_raw = re.sub(r"^(?:تمام،?\s*)?(?:أنا\s+)?(?:و?عنواني\s+|و?العنوان\s+|مقيم(?:ة)?\s+في\s+|ساكن(?:ة)?\s+في\s+)", "",
                          str(body.message or "").strip())
        said_raw = said_raw.strip(" .،")
        if said_raw and said_raw not in reply:
            return replace(turn, execution=replace(turn.execution, response=response.model_copy(
                update={"reply": re.sub(r"العنوان اتسجل", "العنوان اتسجل: " + said_raw, reply, count=1)})))
    return turn


def _fulfilment_choice(turn, body, customer_texts, settings):
    # Delivery or pickup is a choice she can decline, so it is asked before a street address: asking for the full
    # address presumes delivery and quietly removes the pickup option the store's own settings offer.
    try:
        _fulfil_reply = turn.execution.response.reply or ""
        _asks_address = ("عنوان التوصيل بالتفصيل" in _fulfil_reply
                         or "full delivery address" in _fulfil_reply)
        _said_fulfil = normalize(body.message)
        _chose_pickup = bool(re.search(r"استلام|استلم|الفرع|pickup|collect", _said_fulfil))
        _chose_delivery = bool(re.search(r"توصيل|يوصل|دليفري|deliver", _said_fulfil))
        _asked_before = any(re.search(r"استلام|استلم|الفرع|pickup|collect|توصيل|يوصل|deliver",
                                      normalize(text)) for text in (customer_texts[:-1] or ()))
        if _asks_address and not (_chose_pickup or _chose_delivery or _asked_before):
            _ar_fulfil = _reply_language(body.message) == "ar"
            _choice = ("تحب توصيل للقاهرة أو الجيزة ولا تستلم من الفرع؟" if _ar_fulfil
                       else "Would you like delivery inside Cairo or Giza, or collection from the branch?")
            _lead_fulfil = _fulfil_reply.split("عنوان التوصيل بالتفصيل")[0].strip() or ""
            turn = replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
                update={"reply": ((_lead_fulfil + " " + _choice).strip() if _lead_fulfil else _choice),
                        "requiresReview": False})))
            _rule_now = "fulfilment_choice"
        elif (_chose_delivery and "العنوان" not in _fulfil_reply and "؟" not in _fulfil_reply
              and ("معنديش" in _fulfil_reply or not _fulfil_reply.strip() or "التوصيل" in _fulfil_reply)
              and "مش متسجل" not in _fulfil_reply and "مش مسجل" not in _fulfil_reply):
            # Choosing delivery always ends by asking for the address, in the same reply, with one question mark.
            # Three builds failed here because the condition only fired when the reply was empty or a dead end: on
            # the wire the turn answers the window and the fee properly, and then asks nothing.
            _ar_delivery = _reply_language(body.message) == "ar"
            _fee_chosen = getattr(settings, "deliveryFee", None)
            _ask_address = ("ابعتلي العنوان بالتفصيل (المحافظة، المدينة، الشارع)؟" if _ar_delivery
                            else "Send me the full address (governorate, city, street)?")
            _base_delivery = _fulfil_reply.strip().rstrip(" .")
            if not _base_delivery or "معنديش" in _base_delivery:
                _base_delivery = ("التوصيل للقاهرة والجيزة" if _ar_delivery else "Delivery inside Cairo and Giza")
                if _fee_chosen is not None:
                    _base_delivery += (f" بـ{float(_fee_chosen):.0f} جنيه" if _ar_delivery
                                       else f" is {float(_fee_chosen):.0f} EGP")
                _base_delivery += "."
            elif not _base_delivery.endswith((".", "!", "؟")):
                _base_delivery += "."
            turn = replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
                update={"reply": (_base_delivery + " " + _ask_address).strip(), "requiresReview": False})))
            _rule_now = "delivery_chosen"
        elif _chose_pickup and ("العنوان اتسجل" in _fulfil_reply or "address" in _fulfil_reply.lower()):
            # Pickup means no address: claiming one was recorded, or asking for one, contradicts her own choice.
            _pickup_reply = re.sub(r"\s*تمام،?\s*العنوان اتسجل\.?\s*", " ", _fulfil_reply)
            _pickup_reply = re.sub(r"\s{2,}", " ", _pickup_reply).strip()
            _pickup_reply = ("تمام، هتستلم من الفرع. " + _pickup_reply).strip() if _pickup_reply else "تمام، هتستلم من الفرع."
            turn = replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
                update={"reply": _pickup_reply, "requiresReview": False})))
            _rule_now = "pickup_chosen"
    except Exception as error:
        _log_failure('fulfilment_choice', error)
    return turn


# A return, a refund, or the money itself: the store's recorded sentence answers the terms, and the amount is
# the owner's call. This is the third route: the branch that answers these turns used to decide without the
# record in hand and hand off on a store that records a policy, so the record is read here, once, and quoted.
_MONEY_OR_RETURN = re.compile(r"استرجاع|استرداد|ارجاع|إرجاع|ارجّع|أرجّع|ارجعه|أرجعه|مرتجع|ترجيع|"
                              r"فلوسي|فلوس|المبلغ|مش هدفع|مش هدقع|"
                              r"refund|money back|return", re.I)


def _note_business_read(stage, outcome):
    """Log a business read that did not land, so a failed read is never mistaken for a record that says nothing."""
    status = getattr(outcome, "status", None)
    if status in {RetrievalStatus.INVALID, RetrievalStatus.UNAVAILABLE,
                  RetrievalStatus.AUTHORIZATION_FAILED, RetrievalStatus.SCOPE_MISMATCH}:
        logger.error("conversation stage=%s business_read status=%s error=%s",
                     stage, getattr(status, "value", status), getattr(outcome, "error", None))
        return True
    return False


async def _read_return_policy_state(bounded, scope, token):
    """(the recorded return policy or None, whether the read itself failed).

    The two are kept apart: a record that carries no policy and a read that never landed look the same to a caller
    that only takes the value, and only one of them licenses the sentence "she records nothing".
    """
    try:
        outcome = await bounded.get_business_info(scope=scope, context_token=token)
        if _note_business_read('read_return_policy', outcome):
            return None, True
        info = getattr(outcome, "envelope", None)
        settings = getattr(getattr(info, "data", None), "settings", None)
        if settings is None:
            return None, False
        policy = getattr(settings, "returnPolicy", None)
        return (str(policy).strip() if policy else None), False
    except Exception as error:
        _log_failure('read_return_policy', error)
        return None, True


async def _read_return_policy(bounded, scope, token):
    """The store's recorded return policy, read from the business record, or None when it records none."""
    policy, _ = await _read_return_policy_state(bounded, scope, token)
    return policy


async def _refund_route(turn, body, bounded, scope, token):
    """A return, refund or money question, answered from the store's own record.

    The terms come from the record, quoted as stored. The amount is not the bot's to settle: it says the owner
    decides and that the message reaches them. With no policy recorded it hands off and asserts nothing about
    the record - not a policy, and not that there is none.
    """
    said = str(body.message or "")
    if not _MONEY_OR_RETURN.search(normalize(said)) and not _MONEY_OR_RETURN.search(said):
        return turn
    reply = getattr(turn.execution.response, "reply", "") or ""
    policy = await _read_return_policy(bounded, scope, token)
    if policy is None:
        return turn          # nothing recorded: the branch that already hands off is the honest answer
    if policy in reply:
        return turn          # already quoted: never say it twice
    ar = _reply_language(body.message) == "ar"
    line = (f"آسف على اللي حصل. {policy} والمبلغ صاحب المحل هو اللي بيقرره، وهوصله طلبك." if ar
            else f"I'm sorry about that. {policy} The owner decides the amount, and I'll pass your message on.")
    return replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
        update={"reply": line})))


# The not-found sentence, and the shapes that must never be answered with it. A turn the pipeline could not
# place is a turn nobody understood, not a turn that proves the shop does not sell the thing: the store's own
# catalogue is the only thing that can say what the store has, and a search that found nothing is not it.
# The shapes that mean "nothing claimed this turn": the not-found line, the catalogue dump, the empty
# acknowledgement, and the complaint apology that asks what the problem is when she has already said it.
_NOT_FOUND_REPLY = re.compile(r"مش لاقي حاجة في المتجر|مش لاقي المنتج ده في المتجر|"
                              r"مفيش عندنا|ده المتاح عندنا|المتاح عندنا|الأقسام عندنا|"
                              r"تحب أساعدك في حاجة معينة|ممكن تقولي إيه المشكلة بالظبط|"
                              r"مش قادر (?:أ|ا)?تحقق من معلومات المنتج|"
                              r"can'?t find|nothing in the store matches|could not verify the product", re.I)

# A need, not a product name: she describes what she wants it for, and the store's own noun for that thing is
# the way in. Small and explicit on purpose - each entry is a word a customer uses and a word the catalogue uses.
_NEED_NOUNS = (
    (re.compile(r"مفاتيح|مفتاح|keychain|key\s*ring"), ("ميدالية", "مفتاح", "keychain")),
    (re.compile(r"هدية|هديه|gift"), ("هدية", "طقم", "شمعة")),
    (re.compile(r"تعليق|ديكور|حيطة|حيطه|wall"), ("مكرمية", "ديكور")),
)


def _first_price(product):
    """The lowest recorded price on a catalogue product, or None. Read, never worked out."""
    prices = []
    for variant in getattr(product, "variants", ()) or ():
        price = getattr(variant, "effectivePrice", None)
        if price is None:
            continue
        try:
            prices.append(Decimal(str(price)))
        except (ArithmeticError, ValueError):
            continue
    return min(prices) if prices else None


async def _unplaced_route(turn, body, draft, bounded, scope, token, customer_texts=()):
    """The last route: what to say when nothing above claimed the turn.

    It runs only when the answer would be the not-found line, and it may never say the store does not sell the
    thing - that is the one sentence it exists to stop. Four moves: bind a need to the catalogue's own noun,
    answer what a statement implies, read back the order she already has, and hand a procedure or a fact the
    store does not hold to the owner.
    """
    reply = getattr(turn.execution.response, "reply", "") or ""
    if reply.strip() and not _NOT_FOUND_REPLY.search(reply):
        return turn
    said = str(body.message or "").strip()
    text = normalize(said)
    if not text:
        return turn
    ar = _reply_language(body.message) == "ar"

    def answer(line):
        return replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
            update={"reply": line, "requiresReview": False, "orderCandidate": None})))

    # 1. Bind: she named a use, not a product. The catalogue's own noun for that use is what answers her.
    for pattern, nouns in _NEED_NOUNS:
        if not pattern.search(text):
            continue
        for noun in nouns:
            product = await _product_named(noun, bounded, scope, token)
            if product is None:
                continue
            price = _first_price(product)
            name = getattr(product, "name", "") or noun
            if price is None:
                return answer(f"عندنا {name}. تحب أشوفهولك؟" if ar else f"We have {name}. Shall I show it to you?")
            amount = f"{price:.2f}".rstrip('0').rstrip('.')
            return answer((f"عندنا {name} بـ{amount} جنيه. تحب أشوفهالك؟" if ar
                           else f"We have {name} at {amount} EGP. Shall I show it to you?"))
    # 2. Implication: a statement or a preference, answered for what it means rather than as a product search.
    if re.search(r"(?:مش|لا)\s*(?:عايزة|عايزه|عايز|عاوز|عاوزه)\s*(?:بديل|استبدال|غيرها)|"
                 r"(?:don'?t|do not)\s*want\s*(?:a\s*)?(?:replacement|alternative)", text):
        return answer(("تمام، مش هعرض عليك بديل. طلبك مع صاحب المحل وهو اللي هيحدد المبلغ." if ar
                       else "Understood - no replacement. Your order is with the shop owner, who decides the amount."))
    if re.search(r"(?:مفيش|من\s*غير)\s*(?:ال)?\s*50|مفيش\s*رسوم|no\s*fee", text):
        return answer(("لو الاستلام من الفرع، مفيش رسوم توصيل. التوصيل ليه رسومه المسجلة عند المحل." if ar
                       else "Collection from the branch has no delivery fee. Delivery carries the shop's recorded fee."))
    if re.search(r"(?:معلش|طب|طيب)?\s*(?:عايزة|عايزه|عايز|عاوزة|عاوز|ه)?\s*(?:اسأل|اسال)\s*بس|let\s*me\s*just\s*ask", text):
        return answer(("اتفضلي، اسألي وأنا أجاوبك." if ar else "Go ahead - ask me anything."))
    # 3. Read-back: she wants what she already has, together, in one number.
    if re.search(r"(?:ال)?كل(?:هم|ه|ها)?\s*(?:مع\s*بعض|سوا|معًا)|all\s*(?:together|of\s*them)", text):
        if draft is not None and getattr(draft, "items", ()):
            lines = [f"{item.quantity} × {item.productName} = {item.unitPrice * item.quantity:.2f}"
                     for item in draft.items]
            total = sum((item.unitPrice * item.quantity for item in draft.items), Decimal("0.00"))
            return answer(("اللي في طلبك: " if ar else "Your order: ") + "، ".join(lines)
                          + (f". الإجمالي {total:.2f} جنيه." if ar else f". Total {total:.2f} EGP."))
        candidates = list(getattr(getattr(turn.execution, "retrieval", None), "candidates", ()) or ())
        priced = [(getattr(product, "name", ""), _first_price(product)) for product in candidates[:5]]
        priced = [(name, price) for name, price in priced if name and price is not None]
        if priced:
            total = sum((price for _, price in priced), Decimal("0.00"))
            listed = "، ".join(f"{name} بـ{price:.2f} جنيه" for name, price in priced)
            return answer((f"اللي عندنا من اللي ذكرتيه: {listed}. لو خدتيهم كلهم: {total:.2f} جنيه." if ar
                           else f"Of what you mentioned: {listed}. All together: {total:.2f} EGP."))
        # Nothing in the draft: the products she named are still in what she said, so they are read by name.
        from .chat.suggestions import split_items
        named = []
        for said_text in reversed(list(customer_texts or ())):
            parts = [part.strip() for part in split_items(said_text) if part.strip()]
            if len(parts) >= 2:
                named = parts
                break
        priced = []
        for part in named[:4]:
            product = await _product_named(part, bounded, scope, token)
            if product is None:
                continue
            price = _first_price(product)
            if price is not None:
                priced.append((getattr(product, "name", "") or part, price))
        if len(priced) >= 2:
            # What resolved is listed with its real price, and the rest is asked for. No sum: a message can name
            # three things in two clauses, so a total here would be a total for some of what she asked for and
            # would read as all of it.
            listed = "، ".join(f"{name} بـ{price:.2f} جنيه" for name, price in priced)
            return answer((f"اللي لقيته من اللي ذكرتيه: {listed}. قوليلي الباقي وأنا أجمعهولك كله." if ar
                           else f"What I found of what you mentioned: {listed}. Tell me the rest and I will "
                                f"add it all up."))
        return answer(("قوليلي القطع اللي عايزة تجمعيها وأنا أحسبلك الإجمالي." if ar
                       else "Tell me which items to add up and I will give you the total."))
    # 4. Hand-off: a procedure or a fact the store does not hold. Say whose answer it is, invent nothing.
    if re.search(r"(?:اجيبه|أجيبه|ارجعه|أرجعه|هجيبه|ابعته|أبعته)\s*(?:ازاي|إزاي)|how\s*do\s*i\s*(?:bring|return|send)", text):
        # Only the half her record holds: pickupEnabled is true, so collection at the branch is real. There is no
        # recorded courier return route, and naming one would be a procedure her shop never gave.
        return answer(("الاستلام من الفرع متاح، وصاحب المحل هو اللي بيأكد طريقة الاسترجاع." if ar
                       else "Collection at the branch is available, and the shop owner confirms how returns work."))
    # A defect she is reporting, never a hypothetical one: "طب لو مفيش عيب فيه" is a question about the policy,
    # and answering it with an apology and a photo request reads as if something had already gone wrong.
    _fault = re.search(r"مقطوع|مقطوعه|مقطوعة|عيب|عيبه|مش شغال|مش شغاله|باظ|باظت|بايظ|خربان|ناقص|"
                       r"ريحتها راحت|مش زي ما|broken|damaged|defect|faulty", text)
    _negated = re.search(r"(?:مفيش|مش فيه|من غير|لو مش|بدون|no)\s+(?:\w+\s+){0,2}(?:عيب|مشكلة|problem|defect)",
                         text) or re.search(r"لو\s+(?:مفيش|مش)", text)
    if _fault and not _negated:
        # She has said what is wrong. Asking her what the problem is reads as not having listened, and the two
        # things the owner needs are the photo and the order number.
        return answer(("آسف على اللي حصل. ابعتلي صورة الحاجة ورقم الطلب، وأنا هوصلها لصاحب المحل." if ar
                       else "I'm sorry about that. Send me a photo of the item and the order number, and I'll "
                            "pass it to the shop owner."))
    if re.search(r"(?:ارميها|أرميها|ارميها|هروح فيها|أروح فيها|اشيلها في|أشيلها في|bin\s*it|throw\s*it)", text):
        # "Should I bin it?" is a policy question, not permission: the recorded terms answer it, the owner
        # decides the money, and nothing tells her to throw her own purchase away.
        policy = await _read_return_policy(bounded, scope, token)
        if policy:
            return answer((f"مترميهاش. {policy} وصاحب المحل هو اللي بيقرر." if ar
                           else f"Do not throw it away. {policy} The owner decides."))
        return answer(("مترميهاش. صاحب المحل هو اللي يقرر، وهوصله رسالتك." if ar
                       else "Do not throw it away. The owner decides, and I will pass your message on."))
    if re.search(r"(?:هعمل|هعمل|اعمل|أعمل|هتصرف|اعمل ايه|أعمل إيه)\s*(?:ايه|إيه)|what\s*(?:should|do)\s*i\s*do", text):
        return answer(("هوصل طلبك لصاحب المحل وهو اللي يراجعه ويرد عليك. لو عندك رقم الطلب ابعتهولي وأنا أرفقه." if ar
                       else "I'll pass this to the shop owner, who will review it and reply. If you have the "
                            "order number, send it and I'll attach it."))
    if re.search(r"(?:امر|أمر|اجي|أجي|هاجي|هأجي|هيجي)\s*(?:النهاردة|النهارده|اليوم)|come\s*today", text):
        return answer(("مش أقدر أأكدلك مواعيد النهاردة من هنا. صاحب المحل يرد عليك ويقولك." if ar
                       else "I can't confirm today's opening from here. The shop owner will reply and tell you."))
    if re.search(r"(?:ابعتلي|ابعتهولي)?\s*(?:تاكيد|تأكيد)\s*(?:ال)?(?:طلب|اوردر)|send\s*me\s*(?:the\s*)?(?:order\s*)?confirmation", text):
        return answer(("تأكيد الطلب بيتبعت بعد ما الطلب يكتمل. تحب نكمل تفاصيله؟" if ar
                       else "The order confirmation goes out once the order is complete. Shall we finish it?"))
    if re.search(r"رقم(?:هم|وا|كو|ه)|تليفون(?:هم|كو)|whats?\s*their\s*number", text) and not re.search(r"\d{7,}", text):
        return answer(("مفيش رقم فرع مسجل عندي أبعتهولك. صاحب المحل هيتواصل معاك على الرقم اللي عندي." if ar
                       else "I have no branch number recorded to give you. The shop owner will contact you on the "
                            "number I have."))
    return turn


def _one_question(turn):
    """At most one question per reply, and it ends with a question mark.

    Two questions joined by a full stop read like a form: "تحب أنهي المقاس يناسبك أكتر. محتاج كام قطعة؟" The choice
    question stays as information - the options and their prices are already stated above it - and the question
    that blocks the order is the one that is asked.
    """
    response = turn.execution.response
    reply = (response.reply or "").strip()
    if not reply:
        return turn
    sentences = [part for part in re.findall(r"[^.؟?!]+[.؟?!]?", reply) if part.strip()]
    # A question can arrive already closed with a full stop by an earlier stage ("... أكتر. تحب كام قطعة؟"), so the
    # shape counts, not only the question mark.
    _ASK_SHAPE = re.compile(r"^\s*(?:تحب|تحبي|عايز|عايزة|ممكن|ينفع|which|what|how|would|do you|can you)\b|أنهي|انهي")
    questions = [index for index, part in enumerate(sentences)
                 if part.strip().endswith(("؟", "?")) or _ASK_SHAPE.search(part)]
    if len(questions) <= 1:
        return turn
    for index in questions[:-1]:
        sentence = sentences[index].strip()
        stated = " ".join(sentences[:index])
        options_stated = len(re.findall(r"\d", stated)) >= 2
        _choice = re.search(r"(?:أنهي|انهي|أي واحد|which)\s+(.+?)(?:\s+يناسبك|\s*[.؟?]|$)", sentence)
        if _choice:
            # The option word itself ("اللون", "المقاس") is information she needs to answer, so the choice
            # question becomes an invitation that keeps it instead of disappearing.
            _option_word = _choice.group(1).strip()
            sentences[index] = ("اختاري " + _option_word + " اللي يناسبك." if not re.search(r"[a-zA-Z]", sentence)
                                else "Tell me which " + _option_word + " you'd like.")
        elif options_stated:
            sentences[index] = ""
        else:
            sentences[index] = sentence.rstrip("؟?") + "."
    rebuilt = re.sub(r"\s{2,}", " ", " ".join(part.strip() for part in sentences if part.strip())).strip()
    return replace(turn, execution=replace(turn.execution, response=response.model_copy(update={"reply": rebuilt})))


def _asks_about_a_product(text):
    """A question about a product she names, the one shape whose answer depends on the conversation's own line."""
    from .chat.understanding import asks_about_a_named_product
    return asks_about_a_named_product(text)


async def execute_conversation(body,token,data,interpreter,responder,settings):
    from .chat.suggestions import DraftCart, SuggestedItem, draft_action, split_items
    from .nlu import detect_language
    import re
    scope=ExpectedScope(business_id=body.businessId,customer_id=body.customerId,conversation_id=body.conversationId)
    bounded=RequestProductData(data,scope,token,allowed_tools=CONVERSATION_TOOLS)
    replay=ChatSession(bounded,scope,ConversationInterpreter(settings=settings),NaturalResponder(None,settings))
    cart=DraftCart()
    draft=None            # the order draft this turn could see, when the history was complete enough to read one
    prepared=None         # the served history, when this turn needed it: the only place the last reply lives
    status='not_requested'
    clarify=None
    requested_action=draft_action(body.message)
    # A store-fact question (shipping, payment, returns, delivery time) is answered from the store's own
    # settings, whatever product question was left open before it: the product in view must not swallow it.
    store_fact = Intent.GENERAL_INFO in route_current_inquiry(body.message).intents
    contextual=needs_conversation_history(body.message)
    draft_safe=True
    prior_customer_texts=[]

    async def run(text, session, message_id, *, historical=False, prepared_understanding=None, selector_only=False,
                  forced_action=None):
        if selector_only:
            # Browsing context only (which list/product the customer was looking at): never touches the cart.
            turn=await session.send(text,context_token=token,message_id=message_id)
            check_authorization(turn.execution)
            return turn
        action=forced_action if forced_action is not None else draft_action(text)
        # "عايزة أطلبها" / "عايزه اطلعها" with the product AND its colour carried in the request: the line she
        # is asking to continue is the one in view. On a partial history there is no replay to rebuild it from
        # prose, so it is held from the selection itself - the same source the colour answer used.
        # A message that names its own subject is not about the product in view: "هل عندكم قمصان؟" names a
        # product the store may not have, and holding the line in view for it made the cart answer the question
        # with "how many of the keychain?" - the count question was composed from a product she never asked
        # about. The hold is for a message that only refers to the line ("عايزة أطلبها", "الاخضر", "2"), never
        # for one that brings a subject of its own.
        if (not historical and not cart.items and not cart.pending_lines
                and carried_product is not None and carried_variant is not None
                and action in {'set', 'add'} and _answers_the_line_in_view(text, carried_product)):
            cart.hold(str(carried_product.id), str(carried_variant.id), None,
                      getattr(carried_product, "name", None))
            cart.products[carried_product.id] = carried_product
            cart.held_from_selection = True
        if action == 'discount' and not cart.items and not historical:
            # A discount question with nothing selected is a store-policy question, not a draft edit.
            from .chat.understanding import Meaning, Understood
            from .schemas.inquiry import Inquiry
            meaning=rules_meaning(text,Selection()).model_copy(update={"act":"other"})
            prepared_understanding=Understood(Inquiry(text=text,intent_hint="GENERAL_INFO"),meaning,"rules")
            action=None
        before_items, before_labels = dict(cart.items), dict(cart.labels)
        # Only a purchase request splits: "بكام الشنطة والشمعة" names two products in a price question and
        # must still be answered as one question about both.
        # A complaint or a policy question is one sentence, not two purchases: "المنتج اللي وصلني مكسور
        # وعايزة أشتكي" must reach the complaint handler whole, never split on "وعايزة" into a stray answer.
        from .data.business_info import business_topics as _business_topics
        _one_message = bool(set(_business_topics(text)) & {"complaint", "returns", "order_status", "wholesale", "website"})
        parts=split_items(text) if (_multi_purchase(text) and action in {None, 'set', 'add'} and not _one_message) else [text]
        turn=None
        _first_turn=None
        _deferred=False
        _deferred_name=None
        for index, part in enumerate(parts):
            phrase=part if index==0 else ('عايز ' if detect_language(text)=='ar' else 'I want ') + part
            semantic=phrase
            if action == 'add':
                semantic=re.sub(r'^(?:add|also)\s+', 'I want ', semantic, flags=re.I)
            elif action == 'replace':
                # Drop the instruction words and keep the product the customer actually named: "لأ غيرها لشنطة..."
                # must search "شنطة...", not "لشنطة...".
                semantic=re.sub(r'^(?:(?:لأ|لا|لاء)\s+)?(?:change it to|make it|change|replace|'
                                r'(?:غيرها|غيروها|بدلها|بدلوها|خليها|حولها|اعمليها|اعملها)\s*(?:ل|لى|إلى|الي|ب|بـ)?)'
                                r'\s*', '', semantic, flags=re.I)
                selected=cart.selection()
                if selected is not None:
                    session.selection=selected
            # A name, a phone or an address on a line that is half-built is a checkout detail for THAT line, so it
            # is understood like any other turn: a prepared clarification would drop the product and the variant
            # the line already has, and the answer would ask for something already chosen.
            if prepared_understanding is not None and session.selection.products and _contact_detail(phrase):
                prepared_understanding=None
            # The conversation is handed to the pipeline only for a question about a product she names: that is
            # the turn whose answer depends on what the conversation already settled on it.
            turn=await session.send(semantic,context_token=token,message_id=message_id,
                                    prepared_history=(prepared if _asks_about_a_product(phrase) else None),
                                    prepared_understanding=prepared_understanding)
            check_authorization(turn.execution)
            if index == 0:
                _first_turn = turn
            if action is not None:
                _applied = cart.apply(phrase,turn,defer=index > 0 and _multi_purchase(text))
                if _applied == 'deferred' and not historical:
                    _deferred = True
                    _deferred_name = getattr(cart, "deferred", None) or part

            else:
                # A colour or a quantity on its own finishes the item already
                # being chosen; without this the item is silently dropped.
                finished = cart.absorb(phrase, turn)
                if finished is not None and not historical:
                    action = finished
                elif not historical and not cart.items and (option_answer or explicit_quantity(phrase) is not None):
                    # The product in view, one variant the customer just named, and a quantity they already
                    # gave earlier in this conversation: that is a complete line, and nothing is guessed.
                    action = cart.complete_from_context(phrase, turn, carried_quantity[0])
                if action == 'remove' and not cart.invalid:
                    selected=cart.selection()
                    if selected is not None:
                        session.selection=selected
        if len(parts) > 1 and _first_turn is not None:
            # Two products named in one message: the first one's answer is the reply, and the open line is
            # asked about by name. Taking the last part's turn answered only the second product and dropped
            # the first; saying nothing about the queued one left her not knowing it was set aside.
            from .schemas.suggestions import CanonicalAiResponse as _Response
            _line = cart.pending_lines[0] if cart.pending_lines else None
            # The line is what the next answer is about, so it is what the request carries forward. When there is
            # no line - the plan resolved no product for this turn, which is what happens when the answer is a
            # colour for the product the Backend already carried - the carried product is still the subject:
            # writing None there is what left the live colour turn with no selection at all, so the Backend had
            # nothing to persist and the next request arrived without a lastSelection.
            _line_selection = ({'productId': str(_line.get('productId')), 'variantId': _line.get('variantId')}
                               if _line is not None else
                               ({'productId': str(getattr(carried_product, 'id', '')),
                                 'variantId': (str(getattr(carried_variant, 'id', '')) or None)}
                                if carried_product is not None and option_answer else None))
            _product = cart.products.get(_line.get("productId")) if _line is not None else None
            _open_name = getattr(_product, "name", "") or ""
            if not _open_name:
                # The line in view is not always the half-built one in pending_lines: when it is a finished item
                # the name came back empty and the deferral read "خلينا نكمل  الأول" with the product missing and
                # two spaces where its name belonged. The first product of the message is the one being deferred
                # from, so its name comes from the answer that was just built for it.
                _first_sel = getattr(getattr(_first_turn, "response", None), "selection", None)
                _first_pid = str(getattr(_first_sel, "productId", "") or "")
                _open_name = str(getattr(cart.products.get(_first_pid), "name", "") or "") if _first_pid else ""
            if not _open_name:
                _first_plan = tuple(getattr(getattr(getattr(_first_turn, "execution", None), "plan", None),
                                            "products", ()) or ())
                _open_name = str(getattr(_first_plan[0], "name", "") or "") if len(_first_plan) == 1 else ""
            _ar = turn.understanding.meaning.language == 'ar'
            _question = cart.open_question(_line, "ar" if _ar else "en") if _line is not None else None
            # The question belongs to the product this turn answered. Naming the line she set aside asks her for a
            # count of the sheet while the sentence prices the bag - one reply, two products, which is the most
            # confusing thing the bot does. When they differ, the count is asked with no name at all, and the line
            # she left is asked about on its own turn.
            _plan_now = tuple(getattr(getattr(getattr(_first_turn, "execution", None), "plan", None),
                                       "products", ()) or ())
            _answered_pid = (str(getattr(_plan_now[0], "product_id", "")) if len(_plan_now) == 1 else "") or \
                str(getattr(getattr(getattr(_first_turn, "response", None), "selection", None),
                            "productId", "") or "")
            if _question and _line is not None and _answered_pid and str(_line.get("productId")) != _answered_pid:
                _question = ("محتاج كام قطعة؟" if _ar else "How many would you like?")
            _lead = ""
            if _deferred and _deferred_name:
                # The sentence always names what it is deferring from: an unnamed "الأول" is a sentence that
                # tells her nothing about which item she is finishing.
                _open_label = _open_name or ("الطلب الحالي" if _ar else "the current order")
                _lead = (f"خلينا نكمل {_open_label} الأول، وبعد كده نضيف {_deferred_name}. " if _ar
                         else f"Let us finish {_open_label} first, then I will add {_deferred_name}. ")
            _base = (_first_turn.response.reply or "").strip()
            from .chat.suggestions import _already_asked as _asked_already
            if _question and (_question in _base or _asked_already(_base, _question)):
                # The turn's own reply may already ask for what the line is missing, in its generic wording:
                # appending the named question after it asks the same thing twice in one message.
                _question = None
            _reply = re.sub(r"[ \t]{2,}", " ", _lead + _base + (" " + _question if _question else "")).strip()
            _candidate = _first_turn.response.orderCandidate
            if _candidate is None and cart.items:
                # The lines already chosen travel with the answer, so the Backend keeps them.
                from .chat.suggestions import SuggestedOrder
                _candidate = SuggestedOrder(items=list(cart.items.values()), discountRequest=None).model_dump(mode='json')
            if _reply:
                _payload = {**_first_turn.response.model_dump(mode='json'),
                            'reply': _reply,
                            'orderCandidate': _candidate,
                            # The first product is what the next answer is about, so it is what the request
                            # carries forward - not the product that was set aside.
                            'selection': (_line_selection if _line_selection is not None else None),
                            'requiresReview': False, 'confirmedOrder': None}
                turn = replace(_first_turn, execution=replace(
                    _first_turn.execution, response=_Response.model_validate(_payload)))
            cart.deferred = None
        if cart.invalid:
            cart.items,cart.labels=before_items,before_labels
        if historical:
            cart.invalid=False  # Invalid old proposals did not replace Backend's previous valid draft.
            cart.ambiguous=False
            return turn
        # A line held from the Backend's own selection can be answered without complete history: the product and
        # its colour did not come from prose, so a partial page must not turn "عايزة أطلبها" into "which product?".
        return cart.response(text,turn,action,
                             (status=='complete' and draft_safe) or action in {'clear','abandon'}
                             or bool(getattr(cart, "held_from_selection", False)))

    # The selection the Backend persisted with the previous answer is the product this conversation is about,
    # so it is applied before anything is judged or seeded: it is what makes a follow-up answerable without
    # replaying history in order. It is a SHOWN selection - context that says which product is meant, never a
    # choice - so it resolves an ordinal or a colour answer but never creates an order line by itself.
    carried_selection=None
    carried_product=None
    carried_variant=None
    # A name, a phone or an address is a detail of the line in view even when the message also reads like a
    # store question: the carried selection is what says which line, and which variant, it belongs to.
    # An option answer ("الأزرق", "مقاس L") is about the carried product whatever else the message could be read
    # as, so the carried selection is applied for it too: the colour has to have a product to bind to.
    _option_shaped = bool(mentioned_colors(body.message)
                          or _SIZE_ANSWER.fullmatch(normalize(body.message).strip()))
    if body.lastSelection is not None and (not store_fact or _contact_detail(body.message) or _option_shaped):
        carried=await _selection_from_request(body,bounded,scope,token)
        if carried is not None:
            carried_product,carried_variant=carried[0],carried[3]
            if carried_variant is None:
                # The detail call can miss while the Backend still told us the chosen variant in lastSelection:
                # the option values it sent are enough to know the size is settled.
                wanted_variant = str(getattr(body.lastSelection, "variantId", "") or "")
                match = next((v for v in getattr(carried_product, "variants", ()) or ()
                              if str(v.id) == wanted_variant), None)
                if match is not None:
                    carried_variant = match
                    carried = (carried_product, tuple(match.optionValues.items()), carried[2], match)
            replay.selection=Selection((carried_product,),carried[1],None,(),carried[2])
            carried_selection=replay.selection
    named_quantity=_bare_quantity(body.message)
    carried_quantity=[None]
    # A colour or a size of the product in view answers "which one?", never "what is your name".
    option_answer=bool(carried_product is not None and (mentioned_colors(body.message)
                       or _SIZE_ANSWER.fullmatch(normalize(body.message).strip())
                       or _names_an_option(body.message, carried_product)))

    # Full snapshots need complete customer history even when the new turn names
    # another product. No assistant/model assertions become cart contents.
    # A bare "اتنين" or "عدل الكمية لـ3" is a checkout answer: answering it
    # needs the conversation, or the draft it refers to is never seen.
    bare_quantity = extract_entities(re.sub(r"ل[ـ\s]*(\d)", r"\1", body.message)).quantity
    checkout_fields = (any(value is not None for value in _customer_slots([body.message]).values())
                       or bool(_QUANTITY_CUE.search(normalize(body.message)) and bare_quantity is not None)
                       # a reference to the conversation, or an undecided customer, is only answerable from the draft
                       or bool(_REFERENCE_CUE.search(normalize(body.message)))
                       # Dropping a line can leave a product waiting that she named in an earlier message; that
                       # product lives in the conversation, not in the draft, so the removal needs the history.
                       or draft_action(body.message) == 'remove'
                       or normalize(body.message).strip() in _BARE_PRONOUN
                       or bool(_VAGUE_CUE.search(normalize(body.message))))
    # Any message that is not a plain greeting/closing may be an answer to the checkout question or a reference
    # ("منها", "الأول"), so the persisted draft and recent customer turns are read first.
    # An emoji on its own carries no request: answer it without reading the
    # conversation from the backend.
    social_only = is_symbols_only(body.message)
    # A name, a phone or an address handed over mid-order needs the conversation: the question the assistant
    # asked last is what says whether the size or the quantity is the missing piece.
    from .chat.understanding import _contact_detail as _hands_over_contact
    # A yes or a no is an answer to the last question, and only the history says what that question was: the
    # identity line's offer to show the products is one, and without the history a "أيوه" was answered by asking
    # for a colour instead of showing them.
    needs_history = (not social_only) and (contextual or requested_action is not None
                                            or checkout_fields or layer1_intent(body.message) is None
                                            or is_pure_confirmation(body.message)
                                            or _hands_over_contact(body.message))
    if needs_history:
        prepared=await HistoryService(bounded,CONVERSATION_HISTORY_LIMITS).prepare_authorized(body.messageId,scope=scope,context_token=token)
        if prepared.failure in {RetrievalStatus.AUTHORIZATION_FAILED,RetrievalStatus.SCOPE_MISMATCH}:
            raise HTTPException(403,'Backend history authorization rejected')
        status=prepared.coverage.value
        prior_customer_texts = [row.content for row in getattr(prepared,'messages',()) if row.sender_type == 'CUSTOMER']
        # The identity line offers to show the products, so a yes to it must show them - she asked for that
        # follow-up herself. The offer is read from the reply the bot actually sent, never from a flag, so it
        # still holds after a reload: a yes to that question is the listing question, not a "which product?".
        try:
            _last_ai_line = next((str(getattr(row, "content", "") or "")
                                  for row in reversed(getattr(prepared, "messages", ()) or ())
                                  if str(getattr(row, "sender_type", "")).upper() == "AI"), "")
            # The stored reply may carry the quick-reply starters after her sentence, so the offer is recognised
            # by its own opening, not by whole-string equality.
            if (_last_ai_line.strip().startswith(_BOT_IDENTITY_OFFER) and is_pure_confirmation(body.message)):
                body = body.model_copy(update={"message": "عندكم منتجات إيه؟"})
                # The yes is no longer a confirmation of anything: without this the cart answered it with the
                # checkout review sentence, which is what the live turn said instead of the products.
                requested_action = None
        except Exception as error:
            _log_failure('identity_offer_followup', error)
        checkout=bounded.order_draft
        # The persisted draft is authoritative and needs no prose history: answer the checkout question directly.
        active=checkout if checkout and checkout.stage in {OrderStage.COLLECTING, OrderStage.CONFIRMING} and checkout.items else None
        stale_draft = (active is not None and carried_product is not None
                       and all(str(item.productId) != str(carried_product.id) for item in active.items))
        await _line_products(active, cart, bounded, scope, token)
        # A different option named for the line already on the draft is a swap of that line. It is read before
        # the detail parser, so a size never lands in the address field, and before the option-answer gate,
        # because naming another colour of the same product is a correction, not a fresh choice.
        _swap=_option_swap(active,cart,body.message,carried_product) \
            if (bounded.has_order_draft and active is not None) else None
        # "والشنطة شيلها" is a removal of one line, read here so the cart's pronoun lookup cannot lose it.
        _removal=_removal_target(active,body.message,carried_product) \
            if (bounded.has_order_draft and active is not None) else None
        # A removal that does not name a line on the draft is still a removal: it goes through the draft path
        # so the order is kept and the question lists what is actually in it, never through the cart's
        # ambiguity reply, which drops the draft.
        _remove_unknown = (_removal is None and active is not None and bool(active.items) and bool(body.message)
                           and draft_action(body.message) == 'remove')
        if (bounded.has_order_draft and active is not None
                and requested_action not in {'confirm','abandon','clear','review'}
                and not (stale_draft and named_quantity is not None)
                and (not option_answer or _swap is not None or _removal is not None or _remove_unknown)):
            if _remove_unknown:
                direct=('remove',None)
            elif _removal is not None:
                direct=('remove',_removal)
            elif _swap is not None:
                direct=('swap',_swap[0],_swap[1])
            else:
              quantity=quantity_update(active,body.message)
              if quantity is not None:
                direct=quantity
              else:
                slots=slot_update(active,body.message)
                direct=('slots',slots[0],slots[1]) if slots is not None else None
                if direct is None:
                    _spoken = normalize(body.message)
                    # A message that names a product is about that product, not about the order on screen:
                    # "نرجع للمفرش تاني، كام كان؟" came back as "اللي اخترتيه: الشنطة" plus a name-and-phone
                    # question, because "نرجع" reads as a reference to the draft. The product she named answers it.
                    _names_a_product = bool(product_anchors(body.message)) or bool(
                        set(search_terms(body.message)) - _REFERENCE_WORDS)
                    if not _names_a_product and (_REFERENCE_CUE.search(_spoken) or _spoken.strip() in _BARE_PRONOUN):
                        direct=('reference',None)
                    elif not _names_a_product and _VAGUE_CUE.search(_spoken):
                        direct=('vague',None)
            if direct is not None:
                session=ChatSession(bounded,scope,interpreter,responder,
                                    initial_selection=replay.selection if (replay.selection.products and _contact_detail(body.message)) else Selection(),
                                    repeat_current_price=True)
                turn=await session.send(body.message,context_token=token,message_id=body.messageId,
                                        prepared_history=(prepared if _asks_about_a_product(body.message) else None),
                                        prepared_understanding=(None if (session.selection.products and _contact_detail(body.message))
                                                                else interpreter.clarify_context(body.message,'checkout_answer')))
                check_authorization(turn.execution)
                try:
                    turn=await _apply_checkout_state(turn,cart,prior_customer_texts+[body.message],bounded,scope,token,
                                                     complete=True,direct=direct,
                                                     carried_variant=carried_variant, carried_product=carried_product,
                                                     settings=settings)
                except HTTPException:
                    raise
                except Exception as error:
                    _log_failure('checkout_direct',error)
                try:
                    turn = _place_outside_refusal(turn, body, settings)
                except Exception as error:
                    _log_failure('place_outside_checkout', error)
                try:
                    turn = _address_claim(turn, body, settings)
                except Exception as error:
                    _log_failure('address_claim', error)
                try:
                    turn = _fulfilment_choice(turn, body, prior_customer_texts + [body.message], settings)
                except Exception as error:
                    _log_failure('fulfilment_choice', error)
                try:
                    turn = _one_question(turn)
                except Exception as error:
                    _log_failure('one_question', error)
                try:
                    turn = _finalise_turn(turn, active, _reply_language(body.message) == "ar")
                except Exception as error:
                    _log_failure('finalise_turn', error)
                return turn,status
        if prepared.coverage==HistoryCoverage.COMPLETE:
            from datetime import datetime
            draft=checkout if checkout and checkout.stage in {OrderStage.COLLECTING, OrderStage.CONFIRMING} else (bounded.purchase_draft if checkout is None else None)
            # Cart rows are never rebuilt from prose when the Backend attests drafts, so a null purchaseDraft
            # cannot resurrect an old cart: the cart is the attested draft plus this turn only.
            draft_safe=True
            if draft is not None:
                await cart.seed(draft,bounded,scope,token)
                draft_safe = not cart.invalid
            # Older Backends cannot attest whether an old purchase was consumed: never resurrect a cart.
            if not bounded.has_purchase_draft and any(draft_action(row.content) is not None
                                                     for row in (*prepared.messages, *prepared.uncertain_messages)):
                draft_safe=False
            customer_rows=[row for row in prepared.messages if row.sender_type=='CUSTOMER']
            # Browsing context restarts after the customer's last confirmation/cancellation.
            cut=max((i for i,row in enumerate(customer_rows) if draft_action(row.content) in {'confirm','abandon','clear'}),default=-1)
            browse=[]
            for index,row in enumerate(customer_rows):
                if checkout is not None:
                    continue  # The persisted checkout replaces prose reconstruction.
                skip_cart=False
                if draft is not None and draft.updatedAt:
                    boundary=datetime.fromisoformat(draft.updatedAt.replace('Z','+00:00'))
                    if row.timestamp < boundary or (row.timestamp == boundary and row.message_id <= str(draft.updateMessageId)):
                        skip_cart=True
                if bounded.has_purchase_draft and draft is None:
                    skip_cart=True
                if skip_cart:
                    if contextual and index > cut and has_letters(row.content) and layer1_intent(row.content) not in _BROWSE_SKIP:
                        browse.append(row)
                    continue
                # Older Backends cannot attest whether an old purchase was consumed.
                # Still use ordinary selector history, but never resurrect old carts.
                if not bounded.has_purchase_draft and draft_action(row.content) is not None:
                    draft_safe=False
                    continue
                for old in browse[-8:]:
                    await run(old.content,replay,old.message_id,historical=True,selector_only=True)
                browse=[]
                await run(row.content,replay,row.message_id,historical=True)
            for old in browse[-8:]:
                await run(old.content,replay,old.message_id,historical=True,selector_only=True)
            if draft is not None:
                selected=cart.selection()
                if selected is not None:
                    # The variant the Backend carried is part of the line: a replay that re-shows the same product
                    # without re-picking the size must not make the line look size-less again.
                    if (not selected.options and carried_selection is not None and carried_selection.options
                            and selected.products and carried_selection.products
                            and str(selected.products[0].id)==str(carried_selection.products[0].id)):
                        selected=replace(selected,options=carried_selection.options)
                    replay.selection=replace(selected,shown=replay.selection.shown)
            # A size or a colour answers the question the bot just asked, and the product that question was about
            # is the one the Backend carried: the draft's older line must not become the subject instead.
            if option_answer and carried_selection is not None and carried_selection.products:
                replay.selection=Selection((carried_selection.products[0],),carried_selection.options,None,(),())
            # The replay re-shows the product without re-picking the size, so the variant the Backend carried is
            # put back on it: the line keeps the option it already has and the answer asks only for what is left.
            if (carried_selection is not None and carried_selection.options and replay.selection.products
                    and not replay.selection.options
                    and str(replay.selection.products[0].id)==str(carried_selection.products[0].id)):
                replay.selection=replace(replay.selection,options=carried_selection.options)
            # The product in view, the variant she chose and the quantity she already gave all come out of the
            # replay: the quantity turn completes the line instead of re-listing the variants.
            if replay.selection.products:
                # Only what this turn is actually answering: a colour answer takes the variant, a count takes
                # the quantity. A price question takes neither, or it becomes an order she never asked for.
                if option_answer:
                    carried_variant=_variant_matching(replay.selection)
                    if carried_variant is None and carried_product is not None:
                        # The carried selection only names the product: the option values the customer just said
                        # are what pick its variant.
                        _spoken=_with_option_aliases(body.message)
                        carried_variant=next((variant for variant in (getattr(carried_product,"variants",()) or ())
                                              if variant.optionValues and all(normalize(str(value)) in _spoken
                                                                              for value in variant.optionValues.values())), None)

                if explicit_quantity(body.message) is not None:
                    # A count belongs to the line the bot just asked about: the carried product with its variant
                    # wins over the draft's older line, so "2" counts the product on screen.
                    # The Backend's own selection wins even before a variant is chosen: requiring an option
                    # here dropped the product in view on "خلاص ماشي هاخد واحدة", and the replay's last product -
                    # the catalogue's first item - opened the order instead of the bag she was asking about.
                    carried_product=(carried_selection.products[0]
                                     if carried_selection is not None and carried_selection.products
                                     else replay.selection.products[0])
                    carried_quantity[0]=replay.selection.quantity
        # A question that names a product is answered about that product: it never becomes "which product?".
        # A bare price question ("bekam?", "بكام دي", "السعر", "كام") with the product carried by the Backend in
        # view is about that product too, so it is answered on it instead of being asked back.
        if (contextual and not store_fact and not names_its_own_subject(body.message)
                and not asks_what_the_store_sells(body.message)
                and not (carried_product is not None and _bare_price_question(body.message))
                # An answer to the question the bot just asked needs no history: a colour or a size or a count
                # with the product carried in view is resolved from that product. Asking "which product?" here
                # is what turned a bare "بني" into "تقصد أنهي منتج؟" on a turn whose history came back partial.
                # An answer to the colour question the bot just asked needs no history: the product is carried,
                # and the word is one of its own option values. Asking "which product?" here is what turned a
                # bare "بني" into "تقصد أنهي منتج؟" on a turn whose history came back partial.
                and not (carried_product is not None and (mentioned_colors(body.message)
                                                          or _names_an_option(body.message, carried_product)))
                # "اي تاني" after a list asks for the rest of it: it is never a "which product?" clarification.
                and not (is_asking_for_the_rest(body.message) and not _option_question(body.message))
                and (prepared.coverage!=HistoryCoverage.COMPLETE or (
                len(replay.selection.products)!=1 and pick_shown_product(body.message,replay.selection) is None))):
            clarify=interpreter.clarify_context(body.message,'history_unavailable_or_ambiguous')
    # "عايزة اتنين شنطة عباد الشمس" -> "تميل لأنهي اللون؟" -> "البيج": the answer supplies the missing
    # option, so the pending purchase (product + quantity) is completed instead of becoming a bare price answer.
    current_message = body.message
    if (requested_action is None and not cart.items and not store_fact
            # A count with a variant already in view is completed by the cart below, not rewritten.
            and not (carried_variant is not None and explicit_quantity(body.message) is not None)
            # Only a turn that supplies the missing piece continues a pending purchase: a price question does not.
            and (explicit_quantity(body.message) is not None or option_answer)
            and not _ANSWER_IS_A_QUESTION.search(body.message)
            and not is_price_comparison(body.message) and not named_comparison(body.message)):
        pending_text = _pending_purchase_text(prior_customer_texts)
        if pending_text is not None:
            answer = extract_entities(body.message)
            if answer.quantity or answer.color or answer.size or mentioned_colors(body.message):
                requested_action = 'set'
                current_message = f"{pending_text} {body.message}".strip()
                base = await interpreter.understand(current_message, replay.selection)
                pending_quantity = extract_entities(pending_text).quantity
                clarify = replace(base, meaning=base.meaning.model_copy(update={
                    "act": "purchase", "focus": "purchase",
                    "quantity": base.meaning.quantity or pending_quantity}))
    # "3" after the bot showed one product and the customer picked its colour answers "how many of this?".
    # The product and the variant come from the selection the Backend carried - never guessed - and the line
    # it builds is the whole draft, so a draft line for a different product (the customer switched) does not
    # survive next to it. A count with a variant in view is a complete line, not a question to clarify.
    # Product and variant for a line come from ONE source. A variant that belongs to a different product is a
    # mismatch, never a line: that pairing is what put a bracelet line in the draft carrying the bedsheet's variant
    # and then reported a stock shortage that does not exist. On a mismatch the variant is re-read from the product
    # the message is about, and if it cannot be, no line is built at all.
    if carried_product is not None and carried_variant is not None \
            and str(getattr(carried_variant, "catalogItemId", "")) != str(carried_product.id):
        # Only a variant that provably belongs to another product is re-read from the message. A variant row
        # the Backend returns without catalogItemId is the same line, and dropping it here is what silenced the
        # count turn: the count then had no variant, so no draft line was written and the next turn re-asked.
        _spoken = normalize(body.message)
        _rematched = next((v for v in (getattr(carried_product, "variants", ()) or ())
                           if v.optionValues and all(normalize(str(value)) in _spoken
                                                     for value in v.optionValues.values())), None)
        if _rematched is not None:
            carried_variant = _rematched
        elif getattr(carried_variant, "catalogItemId", None) is not None:
            carried_variant = None
    # A size or colour answer with no count yet leaves a line that still needs its count: remember it so the
    # answer asks for the quantity instead of stopping at the price.
    if (option_answer and carried_product is not None and carried_variant is not None and requested_action is None
            and explicit_quantity(body.message) is None):
        cart.hold(carried_product.id,carried_variant.id,None)
    # "عايزة اتنين منها": a quantity word plus a pronoun pointing at the line in view is a complete line, even
    # when the sentence opens with a purchase verb ("عايزة") - it is not a new product search.
    _quantity_pronoun = (explicit_quantity(body.message) is not None
                         and bool(re.search(r"(?<!\w)(?:منها|منه|منهم|منه|it|them)(?!\w)", normalize(body.message))))
    _said_count = explicit_quantity(body.message)
    if _said_count is not None and _ADDRESS_STRUCTURE.search(normalize(body.message)) and re.search(r"\d", body.message or ""):
        # "برج ٣ مدخل ٥ الدول ال٣" is an address, not three pieces: the number in a building, an entrance or a
        # floor is part of where he lives, and reading it as a count turned a 500.00 order into 1500.00.
        _said_count = None
    if _said_count is None and _only_a_count(body.message, _option_words(carried_product)):
        # "قطعة" is one piece and "قطعتين" is two: a quantity word answers the count question exactly like a
        # digit, and reading it as a product or a name is what kept the colour/count loop going forever.
        _said_count = _bare_quantity(body.message)
    # A number that is one of the declared options is an option answer, never a count - whichever way it was
    # read. "تمام 18" picks size 18; it does not order eighteen bracelets.
    # The products in view, not only the one the request carried: on a turn with no lastSelection the carry is
    # null, and the check then saw nothing at all - "18" was consumed as eighteen pieces on a bracelet sized 16
    # and 18, and the evidence handed to the composer said she had asked for a count she never gave.
    _option_products_now = [product for product in (
        ([carried_product] if carried_product is not None else [])
        + [cart.products[key] for key in list(getattr(cart, "products", {}) or {})]) if product is not None]
    if _said_count is not None and _number_is_a_declared_option(body.message, _option_products_now):
        _said_count = None
        _quantity_pronoun = False
    if carried_variant is not None and carried_product is not None \
            and (requested_action is None or (_quantity_pronoun and requested_action == 'set')) \
            and _said_count is not None:
        product, variant = carried_product, carried_variant
        _asked = _said_count
        # The catalogue's own number for this exact variant; nothing is inferred from another line.
        _stock = getattr(variant, "stockQuantity", None) if getattr(variant, "trackInventory", False) else None
        if getattr(variant, "trackInventory", False) and _stock is not None and _asked is not None and _asked > _stock:
            # The count is above what this exact variant has. Nothing is written for it, and the answer names this
            # product and its real available number - never another line's name.
            cart.stock_short = {"product": product, "variant": variant, "available": _stock, "requested": _asked}
            cart.pending = None
            clarify = None
        else:
            # Only this line is set: a second line the customer already added stays in the draft.
            cart.pending=None
            cart.items[variant.id]=SuggestedItem(productId=product.id,variantId=variant.id,quantity=_asked)
            cart.labels[variant.id]=set(search_terms(product.name + ' ' + ' '.join(value for _, value in variant.optionValues.items())))
            cart.products[product.id]=product
            cart.invalid=cart.ambiguous=False
            clarify=None
    # A message that names no product of its own ("دي بكام؟") is about the product the Backend says is in view.
    # Replaying the history re-plans those turns, and their selections must not replace the one the request
    # carried: that is how a pronoun ended up on a product she never named.
    from .chat.understanding import _pure_followup as _bare_followup
    if (carried_selection is not None and not product_anchors(body.message)
            and (_bare_followup(body.message) or not names_its_own_subject(body.message))):
        replay.selection = carried_selection
    session=ChatSession(bounded,scope,interpreter,responder,
                        initial_selection=(replay.selection if (store_fact and _contact_detail(body.message)
                                                                and replay.selection.products)
                                           else Selection() if store_fact else replay.selection),
                        repeat_current_price=True)
    # The Backend's own order draft is attested state, not prose reconstruction: seed the cart from it whatever the
    # history coverage. Without this a total question reads an empty cart and answers "there is nothing in your
    # order" while the draft has lines - a confident false statement about her own order.
    if not cart.items:
        _attested_draft = getattr(bounded, "order_draft", None)
        if _attested_draft is not None and getattr(_attested_draft, "items", None):
            try:
                await cart.seed(_attested_draft, bounded, scope, token)
                draft_safe = not cart.invalid
            except HTTPException:
                raise
            except Exception as error:
                _log_failure("seed_from_order_draft", error)
    turn=await run(current_message,session,body.messageId,prepared_understanding=clarify,forced_action=requested_action)
    check_authorization(turn.execution)
    # A question that resolves to a different product than the one whose option is pending is a new question,
    # not a rejected option: the pending option is dropped and the turn is answered on its own.
    try:
        _pending_plan = getattr(turn.execution, "plan", None)
        _pending_products = tuple(getattr(_pending_plan, "products", ()) or ())
        _pending_reply = turn.execution.response.reply or ""
        if (carried_product is not None and len(_pending_products) == 1
                and str(getattr(_pending_products[0], "product_id", "")) != str(getattr(carried_product, "id", ""))
                and _INVALID_CHOICE.search(_pending_reply)):
            _fresh = ChatSession(bounded, scope, interpreter, responder, initial_selection=Selection(),
                                 repeat_current_price=True)
            turn = await run(body.message, _fresh, body.messageId, prepared_understanding=clarify)
            check_authorization(turn.execution)
    except HTTPException:
        raise
    except Exception as error:
        _log_failure('pending_option_cleared', error)
    # The customer typed something wrong: say back which product was understood, so she can see it landed.
    try:
        _plan = getattr(turn.execution, "plan", None)
        _products = tuple(getattr(_plan, "products", ()) or ())
        _response = turn.execution.response
        _said = normalize(body.message)
        _named = bool(_products) and str(_products[0].name).split()[0] in _said
        if (len(_products) == 1 and not _response.requiresReview and layer1_intent(body.message) is None
                and not is_pure_confirmation(body.message) and not _named
                and _products[0].name not in (_response.reply or "")
                and not _response.reply.rstrip().endswith(("؟", "?"))):
            turn = replace(turn, execution=replace(turn.execution, response=_response.model_copy(
                update={"reply": f"{_products[0].name}: {_response.reply}"})))
    except Exception as error:
        _log_failure('name_resolved_product', error)
    # The variant in play is not only the one the request carried: a turn that resolved the colour itself (from
    # the stored conversation, by calling the catalogue) has it on its own selection while the incoming
    # lastSelection still carries variantId null. That is the live count turn, so the line is read from both.
    # A selection that came with a list is a list, not a chosen product: the first item of a catalogue answer is
    # not "the product she means", and treating it as one is why a praise of the مفرش was answered about the
    # candle at the top of the list.
    _shown_now = tuple(getattr(getattr(body, "lastSelection", None), "shownProductIds", None) or ())
    # lastSelection carries only productId and variantId, so a list anchor cannot be told from a chosen product
    # there. The previous assistant message can: two or more prices in it is a listing, and its first product is
    # an anchor for ordinals, not the product she is asking about.
    _prev_reply = ""
    for _row in reversed(getattr(locals().get("prepared"), "messages", ()) or ()):
        if str(getattr(_row, "sender_type", "")).upper() == "AI":
            _prev_reply = str(getattr(_row, "content", "") or "")
            break
    # A listing names several different products; one product with three colours or two sizes is not a listing,
    # and treating it as one is what lost the مفرش again after the right answer.
    _named_in_prev = {normalize(getattr(product, "name", "") or "").strip()
                      for product in (getattr(getattr(turn.execution, "retrieval", None), "catalog_sample", ()) or ())}
    _named_in_prev.discard("")
    _prev_was_listing = sum(1 for name in _named_in_prev if name and name in normalize(_prev_reply)) >= 2
    # The product in view is set only by the customer's own words: scan the conversation back to the most recent
    # customer turn that named a product, and stop there. A listing, a budget answer, a model-written reply and a
    # restart all leave it alone, so the anchor of a list can never become "the product she means".
    _catalogue_now = list(getattr(getattr(turn.execution, "retrieval", None), "catalog_sample", ()) or ())
    _catalogue_now += [product for product in (getattr(getattr(turn.execution, "retrieval", None), "candidates", ()) or ())
                       if product not in _catalogue_now]
    # The product the request carried is part of the catalogue for this question: a turn that names no product
    # ("طيب لونه ايه") retrieves nothing, and without it the scan cannot confirm that the carry is the product she
    # named one message ago.
    if carried_product is not None and carried_product not in _catalogue_now:
        _catalogue_now.append(carried_product)
    # THE BRANCH COMES FIRST, FROM HER WORDS ALONE: a request to talk about another product is a list request,
    # decided before any product is looked at, so the word "منتج" inside it can never make it a product query.
    _list_answer = False
    # Only her words that ask for another product by name: "فيه إيه تاني" and "اي تاني" already have a list
    # builder with its own wording, and taking those over changed two of the corpus conversations.
    _list_request = bool(re.search(r"منتج تاني|منتج تانى|منتجات تانيه|منتجات تانية|اتكلم عن", normalize(body.message)))
    if _list_request:
        try:
            # The store's own page, never this turn's retrieval sample: a search the previous turn ran would
            # otherwise shrink the list to whatever it happened to return ("the list came back with two items,
            # the two that came up in the turn before").
            _page_items, _catalogue_read = await _read_catalogue(bounded, scope, token)
            _items = _list_source(_page_items) or _list_source(_catalogue_now)
            _lines = []
            for product in _items[:5]:
                price = _field(product, "basePrice", None)
                _name = _field(product, "name", "") or ""
                _lines.append(f"{_name} بـ{float(price):.0f} جنيه" if price is not None else _name)
            if _lines:
                turn = replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
                    update={"reply": "اللي عندنا دلوقتي: " + "، ".join(_lines) + ".",
                            "requiresReview": False, "orderCandidate": None,
                            "selection": SelectionRef(productId=str(_field(_items[0], "id", "")), variantId=None,
                                                      shownProductIds=[str(_field(product, "id", ""))
                                                                       for product in _items[:5]])})))
                _rule_now = "list_request"
                _list_answer = True
        except Exception as error:
            _log_failure('list_request', error)
    _customer_named = _named_product_in(body.message, _catalogue_now)
    # The product she names on this turn beats the product that is merely in view: "اوصفلي إسورة خرز" described the
    # plant hanger, and "الشنطة الكروشيه في منها الوان ؟" listed the plant hanger's colours, because the carry was
    # still the product from the turn before. Her words decide the subject; the guards below still veto.
    if (_customer_named is not None and carried_product is not None
            and str(getattr(_customer_named, "id", "")) != str(getattr(carried_product, "id", ""))):
        carried_product = _customer_named
    elif _customer_named is None and carried_product is not None:
        # Her words name more than one product ("إسورة خرز" fits two bracelets, "الشنطة الكروشيه" two bags): the
        # product in view is not the answer to that, and describing it answers a question she did not ask. The
        # turn asks which one instead, which is what the ambiguity means.
        try:
            from .data.search import search_terms as _terms
            _said_terms = {term for term in _terms(body.message or "") if len(term) >= 3}
            _hits = [product for product in _catalogue_now
                     if _said_terms & {term for term in _terms(str(getattr(product, "name", "") or "")) if len(term) >= 3}]
            if len(_hits) >= 2:
                carried_product = None
        except Exception:
            pass
    if _customer_named is None and product_anchors(body.message) and _has_product_noun(body.message):
        # A noun inside a sentence ("حلو المفرش ده") is still her naming a product. The turn itself retrieved
        # nothing, so the catalogue is read once and the same resolver is used on it.
        try:
            # The read is paged and its outcome is reported on the capture line: a read that fails silently
            # leaves the noun unresolved, the carry answers instead, and nothing says why.
            _full, _catalogue_read = await _read_catalogue(bounded, scope, token)
            if _full:
                _catalogue_now = list(_full) + [p for p in _catalogue_now if p not in _full]
                _customer_named = _named_product_in(body.message, _catalogue_now)
        except Exception as error:
            _log_failure('catalogue_for_named_noun', error)
    if _customer_named is None:
        for _row in reversed(getattr(locals().get("prepared"), "messages", ()) or ()):
            if str(getattr(_row, "sender_type", "")).upper() != "CUSTOMER":
                continue
            _customer_named = _named_product_in(str(getattr(_row, "content", "") or ""), _catalogue_now)
            if _customer_named is not None:
                break
    if _customer_named is None and carried_product is None and _ORDER_REQUEST.search(body.message or ""):
        # "تمام اعمل أوردر" after a price line names nothing, and the product the bot just showed is still what
        # she is ordering: the carry is rebuilt from the last AI reply when exactly one product is named in it.
        for _row in reversed(getattr(locals().get("prepared"), "messages", ()) or ()):
            if str(getattr(_row, "sender_type", "")).upper() != "AI":
                continue
            _row_text = normalize(str(getattr(_row, "content", "") or ""))
            _row_hits = [product for product in (_catalogue_now or ())
                         if normalize(str(getattr(product, "name", "") or ""))
                         and normalize(str(getattr(product, "name", "") or "")) in _row_text]
            if len(_row_hits) == 1:
                carried_product = _row_hits[0]
            break
    # The product in view is the one she named, never the carry: a carry that is not it is a list anchor or a
    # stale selection, and the pin must not fire on it. Both sources are ORed - the earlier version assigned this
    # twice and the second assignment threw the scan away, which is why the resolver changed nothing on 6 and 7.
    # The product in view is only known here, so the option-versus-count check is applied once more with it: a
    # bare number that matches a declared size is that size, never a quantity.
    if _said_count is not None and _matches_declared_option(
            body.message, _customer_named if _customer_named is not None else carried_product):
        _said_count = None
        _quantity_pronoun = False
    _named_now = _customer_named is not None and _named_product_in(body.message, _catalogue_now) is not None
    _list_anchor = (len(_shown_now) > 1 or _prev_was_listing
                    or _customer_named is None or carried_product is None
                    or str(getattr(_customer_named, "id", "")) != str(getattr(carried_product, "id", "")))
    _product_source = ("named_now" if _named_now
                       else "named_earlier" if _customer_named is not None
                       else "carried" if carried_product is not None else "none")
    _variant_now = carried_variant
    _sel_now = getattr(turn.execution.response, "selection", None)
    if (_variant_now is None and carried_product is not None and getattr(_sel_now, "variantId", None)):
        _variant_now = next((variant for variant in (getattr(carried_product, "variants", ()) or ())
                             if str(getattr(variant, "id", "")) == str(_sel_now.variantId)), None)
    if _variant_now is None and carried_product is not None and getattr(body.lastSelection, "variantId", None):
        # The request itself names the variant: even when the carry was dropped upstream, the line in play is
        # this product and this variant, so a count can still finish it.
        _variant_now = next((variant for variant in (getattr(carried_product, "variants", ()) or ())
                             if str(getattr(variant, "id", "")) == str(body.lastSelection.variantId)), None)
    if _variant_now is None and carried_product is not None:
        # Last resort, still the same line: a single-variant product has no colour to lose, so a bare count on
        # it is unambiguous.
        _only_variant = [variant for variant in (getattr(carried_product, "variants", ()) or ())
                         if getattr(variant, "isActive", True)]
        if len(_only_variant) == 1:
            _variant_now = _only_variant[0]
    if carried_product is None and _only_a_count(body.message):
        # A count is not a product search, so a turn that lost the carried product must not lose the line with
        # it: the plan's single resolved product is the line the count belongs to - but only when that product
        # came from something other than the count word itself. Searching "قطعة" is what picked a product out of
        # nowhere on her first turn and started the colour/count loop.
        _plan_products = tuple(getattr(getattr(turn.execution, "plan", None), "products", ()) or ())
        _search_now = normalize(str(getattr(getattr(turn.understanding, "meaning", None), "search", "") or ""))
        _search_is_count = bool(_search_now) and _only_a_count(_search_now)
        if not _plan_products or _search_is_count:
            # Nothing is in play: a piece word names no product, so ask which one instead of choosing for her.
            _empty_reply = turn.execution.response
            turn = replace(turn, execution=replace(turn.execution, response=_empty_reply.model_copy(
                update={"reply": "قطعة من أنهي منتج؟ اكتبلي اسم المنتج وأنا أجهزهولك.",
                        "selection": None, "orderCandidate": None})))
        # Only when this turn named something: a haggle or a "how much" turn retrieves whatever the search
        # returned, and adopting it swapped the product in view for the catalogue's first item mid-order.
        if len(_plan_products) == 1 and not _search_is_count and _named_now:
            carried_product = next((product for product in
                                    (getattr(getattr(turn.execution, "retrieval", None), "candidates", ()) or ())
                                    if str(getattr(product, "id", "")) == str(_plan_products[0].product_id)),
                                   None)
    _count_now = _bare_quantity(body.message)
    if (_count_now is not None and _only_a_count(body.message, _option_words(carried_product))
            and carried_product is not None and _variant_now is not None
            and not ((getattr(turn.execution.response.orderCandidate, "items", None) or ()))):
        # A bare count for the line in play is a finished line, not a sentence: without the candidate the
        # Backend holds no draft line, and the next turn asks for the quantity she just gave.
        from .chat.suggestions import SuggestedItem, SuggestedOrder
        _item = SuggestedItem(productId=str(carried_product.id), variantId=str(_variant_now.id),
                              quantity=_count_now)
        turn = replace(turn, execution=replace(turn.execution,
            response=turn.execution.response.model_copy(update={
                "orderCandidate": SuggestedOrder(items=[_item], discountRequest=None),
                "selection": SelectionRef(productId=str(carried_product.id),
                                          variantId=str(_variant_now.id))})))
    if (_only_a_count(body.message, _option_words(carried_product)) and carried_product is not None
            and turn.execution.response.orderCandidate is None):
        _count_reply = turn.execution.response.reply or ""
        # A count she gave for the line in play is never a product search: answering it with "which product?"
        # throws away the product the request carried. Ask for the one thing still missing on that line instead.
        if any(_phrase in _count_reply for _phrase in ("تقصد أنهي منتج", "مش لاقي", "مفيش منتج")):
            _options = getattr(carried_product, "options", None) or {}
            _name = getattr(carried_product, "name", "") or ""
            if _options:
                _key = next(iter(_options))
                _values = [str(value) for value in _options[_key]][:2]
                _question = (f"{_name}: تحب أنهي {_key} يناسبك أكتر: " + " ولا ".join(_values) + "؟")
            else:
                _question = (f"محتاج كام قطعة من {_name}؟" if _name else _count_reply)
            turn = replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
                update={"reply": _question,
                        "selection": SelectionRef(productId=str(carried_product.id), variantId=None)})))
    if _variant_now is not None:
        # Availability is a fact she acts on, so it cannot depend on the generator remembering to type it. A
        # priced line that is in stock says so, whether the sentence came from the model or the rules.
        _reply_now = turn.execution.response.reply or ""
        _stock = getattr(_variant_now, "stockQuantity", None)
        if "متاح" not in _reply_now and _stock is not None and _stock > 0:
            # Any priced line says it is in stock, whatever form the price takes: "بـ210 جنيه" from a colour
            # answer, "1 × X = 280.00 جنيه" from a cart line. A total is not a price she can order at.
            for _price in re.finditer(r"\d[\d.,]*\s*جنيه", _reply_now):
                _head = _reply_now[max(0, _price.start() - 30):_price.start()]
                if "الإجمالي" in _head or "الباقي" in _head:
                    continue
                # The price is already inside a bracket ("شنطة ... (275 جنيه)") or already marked: closing the
                # bracket with " (متاح)" produced "(275 جنيه (متاح))".
                if _reply_now[_price.end():].lstrip().startswith(("(", ")")):
                    break
                _marked = (_reply_now[:_price.end()] + " (متاح)"
                           + _reply_now[_price.end():])
                turn = replace(turn, execution=replace(turn.execution,
                    response=turn.execution.response.model_copy(update={"reply": _marked})))
                break
    if carried_variant is not None and carried_product is not None:
        # A settled variant is settled: only a different colour she names may change it. Asking the colour again
        # after she chose one is the loop that ran live - colour, count, colour, count, forever.
        _said_now = turn.execution.response.reply or ""
        # This local used to carry the name of the module function `_option_values`, which made that name local
        # to this whole function: every call to it later on - the size list with prices, and the bare-size stage
        # that adds prices to a size answer - raised UnboundLocalError or "set object is not callable" and was
        # swallowed by its own handler, so three price stages never ran on any turn.
        _option_values_now = _option_words(carried_product)
        _spoken_now = normalize(body.message)
        _names_another = any(value and value in _spoken_now for value in _option_values_now)
        # A message that names another product is that product's turn, not a repeat of this line's colour.
        _plan_now = tuple(getattr(getattr(turn.execution, "plan", None), "products", ()) or ())
        _other_product = any(str(getattr(product, "product_id", "")) != str(carried_product.id)
                             for product in _plan_now) or product_anchors(body.message)
        if (not _names_another and not _other_product
                and re.search(r"تحب\s+أنهي|which\s+(color|colour|size)", _said_now)):
            _values = [str(value) for value in (getattr(carried_variant, "optionValues", {}) or {}).values()]
            _price = (getattr(carried_variant, "effectivePrice", None)
                      or getattr(carried_variant, "unitPrice", None))
            _stock = getattr(carried_variant, "stockQuantity", None)
            _marker = " (متاح)" if _stock is not None and _stock > 0 else ""
            _price_text = f" بـ{_price} جنيه" if _price else ""
            _name = getattr(carried_product, "name", "") or ""
            turn = replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
                update={"reply": f"{_name}: تمام، {' '.join(_values)}{_price_text}{_marker}. محتاج كام قطعة؟",
                        "selection": SelectionRef(productId=str(carried_product.id),
                                                  variantId=str(carried_variant.id))})))
    if carried_product is not None:
        # The product already established in this conversation is the active product: a colour, size, price or
        # availability question with no product noun of its own is answered about it, never by re-deriving a
        # product from the whole catalogue. "تعرف ايه لونه" one message after the مفرش was answered jumped to a
        # stainless-steel bracelet because nothing pinned the line.
        _said_in_view = turn.execution.response.reply or ""
        _spoken_in_view = normalize(body.message)
        # "ده" and "دي" are the pronouns that point at the line in view, and only when they are words of their
        # own: matched as substrings they fired inside "كده" ("تمام كده بدأت تفهمني") and made a message about
        # shirts look like a question about the keychain.
        _asks_about_it = bool(re.search(r"لونه|لونها|مقاسه|مقاسها|سعره|سعرها|بكام|الشكل|شكله|الخامة|خامته|"
                                        r"متاح|موجود|\bده\b|\bدي\b|بتاعه|بتاعها", _spoken_in_view))
        # A message that names another product (or that the plan resolved to one) is that product's turn.
        _plan_pin = tuple(getattr(getattr(turn.execution, "plan", None), "products", ()) or ())
        _names_another = (bool(product_anchors(body.message))
                          or any(str(getattr(product, "product_id", "")) != str(carried_product.id)
                                 for product in _plan_pin)
                          or bool(getattr(getattr(turn.execution, "plan", None), "products", ())
                                  and not _plan_pin and False))
        _other_product_named = (not _names_another and False)
        _wrong_product = (_asks_about_it and not _names_another and _said_in_view.strip()
                          and normalize(getattr(carried_product, "name", "") or "").split()[:1]
                          and not any(word in _said_in_view
                                      for word in normalize(getattr(carried_product, "name", "") or "").split()[:3]))
        # A message that brings its own subject is not about the line in view: "هل عندكم قمصان ؟" names a product
        # the shop may not sell, and it is answered as what it is - never with the keychain's colours.
        if (_asks_about_it and not _list_answer and not _names_another and not _list_anchor and not _named_now
                and carried_product is not None and _answers_the_line_in_view(body.message, carried_product)
                and (_wrong_product
                     or any(phrase in _said_in_view for phrase in ("تقصد أنهي منتج", "مش قادر أتحقق من منتج مطابق",
                                                                   "مش لاقي حاجة في المتجر", "مش لاقي المنتج")))):
            _name = getattr(carried_product, "name", "") or ""
            _options = getattr(carried_product, "options", None) or {}
            _line = _product_answer(carried_product, body.message)
            turn = replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
                update={"reply": _line,
                        "selection": SelectionRef(productId=str(carried_product.id), variantId=None)})))
            _rule_now = "pin"
    # "تقدر توصفهولي" / "هو عبارة عن ايه": a description request about the product in view is answered with the
    # recorded description, not with "I have no confirmed information" and not with a quantity question.
    _asks_description = re.search(r"توصف|اوصف|وصف|عباره عن|عبارة عن|اشرح|اشرحي|يعني ايه|ايه هو|تفاصيل",
                                  normalize(body.message))
    if _asks_description and not _list_answer:
        # The product she names is the one to describe: after a list, "اوصفلي ساعة اليد" described the earrings
        # at the top of the list instead of the watch she asked about.
        _describe = _customer_named if _customer_named is not None else carried_product
        if _describe is None:
            _plan_p = tuple(getattr(getattr(turn.execution, "plan", None), "products", ()) or ())
            _cands = list(getattr(getattr(turn.execution, "retrieval", None), "candidates", ()) or ())
            _want = str(getattr(_plan_p[0], "product_id", "")) if len(_plan_p) == 1 else ""
            _describe = next((product for product in _cands if _want and str(getattr(product, "id", "")) == _want),
                             _cands[0] if (not _want and len(_cands) == 1) else None)
        if _describe is None:
            # Nothing in view: ask which product, and do not flag an ordinary description request for the owner.
            turn = replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
                update={"reply": "تحب أوصفلك أنهي منتج؟ اكتبلي اسمه وأنا أقولك تفاصيله.",
                        "requiresReview": False, "orderCandidate": None})))
            _rule_now = "description_ask"
        if _describe is not None:
            _desc = (getattr(_describe, "description", None) or "").strip()
            _price = getattr(_describe, "basePrice", None)
            _line = (f"{_describe.name}: " + (_desc or "المنتج ده متاح عندنا."))
            if _price:
                _line += f" سعره يبدأ من {_price} جنيه."
            turn = replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
                update={"reply": _line, "requiresReview": False, "orderCandidate": None,
                        "selection": SelectionRef(productId=str(_describe.id), variantId=None)})))
            _rule_now = "description"
    # A model may reword the sentence, never change the product: when she named no product, a reply about a
    # different product is a rejected answer, not a new product. The product in view is fixed before this.
    _rejected_switch = False
    _in_view = _customer_named if _customer_named is not None else carried_product
    _listing_turn = (len(getattr(getattr(turn.execution, "plan", None), "products", ()) or ()) > 1
                     or len(re.findall(r"جنيه", turn.execution.response.reply or "")) >= 2)
    _price_question = bool(re.search(r"أغلى|اغلى|أرخص|ارخص|أقل من|اقل من|أكثر من|اكثر من|cheapest|most expensive",
                                     normalize(body.message)))
    _plan_one_product = len(getattr(getattr(turn.execution, "plan", None), "products", ()) or ()) == 1
    _priced_reply = "جنيه" in (turn.execution.response.reply or "")
    if (not _list_answer and _in_view is not None and not _named_now and not _listing_turn and not _price_question
            and not _priced_reply and not _plan_one_product):
        _sel_after = getattr(turn.execution.response, "selection", None)
        _switched = (getattr(_sel_after, "productId", None) is not None
                     and str(_sel_after.productId) != str(getattr(_in_view, "id", "")))
        if _switched:
            _line = _product_answer(_in_view, body.message, _reply_language(body.message))
            turn = replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
                update={"reply": _line,
                        "selection": SelectionRef(productId=str(getattr(_in_view, "id", "")), variantId=None)})))
            _rejected_switch = True
            _rule_now = "product_switch_rejected"
    # A budget she states is a filter, not chatter: "معايا ١٣٠٠ جنيه" must recommend within it instead of
    # repeating the whole catalogue.
    _BUDGET_WORDS = {"مية": 100, "ميه": 100, "ميتين": 200, "مئتين": 200, "تلتمية": 300, "تلتميه": 300,
                     "ربعمية": 400, "ربعميه": 400, "خمسمية": 500, "خمسميه": 500, "خمسماية": 500}
    _budget = re.search(r"(?:معايا|ميزانيتي|ميزانيه|budget|عندي)\D{0,12}(\d{3,6})", normalize(body.message))
    if _budget is None:
        _said_budget_text = normalize(body.message)
        if re.search(r"ميزاني|budget|معايا|عندي", _said_budget_text):
            for _word, _amount in _BUDGET_WORDS.items():
                if _word in _said_budget_text:
                    _budget = re.match(r"(\d+)", str(_amount))
                    break
    _already_answered = bool(re.search(r"أقل من|اقل من|في حدود|under \d", turn.execution.response.reply or ""))
    if _budget and (carried_product is None or _list_anchor) and not _already_answered:
        _limit = int(_budget.group(1))
        _catalogue = list(getattr(getattr(turn.execution, "retrieval", None), "catalog_sample", ()) or ())
        if not _catalogue:
            _catalogue = list(getattr(getattr(turn.execution, "retrieval", None), "candidates", ()) or ())
        _within = []
        for product in _list_source(_catalogue):
            try:
                _price = float(getattr(product, "basePrice", 0) or 0)
            except (TypeError, ValueError):
                continue
            if 0 < _price <= _limit and product not in _within:
                _within.append(product)
        if _within:
            _lines = [f"{product.name} بـ{float(product.basePrice):.0f} جنيه" for product in _within[:5]]
            turn = replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
                update={"reply": f"تحت {_limit} جنيه عندنا: " + "، ".join(_lines) + ". تحب أنهي واحد فيهم؟"})))
            _rule_now = "budget"
    _stacked = turn.execution.response.reply or ""
    # A sentence repeated inside one reply reads as a stutter: "إسورة … ذهب." then "إسورة … ذهب، مش بتغير لونها".
    _sentences = [part.strip() for part in re.split(r"(?<=[.!؟])\s+", _stacked) if part.strip()]
    if len(_sentences) > 1:
        _seen, _kept = set(), []
        for _sentence in _sentences:
            _key = normalize(_sentence)
            if any(_key and (_key in _other or _other in _key) for _other in _seen):
                continue
            _seen.add(_key)
            _kept.append(_sentence)
        if len(_kept) != len(_sentences):
            _stacked = " ".join(_kept)
            turn = replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
                update={"reply": _stacked})))
    if _stacked.count("؟") > 1:
        # Two questions run together read as one sentence ("تحب أنهي اللون أكتر؟ محتاج كام قطعة؟"). Each question
        # starts its own sentence, so she can answer them one at a time.
        _split = re.sub(r"؟\s+(?=[^؟]{1,80}؟)", ". ", _stacked, count=1)
        if _split != _stacked:
            turn = replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
                update={"reply": _split})))
    if option_answer and carried_product is not None:
        # The colour she named is the colour she gets: it is read off the catalogue, not off whatever the
        # provider decided this turn. Two identical runs of the same conversation differed only in provider,
        # and one of them re-listed the colours or said it could not find the product she had already chosen.
        _spoken_now = normalize(body.message)
        _matched = [variant for variant in (getattr(carried_product, "variants", ()) or ())
                    if getattr(variant, "isActive", True) and getattr(variant, "optionValues", None)
                    and all(normalize(str(value)) in _spoken_now for value in variant.optionValues.values())]
        _chosen = _matched[0] if len(_matched) == 1 else None
        _response_now = turn.execution.response
        _reply_now = _response_now.reply or ""
        _selection_now = getattr(_response_now, "selection", None)
        _names_the_option = (_chosen is None or all(
            normalize(str(value)) in normalize(_reply_now) for value in _chosen.optionValues.values()))
        _lost = (not getattr(_selection_now, "variantId", None)
                 or not _names_the_option
                 or any(phrase in _reply_now for phrase in ("مش لاقي", "تحب أنهي", "مفيش منتج")))
        if _chosen is not None and _lost:
            _values = [str(value) for value in _chosen.optionValues.values()]
            _price = getattr(_chosen, "effectivePrice", None) or getattr(_chosen, "unitPrice", None)
            _label = " ".join(_values)
            _name = getattr(carried_product, "name", "") or ""
            _stock = getattr(_chosen, "stockQuantity", None)
            _marker = " (متاح)" if _stock is not None and _stock > 0 else ""
            _price_text = f" بـ{_price} جنيه" if _price else ""
            turn = replace(turn, execution=replace(turn.execution, response=_response_now.model_copy(
                update={"reply": f"{_name}: تمام، {_label}{_price_text}{_marker}. محتاج كام قطعة؟",
                        "selection": SelectionRef(productId=str(carried_product.id),
                                                  variantId=str(_chosen.id))})))
            cart.hold(carried_product.id, _chosen.id, None)
    if option_answer and carried_product is not None:
        # She answered the colour question, so the line is settled except for its count. Whatever produced the
        # sentence - the plan, the cart, the name-prefixing above - it confirms the colour and then asks: a reply
        # that stops at the price leaves her with no next step, which is where the live conversation stalled.
        _response = turn.execution.response
        _said = (_response.reply or "").strip()
        # The option she picked has no stock on its record: the reply says so, and asking her how many of it she
        # wants asks her to order something the shop cannot send. The question is dropped, not reworded - the
        # sentence that names the available colour instead needs the shop's own words.
        _chosen_variant = carried_variant
        if _chosen_variant is None:
            _chosen_id = str(getattr(getattr(_response, "selection", None), "variantId", "") or "")
            _chosen_variant = next((variant for variant in (getattr(carried_product, "variants", ()) or ())
                                    if str(getattr(variant, "id", "")) == _chosen_id), None)
        _chosen_stock = getattr(_chosen_variant, "stockQuantity", None)
        _recorded_zero = _chosen_stock is not None and _chosen_stock <= 0
        # An order that has just been registered is its own answer: asking her how many pieces she wants after
        # telling her the order is with the shop re-opens an order she has already placed.
        _already_registered = (getattr(getattr(_response, "confirmedOrder", None), "items", None) is not None
                               or getattr(getattr(_response, "orderDraft", None), "stage", None) == OrderStage.CONFIRMED
                               or (vars(bounded).get("_checkout_outcome") is not None
                                   if hasattr(bounded, "__dict__") else False))
        if (_said and not _already_registered and '؟' not in _said and '?' not in _said and 'كام قطعة' not in _said
                and getattr(getattr(_response, "selection", None), "variantId", None) and not _recorded_zero):
            turn = replace(turn, execution=replace(turn.execution,
                response=_response.model_copy(update={"reply": _said.rstrip(' .،') + '. محتاج كام قطعة؟'})))
    # A product she names on this turn is the product the turn is about, so the selection that goes back with the
    # answer has to be that product. It was the one from the turn before, and the next turn then read her colour
    # against the older product's options: "و شنطة شبك بيج" priced the bag at 275, and "البيج" after it answered
    # "الاختيار ده مش موجود عندنا، والمتاح: المقاس: 120×180، 160×200" about the bed sheet.
    try:
        _named_id_now = str(getattr(_customer_named, "id", "") or "")
        _sel_live = getattr(turn.execution.response, "selection", None)
        _sel_live_id = str(getattr(_sel_live, "productId", "") or "")
        if _named_id_now and _sel_live_id and _named_id_now != _sel_live_id:
            _named_variant = None
            _spoken_named = normalize(body.message)
            _named_matches = [variant for variant in (getattr(_customer_named, "variants", ()) or ())
                              if getattr(variant, "isActive", True) and getattr(variant, "optionValues", None)
                              and all(normalize(str(value)) in _spoken_named
                                      for value in variant.optionValues.values())]
            if len(_named_matches) == 1:
                _named_variant = _named_matches[0]
            turn = replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
                update={"selection": SelectionRef(productId=_named_id_now,
                                                  variantId=(str(_named_variant.id) if _named_variant is not None else None))})))
            if _named_variant is not None:
                cart.hold(_customer_named.id, _named_variant.id, None)
            _rule_now = "named_product_selected"
    except Exception as error:
        _log_failure('named_product_selected', error)
    customer_texts = prior_customer_texts + [body.message]
    try:
        turn = await _apply_checkout_state(turn, cart, customer_texts, bounded, scope, token,
                                           complete=status == 'complete' and draft_safe,
                                           option_answer=option_answer,
                                           history=prepared,
                                           carried_variant=carried_variant, carried_product=carried_product,
                                           settings=settings)
    except HTTPException:
        raise
    except Exception as error:
        # The plain product answer is still correct; a checkout-layer bug must not become a 503/fallback.
        _log_failure('checkout_state',error)
    try:
        from .chat.starters import starter_pairs, with_starters
        from .schemas.suggestions import CanonicalAiResponse as _Canonical
        response = turn.execution.response
        greeting = layer1_intent(body.message) in {Intent.GREETING, Intent.SMALL_TALK}
        # Greet once, at the very start of a conversation: after that the customer gets an answer, not a welcome.
        first_turn = not prior_customer_texts and greeting
        from .schemas.response import E03Intent as _E03
        conversational = (response.intent == _E03.OTHER and not response.requiresReview
                          and response.orderCandidate is None and response.orderDraft is None)
        order_done = response.confirmedOrder is not None or (
            response.orderDraft is not None and response.orderDraft.stage.value == 'CONFIRMED')
        if order_done or (first_turn and conversational):
            sample = list(turn.execution.retrieval.catalog_sample)
            if not sample and greeting and settings.starter_suggestions_on_greeting:
                catalog_page = await bounded.get_products(20, 0, scope=scope, context_token=token)
                if catalog_page.envelope is not None:
                    sample = list(catalog_page.envelope.data.items)
            pairs = starter_pairs(sample)
            questions = [question for _, question in pairs]
            if questions:
                payload = response.model_dump(mode='json')
                payload['reply'] = with_starters(payload['reply'], pairs)
                payload['starterSuggestions'] = [{'label': label, 'question': question} for label, question in pairs]
                turn = replace(turn, execution=replace(turn.execution,
                                                        response=_Canonical.model_validate(payload)))
    except Exception as error:
        _log_failure('starter_suggestions',error)
    # A turn that is not about a product (a conversational nudge, "one moment") must not clear the product or
    # the question still pending: the selection the conversation already had stays in view, unchanged, so the
    # next answer lands on it.
    if (turn.response.selection is None and carried_selection is not None and carried_selection.products
            and not turn.execution.plan.products):
        variant_id = getattr(carried_variant, "id", carried_variant)
        kept = SelectionRef(productId=str(carried_selection.products[0].id),
                            variantId=str(variant_id) if variant_id is not None else None)
        turn = replace(turn, execution=replace(turn.execution,
                                               response=turn.response.model_copy(update={"selection": kept})))
    # The same choke point the pipeline path uses, for every reply this path can return - including an answer the
    # model itself wrote: an Arabic reply never carries the Latin currency code, and an option field form
    # ("(الرائحة: قرفة)") becomes the customer's words instead of reaching her.
    try:
        from .pipeline.evidence_planner import humanise_option_parens, localise_currency, looks_internal
        said = getattr(turn.response, "reply", "") or ""
        _original_said = said
        # The draft this turn produced wins: a quantity given now is in the new draft, and the summary must
        # show it rather than the one the request carried.
        _draft = turn.response.orderDraft or getattr(bounded, "order_draft", None)
        _arabic = len(re.findall(r"[\u0600-\u06FF]", said)) > len(re.findall(r"[A-Za-z]", said))
        # The order review is the order's own text. Once every customer field is in, it is rendered from the
        # Backend-attested draft - never left to a model's own block, which is where EGP and "(16)" came from.
        # A discount question is answered AND flagged for the owner, and the answer stays a question so the
        # customer keeps buying: the owner reviews, the conversation does not stop.
        _discount_cue = re.search(r"خصم|تخفيض|تنزل|تنزلي|نزلي|discount|coupon|كوبون", normalize(body.message))
        if _discount_cue and "الخصم" not in said and "discount" not in said.lower():
            said += (" السعر هو المسجل عندنا، والخصم قرار صاحب المتجر. تحب أسألهولك؟" if _arabic
                     else " The price is the recorded one, and a discount is the shop owner's call. "
                          "Would you like me to ask them?")
        # A price complaint gets the price AND the answer about the complaint: a discount is the shop owner's
        # call, never something the assistant grants or ignores.
        if (_PRICE_COMPLAINT.search(body.message) and re.search(r"\d", said)
                and "الخصم" not in said and "discount" not in said.lower()):
            said += (" السعر هو المسجل عندنا، والخصم قرار صاحب المتجر. تحب أسألهولك؟" if _arabic
                     else " The price is the recorded one, and a discount is the shop owner's call. "
                          "Would you like me to ask them?")
        # A discount request and a price complaint are answered and flagged, never replaced by the order block:
        # the customer asked something the block does not answer.
        # A registered order is its own answer: the block would replace "your order is with the shop" with a
        # summary that asks to confirm an order that already exists.
        # A created order is its own answer: the checkout outcome stashed on this request is the state that says
        # one was made, and the block would replace "your order is with the shop" with a summary asking her to
        # confirm an order that already exists.
        _created_now = (vars(bounded).get("_checkout_outcome") is not None) if hasattr(bounded, "__dict__") else False
        # A reply that already tells her the one word that registers the order is the answer to what she asked;
        # the block would replace it with the summary she has just been shown, leaving her with no next step.
        _confirm_word_asked = 'ابعت «أكد»' in said or 'Reply “confirm”' in said
        _not_the_order = bool(_discount_cue or (_PRICE_COMPLAINT.search(body.message) and re.search(r"\d", said))
                              or turn.response.confirmedOrder is not None
                              or getattr(_draft, "stage", None) == OrderStage.CONFIRMED
                              or _created_now or _confirm_word_asked)
        fixed = _finalise_reply_text(localise_currency(humanise_variant_parens(humanise_option_parens(said), _draft)),
                                     _draft, _arabic, order_block=not _not_the_order)
        if looks_internal(fixed):
            kept = "\n".join(line for line in fixed.split("\n") if line.strip() and not looks_internal(line))
            fixed = kept if kept.strip() else (
                "مش قادر أتأكد من التفاصيل دي دلوقتي. تحب أوضحلك حاجة تانية عن المنتجات أو الطلب؟"
                if re.search(r"[\u0600-\u06FF]", said) else
                "I can't confirm that right now. Would you like me to help with something else about the products or an order?")
        if fixed != _original_said or (_discount_cue and not turn.response.requiresReview):
            _update = {"reply": fixed}
            if _discount_cue:
                # The owner should see a discount request; the customer keeps talking.
                _update["requiresReview"] = True
            turn = replace(turn, execution=replace(turn.execution,
                                                   response=turn.response.model_copy(update=_update)))
    except Exception as error:
        _log_failure('reply_localisation', error)
    # Three unproductive turns in a row are a handover, not a fourth apology. The count is read from the
    # stored history; when that history is only partial the threshold drops by one, because a run the AI cannot
    # fully see must still end in the owner's hands rather than in another "I cannot help".
    try:
        from .data.history import HistoryCoverage as _Coverage
        _current_reply = getattr(turn.response, "reply", "") or ""
        if not turn.response.requiresReview:
            # The replies this turn is measured against are read from the conversation as the Backend stored it,
            # because the request carries no history and this turn may not have needed any until now.
            _prepared = locals().get("prepared")
            if _prepared is None and _unproductive_reply(_current_reply):
                # A turn that gave up on a no-history route reads the conversation the same way every other
                # turn does, so the run is measured on what the Backend stored. Social turns never take this
                # path: they cannot give up, and their call set stays exactly what it was.
                _social = layer1_intent(body.message) in {Intent.GREETING, Intent.SMALL_TALK,
                                                          Intent.THANKYOU, Intent.CLOSING}
                if not _social:
                    _prepared = await HistoryService(bounded, CONVERSATION_HISTORY_LIMITS).prepare_authorized(
                        body.messageId, scope=scope, context_token=token)
            _complete = getattr(_prepared, "coverage", None) == _Coverage.COMPLETE
            _needed = 2 if _complete else 1
            _this_turn = (_unproductive_reply(_current_reply)
                          or _repeats_the_last_question(_current_reply, _prepared))
            # A handover is said once. Once the bot has handed the conversation to the owner, every later turn
            # handed over again - four times in a row, including "لا مش عيز" and "فل يا صديقي" - because the
            # handover line itself counts as an unproductive reply and keeps the run alive. After it, the turn is
            # answered normally and the owner's reply is what ends the wait.
            _already_handed_over = False
            if _prepared is not None:
                _last_ai_reply = next((str(getattr(row, "content", "") or "")
                                       for row in reversed(getattr(_prepared, "messages", ()) or ())
                                       if str(getattr(row, "sender_type", "")).upper() == "AI"), "")
                _already_handed_over = _last_ai_reply.strip().startswith("هحوّلك لصاحب المحل")
            if (_prepared is not None and _this_turn and not _already_handed_over
                    and _unproductive_run(_prepared) >= _needed):
                turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                    update={"reply": _HANDOVER_LINE, "requiresReview": True, "selection": None,
                            "orderCandidate": None})))
                _rule_now = "handover"
    except Exception as error:
        _log_failure('handover_after_repeats', error)
    # A rude message is handed over and the turn ends there: the calm line and the handover, with nothing
    # after it - no product search, no alternatives, no invented product miss.
    try:
        from .pipeline.evidence_planner import _insulted, _calm_reply
        _said_now = getattr(body, "message", "") or ""
        _current = getattr(turn.response, "reply", "") or ""
        if _insulted(_said_now) and _current and _current.strip() != _calm_reply("ar").strip():
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _calm_reply("ar"), "requiresReview": True, "selection": None,
                        "orderCandidate": None, "handoffReason": "CUSTOMER_COMPLAINT"})))
    except Exception as error:
        _log_failure('calm_reply', error)
    # A message that opens with a greeting and then asks something is answered in kind: the greeting is not a
    # separate message she has to send, and it never replaces the answer she asked for.
    try:
        from .layer1 import strict_greeting, social_kind
        _said = getattr(body, "message", "") or ""
        greeting, rest = strict_greeting(_said)
        # Only a message that actually opens with a greeting is answered in kind. A correction or a mid-flow
        # turn ("لا استنى 120 احسن", "لأ اسمي سارة") is not a greeting however loosely it resembles one, and
        # starting the reply with "أهلاً!" there reads as the bot beginning again.
        _reply = getattr(turn.response, "reply", "") or ""
        if (greeting and rest and _reply
                and not re.match(r"^\s*(?:وعليكم|أهلاً|اهلا|مرحب|hello|hi\b)", _reply, re.I)):
            welcome = "وعليكم السلام! " if social_kind(greeting) == "GREETING_SALAM" else "أهلاً! "
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": welcome + _reply})))
    except Exception as error:
        _log_failure('greeting_reply', error)
    # A praise gets a reply about the product she praised, not an acknowledgement that stops the conversation;
    # and a greeting in the middle of a conversation answers in context instead of offering a list that is not
    # on her screen.
    try:
        _said_reply = turn.execution.response.reply or ""
        _view_product = _customer_named if _customer_named is not None else carried_product
        # Praise is about the product she named, not the one a list left in view: after a five-item list the carry
        # is the list's first item, and answering "حلو المفرش ده" about طقم شموع is the same bug the praise
        # branch was written to fix. Named in the current message wins, on this branch too.
        _praise_now = bool(re.search(r"حلو|جميل|عجبني|عجبتني|روعه|روعة|تحفه|تحفة|لذيذ|nice|love it|great",
                                     normalize(body.message)))
        # Named in THIS message, not carried from an earlier one: a bare "شكراً، عجبني" names nothing and gets a
        # thanks, and a product from three turns ago must not become the subject of it.
        _named_now = _named_product_in(body.message, _catalogue_now)
        if _praise_now and _named_now is None and not _list_answer:
            # The praise path reads the store the same way every other path does: after a list the turn's own
            # sample can be empty, and a praise that cannot resolve her noun would answer about the carry.
            _full_praise, _catalogue_read = await _read_catalogue(bounded, scope, token)
            if _full_praise:
                _named_now = _named_product_in(body.message, list(_full_praise) + _catalogue_now)
        if not _list_answer and _named_now is not None and _praise_now:
            _line = "يسعدني إنه عجبك! " + _product_answer(_named_now, body.message, _reply_language(body.message))
            # The product she praised is the product in view from here: without this the carry (the list's first
            # item) stays the selection and the next question drifts onto a product she never mentioned.
            turn = replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
                update={"reply": _line,
                        "selection": SelectionRef(productId=str(_field(_named_now, "id", "")), variantId=None)})))
            _rule_now = "praise_engaged"
        elif (not _list_answer and _view_product is not None
                and re.search(r"خدت بالي|تحب أساعدك في حاجة معينة", normalize(_said_reply))):
            _line = "يسعدني إنه عجبك! " + _product_answer(_view_product, body.message, _reply_language(body.message))
            turn = replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
                update={"reply": _line})))
            _rule_now = "praise_engaged"
        _greeting_now = layer1_intent(body.message) in {Intent.GREETING, Intent.SMALL_TALK}
        if _greeting_now and _view_product is not None and re.search(r"اختار من اللي تحت|أقدر أساعدك إزاي",
                                                                     _said_reply):
            turn = replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
                update={"reply": f"أهلاً بيك تاني! تحب نكمل على {getattr(_view_product, 'name', '')}؟"})))
            _rule_now = "greeting_in_context"
    except Exception as error:
        _log_failure('praise_or_greeting', error)
    # Her words decide the intent, not the shape of the reply: a colour, size or price question is an inquiry,
    # and an empty candidate is no candidate. The backend stamps purchaseIntentAt from this, so a wrong label
    # shows the owner an intent she never had.
    try:
        _resp_intent = turn.execution.response
        _cand_now = getattr(_resp_intent, "orderCandidate", None)
        if _cand_now is not None and not (getattr(_cand_now, "items", None) or ()):
            turn = replace(turn, execution=replace(turn.execution, response=_resp_intent.model_copy(
                update={"orderCandidate": None})))
            _resp_intent = turn.execution.response
        _buys = bool(re.search(r"أطلب|اطلب|هات|هاته|عايز أشتري|عايزه اشتري|أكده|اكده|أكد|اكد|"
                               r"خليها|خليه|الكمية|عايز \d|عايزه \d|أخد \d|اخد \d", normalize(body.message)))
        _has_draft_or_candidate = (getattr(_resp_intent, "orderCandidate", None) is not None
                                   or getattr(_resp_intent, "orderDraft", None) is not None)
        if (getattr(_resp_intent, "intent", None) is not None
                and str(getattr(_resp_intent.intent, "value", _resp_intent.intent)) == "PURCHASE_INTENT"
                and not _buys and not _has_draft_or_candidate):
            from .schemas.response import E03Intent as _E03
            turn = replace(turn, execution=replace(turn.execution, response=_resp_intent.model_copy(
                update={"intent": _E03.INQUIRY})))
            _rule_now = "intent_inquiry"
    except Exception as error:
        _log_failure('intent_honesty', error)
    # A draft whose customer name was never a name is not carried: an order must never be issued to a customer
    # called "تقدر توصفهولي". The guard stops new ones; this repairs the one already stored.
    try:
        _draft_now = turn.execution.response.orderDraft
        if _draft_now is not None and getattr(_draft_now, "customerName", None):
            _stored_name = str(_draft_now.customerName)
            if (not _looks_like_name(_stored_name) or _quantity_word(_stored_name) is not None
                    or _ASKS_FOR_SOMETHING.search(normalize(_stored_name))):
                turn = replace(turn, execution=replace(turn.execution, response=turn.execution.response.model_copy(
                    update={"orderDraft": _draft_now.model_copy(update={"customerName": None})})))
                _rule_now = "draft_name_cleared"
    except Exception as error:
        _log_failure('draft_name_cleared', error)
    # A total or a bill asked for when nothing has been attested into the cart yet is still a total about the line
    # in view. Saying "there is nothing in your order" is a false statement about her own order, and searching the
    # catalogue for the word "الحساب" answers a question she did not ask. Name the line and its price, then ask for
    # the one thing still missing.
    try:
        _asked_total = bool(_BILL_ASK.search(normalize(body.message))
                            or _TOTAL_ASK.search(normalize(body.message)))
        _said_total = getattr(turn.response, "reply", "") or ""
        _asks_two = bool(re.search(r"(?:الاتنين|الاثنين|اتنين)\b", normalize(body.message)))
        # A conversation that has order lines anywhere - attested by the Backend, or added in the history this turn
        # read - has its own total branch, and this one must not stand in front of it.
        _draft_anywhere = bool(getattr(getattr(bounded, "order_draft", None), "items", None))
        if not _draft_anywhere:
            _draft_anywhere = any(draft_action(str(getattr(row, "content", "") or "")) in {"add", "replace", "remove"}
                                  for row in (getattr(locals().get("prepared"), "messages", ()) or ())
                                  if str(getattr(row, "sender_type", "")).upper() == "CUSTOMER")
        # It fires only where the reply failed her: a give-up, "there is no total" while a line is in view, or a
        # single price where she asked for two. A reply that already totalled a draft is left alone.
        _total_missing = (_unproductive_reply(_said_total) or "مفيش إجمالي" in _said_total
                          or (_asks_two and "الإجمالي" not in _said_total and "الاتنين" not in _said_total))
        if (_asked_total and carried_product is not None and not getattr(cart, "items", None)
                and not _draft_anywhere and _total_missing):
            _unit_price = None
            if carried_variant is not None and getattr(carried_variant, "effectivePrice", None) is not None:
                _unit_price = float(carried_variant.effectivePrice)
            elif getattr(carried_product, "basePrice", None) is not None:
                _unit_price = float(carried_product.basePrice)
            _label = " ".join(str(value) for value in (getattr(carried_variant, "optionValues", {}) or {}).values())
            _line_name = (getattr(carried_product, "name", "") or "") + (f" {_label}" if _label else "")
            _qty_now = explicit_quantity(body.message)
            if _qty_now is None and _asks_two:
                # "بكام الاتنين" is two of the line in view, not one: the total is twice its price.
                _qty_now = 2
            if _unit_price is None:
                _line = f"عندك {_line_name}، بس السعر مش مسجل عندي دلوقتي."
            elif _qty_now and _qty_now > 1:
                _line = (f"{_qty_now} × {_line_name} = {_unit_price * _qty_now:.2f} جنيه"
                         f" (الواحد {_unit_price:.2f} جنيه).")
            else:
                _line = f"عندك {_line_name} بـ{_unit_price:.2f} جنيه."
            _tail = "محتاج كام قطعة؟" if not _qty_now else "تحب نكمل الطلب؟"
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _line + " " + _tail, "requiresReview": False,
                        "selection": SelectionRef(productId=str(_field(carried_product, "id", "")),
                                                 variantId=(str(_field(carried_variant, "id", ""))
                                                            if carried_variant is not None else None))})))
            _rule_now = "total_in_view"
    except Exception as error:
        _log_failure('total_in_view', error)
    # A colour or size question is answered as one, even mid-order: "لونه ايه" while a size is being collected asks
    # about the colour, and answering it with "how many would you like?" answers a question she did not ask.
    try:
        # Her colour and size words in all three scripts: Arabic, English, and franco written in Latin letters.
        _asks_option = bool(re.search(
            r"لون|لونه|لونها|الوان|ألوان|مقاس|مقاسه|مقاسها|"
            r"colou?r|size|sizes|maqas|maqasat|ma2as|lon|lonha|lonu|white|black|beige|brown|grey|gray|blue|red|"
            r"green|gold|silver|abyad|eswed|beige|bony|wed",
            normalize(body.message)))
        _opt_product = _customer_named if _customer_named is not None else carried_product
        _said_option_reply = getattr(turn.response, "reply", "") or ""
        # Only when she ASKS: "Yellow" is an answer to the variant question, not a question about colours.
        # The question mark is checked on her message as she wrote it: normalize() drops it, so a question that
        # only carried its mark ("طيب في منها الوان؟") read as a statement and got a price and a count instead of
        # the answer about colours.
        _option_is_question = bool(re.search(r"[?؟]|ايه|إيه|اي\b|كام|هل|which|what|do you|is |are |fe |فيه|ينفع|"
                                            r"في منها|منها|فيها|فيه الوان|في الوان",
                                            normalize(body.message))
                                    or "؟" in (body.message or "") or "?" in (body.message or ""))
        # The reply counts as having answered only when it answered the option she asked about: a priced size
        # line does not answer "لونه ايه", and treating any option word as an answer is why a colour question on a
        # product with no colours came back as a price and a quantity.
        _asked_colour = bool(re.search(r"لون|لونه|لونها|الوان|ألوان|colou?r|lonha|lonu", normalize(body.message)))
        _answered_word = (r"لون|ألوان|الوان|color|colour" if _asked_colour else r"مقاس|size")
        if (_option_is_question and _asks_option and _opt_product is not None and not _list_answer
                and not re.search(_answered_word, _said_option_reply)):
            _option_answer = _product_answer(_opt_product, body.message, _reply_language(body.message))
            # A price the reply already had is part of the answer when the answer lists the choices she can pick
            # from: a colour list that drops it makes her ask again. It does not belong on an answer that says
            # there is no such choice - that sentence already offered the sizes and asked which one, and a bare
            # price stranded after the question reads as a fragment ("... يناسبك أكتر؟ 1050 جنيه.").
            _price_now = re.search(r"[\d.,]+\s*جنيه", _said_option_reply)
            _lists_the_choices = bool(re.search(r"الألوان المتاحة|الاختيارات المتاحة|available colours|"
                                                r"available options", _option_answer))
            if (_lists_the_choices and _price_now
                    and _price_now.group(0) not in _option_answer):
                _option_answer += " " + _price_now.group(0).strip() + "."
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _option_answer,
                        "selection": SelectionRef(productId=str(_field(_opt_product, "id", "")), variantId=None)})))
            _rule_now = "option_question"
    except Exception as error:
        _log_failure('option_question', error)
    # A size written as a token ("160*200", "160x200", "160×200") is a question about the product in view, never a
    # product search and never another product's stock. When that size is not recorded on the product, say so.
    try:
        # On the raw message first: normalize drops the separator, so "160*200" arrives as "160 200" and the
        # token is lost. The spaced form is accepted too, for messages that already read that way.
        _size_text = _ascii_digits(str(body.message or ""))
        # A real separator is required: with the separator optional, a phone number ("01015193700") read as
        # "مقاس 010×151" and the stage answered a checkout detail with a size sentence.
        _size_token = (re.search(r"(\d{2,3})\s*(?:[*x×X]|سم\s*)\s*(\d{2,3})", _size_text)
                       or re.search(r"(?<!\d)(\d{2,3})\s+(\d{2,3})(?!\d)", normalize(_size_text)))
        _size_product = _customer_named if _customer_named is not None else carried_product
        if _size_token is not None and _size_product is None:
            # The product the reply itself is about is the product in view, even when the carry is empty.
            _sel_now = getattr(getattr(turn.response, "selection", None), "productId", None)
            if _sel_now is not None:
                _size_product = next((product for product in _catalogue_now
                                      if str(_field(product, "id", "")) == str(_sel_now)), None)
        if _size_token is not None and _size_product is not None and not _list_answer:
            _wanted = f"{_size_token.group(1)}×{_size_token.group(2)}"
            _matched_variant = None
            for _variant in (_field(_size_product, "variants", ()) or ()):
                _values = " ".join(str(value) for value in (_field(_variant, "optionValues", {}) or {}).values())
                if _size_token.group(1) in _values and _size_token.group(2) in _values:
                    _matched_variant = _variant
                    break
            _size_name = str(_field(_size_product, "name", "") or "")
            ar = _reply_language(body.message) == "ar"
            if _matched_variant is not None:
                _price = _field(_matched_variant, "effectivePrice", None) or _field(_matched_variant, "unitPrice", None)
                _stock = _field(_matched_variant, "stockQuantity", None)
                _tracks = _field(_matched_variant, "trackInventory", False)
                _available = (not _tracks) or (_stock or 0) > 0
                _say = (f"{_size_name}: مقاس {_wanted} "
                        + (f"بـ{float(_price):.0f} جنيه" if _price is not None else "سعره مش مسجل عندي")
                        + (" ومتاح." if _available else " بس مش متاح دلوقتي.")
                        + " تحب نكمل عليه؟" if ar else
                        f"{_size_name}: size {_wanted} "
                        + (f"is {float(_price):.0f} EGP" if _price is not None else "has no recorded price")
                        + (" and it's available." if _available else " but it's out of stock right now.")
                        + " Shall we go with it?")
            else:
                _recorded_sizes = (_option_values(_size_product, "مقاس") or _option_values(_size_product, "size"))
                if not _recorded_sizes:
                    # A product with no size options at all is not a product with missing sizes: an empty
                    # "المقاسات المسجلة: ." reads like a broken sentence to the customer.
                    _say = (f"{_size_name} مش بالمقاسات، بييجي مقاس واحد." if ar
                            else f"{_size_name} does not come in sizes - it is one size.")
                else:
                    _say = (f"{_size_name}: مقاس {_wanted} مش مسجل عندي. المقاسات المسجلة: "
                            + "، ".join(_recorded_sizes)
                            + "." if ar else
                            f"{_size_name}: size {_wanted} is not recorded. The recorded sizes are: "
                            + ", ".join(_recorded_sizes) + ".")
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _say, "requiresReview": False,
                        "selection": SelectionRef(productId=str(_field(_size_product, "id", "")),
                                                 variantId=(str(_field(_matched_variant, "id", ""))
                                                            if _matched_variant is not None else None))})))
            _rule_now = "size_token"
    except Exception as error:
        _log_failure('size_token', error)
    # An English question gets one English sentence. A reply that splices English clauses into an Arabic template
    # ("That option isn't available here, and Available: المقاس: ...") reads as two fragments glued together.
    try:
        _final_language = _reply_language(body.message)
        _final_reply = getattr(turn.response, "reply", "") or ""
        _final_product = _customer_named if _customer_named is not None else carried_product
        # Only a question gets rewritten: "Yellow" is her answer to the variant question, and turning it into a
        # colour list asks her the question she has just answered.
        _final_is_question = bool(re.search(r"[?؟]|ايه|إيه|كام|هل|which|what|do you|is |are |fe |فيه|ينفع",
                                            normalize(body.message)))
        if (_final_language == "en" and _final_is_question and _final_product is not None
                and re.search(r"المقاس|المقاسات|المتاح|تحب|أنهي|الرايحة|الألوان|الالوان|مش متاح|متاح", _final_reply)):
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _product_answer(_final_product, body.message, "en"),
                        "selection": SelectionRef(productId=str(_field(_final_product, "id", "")), variantId=None)})))
            _rule_now = "language_rebuilt"
    except Exception as error:
        _log_failure('language_rebuilt', error)
    # A size list answers with the prices of those sizes. A reply that names the sizes and leaves her to ask
    # "and how much is each?" has answered half the question.
    try:
        _sizes_product = _customer_named if _customer_named is not None else carried_product
        if _sizes_product is None:
            _sizes_sel = getattr(getattr(turn.response, "selection", None), "productId", None)
            if _sizes_sel is not None:
                _sizes_product = next((product for product in _catalogue_now
                                       if str(_field(product, "id", "")) == str(_sizes_sel)), None)
        _sizes_reply = getattr(turn.response, "reply", "") or ""
        _bare_sizes = [value for value in (_option_values(_sizes_product, "مقاس") or _option_values(_sizes_product, "size"))
                       if value and f"{value} بـ" not in _sizes_reply] if _sizes_product is not None else []
        # Only while the size is still open: a turn that settled a size must not re-offer the other one.
        _size_settled = bool(getattr(getattr(turn.response, "selection", None), "variantId", None))
        if (_sizes_product is not None and _bare_sizes and "مقاس" in _sizes_reply and "جنيه" not in _sizes_reply
                and not _size_settled):
            _with_prices = []
            for _value in _bare_sizes:
                _variant = next((v for v in (_field(_sizes_product, "variants", ()) or ())
                                 if _value in [str(x) for x in (_field(v, "optionValues", {}) or {}).values()]), None)
                _price = _field(_variant, "effectivePrice", None) if _variant is not None else None
                _with_prices.append(f"{_value} بـ{float(_price):.0f} جنيه" if _price is not None else _value)
            _new_reply = _sizes_reply
            for _value, _priced in zip(_bare_sizes, _with_prices):
                _new_reply = _new_reply.replace(_value, _priced, 1)
            if _new_reply != _sizes_reply:
                turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                    update={"reply": _new_reply})))
                # A stage that only adds prices to a size list does not own the turn: erasing the branch that
                # decided the answer ("praise_engaged" on a praise turn) makes the diagnostics say the wrong thing.
                if _rule_now in (None, "", "none"):
                    _rule_now = "size_prices"
    except Exception as error:
        _log_failure('size_prices', error)
    # A greeting written as one run-on word ("مساءالخيركنت عايزةاسألعنكموشكرا") is still a greeting: greet and
    # invite her, and never answer it with the not-found line or a catalogue.
    try:
        _flat_message = re.sub(r"\s+", "", normalize(body.message))
        _said_greeting = re.match(r"^(?:مساءالخير|صباحالخير|السلامعليكم|وعليكم|اهلا|أهلا|مرحبا|هلا|هاي|hello|hi)",
                                  _flat_message)
        # Only the glued form: "السلام عليكم" on its own is answered properly by the greeting branch, and a repair
        # that fires on it would replace a good answer with a generic one.
        _raw_greeting = str(body.message or "").strip()
        _first_token = _raw_greeting.split()[0] if _raw_greeting.split() else ""
        _glued = any(_first_token.startswith(word) and len(_first_token) > len(word)
                     for word in ("مساءالخير", "صباحالخير", "السلامعليكم", "اهلا", "مرحبا", "هلا"))
        if _glued and (_unproductive_reply(getattr(turn.response, "reply", "") or "")
                               or "مش لاقي" in (getattr(turn.response, "reply", "") or "")):
            ar = _reply_language(body.message) == "ar"
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": ("أهلاً بيك! تحت أمرك، اسألي اللي تحبي وأنا أساعدك." if ar
                                  else "Hello! I'm here - ask me anything and I'll help."),
                        "requiresReview": False, "selection": None})))
            _rule_now = "greeting_run_on"
    except Exception as error:
        _log_failure('greeting_run_on', error)
    # A photo request is answered as one: it cannot send photos, and it says what it can do instead.
    try:
        if re.search(r"صوره|صورة|صورتها|صورته|صورهم|ابعتلي\s*صور|photo|picture|image", normalize(body.message)) \
                and re.search(r"ابعتها|ابعتهالي|ابعتيلي|ابعتلي|هاتها|send|show me", normalize(body.message)):
            ar = _reply_language(body.message) == "ar"
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": ("مش بقدر أبعت صور من هنا. أقدر أوصفلك المنتج بالكلام، أو اكتبي اسمه وأنا أقولك "
                                  "تفاصيله ومقاساته وألوانه." if ar else
                                  "I can't send photos from here. I can describe the product in words - send me its "
                                  "name and I'll tell you its details, sizes and colours."),
                        "requiresReview": False})))
            _rule_now = "photo_request"
    except Exception as error:
        _log_failure('photo_request', error)
    # A place outside the delivery area gets a no, in whichever language she asked: the settings-driven delivery
    # answer used to arrive with no refusal in it, which reads as a yes.
    try:
        from .pipeline.evidence_planner import _PLACE_OUTSIDE, _PLACES_OUTSIDE, _PLACES_INSIDE
        _raw_message_now = str(body.message or "")
        _said_place_now = _PLACE_OUTSIDE.search(_raw_message_now) or _PLACE_OUTSIDE.search(normalize(_raw_message_now))
        _reply_place_now = getattr(turn.response, "reply", "") or ""
        if (_said_place_now is not None and not _PLACES_INSIDE.search(_raw_message_now)
                and not re.search(r"مفيش توصيل|مش بنوصل|غير متاح|مش متاح|no delivery|do not deliver|does not deliver|"
                                  r"don't deliver|cannot deliver", _reply_place_now, re.I)):
            _place_name = _PLACES_OUTSIDE.get(_said_place_now.group(0), _said_place_now.group(0))
            ar = _reply_language(body.message) == "ar"
            _no_line = (f"مفيش توصيل {with_lam(_place_name)}. التوصيل عندنا داخل القاهرة والجيزة بس. تحب تستلم من الفرع؟" if ar
                        else f"No - we don't deliver to {_place_name}. Delivery is inside Cairo and Giza only. "
                             f"Would you like to collect from the branch instead?")
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _no_line, "requiresReview": False})))
            _rule_now = "place_outside"
    except Exception as error:
        _log_failure('place_outside', error)
    # The last word on which product the turn is about: whatever wrote the sentence, the product in view is the
    # only product a reply may be about when she named none. It runs after every other block, so a model-written
    # reply cannot move the conversation onto a product she never mentioned.
    try:
        try:
            turn, _stock_rejected = _guard_catalogue_stock(
                turn, _customer_named if _customer_named is not None else carried_product)
        except Exception as error:
            _log_failure('catalogue_stock_guard', error)
        turn, _guard_rejected = _guard_reply_product(
            turn, _customer_named if _customer_named is not None else carried_product, _catalogue_now,
            body.message, named_now=_named_now,
            list_answer=bool(locals().get("_list_answer", False)),
            listing_turn=bool(locals().get("_listing_turn", False)))
        if _guard_rejected:
            _rejected_switch = True
            _rule_now = "product_switch_rejected"
    except Exception as error:
        _log_failure('model_product_guard', error)
    # "ايه رايك" after a list is a request for a recommendation: pick from the products she was actually shown,
    # inside any budget the conversation has stated, and never claim "من اللي شوفتيه" about something that was not
    # in that list. When nothing in the list fits, say so and offer the nearest with its price.
    try:
        _ASK_OPINION = re.compile(r"ايه رايك|إيه رأيك|ايه رأيك|رأيك ايه|رايك ايه|تنصحني|تنصحينى|تنصحيني|ايه الاحسن|"
                                  r"إيه الأحسن|ايه الافضل|which do you recommend|what do you recommend|"
                                  r"what would you recommend|any recommendation|recommend one")
        if _ASK_OPINION.search(normalize(body.message)) and not getattr(cart, "items", None):
            ar = _reply_language(body.message) == "ar"
            _history_rows = list(getattr(locals().get("prepared"), "messages", ()) or ())
            _previous_reply = ""
            for _row in reversed(_history_rows):
                if str(getattr(_row, "sender_type", "")).upper() in {"AI", "ASSISTANT", "BOT"}:
                    _previous_reply = str(getattr(_row, "content", "") or "")
                    break

            def _in_previous_list(product):
                token = str(_field(product, "name", "") or "").split()[0]
                return bool(token) and token in _previous_reply

            _pool = [product for product in _catalogue_now if _in_previous_list(product)]
            if not _pool:
                _full_pool, _ = await _read_catalogue(bounded, scope, token)
                _pool = [product for product in _full_pool if _in_previous_list(product)]
            # Any budget stated in the conversation, in digits or in words.
            _budget_now = None
            _BUDGET_WORDS_OP = {"مية": 100, "ميه": 100, "ميتين": 200, "مئتين": 200, "تلتمية": 300, "تلتميه": 300,
                                "ربعمية": 400, "ربعميه": 400, "خمسمية": 500, "خمسميه": 500, "خمسماية": 500}
            for _row in reversed(_history_rows[-8:] + [type("R", (), {"content": body.message, "sender_type": "CUSTOMER"})()]):
                _row_text = normalize(str(getattr(_row, "content", "") or ""))
                _found = re.search(r"(?:معايا|ميزانيتي|ميزانيه|budget|عندي)\D{0,12}(\d{3,6})", _row_text)
                if _found:
                    _budget_now = int(_found.group(1))
                    break
                if re.search(r"ميزاني|budget|معايا|عندي", _row_text):
                    for _word, _amount in _BUDGET_WORDS_OP.items():
                        if _word in _row_text:
                            _budget_now = _amount
                            break
                if _budget_now is not None:
                    break
            _priced_pool = [product for product in _pool
                            if _field(product, "basePrice", None) is not None]
            _fits = [product for product in _priced_pool
                     if _budget_now is None or float(_field(product, "basePrice", 0) or 0) <= _budget_now]
            if _fits:
                _pick = _fits[0]
                _pick_price = float(_field(_pick, "basePrice", 0) or 0)
                _pick_name = str(_field(_pick, "name", "") or "")
                _reply_now = (f"أنا أرشح {_pick_name} بـ{_pick_price:.0f} جنيه، من اللي شوفتيه دلوقتي. تحب نكمل عليه؟"
                              if ar else
                              f"I'd go for {_pick_name} at {_pick_price:.0f} EGP, from what you were shown. "
                              f"Shall we go with it?")
            elif _priced_pool:
                _nearest = min(_priced_pool, key=lambda product: abs(float(_field(product, "basePrice", 0) or 0)
                                                                    - (_budget_now or 0)))
                _nearest_price = float(_field(_nearest, "basePrice", 0) or 0)
                _nearest_name = str(_field(_nearest, "name", "") or "")
                _reply_now = (f"مفيش حاجة في اللي شوفتيه في حدود {_budget_now} جنيه. أقرب حاجة {_nearest_name} "
                              f"بـ{_nearest_price:.0f} جنيه، تحب أشوفلك؟" if ar and _budget_now else
                              f"Nothing in what you were shown fits that budget. The nearest is {_nearest_name} at "
                              f"{_nearest_price:.0f} EGP - shall I show you?")
                _pick = _nearest
            else:
                _pick = None
                _reply_now = None
            if _pick is not None and _reply_now:
                turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                    update={"reply": _reply_now, "requiresReview": False,
                            "selection": SelectionRef(productId=str(_field(_pick, "id", "")), variantId=None)})))
                _rule_now = "recommendation"
    except Exception as error:
        _log_failure('recommendation', error)
    # The product in view is only a candidate for an order when she named it herself. In HO-20 she said "هطلب"
    # after a delivery conversation about no product at all, and the order opened on a candle she had never
    # mentioned; the catalogue's first item did the same in HO-06.
    _named_by_her = []
    for _row in list(getattr(locals().get("prepared"), "messages", ()) or ()):
        if str(getattr(_row, "sender_type", "")).upper() != "CUSTOMER":
            continue
        _hit = _named_product_in(str(getattr(_row, "content", "") or ""), _catalogue_now)
        if _hit is not None:
            _named_by_her.append(str(_field(_hit, "id", "")))
    if _customer_named is not None:
        _named_by_her.append(str(_field(_customer_named, "id", "")))
    # A recommendation is the assistant's own offer of ONE product: "great, i will take one" accepts it, and asking
    # her to name it again loses the very thing she was just shown.
    # The "exactly one" is the whole rule, not a detail to relax: a reply that listed several products is not an
    # offer of one, so none of them may be taken from that list. That is why HO-20 t5 ("طيب خلاص هطلب" after a
    # delivery conversation) asks which product while HO-06 t5 ("خلاص ماشي هاخد واحدة") opens the bag she was
    # quoted. Accepting any item of a list is the bug this guard was added to stop.
    _last_ai_reply = ""
    for _row in reversed(list(getattr(locals().get("prepared"), "messages", ()) or ())):
        if str(getattr(_row, "sender_type", "")).upper() in {"AI", "ASSISTANT", "BOT"}:
            _last_ai_reply = str(getattr(_row, "content", "") or "")
            break
    if _last_ai_reply:
        _offered = [str(_field(product, "id", "")) for product in _catalogue_now
                    if str(_field(product, "name", "") or "").split()[:1]
                    and str(_field(product, "name", "") or "").split()[0] in _last_ai_reply]
        if len(set(_offered)) == 1:
            _named_by_her.append(_offered[0])
    # A service the shop does not record is handed over, not answered with the nearest product: gift wrapping was
    # met with a candle list, and "so there's no wrapping?" with the not-found line.
    try:
        _wrap_said = str(getattr(turn.response, "reply", "") or "")
        if (re.search(r"تغلفوا|تغلفون|تغليف|بتغلف|غلفوا|gift\s*wrap|wrapping|betghalfo|betghalf|taghleef|"
                      r"el\s*hadaya|hadaya", normalize(body.message))
                and not re.search(r"تغليف|بتغلف|لف|wrap", _wrap_said)):
            ar = _reply_language(body.message) == "ar"
            _wrap = ("التغليف مش مسجل عندي، فمش هأكدلك إنه متاح ولا بكام. صاحب المحل يقدر يقولك، تحب أسأله؟" if ar
                     else "Gift wrapping isn't recorded here, so I can't confirm whether it's offered or what it "
                          "costs. The owner can tell you - shall I ask?")
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _wrap, "requiresReview": True, "orderCandidate": None})))
            _rule_now = "unrecorded_service"
    except Exception as error:
        _log_failure('unrecorded_service', error)
    # A vague opener asks one narrowing question instead of listing the catalogue or claiming nothing matches.
    try:
        _vague_text = normalize(body.message)
        if (re.search(r"(?:عايزه?|عاوز|محتاجه?|بدور\s*على|looking\s*for|i\s*want|i\s*need|"
                      r"3ayz[ae]?|3awez|7aga)", _vague_text)
                and re.search(r"حاجه\s*(?:تكون\s*)?(?:حلوه|حلوة|جميله|جميلة|لطيفه|لطيفة)|"
                              r"something\s*(?:nice|pretty|sweet)|haga\s*(?:tekon|tkon)?\s*(?:7elwa|helwa)|"
                              r"7aga\s*(?:tekon|tkon)?\s*(?:7elwa|helwa)", _vague_text)
                and not re.search(r"شنطه|شنطة|شمعه|شمعة|مفرش|اسوره|إسورة|سلسله|سلسلة|معلقه|معلقة|برطمان|كوب|"
                                  r"بكام|سعر|اسأل|أسأل|بحب|عشان|للبيت|للمطبخ|البسها|ألبسها|مش\s*محتاجه|مش\s*عايزه",
                                  _vague_text)
                and len(_vague_text.split()) <= 5
                and _customer_named is None and not getattr(cart, "items", None)):
            ar = _reply_language(body.message) == "ar"
            _narrow = ("أكيد. هي ليكي ولا هدية؟ وفي حدود كام؟" if ar
                       else "Sure - is it for you or a gift, and around what budget?")
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _narrow, "requiresReview": False, "orderCandidate": None, "selection": None})))
            _rule_now = "vague_opener"
    except Exception as error:
        _log_failure('vague_opener', error)
    # "حاجة تانية" asks to change the subject: ask what she wants, do not search for the words themselves.
    try:
        # Only a positive switch. "مفيش حاجة تانية؟" is the third unproductive turn in a row, and answering it as
        # a fresh request reset the streak so the handover after three never came.
        _switch_text = normalize(body.message)
        if (re.search(r"حاجه\s*تانيه|حاجة\s*تانية|موضوع\s*تاني|حاجه\s*تانى|something\s*else|another\s*(?:thing|item)",
                      _switch_text)
                and not re.search(r"مفيش|مش\s|لا\s|خلاص|مش\s*عايز", _switch_text)):
            ar = _reply_language(body.message) == "ar"
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": ("تحب إيه؟ قوليلي وأنا أجهزهولك." if ar else "Sure - what would you like?"),
                        "requiresReview": False, "orderCandidate": None, "selection": None})))
            _rule_now = "subject_switch"
    except Exception as error:
        _log_failure('subject_switch', error)
    # A return question is the policy, not a grievance: "لو المقاس مش عاجبني ارجعه؟" was answered with the
    # not-recorded line AND an apology for something breaking. A question gets the recorded policy, or the honest
    # "not recorded, the owner will confirm", and never the complaint apology.
    try:
        _return_text = normalize(body.message)
        if (re.search(r"ارجعه|أرجعه|ارجاع|إرجاع|استرجاع|استبدال|مرتجع|ترجيع|return|refund", _return_text)
                and re.search(r"لو\b|ينفع|ممكن|ازاي|إزاي|ايه|إيه|هل|can i|how|what if", _return_text)
                and not re.search(r"فلوسي|فلوس|استرد|مش هدقع|مش هيدفع", _return_text)):
            ar = _reply_language(body.message) == "ar"
            # Read the record here. This used to read a cached attribute that does not exist on this object, so
            # it was always None and the branch always said the policy was not recorded - on a store that records
            # one, and even when the read had failed outright.
            _recorded_return, _return_unread = await _read_return_policy_state(bounded, scope, token)
            # The answer itself is whatever the store records, quoted as it is stored; what this branch takes out
            # is the complaint apology, because a question about the policy is not a grievance.
            _said_return = str(getattr(turn.response, "reply", "") or "")
            # Drop the complaint sentences whole: the apology and the "the owner will sort it out" line belong to
            # a grievance, and leaving half of one behind reads worse than either answer alone.
            _kept_sentences = [sentence for sentence in re.split(r"(?<=[.\n])", _said_return)
                               if sentence.strip() and not re.search(
                                   r"آسف على اللي حصل|متأسفين إن ده حصل|يحل الموضوع|sort this out|sorry that happened",
                                   sentence)]
            _return_reply = " ".join(sentence.strip() for sentence in _kept_sentences).strip()
            if _recorded_return and _recorded_return not in _return_reply:
                # The record answers it, quoted as stored.
                _return_reply = _recorded_return
            elif not _return_reply or not re.search(r"استرجاع|ارجاع|إرجاع|return", _return_reply):
                if _return_unread:
                    # Nothing was read, so nothing may be said about what her record holds.
                    from .data.business_info import unread_business_answer
                    _return_reply = unread_business_answer("ar" if ar else "en")
                else:
                    _return_reply = ("سياسة الاسترجاع مش مسجلة عندي، وصاحب المحل هو اللي يقدر يوضحلك الشروط. "
                                     "تحب أسألهولك؟" if ar else
                                     "The return policy isn't recorded here - the shop owner can tell you the "
                                     "conditions. Shall I ask them?")
            # The review flag follows the message: a plain question about the policy raises none, and a customer
            # saying the item does not please her is a grievance the owner should see. This branch only takes the
            # apology out of the sentence; the policy itself is quoted as stored.
            _unhappy = bool(re.search(r"مش\s*عاجبني|مش\s*عاجباني|مش\s*حلو|وحش|سيء|not\s*happy|disappointed",
                                      _return_text))
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _return_reply, "orderCandidate": None,
                        "requiresReview": True if _unhappy else getattr(turn.response, "requiresReview", False)})))
            _rule_now = "return_policy_question"
    except Exception as error:
        _log_failure('return_policy_question', error)
    # "مش عارفة اسمها بالظبط" is an answer about what she does not know, not a failed product search.
    try:
        if re.search(r"مش\s*عارفه?\s*(?:اسمه|اسمها|الاسم)|مش\s*عرفه?\s*(?:اسمه|اسمها|الاسم)|"
                     r"مش\s*متأكده?\s*من\s*الاسم|مش\s*متاكده?\s*من\s*الاسم|مش\s*فاكره?\s*اسمه",
                     normalize(body.message)):
            ar = _reply_language(body.message) == "ar"
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": ("مفيش مشكلة. استخدامها إيه أو بتتحط فين؟ وأنا أدورلك على اللي يشبهها." if ar
                                  else "No problem - what is it for, or where would it go? I'll look for "
                                       "something like it."),
                        "requiresReview": False, "orderCandidate": None})))
            _rule_now = "unknown_name_accepted"
    except Exception as error:
        _log_failure('unknown_name_accepted', error)
    # "اها هي دي" confirms the product she has just been shown: confirm it back with its price and availability.
    try:
        _confirm_text = normalize(body.message)
        _confirm_product = _customer_named if _customer_named is not None else carried_product
        if (re.search(r"(?:اها|ايوه|أيوه|اه|آه|ايوه|طيب)\s*(?:هي|هو)\s*(?:دي|ده)|^(?:هي دي|هو ده)$|"
                      r"^هي هي$|بالظبط هي|هي نفسها|that.s the one|^(?:ahya\s*heya|ahowa\s*da|heya\s*heya|"
                      r"howa\s*da|da\s*howa)$", _confirm_text)
                and _confirm_product is not None and not getattr(cart, "items", None)):
            ar = _reply_language(body.message) == "ar"
            _c_name = str(_field(_confirm_product, "name", "") or "")
            _c_price = _field(_confirm_product, "basePrice", None)
            if _c_price is None:
                _c_price = next((_field(v, "effectivePrice", None)
                                 for v in (_field(_confirm_product, "variants", ()) or ())
                                 if _field(v, "effectivePrice", None) is not None), None)
            _c_in_stock = any((_field(v, "stockQuantity", 0) or 0) > 0 for v in (_field(_confirm_product, "variants", ()) or ())
                              if _field(v, "trackInventory", False) is True) or not list(_field(_confirm_product, "variants", ()) or ())
            _c_line = (f"أيوه، {_c_name}" + (f" بـ{float(_c_price):.0f} جنيه" if _c_price is not None else "")
                       + (" ومتاح." if _c_in_stock else " بس مش متاح دلوقتي.")
                       + " تحب كام قطعة؟") if ar else (
                       f"Yes - {_c_name}" + (f" at {float(_c_price):.0f} EGP" if _c_price is not None else "")
                       + (" and it's in stock." if _c_in_stock else " but it's out of stock right now.")
                       + " How many would you like?")
            # The variant the confirmation is about: the one whose price was just quoted. Without it every later
            # turn had a product with no variant, and the follow-up price question had nothing to answer for.
            _c_variants = list(_field(_confirm_product, "variants", ()) or ())
            _c_variant = None
            if len(_c_variants) == 1:
                _c_variant = _c_variants[0]
            elif _c_price is not None:
                _c_matched = [v for v in _c_variants if _field(v, "effectivePrice", None) == _c_price]
                _c_variant = _c_matched[0] if len(_c_matched) == 1 else None
            if _c_variant is not None:
                cart.hold(_field(_confirm_product, "id", ""), _field(_c_variant, "id", None), None,
                          _c_name)
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _c_line, "requiresReview": False, "orderCandidate": None,
                        "selection": SelectionRef(productId=str(_field(_confirm_product, "id", "")),
                                                 variantId=(str(_field(_c_variant, "id", ""))
                                                            if _c_variant is not None else None))})))
            _rule_now = "product_confirmed"
    except Exception as error:
        _log_failure('product_confirmed', error)
    # "ازاي يعني" after pickup or delivery is asking how that works: give the steps, and hand over the address
    # the store does not record.
    try:
        if (re.fullmatch(r"(?:ازاي|إزاي|ازاى|كيف)\s*(?:يعني|بقى|كده)?\s*[؟?]?", normalize(body.message).strip())
                and re.search(r"استلم|الفرع|تستلم|pickup|pick up", normalize(body.message) + " " +
                              " ".join(str(getattr(row, "content", "") or "")
                                       for row in list(getattr(locals().get("prepared"), "messages", ()) or [])[-4:]))):
            ar = _reply_language(body.message) == "ar"
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": ("الاستلام من الفرع: تتفقي مع صاحب المحل على ميعاد، وتستلمي الطلب بنفسك أو "
                                  "تبعتيله حد باسمك. عنوان الفرع مش مسجل عندي، وهو يقولك عليه." if ar else
                                  "Branch pickup: agree a time with the shop owner, then collect it yourself or "
                                  "send someone in your name. The branch address isn't recorded here - the owner "
                                  "can give it to you."),
                        "requiresReview": True, "orderCandidate": None})))
            _rule_now = "pickup_steps"
    except Exception as error:
        _log_failure('pickup_steps', error)
    # "what scents do you have?" names the recorded ones; the generic "a wonderful variety" says nothing.
    try:
        _scents_text = normalize(body.message)
        if re.search(r"(?:what|which|el|the)\s*(?:scents?|smells?|rawaye7|rawa2e7)|"
                     r"(?:ال)?(?:روايح|رايحه|رائحة|ريحة)\s*(?:ايه|إيه|كام)|rawaye7\s*eh|rawa2e7\s*eh", _scents_text):
            _scent_values = []
            for _product in list(_catalogue_now):
                # Only a value a sellable variant actually carries: a stray option string with no live variant
                # behind it ("m") is not a scent the shop has.
                for _variant in (_field(_product, "variants", ()) or ()):
                    if (_field(_variant, "isActive", True) is False
                            or _field(_variant, "effectivePrice", None) is None):
                        continue
                    _value = str((_field(_variant, "optionValues", {}) or {}).get("الرايحة", "") or "")
                    if _value and _value not in _scent_values:
                        _scent_values.append(_value)
            if _scent_values:
                ar = _reply_language(body.message) == "ar"
                turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                    update={"reply": (("الروايح المسجلة عندنا: " + "، ".join(_scent_values) + ".") if ar
                                      else ("The scents we have recorded: " + ", ".join(_scent_values) + ".")),
                            "requiresReview": False, "orderCandidate": None})))
                _rule_now = "scents_named"
    except Exception as error:
        _log_failure('scents_named', error)
    # A value of the option the bot just asked about is an answer, even written in Latin letters: "vanilla" to
    # "which scent?" picks the vanilla line, it is not a new product search.
    try:
        _option_product = carried_product if carried_product is not None else _customer_named
        _spoken_options = _with_option_aliases(body.message)
        if (_option_product is not None and not getattr(cart, "items", None)
                and not (getattr(turn.execution.response.orderCandidate, "items", None) or ())):
            _picked_variant = None
            _picked_value = None
            # A size answer is the size path's turn, not this one: it confirms the size and its price, and it
            # already keeps the product in view.
            _declares_size = any(str(key) in {"المقاس", "مقاس", "size", "Size"}
                                 for key in (_field(_option_product, "options", {}) or {}))
            _is_size_answer = _declares_size or bool(
                re.search(r"\d+\s*[x×]\s*\d+|مقاس|ma2as|maqas|size", _spoken_options))
            for _variant in ([] if _is_size_answer else (_field(_option_product, "variants", ()) or ())):
                if _field(_variant, "isActive", True) is False or _field(_variant, "effectivePrice", None) is None:
                    continue
                # An out-of-stock line still ANSWERS the question she was asked: telling her "we don't have that
                # one now" is right, and sending her back to a product list is not. The branch says so below.
                # A size is the size path's answer even when it arrives as a word ("the larger one").
                if any(str(key) == "المقاس" for key in (_field(_variant, "optionValues", {}) or {})):
                    continue
                _values = [str(value) for value in (_field(_variant, "optionValues", {}) or {}).values()]
                if _values and all(normalize(value) and normalize(value) in _spoken_options for value in _values):
                    _picked_variant, _picked_value = _variant, _values
                    break
            _said_anything_else = len([word for word in _spoken_options.split()
                                       if word and not any(normalize(value) in word
                                                           for value in (_picked_value or []))]) > 3
            # A word several products carry is not a choice between them: "شمعة الفانيليا" is three candles, and
            # pricing whichever one the resolution landed on is a guess about her order. This is the branch that
            # composed that sentence on the live path, so the guard goes here and not in the planner.
            from .pipeline.evidence_planner import _carried_by as _carried_by_words
            _carriers = _carried_by_words(normalize(body.message or ""),
                                          list(getattr(turn.execution.retrieval, "candidates", ()) or ()))
            if _picked_variant is not None and len(_carriers) > 1:
                _carrier_names = "، ".join(str(_field(product, "name", "")) for product in _carriers[:4])
                turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                    update={"reply": (f"تقصد أنهي واحد: {_carrier_names}؟" if _reply_language(body.message) == "ar"
                                      else f"Which one do you mean - {_carrier_names}?"),
                            "selection": None, "orderCandidate": None})))
                _picked_variant = None
            if _picked_variant is not None and not _said_anything_else:
                ar = _reply_language(body.message) == "ar"
                _o_name = str(_field(_option_product, "name", "") or "")
                _o_price = _field(_picked_variant, "effectivePrice", None)
                _o_short = (_field(_picked_variant, "trackInventory", False) is True
                            and (_field(_picked_variant, "stockQuantity", 0) or 0) <= 0)
                # Echo her own word for the value ("الأزرق", not "أزرق"): the reply repeats what she said.
                # Her own word only when it carries the catalogue value ("الأزرق" carries "أزرق"); otherwise the
                # catalogue's own spelling, so a dialect spelling ("اسود") never replaces the recorded "أسود".
                # Her words as she typed them, not normalised: the reply repeats her spelling.
                _spoken_words = str(body.message or "").split()
                _normal_words = normalize(body.message).split()

                def _her_word(value):
                    """Her own spelling of the value when she used it ("الأزرق" for "أزرق"), else the catalogue's."""
                    wanted = normalize(value)
                    if not wanted:
                        return str(value)
                    for word in _spoken_words:
                        if wanted in normalize(word):
                            return word
                    for word in _normal_words:
                        if wanted in word:
                            return word
                    return str(value)

                _o_label = "، ".join(_her_word(value) for value in _picked_value)
                # An option with no stock is answered with the offer to show something else and nothing more: the
                # price and the count question were welded on after the sentence that says it cannot be sent, so
                # she was told it is unavailable, quoted for it, and asked how many she wants.
                _o_price_text = (f" بـ{float(_o_price):.0f} جنيه" if _o_price is not None else "") if not _o_short else ""
                _o_en_price_text = (f" at {float(_o_price):.0f} EGP" if _o_price is not None else "") if not _o_short else ""
                _o_tail = "" if _o_short else ". محتاج كام قطعة؟"
                _o_en_tail = "" if _o_short else ". How many would you like?"
                turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                    update={"reply": ((f"{_o_name} ({_o_label}) مش متاح دلوقتي، تحب أشوفلك حاجة تانية؟" if _o_short
                                       else f"تمام، {_o_name} ({_o_label})")
                                      + _o_price_text + _o_tail) if ar else
                                      (f"{_o_name} ({_o_label}) is out of stock right now - shall I show you "
                                       f"something else?" if _o_short else
                                       f"Got it - {_o_name} ({_o_label})" + _o_en_price_text + _o_en_tail),
                            "requiresReview": False, "orderCandidate": None,
                            "selection": SelectionRef(productId=str(_field(_option_product, "id", "")),
                                                     variantId=str(_field(_picked_variant, "id", "")))})))
                _rule_now = "option_value_answer"
    except Exception as error:
        _log_failure('option_value_answer', error)
    # A bill or total question is answered on the product in view, even when the draft could not be rebuilt: a
    # partial history page left the cart empty and the reply told her her order was empty while the line was on
    # her screen. The line's own price, times the count she gave, is the total.
    try:
        _bill_text = normalize(body.message)
        # A bill request is a total request. "ابعتلي رقم الحساب" asks WHERE to send the money, and answering it
        # with a total is the mirror of the money bug: the customer gets a number when she asked for a method.
        _bill_payment = re.search(r"رقم\s*الحساب|حساب\s*البنك|حساب\s*بنكي|انستاباي|instapay|فودافون|vodafone|"
                                  r"تحويل|ادفع|أدفع|ه?دفع|فين\s*ادفع|ازاي\s*ادفع|\bpay\b|payment", _bill_text)
        # One definition of a total request, shared with the cart (imported at module level): "كام بقى"
        # normalises to "كام بقي" and only one of the two regexes that used to exist matched it, so this branch
        # never ran for the commonest phrasing.
        _bill_ask = _TOTAL_ASK.search(_bill_text)
        # The draft's own total branch owns any turn with lines in it: it itemises every line and sums them. This
        # branch exists for the case that branch cannot see - a total asked when the cart could not be rebuilt -
        # and firing it over a live draft is what replaced a correct two-line total with one product's price.
        _counted_lines = [entry for entry in list((getattr(cart, "items", {}) or {}).values())
                          if (entry.get("quantity") if isinstance(entry, dict)
                              else getattr(entry, "quantity", None))]
        _counted_lines += [entry for entry in list(getattr(cart, "pending_lines", ()) or [])
                           if entry.get("quantity")]
        _bill_has_lines = bool(_counted_lines)
        # The line in the cart is itself the product: a bill must not need the turn to name one, or a turn that
        # only says "كام بقى" answers as if nothing were on the table.
        _pending_product = None
        for _entry in list(getattr(cart, "pending_lines", ()) or []):
            _candidate = (getattr(cart, "products", {}) or {}).get(_entry.get("productId"))
            if _candidate is None and _entry.get("productId"):
                # A line rebuilt from history keeps its id and its name but not the catalogue row: the product an
                # earlier turn read is not in this request's cache. Read it, so a total asked over the line she is
                # on prices that line instead of answering as if her order were empty.
                try:
                    from uuid import UUID as _UUID
                    _page = await bounded.get_product_details(_UUID(str(_entry.get("productId"))), scope=scope,
                                                              context_token=token)
                    _candidate = getattr(getattr(_page, "envelope", None), "data", None)
                    if _candidate is not None:
                        (cart.products if getattr(cart, "products", None) is not None else {})[
                            _entry.get("productId")] = _candidate
                except Exception as error:
                    _log_failure('bill_line_product', error)
                    _candidate = None
            if _candidate is not None:
                _pending_product = _candidate
                break
        # A bill prices a LINE, never a product the selection merely carries. After she removes an item the
        # Backend still reports it as lastSelection - it only ever repeats the previous reply - so pricing the
        # carried product put a cancelled bag back on the bill at 350. The line has to be in the cart.
        _cart_line_ids = {str(_entry.get("productId")) for _entry in
                          list(getattr(cart, "pending_lines", ()) or [])}
        _cart_line_ids |= {str(_entry.get("productId") if isinstance(_entry, dict)
                               else getattr(_entry, "productId", ""))
                           for _entry in list((getattr(cart, "items", {}) or {}).values())}
        _bill_product = None
        for _candidate in (_pending_product, _customer_named, carried_product):
            if _candidate is not None and str(_field(_candidate, "id", "")) in _cart_line_ids:
                _bill_product = _candidate
                break
        if _bill_product is None:
            # No line in the cart. That is two different states, and only one of them may be priced from the
            # product the selection carries: a cart that could not be rebuilt (the history page is partial, the
            # line is on her screen) against a cart she emptied herself. Her own last order instruction decides
            # it - after "شيلها" the product the Backend still reports as lastSelection is the item she took out,
            # and pricing it puts a cancelled line back on the bill.
            _last_draft_action = None
            for _row in reversed(list(getattr(locals().get("prepared"), "messages", ()) or [])):
                if str(getattr(_row, "sender_type", "")).upper() != "CUSTOMER":
                    continue
                _row_action = draft_action(str(getattr(_row, "content", "") or ""))
                if _row_action is not None:
                    _last_draft_action = _row_action
                    break
            if _last_draft_action not in {'remove', 'clear'}:
                for _candidate in (_customer_named, carried_product):
                    if _candidate is not None:
                        _bill_product = _candidate
                        break
        if _bill_ask and not _bill_payment and not _bill_has_lines and _bill_product is not None:
            _bill_product_id = str(_field(_bill_product, "id", ""))
            # The line's own state decides what the bill can say: the variant on the line, the quantity on the
            # line, and whether anything is still waiting outside it.
            _line = None
            for _entry in list(getattr(cart, "pending_lines", ()) or []):
                if str(_entry.get("productId")) == _bill_product_id:
                    _line = _entry
                    break
            _line_variant_id = _line.get("variantId") if _line else None
            _line_quantity = _line.get("quantity") if _line else None
            if _line_variant_id is None:
                # The line may not have been rebuilt on this request, but the Backend still reports the selection
                # the bot itself put in front of her as lastSelection. That is the line she chose: "كام بقى"
                # after picking the beige bracelet must price the beige bracelet, not deny the order.
                _carried_variant_id = getattr(carried_variant, "id", None)
                if _carried_variant_id is not None and str(getattr(carried_product, "id", "")) == _bill_product_id:
                    _line_variant_id = _carried_variant_id
            _bill_count = explicit_quantity(body.message)
            if _bill_count is None:
                _bill_count = carried_quantity[0] if carried_quantity else None
            if _bill_count is None:
                _bill_count = _line_quantity
            if _bill_count is None:
                # The count she gave on an earlier turn is the count of the line: "٢" then "اكتبلي الحساب".
                for _row in reversed(list(getattr(locals().get("prepared"), "messages", ()) or [])):
                    if str(getattr(_row, "sender_type", "")).upper() != "CUSTOMER":
                        continue
                    _prior = explicit_quantity(str(getattr(_row, "content", "") or ""))
                    if _prior is None and _only_a_count(str(getattr(_row, "content", "") or "")):
                        _prior = _bare_quantity(str(getattr(_row, "content", "") or ""))
                    if _prior is not None:
                        _bill_count = _prior
                        break
            _line_variant = next((v for v in (getattr(_bill_product, "variants", ()) or ())
                                  if str(getattr(v, "id", "")) == str(_line_variant_id)), None)
            _prices = sorted({float(getattr(v, "effectivePrice")) for v in (getattr(_bill_product, "variants", ()) or ())
                              if getattr(v, "effectivePrice", None) is not None})
            _low, _high = (_prices[0], _prices[-1]) if _prices else (None, None)
            _chosen_price = float(getattr(_line_variant, "effectivePrice")) if _line_variant is not None else None
            _price = _chosen_price if _chosen_price is not None else _low
            # What is still waiting outside this line: another half-built line, or a product she named while this
            # one was being built. A partial sum is said as a partial sum and the waiting product is named.
            _waiting = [str(item.get("name") or "") for item in (getattr(cart, "pending_lines", ()) or [])
                        if str(item.get("productId")) != _bill_product_id and item.get("name")]
            if not _waiting:
                _waiting_name = getattr(cart, "deferred", None)
                if not _waiting_name:
                    _deferred_line = getattr(cart, "deferred_line", None)
                    _waiting_name = (_deferred_line[1] if isinstance(_deferred_line, tuple) and len(_deferred_line) > 1
                                     else None)
                if _waiting_name:
                    _waiting = [str(_waiting_name)]
            if _price is not None:
                ar = _reply_language(body.message) == "ar"
                _bill_name = str(_field(_bill_product, "name", "") or "")
                _bill_qty = _bill_count or 1
                _bill_total = float(_price) * _bill_qty
                # The product's recorded price range, quoted as recorded, so a bill asked before the size is
                # settled cannot read as one size's price pretending to be the product's.
                # A line with its size chosen quotes its own price: a 160x200 sheet is 1050 and saying "from 850"
                # under it tells her the thing she picked might be cheaper than it is. The range belongs to a
                # product with no size chosen, and nowhere else.
                # A line that carries a variant quotes that variant's own price. The range belongs to a product
                # with no size chosen and nowhere else: under a 160x200 line, "من 850 لـ1050" tells her the sheet
                # she picked might be the cheaper one.
                _range = (f"{_chosen_price:.0f}" if _chosen_price is not None else
                          f"من {_low:.0f} لـ{_high:.0f}" if (_low is not None and _high is not None and _low != _high)
                          else (f"{_low:.0f}" if _low is not None else ""))
                _variant_label = ""
                if _line_variant is not None:
                    _variant_label = " " + " ".join(str(value) for value in
                                                    (getattr(_line_variant, "optionValues", {}) or {}).values())
                if _waiting:
                    _bill_reply = ((f"{_bill_name}{_variant_label}: {_range} جنيه. "
                                    f"لسه فاضل نضيف {_waiting[0]}، تحب نكمل عليه؟") if ar else
                                   (f"{_bill_name}: {_range} EGP. {_waiting[0]} is still to be added - shall we "
                                    f"do that next?"))
                elif _line_variant is None:
                    # The option is the product's own: a keychain whose variants are colours was asked "which
                    # size", an attribute her record does not have for it.
                    _option_label = ""
                    for _variant in (getattr(_bill_product, "variants", ()) or ()):
                        _keys = [str(key) for key in (getattr(_variant, "optionValues", {}) or {})]
                        if _keys:
                            _option_label = _keys[0]
                            break
                    _bill_reply = ((f"{_bill_name}: {_range} جنيه. تحب أنهي {_option_label or 'مقاس'} يناسبك؟") if ar
                                   else (f"{_bill_name}: {_range} EGP. Which {_option_label or 'option'} would you "
                                         f"like?"))
                elif _bill_count is None:
                    # No "إجمالي" here: the count is still open, so this is the line's own price and nothing else.
                    # The word for the final figure belongs to the figure the backend's confirmation block shows.
                    _bill_reply = ((f"{_bill_name}{_variant_label} بـ{_bill_total:.0f} جنيه. تحب كام قطعة؟") if ar else
                                   (f"{_bill_name}{_variant_label} is {_bill_total:.0f} EGP. How many would you "
                                    f"like?"))
                else:
                    _bill_reply = ((f"{_bill_qty} × {_bill_name}{_variant_label} = {_bill_total:.0f} جنيه — "
                                    f"الإجمالي {_bill_total:.0f} جنيه.") if ar else
                                   (f"{_bill_qty} × {_bill_name} = {_bill_total:.0f} EGP - total "
                                    f"{_bill_total:.0f} EGP."))
                turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                    update={"reply": _bill_reply, "requiresReview": False})))
                _rule_now = "bill_from_line"
    except Exception as error:
        _log_failure('bill_from_line', error)
    # A place outside the delivery area gets the refusal sentence, whatever route the turn took: it was reaching
    # the delivery-fee answer and the not-found line instead, and neither of those is an answer about her city.
    try:
        from .pipeline.evidence_planner import _PLACE_OUTSIDE, _PLACES_OUTSIDE, _PLACES_INSIDE
        _place_text = normalize(body.message)
        _outside = _PLACE_OUTSIDE.search(_place_text)
        # A store with no delivery at all answers "delivery is not available", not an area sentence: the area
        # refusal belongs to a store that does deliver, somewhere.
        _delivery_on = getattr(settings, "deliveryEnabled", None) is not False
        _already_refused = bool(re.search(r"مفيش توصيل|مش بنوصل|التوصيل غير متاح|غير متاح دلوقتي|no delivery|"
                                          r"do not deliver|isn.t available", getattr(turn.response, "reply", "") or ""))
        if (_outside is not None and not _PLACES_INSIDE.search(_place_text) and _delivery_on
                and not _already_refused):
            # `_PLACE_OUTSIDE` is the pattern; `_PLACES_OUTSIDE` is the map of pattern to display name. Calling
            # .get on the pattern raised AttributeError on every turn that named a place outside the area, and the
            # stage's own handler swallowed it, so this refusal never ran.
            _said_place = _PLACES_OUTSIDE.get(_outside.group(0), _outside.group(0))
            ar = _reply_language(body.message) == "ar"
            _refusal = (f"مفيش توصيل {with_lam(_said_place)}. التوصيل عندنا داخل القاهرة والجيزة بس. تحب تستلم من الفرع؟"
                        if ar else
                        f"We do not deliver to {_said_place} - delivery is inside Cairo and Giza only. Would you "
                        f"like to collect from the branch instead?")
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _refusal, "requiresReview": False, "orderCandidate": None})))
            _rule_now = "place_outside"
    except Exception as error:
        _log_failure('place_outside', error)
    # "ابعت" on its own, with a product in view, is "send me that one": keep the product, say its price and move
    # the order on. It fell to the not-understood line while the product was still on her screen.
    try:
        if (re.fullmatch(r"(?:طب\s*)?(?:ابعت|ابعتلي|ابعتها|ابعته|بعتها|send\s*(?:it)?|send\s*me\s*it)[\s.!?]*",
                         normalize(body.message))
                and (_customer_named is not None or carried_product is not None)
                and not getattr(cart, "items", None)):
            _send_product = _customer_named if _customer_named is not None else carried_product
            _send_price = _field(_send_product, "basePrice", None)
            if _variant_now is not None and _field(_variant_now, "effectivePrice", None) is not None:
                _send_price = _field(_variant_now, "effectivePrice", None)
            ar = _reply_language(body.message) == "ar"
            _send_name = str(_field(_send_product, "name", "") or "")
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": ((f"تمام، {_send_name}"
                                   + (f" بـ{float(_send_price):.0f} جنيه" if _send_price is not None else "")
                                   + ". ابعتلي اسمك ورقم موبايلك، وتحب توصيل للقاهرة أو الجيزة ولا تستلم من الفرع؟")
                                  if ar else
                                  (f"Sure - {_send_name}"
                                   + (f" at {float(_send_price):.0f} EGP" if _send_price is not None else "")
                                   + ". Send me your name and mobile number, and whether you'd like delivery "
                                     "inside Cairo or Giza or collection from the branch.")),
                        "requiresReview": False, "orderCandidate": None,
                        "selection": SelectionRef(productId=str(_field(_send_product, "id", "")),
                                                 variantId=(str(_field(_variant_now, "id", ""))
                                                            if _variant_now is not None else None))})))
            _rule_now = "send_that_one"
    except Exception as error:
        _log_failure('send_that_one', error)
    # "ليه مش بتوصلوا" asks why: the honest reason is the owner's own delivery area, not the not-found line and
    # not a courier policy we do not have.
    try:
        if re.search(r"ليه\s*(?:مش\s*)?(?:بتوصلوا|بتوصلون|مش\s*بتوصلوا)|لي\s*مش\s*بتوصلوا|"
                     r"why\s*(?:don.t|do\s*not)\s*(?:you\s*)?deliver", normalize(body.message)):
            ar = _reply_language(body.message) == "ar"
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": ("التوصيل عندنا داخل القاهرة والجيزة بس، وده اللي صاحب المحل حدده. "
                                  "لو تحب تستلم من الفرع أنا أساعدك." if ar else
                                  "Delivery is inside Cairo and Giza only - that is what the shop owner has set. "
                                  "If you'd like to collect from the branch, I can help with that."),
                        "requiresReview": False, "orderCandidate": None})))
            _rule_now = "delivery_area_reason"
    except Exception as error:
        _log_failure('delivery_area_reason', error)
    # An order that has not arrived is a specific complaint: acknowledge it, take the number, hand it to the owner.
    # It used to be answered with "ممكن تقولي إيه المشكلة بالظبط؟" after she had just said what the problem was.
    try:
        _late_text = normalize(body.message)
        _late_order = re.search(r"(?:ال)?(?:اوردر|أوردر|طلب|طلبيه|طلبية)\b", _late_text) and re.search(
            r"مجاش|مجاش|لسه\s*مجاش|متأخر|متاخر|اتأخر|اتاخر|مش\s*وصل|مش\s*وصلني|بقاله|بقالي|من\s*اسبوع|"
            r"not\s*arrived|hasn.t\s*arrived|late|delayed", _late_text)
        _order_number_now = re.search(r"[A-Za-z0-9]{5,}", _late_text)
        _late_recent = any(re.search(r"رقم الطلب|التأخير|order number|hasn.t arrived|late",
                                     str(getattr(_row, "content", "") or ""))
                           for _row in list(getattr(locals().get("prepared"), "messages", ()) or [])[-4:])
        if _late_order and not getattr(cart, "items", None):
            ar = _reply_language(body.message) == "ar"
            _has_number = bool(re.search(r"[0-9]", _late_text)) and _order_number_now is not None
            if _has_number:
                _late_reply = (f"آسف على التأخير. هوصل رقم الطلب {_order_number_now.group(0)} لصاحب المحل يراجعه "
                               f"ويرد عليك باللي حصل فيه." if ar else
                               f"Sorry about the wait. I'll pass order {_order_number_now.group(0)} to the owner to "
                               f"check and come back to you.")
            else:
                _late_reply = ("آسف على التأخير. ابعتلي رقم الطلب وأنا أوصله لصاحب المحل يراجعه ويرد عليك."
                               if ar else
                               "Sorry about the wait. Send me the order number and I'll pass it to the owner to "
                               "check and come back to you.")
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _late_reply, "requiresReview": True, "orderCandidate": None})))
            _rule_now = "late_order"
        elif (re.search(r"^(?:طب\s*)?(?:اعمل|أعمل|هعمل)\s*(?:ايه|إيه)|what\s*(?:should|do)\s*i\s*do", _late_text)
              and _late_recent):
            ar = _reply_language(body.message) == "ar"
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": ("صاحب المحل هو اللي يقدر يراجع الطلب ويقولك هو فين. شكوتك وصلتله، وهو هيرد عليك."
                                  if ar else
                                  "The shop owner can check the order and tell you where it is. Your complaint is "
                                  "with them and they'll come back to you."),
                        "requiresReview": True, "orderCandidate": None})))
            _rule_now = "late_order_followup"
    except Exception as error:
        _log_failure('late_order', error)
    # A price objection is not a complaint about the shop: "275 كتير اوي" was answered with an apology for
    # something breaking. The price is the recorded one and the work is handmade, so the answer holds the price,
    # offers to ask the owner, and never grants a discount or apologises for a fault.
    try:
        _objection_filler = re.compile(r"كتير|كتيره|اوي|أوي|اوى|عليا|عليّا|خالص|بجد|صراحه|الصراحه|too|much|very|"
                                       r"really|so|غالي|غاليه|غالية|غالى|رخيص|expensive|pricey|costly|overpriced|"
                                       r"مش|بس|طب|طيب|يعني|يا|ده|دي|هو|هي|ال|و", re.I)
        _objection = _PRICE_OBJECTION.search(normalize(body.message)) or re.search(
            r"\b(?:kteer|ktir|ketir|keter)\s*(?:awy|awi|3a?lia|3alaya)\b|\bghaly\b|\bghali\b|too\s+much",
            normalize(body.message), re.I)
        _objection_left = [word for word in re.split(r"\s+", normalize(body.message))
                           if word and not _objection_filler.fullmatch(word)
                           and not re.fullmatch(r"[\d.,]+", word)]
        _objection_product = _customer_named if _customer_named is not None else carried_product
        _objection_price = None
        if _objection_product is not None:
            _objection_price = _field(_objection_product, "basePrice", None)
            if _objection_price is None:
                _objection_price = next((_field(v, "effectivePrice", None)
                                         for v in (_field(_objection_product, "variants", ()) or ())
                                         if _field(v, "effectivePrice", None) is not None), None)
        if (_objection and _objection_product is not None and _objection_price is not None
                and len(_objection_left) <= 2 and not getattr(cart, "items", None)
                and not (getattr(turn.execution.response.orderCandidate, "items", None) or ())):
            _objection_name = str(_field(_objection_product, "name", "") or "")
            ar = _reply_language(body.message) == "ar"
            _objection_reply = (
                f"السعر ده هو المسجل عندنا، و{_objection_name} معمول بإيد صاحب المتجر مش من مصنع. "
                f"مفيش تخفيض من عندي، بس أقدر أسأله لو ينفع يعمل حاجة. تحب؟" if ar else
                f"That is the recorded price, and {_objection_name} is handmade by the shop owner rather than "
                f"factory-made. I can't discount it myself, but I can ask them. Shall I?")
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _objection_reply, "requiresReview": False, "orderCandidate": None,
                        "selection": SelectionRef(productId=str(_field(_objection_product, "id", "")),
                                                 variantId=None)})))
            _rule_now = "price_objection"
    except Exception as error:
        _log_failure('price_objection', error)
    # "هاخدها" with a product in view starts the order: ask for the details an order needs instead of repeating the
    # sizes she has already chosen from.
    try:
        # "ماشي هاتها" is the same acceptance as "هاخدها": a customer who says give it to me is taking the line in
        # view, and the turn was falling through to a fresh product search that offered two unrelated products.
        _TAKE_IT = re.compile(r"هاخد|هاخده|هاخدها|هطلب|هجيبه|هاتها|هاته|هاتيه|هاتيني|هاتوها|هاتولي|"
                              r"i.ll take|i will take|i.ll get|i want it|"
                              r"take one|take it|hakhod|ha5od|hakhodha|hatleb|ha2od|hageeb|haat(?:ha|u)?|"
                              r"ha3mel\s*order", re.I)
        _take_product = _customer_named if _customer_named is not None else carried_product
        # Nothing she never named may open an order: the product in view can be a retrieval artefact, and an
        # order for a candle she never mentioned is worse than asking which product she means.
        _take_unnamed = (_take_product is not None
                         and str(_field(_take_product, "id", "")) not in _named_by_her)
        if (_TAKE_IT.search(normalize(body.message)) and _take_unnamed
                and not getattr(cart, "items", None)):
            ar = _reply_language(body.message) == "ar"
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": ("تحب تطلب أنهي منتج؟ اكتبلي اسمه وأنا أجهزهولك." if ar
                                  else "Which product would you like to order? Send me its name and I'll set it up."),
                        "requiresReview": False, "orderCandidate": None, "selection": None})))
            _rule_now = "start_order_unnamed"
        if (_TAKE_IT.search(normalize(body.message)) and _take_product is not None and not _take_unnamed
                and not getattr(cart, "items", None)):
            _take_name = str(_field(_take_product, "name", "") or "")
            ar = _reply_language(body.message) == "ar"
            # The opening turn carries what the order already knows: the recorded price, the total for a count she
            # has given, and the one field that genuinely blocks the line. Asking for a count she just gave, or
            # opening a size-dependent product without its size, is what made four of six openings wrong.
            _take_variants = list(_field(_take_product, "variants", ()) or ())
            # The variant she chose is pinned through the line: the Backend's lastSelection can come back with a
            # null variantId on the count turn, and the price then fell to another variant of the same product
            # (160×200 at 1050 billed as the 850 line). The half-built line still knows which one she picked.
            if _variant_now is None:
                _pending_variant_id = (getattr(cart, "pending", None) or {}).get("variantId")
                if _pending_variant_id:
                    _variant_now = next((v for v in _take_variants
                                         if str(_field(v, "id", "")) == str(_pending_variant_id)), None)
            _take_price = None
            if _variant_now is not None:
                _take_price = _field(_variant_now, "effectivePrice", None)
            if _take_price is None:
                _take_price = _field(_take_product, "basePrice", None)
            if _take_price is None:
                _take_price = next((_field(v, "effectivePrice", None) for v in _take_variants
                                    if _field(v, "effectivePrice", None) is not None), None)
            # No single figure without a choice: when the product has more than one option and none is chosen, the
            # price is a range tied to that option, in whatever language the reply is written. A single figure there
            # is a wrong number with a confident face, and it contradicted the same reply's "which size?".
            _take_prices = [float(_field(v, "effectivePrice")) for v in _take_variants
                            if _field(v, "effectivePrice", None) is not None
                            and _field(v, "isActive", True) is not False]
            _take_low = min(_take_prices) if _take_prices else None
            _take_high = max(_take_prices) if _take_prices else None
            _take_count = explicit_quantity(body.message)
            if _take_count is None and _only_a_count(body.message, _option_words(_take_product)):
                _take_count = _bare_quantity(body.message)
            _take_options = _field(_take_product, "options", {}) or {}
            _settled = dict(_field(_variant_now, "optionValues", {}) or {}) if _variant_now is not None else {}
            _open_option = next((key for key in _take_options if key not in _settled), None)
            _open_values = []
            if _open_option is not None:
                for value in list(_take_options.get(_open_option) or [])[:4]:
                    _match = next((v for v in _take_variants
                                   if str((_field(v, "optionValues", {}) or {}).get(_open_option, "")) == str(value)), None)
                    # Never offer a value the shop cannot sell: a variant that is inactive or has no price is not
                    # an option, and "m (متاح)" was a stray inactive row being offered as a choice.
                    if (_match is None or _field(_match, "isActive", True) is False
                            or _field(_match, "effectivePrice", None) is None):
                        continue
                    _in_stock = True
                    if _field(_match, "trackInventory", False) is True:
                        _in_stock = (_field(_match, "stockQuantity", 0) or 0) > 0
                    _open_values.append(f"{value} (متاح)" if _in_stock else f"{value} (مش متاح دلوقتي)")
            _price_choice_open = (_open_option is not None and _take_low is not None and _take_high is not None
                                  and _take_low != _take_high)
            _option_en = {"المقاس": "size", "اللون": "colour", "الرايحة": "scent"}.get(
                _open_option or "", _open_option or "")
            if ar:
                _ask = f"تمام، {_take_name}"
                if _price_choice_open:
                    _ask += f"، سعره بيختلف حسب {_open_option}: من {_take_low:.0f} لـ{_take_high:.0f} جنيه"
                elif _take_price is not None:
                    _ask += f" بـ{float(_take_price):.0f} جنيه"
                _ask += "."
                if _take_count is not None and _take_count > 1 and _take_price is not None and not _price_choice_open:
                    _ask += f" {_take_count} يعني {float(_take_price) * _take_count:.0f} جنيه."
                if _open_option is not None and _open_values:
                    _ask += (f" المتاح: {'، '.join(_open_values)}. تحب أنهي {_open_option}؟" if ar
                             else "")
                else:
                    _ask += (" ابعتلي اسمك ورقم موبايلك، وتحب توصيل للقاهرة أو الجيزة ولا تستلم من الفرع؟")
            else:
                _ask = f"Great - {_take_name}"
                if _price_choice_open:
                    _ask += (f" - the price depends on the {_option_en}: from {_take_low:.0f} to "
                             f"{_take_high:.0f} EGP")
                elif _take_price is not None:
                    _ask += f" is {float(_take_price):.0f} EGP"
                _ask += "."
                if _take_count is not None and _take_count > 1 and _take_price is not None and not _price_choice_open:
                    _ask += f" {_take_count} comes to {float(_take_price) * _take_count:.0f} EGP."
                if _open_option is not None and _open_values:
                    _ask += f" Available: {', '.join(_open_values)}. Which {_option_en} would you like?"
                else:
                    _ask += (" Send me your name and mobile number, and whether you'd like delivery inside "
                             "Cairo or Giza, or collection from the branch.")
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _ask, "requiresReview": False,
                        "selection": SelectionRef(productId=str(_field(_take_product, "id", "")),
                                                 variantId=(str(_field(_variant_now, "id", ""))
                                                            if _variant_now is not None else None))})))
            _rule_now = "start_order"
    except Exception as error:
        _log_failure('start_order', error)
    # A requirement the catalogue has no answer for, read from the message she actually sent. The planner decides
    # this branch from the canonical form it is given, and that form can drop the word itself ("رخيصة" is filtered
    # out as a price word before the planner sees the sentence), so the live path closes the gap here rather than
    # letting a product match answer it. The rule is the same one: the word must be the whole request.
    try:
        from .pipeline.evidence_planner import unmatched_requirement as _requirement_word
        _req_word = _requirement_word(body.message)
        _said_now = getattr(turn.response, "reply", "") or ""
        if _req_word is not None:
            # The branch is named whatever answered it: the planner answers before the model is asked, and a test
            # that keys on the rule name must see the same name for all three spellings.
            _rule_now = "unmatched_requirement"
        if _req_word is not None and "الأقسام عندنا" not in _said_now and "الأقسام اللي عندنا" not in _said_now:
            _season_now = bool(re.search(r"شتوي|شتوى|شتا|شتاء|صيفي|صيف|ربيعي|خريفي|winter|summer|spring|autumn",
                                         _req_word))
            _cats_page = []
            try:
                _page_req_items, _catalogue_read = await _read_catalogue(bounded, scope, token)
                for _product_req in _list_source(_page_req_items):
                    _cat_req = (_field(_product_req, "attributes", {}) or {}).get("category")
                    if isinstance(_cat_req, str) and _cat_req.strip() and _cat_req.strip() not in _cats_page:
                        _cats_page.append(_cat_req.strip())
            except Exception as error:
                _log_failure('unmatched_requirement_categories', error)
            _head_req = (f"مفيش عندنا حاجة {_req_word} دلوقتي." if _season_now
                         else "مفيش عندنا قسم بالوصف ده دلوقتي.")
            _offer_req = "تحب أشوفلك حاجة منهم؟" if _season_now else "تحب أشوفلك الأرخص فيهم؟"
            _reply_req = (f"{_head_req} الأقسام عندنا: " + "، ".join(_cats_page) + f". {_offer_req}"
                          if _cats_page else f"{_head_req} تحب أشوفلك الأقسام اللي عندنا؟")
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _reply_req, "requiresReview": False, "orderCandidate": None, "selection": None})))
            _rule_now = "unmatched_requirement"
    except Exception as error:
        _log_failure('unmatched_requirement', error)
    # A greeting is not about the product. "ازيك" after a price question was answered with the sheet's sizes and
    # prices, because the model writes that turn (reply_source=groq_conversation, rule=none) and it writes it from
    # the product in view. A greeting gets the greeting, and the product is left where it was.
    try:
        _greeting_only = re.fullmatch(
            r"(?:السلام\s*عليكم|سلام\s*عليكم|سلام|ازيك|إزيك|ازايك|عامل\s*ايه|عامله\s*ايه|عاملة\s*ايه|"
            r"اخبارك|أخبارك|ايه\s*اخبارك|hello|hi|hey|good\s*morning|good\s*evening|"
            # The greetings customers actually open with, in the same list as the rest: "مساء الخير" was not in
            # it, so a first message greeted nothing and the product the request carried was priced at her.
            r"(?:مساء|صباح)\s*(?:الخير|النور|الفل|الورد)|(?:يسعد|يسعدك)\s*(?:صباحك|مساك))[\s!؟?.,]*",
            normalize(body.message or "").strip())
        _greet_reply = str(getattr(turn.response, "reply", "") or "")
        _quotes_the_product = bool(re.search(r"جنيه|EGP", _greet_reply)) or (
            str(getattr(getattr(turn.response, "selection", None), "productId", "") or "") != ""
            and any(word and word in normalize(_greet_reply)
                    for word in normalize(str(_field(_product_in_view(turn, cart), "name", "") or "")).split()[:2]))
        if _greeting_only and _quotes_the_product:
            _greet_language = _reply_language(body.message)
            _greet_said = normalize(body.message or "")
            _greet_key = ("GREETING_SALAM" if "سلام" in _greet_said else
                          "GREETING" if re.search(r"مساء|صباح|good\s*(?:morning|evening)", _greet_said) else
                          "HOW_ARE_YOU")
            from .prompts.templates import t as _template
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                # The product stays in view: a greeting is not about it, but the conversation still is.
                update={"reply": _template(_greet_language, _greet_key), "orderCandidate": None})))
    except Exception as error:
        _log_failure('greeting_only', error)
    # A phone number is a field value, and the sentence that says so has to be the reply the customer reads. That
    # turn is composed by the model from the draft, and on a partial history the checkout composition bails before
    # anything in it can answer - so the acknowledgement is written here, at the end of the request path, from the
    # draft the turn ended up holding, where nothing later can stand in for it.
    try:
        turn = _a_phone_number_is_acknowledged(turn, body, bounded)
    except Exception as error:
        _log_failure('phone_acknowledged', error)
    # One INFO line per live turn, on the path her traffic takes: where the sentence came from, which provider
    # wrote it, whether the guard sent a rewrite back to the template, and the product left active afterwards.
    try:
        _diag = getattr(getattr(turn, "execution", None), "diagnostics", None)
        _resp = getattr(turn, "response", None)
        _active = getattr(getattr(_resp, "selection", None), "productId", None)
        logger.info("turn reply_source=%s understanding=%s model=%s review=%s review_reason=%s rule=%s "
                    "intent=%s active_product=%s list_anchor=%s product_source=%s rejected_product_switch=%s "
                    "unproductive_streak=%d catalogue_read=%s reply_chars=%d",
                    getattr(_diag, "generation_source", "unknown"),
                    getattr(getattr(turn, "understanding", None), "source", "unknown"),
                    getattr(_diag, "generator_model", None) or getattr(_diag, "model", None),
                    bool(getattr(_resp, "requiresReview", False)),
                    (getattr(getattr(turn, "execution", None), "plan", None) and
                     (getattr(turn.execution.plan, "review_reason", None)
                      or getattr(turn.execution.plan, "review_reasons", None)))
                    or (getattr(_diag, "review_reason", None))
                    or (locals().get("_rule_now") if bool(getattr(_resp, "requiresReview", False)) else None)
                    or ("unspecified" if bool(getattr(_resp, "requiresReview", False)) else None),
                    locals().get("_rule_now", "none"),
                    getattr(_resp, "intent", None), _active, bool(locals().get("_list_anchor", False)),
                    locals().get("_product_source", "none"), bool(locals().get("_rejected_switch", False)),
                    _unproductive_run(locals().get("prepared"))
                    + (1 if _unproductive_reply(getattr(_resp, "reply", "")) else 0),
                    locals().get("_catalogue_read", "not_read"),
                    len(getattr(_resp, "reply", "") or ""))
    except Exception as error:
        _log_failure('turn_capture', error)
    try:
        turn = await _policy_is_not_a_complaint(turn, body, bounded, scope, token)
    except Exception as error:
        _log_failure('policy_not_complaint', error)
    try:
        turn = await _carry_the_variant(turn, body, bounded, scope, token)
    except Exception as error:
        _log_failure('carry_the_variant', error)
    try:
        turn = _how_buying_works(turn, body)
    except Exception as error:
        _log_failure('how_buying_works', error)
    try:
        turn = _no_invented_support_team(turn, body)
    except Exception as error:
        _log_failure('invented_support_team', error)
    try:
        turn = _handmade_from_the_record(turn, body, cart)
    except Exception as error:
        _log_failure('handmade_from_record', error)
    try:
        turn = _return_context_wins(turn, body, locals().get("prepared"))
    except Exception as error:
        _log_failure('return_context_wins', error)
    try:
        turn = _no_repeated_proposal(turn, body, locals().get("prepared"))
    except Exception as error:
        _log_failure('no_repeated_proposal', error)
    try:
        turn = _greeting_is_not_a_missing_record(turn, body)
    except Exception as error:
        _log_failure('greeting_not_missing', error)
    try:
        turn = _a_yes_to_buy_asks_for_details(turn, body)
    except Exception as error:
        _log_failure('yes_to_buy_details', error)
    try:
        turn = _open_attribute_before_name(turn, body, cart)
    except Exception as error:
        _log_failure('open_attribute_before_name', error)
    try:
        turn = _no_invented_name(turn, body, customer_texts)
    except Exception as error:
        _log_failure('invented_name', error)
    try:
        turn = _a_confirmed_line_is_not_an_empty_order(turn, body, cart)
    except Exception as error:
        _log_failure('confirmed_line_not_empty', error)
    try:
        turn = _price_only_answer(turn, body, _catalogue_now)
    except Exception as error:
        _log_failure('price_only_answer', error)
    try:
        turn = _count_question_after_a_choice(turn, body)
    except Exception as error:
        _log_failure('count_question_after_choice', error)
    try:
        turn = _a_listing_is_not_a_description(turn, body, _catalogue_now, _prev_reply)
    except Exception as error:
        _log_failure('listing_is_not_a_description', error)
    try:
        turn = _a_collective_question_needs_a_product(turn, body, _prev_reply)
    except Exception as error:
        _log_failure('collective_question_needs_product', error)
    try:
        turn = _a_name_statement_is_her_name(turn, body, locals().get("active"), cart, _prev_reply,
                                              _catalogue_now)
    except Exception as error:
        _log_failure('name_statement_is_her_name', error)
    try:
        turn = _her_phone_is_taken_in_every_stage(turn, body, locals().get("active"))
    except Exception as error:
        _log_failure('phone_in_every_stage', error)
    try:
        turn = _a_pronoun_describes_the_named_product(turn, body, _prev_reply, _catalogue_now)
    except Exception as error:
        _log_failure('pronoun_describes_named', error)
    try:
        turn = _macrame_is_explained_before_its_products(turn, body)
    except Exception as error:
        _log_failure('macrame_definition', error)
    # A colour after a list filters the last list, and that list may name products this turn's retrieval never
    # saw (a colour turn names no product). The store page is read only for that shape of message.
    _colour_catalogue = list(_catalogue_now)
    try:
        if _a_colour_about_the_list(body.message) and not _colour_catalogue:
            _colour_items, _colour_pages = await _read_catalogue(bounded, scope, token)
            _colour_catalogue = list(_list_source(_colour_items) or ())
    except Exception as error:
        _log_failure('colour_catalogue', error)
    try:
        turn = _a_colour_filters_the_list(turn, body, _prev_reply, _colour_catalogue, locals().get("prepared"))
    except Exception as error:
        _log_failure('colour_filters_list', error)
    try:
        turn = _a_greeting_is_only_a_greeting(turn, body)
    except Exception as error:
        _log_failure('greeting_only', error)
    try:
        turn = _a_refusal_is_acknowledged(turn, body)
    except Exception as error:
        _log_failure('refusal_acknowledged', error)
    try:
        turn = _a_meta_remark_is_not_a_complaint(turn, body)
    except Exception as error:
        _log_failure('meta_remark_not_complaint', error)
    try:
        turn = _a_name_statement_that_is_not_a_name(turn, body, locals().get("active"))
    except Exception as error:
        _log_failure('name_statement_not_a_name', error)
    try:
        turn = _contact_data_without_an_order(turn, body, locals().get("active"), _prev_reply)
    except Exception as error:
        _log_failure('contact_data_without_order', error)
    try:
        turn = _the_reply_is_in_her_language(turn, body, customer_texts, locals().get("active"),
                                             locals().get("carried_product"), locals().get("carried_variant"))
    except Exception as error:
        _log_failure('reply_language', error)
    try:
        turn = _a_closing_asks_nothing(turn, body)
    except Exception as error:
        _log_failure('closing_asks_nothing', error)
    try:
        turn = _place_outside_refusal(turn, body, settings)
    except Exception as error:
        _log_failure('place_outside_checkout', error)
    try:
        turn = _address_claim(turn, body, settings)
    except Exception as error:
        _log_failure('address_claim', error)
    try:
        turn = _fulfilment_choice(turn, body, customer_texts, settings)
    except Exception as error:
        _log_failure('fulfilment_choice', error)
    try:
        turn = _one_question(turn)
    except Exception as error:
        _log_failure('one_question', error)
    try:
        turn = await _refund_route(turn, body, bounded, scope, token)
    except Exception as error:
        _log_failure('refund_route', error)
    try:
        turn = await _unplaced_route(turn, body, draft, bounded, scope, token, customer_texts)
    except Exception as error:
        _log_failure('unplaced_route', error)
    # An availability question about something the shop does not sell gets a plain no and the departments, not
    # three products she never asked about. The plan tags its no-match answer; her own words are only here, so the
    # form of the question is read from the turn body and not from the rewritten query the planner saw.
    try:
        _plan_now = getattr(getattr(turn, "execution", None), "plan", None)
        _no_match_suggest = "no_match_suggest" in tuple(getattr(_plan_now, "limitations", ()) or ())
        # The plan does not always tag its no-match: with a variant held from an earlier selection the answer comes
        # back as "مش لاقي حاجة في المتجر" with no tag, and she was told to pick a product instead of hearing what
        # the shop has. The sentence itself is the evidence that nothing matched.
        _said_now_reply = str(getattr(getattr(turn, "execution", None), "response", None).reply or "")
        _no_match_said = any(phrase in _said_now_reply for phrase in ("مش لاقي حاجة في المتجر", "مش لاقي المنتج"))
        # A one-word or two-word request that matched nothing is the same question as "عندكم ...؟": "ملابس" on its
        # own was answered "مش لاقي حاجة في المتجر" while "عندكم ملابس؟" got the departments.
        _short_no_match = (_no_match_said and len(normalize(body.message or "").split()) == 1)
        if ((_no_match_suggest or _no_match_said)
                and (re.search(r"عندكم|عندكو|هل\s*عندكم|do you (?:have|sell|stock)", normalize(body.message or ""))
                     or _short_no_match)):
            _departments = []
            try:
                _items_now, _catalogue_now = await _read_catalogue(bounded, scope, token)
                for _product_now in _list_source(_items_now):
                    _cat_now = (_field(_product_now, "attributes", {}) or {}).get("category")
                    if isinstance(_cat_now, str) and _cat_now.strip() and _cat_now.strip() not in _departments:
                        _departments.append(_cat_now.strip())
            except Exception as error:
                _log_failure('availability_departments', error)
            if _departments:
                turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                    update={"reply": ("مفيش عندنا قسم بالوصف ده دلوقتي. الأقسام عندنا: "
                                      + "، ".join(_departments) + "." if _reply_language(body.message) == "ar"
                                      else "We don't sell that. What we have: " + ", ".join(_departments) + "."),
                            "orderCandidate": None})))
    except Exception as error:
        _log_failure('availability_answer', error)
    # A handoff is composed LAST, after every stage that can attach a question to a reply. A customer telling the
    # bot its answers do not make sense gets the handoff and nothing else: the same reply used to carry "محتاج كام
    # قطعة؟" appended after it by the count-question stage, which undoes a handoff in the same breath.
    try:
        if _bot_complaint(body.message):
            # A real handoff: the Backend switches the AI off for this conversation and tells the owner once.
            # The review marker kept the bot answering the customer it had just promised to hand over.
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _HANDOVER_LINE, "orderCandidate": None,
                        "handoffReason": "CUSTOMER_COMPLAINT"})))
        else:
            # A product the shop does not have, or one whose price is not recorded, gets one honest sentence -
            # never a raw "Unspecified" price, a product list or a quantity question. The shop's rule: answer it
            # once, and hand it to the owner only when the customer presses on the same thing again.
            _reply_now = getattr(getattr(getattr(turn, "execution", None), "response", None), "reply", "") or ""
            _pressed = _a_second_attempt(body.message or "")
            _last_ai = ""
            # The previous AI reply is what says she is pressing on the not-sold or no-price sentence, and a turn
            # that did not need the history had none loaded: load it here rather than guess.
            _history_now = locals().get("prepared")
            if _history_now is None:
                try:
                    _history_now = await HistoryService(bounded, CONVERSATION_HISTORY_LIMITS).prepare_authorized(
                        body.messageId, scope=scope, context_token=token)
                except Exception:
                    _history_now = None
            try:
                for _row in reversed(getattr(_history_now, "messages", ()) or ()):
                    if str(getattr(_row, "sender_type", "")).upper() == "AI":
                        _last_ai = str(getattr(_row, "content", "") or "")
                        break
            except Exception:
                _last_ai = ""
            _reason = None
            # The positive rule for this whole block: the not-sold sentence, the no-price sentence and the press
            # handoff exist only on a turn that resolved to a specific product. Gating one of them off while the
            # other still read the model's own "غير متوفر" line handed five chats to the owner (Mohamed's 34, 36,
            # 42, 52, 61), so both sides read the same resolution and everything else takes the normal path.
            try:
                # The message's own resolution only: _customer_named can carry a product over from an earlier
                # turn, and using that kept "المنتج ده غير متوفر حالياً." on turns that name nothing.
                _resolved_in_message = _named_product_in(body.message or "",
                                                         locals().get("_catalogue_now") or ())
            except Exception:
                _resolved_in_message = None
            try:
                _resolved_product = (locals().get("_customer_named")
                                     or locals().get("carried_product")
                                     or _named_product_in(body.message or "", locals().get("_catalogue_now") or ()))
            except Exception:
                _resolved_product = locals().get("_customer_named") or locals().get("carried_product")
            if _NO_PRICE.search(_reply_now):
                # Straight to the owner, first message, no repeat: the price is his to confirm.
                _reason = "PRODUCT_WITHOUT_PRICE"
                turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                    update={"reply": _NO_PRICE_LINE, "orderCandidate": None, "selection": None})))
            elif _NOT_IN_CATALOGUE.search(_reply_now) and _resolved_product is not None:
                try:
                    # No local import here: a name imported inside the function becomes local to the whole
                    # function and broke every other layer1_intent() call in it (UnboundLocalError).
                    _skip = layer1_intent(body.message or "") in {Intent.GREETING, Intent.THANKYOU,
                                                                 Intent.SMALL_TALK, Intent.CLOSING}
                except Exception:
                    _skip = False
                if not _skip and _NOT_IN_CATALOGUE.search(_last_ai) and _pressed:
                    _reason = "PRODUCT_NOT_AVAILABLE"
                elif not _skip:
                    turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                        update={"reply": _NOT_SOLD_LINE, "orderCandidate": None, "selection": None})))
            elif (_UNCLEAR.search(_reply_now) or "أنهي" in _reply_now
                                   or _reply_now.count("جنيه") >= 2):
                # A product the shop has but is not selling is invisible to retrieval (it filters inactive rows out),
                # so the turn comes back as a list or a "which product". One extra read of the inactive rows answers
                # it in her sentence, with no handoff until she presses.
                try:
                    _inactive_items, _inactive_status = await _read_catalogue(
                        locals().get("bounded"), locals().get("scope"), locals().get("token"), include_inactive=True)
                    _inactive = _named_product_in(body.message or "", _inactive_items)
                except Exception:
                    _inactive = None
                if _inactive is not None and (getattr(_inactive, "isActive", True) is False
                                              or getattr(_inactive, "isSellable", True) is False):
                    turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                        update={"reply": _NOT_SOLD_LINE, "orderCandidate": None, "selection": None})))
            # Pressing on the shop's own not-sold / no-price sentence hands the chat to the owner: that sentence in
            # the last AI turn is a resolution of its own, even when this message names nothing. A model sentence
            # that merely says "غير متوفر" is not enough - that is what handed five chats over on v136.
            _pressed_on_shop_sentence = (_NOT_SOLD_LINE in _last_ai) or (_NO_PRICE_LINE in _last_ai)
            if not _reason and _pressed and (_resolved_product is not None or _pressed_on_shop_sentence) and (
                    _UNCLEAR.search(_reply_now) or "أنهي" in _reply_now or _reply_now.count("جنيه") >= 2) and (
                    _NO_PRICE.search(_last_ai) or _NOT_IN_CATALOGUE.search(_last_ai)):
                # The customer came back to the same thing and this turn has no answer either ("طيب موجود؟" after
                # the not-sold line was answered "تقصد أنهي منتج؟"): that is the press the shop asked to hand over.
                _reason = "PRODUCT_WITHOUT_PRICE" if _NO_PRICE.search(_last_ai) else "PRODUCT_NOT_AVAILABLE"
            if _reason:
                # The price sentence already carries the handover ("وصاحب المحل هو اللي يأكدلك السعر"): one sentence
                # that says both, then the AI goes silent.
                _final_line = _NO_PRICE_LINE if _reason == "PRODUCT_WITHOUT_PRICE" else _HANDOVER_LINE
                turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                    update={"reply": _final_line, "orderCandidate": None, "selection": None,
                            "requiresReview": True, "handoffReason": _reason})))
            if not _reason and not locals().get("_resolved_in_message"):
                # Nothing in the message itself named a product, so the shop's not-available sentence is not an
                # answer to anything. The model writes it by itself ("تمام كده بدأت تفهمني", "عندكم ملابس ؟", an
                # address), so the sentence is replaced with a normal reply for what the message actually is.
                # "Resolved" here is the message's own resolution, not the product still in view from an earlier
                # turn: carried_product is set on almost every turn and would keep the sentence everywhere.
                _said_now = getattr(getattr(getattr(turn, "execution", None), "response", None), "reply", "") or ""
                if _NOT_SOLD_LINE in _said_now or _NO_PRICE_LINE in _said_now or _NOT_IN_CATALOGUE.search(_said_now):
                    # A product the shop has but is not selling is not in the active read: "بكام محمد؟" names one,
                    # and that turn keeps the shop's sentence.
                    try:
                        _inactive_items_now, _ = await _read_catalogue(
                            bounded, scope, token, include_inactive=True)
                        _names_inactive = _named_product_in(body.message or "", _inactive_items_now)
                    except Exception:
                        _names_inactive = None
                    if _names_inactive is not None:
                        _names_inactive = None
                    else:
                        _said_body = normalize(body.message or "")
                        if re.search(r"شارع|برج|مدخل|الدور|عمارة|القاهرة|الجيزة|عباسية|المعادي|مدينة نصر|عنوان", _said_body):
                            _fallback_line = "العنوان مش مسجل عندي. تحب أوصلك بصاحب المحل يديك العنوان بالظبط؟"
                        elif re.search(r"[0-9٠-٩]{8,}", _said_body):
                            _fallback_line = ("تمام. مفيش طلب مفتوح عندي أسجل عليه البيانات دي. "
                                              "تحب نبدأ طلب وأسجلها؟")
                        else:
                            _fallback_line = "تحب أوريك المنتجات المتاحة عندنا والأسعار؟"
                        turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                            update={"reply": _fallback_line, "orderCandidate": None, "selection": None})))
    except Exception as error:
        _log_failure('bot_complaint', error)
    # An accepted one-piece confirmation is composed LAST, after the cart's own confirm branch and every stage that
    # can attach a question: the accept happened, and no later stage may overwrite the sentence that says so.
    try:
        _accepted_line = getattr(cart, "accepted_reply", None)
        if _accepted_line:
            _accepted_draft = getattr(cart, "accepted_draft", None)
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _accepted_line, "requiresReview": False, "orderCandidate": None,
                        "selection": turn.response.selection,
                        **({"orderDraft": _accepted_draft} if _accepted_draft is not None else {})})))
            cart.accepted_reply = None
            cart.accepted_draft = None
    except Exception as error:
        _log_failure('accepted_confirmation', error)
    # The two questions about the assistant itself, in her words and composed last so nothing welds a question onto
    # them. A name question is not a product question: "اسمي ايه؟" was answered with a quantity ask, and "بتعرف
    # تعمل ايه؟" with the colours of whatever product happened to be in view.
    try:
        _said_final = normalize(body.message or "")
        if _BOT_IDENTITY_Q.search(_said_final):
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _BOT_IDENTITY_LINE, "orderCandidate": None, "selection": None,
                        "requiresReview": False})))
        elif _BOT_CAPABILITY_Q.search(_said_final):
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _BOT_CAPABILITY_LINE, "orderCandidate": None, "selection": None,
                        "requiresReview": False})))
    except Exception as error:
        _log_failure('bot_identity', error)
    # A family, not one product: name that family with its prices and ask which one. This runs before the
    # complaint guard and after every product stage, so the unrelated product in view cannot answer it.
    try:
        _family = _family_matches(body.message, _catalogue_now)
        _reply_final = getattr(getattr(getattr(turn, "execution", None), "response", None), "reply", "") or ""
        # The reply BEFORE this turn is what she is asking the prices of: the history is loaded when the turn
        # has not needed it (the same reason the press-handoff needs it).
        _prev_text = ""
        _history_for_price = locals().get("prepared")
        if _history_for_price is None:
            try:
                _history_for_price = await HistoryService(bounded, CONVERSATION_HISTORY_LIMITS).prepare_authorized(
                    body.messageId, scope=scope, context_token=token)
            except Exception:
                _history_for_price = None
        try:
            for _row in reversed(getattr(_history_for_price, "messages", ()) or ()):
                if str(getattr(_row, "sender_type", "")).upper() == "AI":
                    _prev_text = str(getattr(_row, "content", "") or "")
                    break
        except Exception:
            _prev_text = ""
        _prev_named = [product for product in (_catalogue_now or ())
                       if normalize(str(getattr(product, "name", "") or "")) and
                       normalize(str(getattr(product, "name", "") or "")) in normalize(_prev_text)]
        try:
            _dbg = await _option_value_matches_with_variants(
                body.message, (_prev_named or _catalogue_now), bounded, scope, token)
            logger.info("OPTION-PROBE said=%r prev_named=%d catalogue=%d hits=%d names=%r",
                        (body.message or "")[:30], len(_prev_named), len(_catalogue_now or ()), len(_dbg),
                        [str(getattr(p, "name", ""))[:20] for p, _ in _dbg])
        except Exception as _e:
            logger.info("OPTION-PROBE failed %s", type(_e).__name__)
        if len(_family) >= 2 and not _list_answer and not _DEFINITION_Q.search(body.message or ""):
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _family_line(_family), "orderCandidate": None, "selection": None})))
        elif _dbg:
            # She named an option value ("عايزه الاوف وايت") without naming the product: it attaches to the
            # products that actually have that value, one of them if only one does, the family if several do.
            _options = _dbg
            logger.info("OPTION-BRANCH fired hits=%d", len(_options))
            if len(_options) == 1:
                _product, _variant = _options[0]
                _price = getattr(_variant, "unitPrice", None) or getattr(_variant, "effectivePrice", None)
                # Not _variant_label here: this function has its own local of that name further up, and calling
                # it from here raised UnboundLocalError and swallowed the whole branch.
                _label = _option_label_for(getattr(_variant, "optionValues", {}) or {}, with_keys=False)
                turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                    update={"reply": (f"تمام، {getattr(_product, 'name', '')} ({_label})"
                                      + (f" بـ{_price} جنيه" if _price is not None else "") + ". محتاج كام قطعة؟"),
                            "orderCandidate": None,
                            "selection": SelectionRef(productId=str(getattr(_product, "id", "")),
                                                      variantId=str(getattr(_variant, "id", "")))})))
            else:
                turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                    update={"reply": _family_line([product for product, _ in _options]),
                            "orderCandidate": None, "selection": None})))
        elif _REMAINDER_Q.search(body.message or "") and _prev_text:
            # "في حاجه غيرها" asks for what has not been shown yet: the remainder, not the whole catalogue again.
            _shown = normalize(_prev_text)
            _rest = [product for product in (_catalogue_now or ())
                     if getattr(product, "isActive", True) is not False
                     and normalize(str(getattr(product, "name", "") or ""))
                     and normalize(str(getattr(product, "name", "") or "")) not in _shown]
            if _rest:
                _rest_lines = []
                for _product in _rest[:6]:
                    _price = getattr(_product, "basePrice", None)
                    _rest_lines.append(str(getattr(_product, "name", "") or "")
                                       + (f" بـ{_price} جنيه" if _price is not None else ""))
                turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                    update={"reply": "دي الباقي عندنا: " + " / ".join(_rest_lines) + ".", "orderCandidate": None,
                            "selection": None})))
        elif _asks_a_price(body.message) and re.search(r"ممكن اسمك|your name", _reply_final or ""):
            # A price question never opens an order: what she asked for is the price, so the answer is the price
            # of what is in view and the question that follows it, not a name request.
            _line = ""
            _target = (_prev_named or [_customer_named] or [carried_product])
            _target = [product for product in _target if product is not None]
            if _target:
                _product = _target[0]
                _price = getattr(_product, "basePrice", None)
                _line = (f"{getattr(_product, 'name', '')}" + (f" بـ{_price} جنيه." if _price is not None else "."))
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": (_line + " تحب تشوف حاجة تانية؟") if _line else "الأسعار عندي للمنتجات اللي عرضتها.",
                        "orderCandidate": None, "orderDraft": None, "selection": None})))
        elif _asks_a_price(body.message) and len(_prev_named) >= 2:
            # "كل واحده منهم بكام" asks the prices of what was just shown: list them, never open an order.
            _lines = []
            for _product in _prev_named[:5]:
                _price = getattr(_product, "basePrice", None)
                _lines.append(f"{getattr(_product, 'name', '')}" + (f" بـ{_price} جنيه" if _price is not None else ""))
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": "الأسعار: " + " / ".join(_lines) + ".", "orderCandidate": None,
                        "selection": None})))
    except Exception as error:
        _log_failure('family_or_price_list', error)
    # A sentence that claims something is available must be backed by the catalogue: the model wrote "أيوه يا قمر،
    # متاحة وهانأكدلك التفاصيل حالا" about a product with no stock on record.
    try:
        _reply_now_avail = getattr(getattr(getattr(turn, "execution", None), "response", None), "reply", "") or ""
        _claimed = _customer_named or carried_product
        if _AVAILABILITY_CLAIM.search(_reply_now_avail) and _claimed is not None and not _product_in_stock(_claimed):
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _NOT_SOLD_LINE, "orderCandidate": None, "selection": None})))
    except Exception as error:
        _log_failure('availability_claim', error)
    # A raw catalogue fragment is not customer language: one turn went out as a quoted name with an empty bracket
    # and "المخزون غير متتبع والتوافر غير مؤكد". The customer gets the shop's own list instead.
    try:
        _raw_now = getattr(getattr(getattr(turn, "execution", None), "response", None), "reply", "") or ""
        if "[]" in _raw_now or "المخزون غير متتبع" in _raw_now:
            _clean_lines = []
            for _product in list(_catalogue_now or ())[:6]:
                if getattr(_product, "isActive", True) is False:
                    continue
                _price = getattr(_product, "basePrice", None)
                _clean_lines.append(str(getattr(_product, "name", "") or "")
                                    + (f" بـ{_price} جنيه" if _price is not None else ""))
            if _clean_lines:
                turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                    update={"reply": "المتاح عندنا دلوقتي: " + " / ".join(_clean_lines) + "."})))
    except Exception as error:
        _log_failure('raw_catalogue_fragment', error)
    # A handover promise is only allowed when a handoff actually happens. The model writes the shop's handover
    # sentence by itself on some runs (Mohamed's name, and "ساعة يد رجال"), and handoffReason stays null, so the
    # customer is told she is being transferred and nothing follows.
    try:
        _promise_now = getattr(getattr(getattr(turn, "execution", None), "response", None), "reply", "") or ""
        _promise_reason = getattr(getattr(getattr(turn, "execution", None), "response", None), "handoffReason", None)
        if _HANDOVER_PROMISE.search(_promise_now) and not _promise_reason:
            # No _bot_complaint check here: a real complaint already carries handoffReason, so this branch is by
            # definition a promise nothing will keep - and "انت كتبت العنوان بتاعي" is exactly that case.
            if True:
                _promise_product = _named_product_in(body.message or "", _catalogue_now or ())
                _promise_body = normalize(body.message or "")
                if _promise_product is not None:
                    _pprice = getattr(_promise_product, "basePrice", None)
                    _promise_line = (str(getattr(_promise_product, "name", "") or "")
                                     + (f" بـ{_pprice} جنيه." if _pprice is not None else ".")
                                     + " تحب تعرف تفاصيل أكتر عنه؟")
                elif re.search(r"شارع|برج|مدخل|الدور|عمارة|القاهرة|الجيزة|عباسية|عنوان", _promise_body):
                    _promise_line = "العنوان مش مسجل عندي. تحب أوصلك بصاحب المحل يديك العنوان بالظبط؟"
                elif re.search(r"[0-9٠-٩]{8,}", _promise_body):
                    _promise_line = ("تمام. مفيش طلب مفتوح عندي أسجل عليه البيانات دي. "
                                     "تحب نبدأ طلب وأسجلها؟")
                else:
                    _promise_line = "تحب أوريك المنتجات المتاحة عندنا والأسعار؟"
                turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                    update={"reply": _promise_line, "orderCandidate": None, "selection": None})))
    except Exception as error:
        _log_failure('false_handover_promise', error)
    # A line that calls the same thing available and unavailable contradicts itself: "بالنسبة للـ2 قطع ... (متاح)،
    # والكمية دي مش متاحة". The availability tag goes, the honest sentence stays.
    try:
        _contra = getattr(getattr(getattr(turn, "execution", None), "response", None), "reply", "") or ""
        if "(متاح)" in _contra and ("مش متاحة" in _contra or "مش متاح" in _contra):
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _contra.replace("(متاح)", "").replace("  ", " ").strip()})))
    except Exception as error:
        _log_failure('availability_contradiction', error)
    # "تمام اعمل أوردر" while a product is already in view is a request to order that product, not a request to
    # name one: the turn answered it with "اكتبلي اسم المنتج اللي عايزه" and dropped the candle she had chosen.
    try:
        _order_now = getattr(getattr(getattr(turn, "execution", None), "response", None), "reply", "") or ""
        _order_product = (locals().get("carried_product") or locals().get("_customer_named")
                          or (locals().get("_prev_named") or [None])[0])
        if _order_product is None:
            # The carry can be empty by this point: the product the bot just showed is still the one she means, so
            # it is read back from the last AI reply when exactly one product is named in it.
            for _orow in reversed(getattr(locals().get("prepared"), "messages", ()) or ()):
                if str(getattr(_orow, "sender_type", "")).upper() != "AI":
                    continue
                _otext = normalize(str(getattr(_orow, "content", "") or ""))
                _ohits = [product for product in (locals().get("_catalogue_now") or ())
                          if normalize(str(getattr(product, "name", "") or ""))
                          and normalize(str(getattr(product, "name", "") or "")) in _otext]
                if len(_ohits) == 1:
                    _order_product = _ohits[0]
                break
        _order_named = bool(_order_product is not None
                            and normalize(str(getattr(_order_product, "name", "") or ""))
                            and normalize(str(getattr(_order_product, "name", "") or "")) in normalize(_order_now))
        if ((_ORDER_REQUEST.search(body.message or "") or _ORDER_REQUEST.search(normalize(body.message or "")))
                and _order_product is not None and not _order_named):
            _oprice = getattr(_order_product, "basePrice", None)
            _oline = (str(getattr(_order_product, "name", "") or "")
                      + (f" بـ{_oprice} جنيه." if _oprice is not None else ".")
                      + " محتاج كام قطعة؟")
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"reply": _oline, "orderCandidate": None})))
    except Exception as error:
        _log_failure('order_request_with_product', error)
    # An address is a slot value, never a reason to show the summary again: her address was answered with
    # "ملخص طلبك: ..." and the address itself was never recorded.
    try:
        _addr_now = getattr(getattr(getattr(turn, "execution", None), "response", None), "reply", "") or ""
        _addr_prev = locals().get("previous")
        if ((_ADDRESS_HINT.search(body.message or "") or _ADDRESS_HINT.search(normalize(body.message or "")))
                and _addr_prev is not None
                and re.search(r"ملخص طلبك|ملخص الطلب|الإجمالي|الاجمالي", _addr_now)):
            _addr_said = _customer_slots([body.message or ""], order_open=True)
            _addr_value = _addr_said.get("shippingAddress")
            if _addr_value:
                _addr_draft = OrderManager.modify(_addr_prev, shippingAddress=_addr_value)
                _addr_q = _next_checkout_question(_addr_draft)
                turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                    update={"reply": "تمام، العنوان اتسجل." + (" " + _addr_q if _addr_q else ""),
                            "orderDraft": _addr_draft, "orderCandidate": None})))
    except Exception as error:
        _log_failure('address_slot_over_summary', error)
    # A quantity that the shop cannot send is answered and clamped in the draft; it is not something the owner has
    # to review. The model's own refusal sentence came with an orderCandidate whose reviewReasons force
    # requiresReview=True in the response validator, which put an ordinary "قطعتين" turn in her review list.
    try:
        _qty_now = getattr(getattr(getattr(turn, "execution", None), "response", None), "reply", "") or ""
        _qty_said = normalize(body.message or "")
        _qty_reply = ("الكمية" in _qty_now and ("مش متاحة" in _qty_now or "أقل من" in _qty_now
                                                or "متاح أقل" in _qty_now))
        _qty_asked = bool(re.search(r"[0-9٠-٩]|قطعة|قطعتين|قطع|كمية", _qty_said))
        if _qty_reply and _qty_asked:
            turn = replace(turn, execution=replace(turn.execution, response=turn.response.model_copy(
                update={"requiresReview": False, "orderCandidate": None})))
    except Exception as error:
        _log_failure('quantity_review_flag', error)

    return turn,status
