"""Session-owned conversational composition over the existing standalone stack."""
import asyncio
import re
from dataclasses import asdict, dataclass, field, replace
from uuid import uuid4

from ..data.options import resolve_options
from ..data.search import search_terms, is_price_comparison, named_comparison
from ..data.retrieval import RetrievalDecision
from ..data.routing import route_current_inquiry
from ..schemas import Intent
from ..nlu import FRANCO_HINT as _FRANCO_HINT, asks_for_the_rest, extract_entities, is_asking_for_the_rest, normalize
from ..data.history import _ASKS_FOR_THE_REST
from ..pipeline.standalone import BoundHistory, StandalonePipeline, StandaloneExecutionResult, TurnBinding
from ..pipeline.evidence_planner import EvidencePlanner, Resolution, GroundedStatement, EvidenceSource, _wants_to_buy
from ..schemas.response import E03Intent, ReviewReason
def _count_that_is_really_an_option(quantity, plan):
    """A number that is one of the declared option values of the products in view is that option, not a count.

    "18" answers the size question on a bracelet sized 16 and 18. When the number reaches the plan as a requested
    quantity, the evidence handed to the composer says she asked for eighteen pieces, and the composer writes a
    sentence about a quantity she never gave and about stock it cannot send. The plan is the last place the
    mistake can be stopped before prose is written from it, so it is stopped here: no requested quantity at all.
    """
    if quantity is None:
        return None
    said = str(quantity)
    for variant in getattr(plan, "variants", ()) or ():
        for _key, value in (getattr(variant, "option_values", ()) or ()):
            if said in re.findall(r"\d+", normalize(str(value))):
                return None
    for product in getattr(plan, "products", ()) or ():
        for _key, values in (getattr(product, "declared_options", ()) or ()):
            for value in values or ():
                if said in re.findall(r"\d+", normalize(str(value))):
                    return None
    return quantity


from ..pipeline.price_comparison import compare_verified_pair
from ..schemas.backend import InventoryState
from ..schemas.backend import ExpectedScope
from ..data.query_expansion import CatalogQueryExpander
from .understanding import (ConversationInterpreter, Selection, Understood, declines_selection,
                            asks_stock_quantity, is_deictic_reference, _bare_price_question)


@dataclass(frozen=True)
class ChatTurn:
    execution: StandaloneExecutionResult = field(repr=False)
    understanding: Understood = field(repr=False)
    tools: tuple[str, ...]

    @property
    def response(self):
        return self.execution.response

    def diagnostics(self):
        e = self.execution
        return {"intent": self.response.intent.value, "understanding": self.understanding.source,
                "understandingProvider": self.understanding.source.split("_")[0],
                "replyProvider": (e.diagnostics.generation_source.split("_")[0]
                                  if e.diagnostics.generation_source in {"gemini_conversation","groq_conversation","openrouter_conversation"} else "deterministic"),
                "tools": self.tools, "candidates": [p.name for p in e.retrieval.candidates],
                "matchingVariants": [str(v) for v in e.plan.matching_variant_ids],
                "selectedVariant": str(e.plan.selected_variant_id) if e.plan.selected_variant_id else None,
                "clarification": e.plan.requires_clarification, "resolution": e.plan.resolution.value,
                "fallback": self.understanding.fallback or e.diagnostics.fallback_reason,
                "understandingFailure": self.understanding.fallback,
                "replyFailure": e.diagnostics.fallback_reason,
                "providerFailures": {
                    "understanding": [asdict(d) for d in self.understanding.provider_diagnostics],
                    "reply": [asdict(d) for d in e.generation.provider_diagnostics]},
                "source": e.diagnostics.generation_source, "ordersEnabled": False,
                "backendCalls": e.diagnostics.backend_calls,
                "understandingMs": self.understanding.elapsed_ms,
                "executionMs": e.diagnostics.elapsed_ms,
                "elapsedMs": e.diagnostics.elapsed_ms + self.understanding.elapsed_ms,
                "quantity": e.plan.requested_quantity}




_NOT_FOUND_RESOLUTIONS = frozenset({Resolution.UNAVAILABLE, Resolution.INVALID, Resolution.NO_MATCH_PARTIAL,
                                    Resolution.NO_MATCH_EXHAUSTED, Resolution.MISSING_DETAIL})


def _found_nothing(plan) -> bool:
    """True when a plan names no product at all: nothing to show, so a better reading may still answer."""
    return not getattr(plan, "products", ()) and getattr(plan, "resolution", None) in _NOT_FOUND_RESOLUTIONS




def _topic_overlap(fact: str, message: str) -> bool:
    """True when a store fact already said is about the same topic as the new message."""
    words = {word for word in normalize(message).split() if len(word) >= 3}
    topics = ("توصيل", "شحن", "دفع", "استرجاع", "ارجاع", "مواعيد", "عنوان")
    return any(topic in normalize(fact) and (topic in words or topic in normalize(message)) for topic in topics)

class ChatSession:
    """One explicitly scoped conversation. Serialize its turns; no global registry.

    This local caller establishes scope, not authentication. A production caller
    must authenticate scope and persist/version these hints server-side. No raw
    historical assistant prose, prices or stock are used to prepare a follow-up.
    """
    def __init__(self, data, scope: ExpectedScope, interpreter: ConversationInterpreter, responder, *,
                 initial_selection=None,repeat_current_price=False):
        self.scope, self.interpreter = scope, interpreter
        self._data, self._responder = data, responder
        self.selection = initial_selection or Selection()
        # Store facts already told in this conversation stay available for the rest of it.
        self.store_facts: list[str] = []
        self._repeat_current_price=repeat_current_price
        client = getattr(interpreter, 'client', None)
        self._expander = CatalogQueryExpander(client, interpreter.settings) if client is not None else None
        self._lock = asyncio.Lock()

    def _a_phone_is_a_field_value(self, text, execution, understood):
        """A phone number is a field value, not something to compose prose about.

        On the confirming stage the model wrote the order summary over the recorded number and the acknowledgement
        never reached the customer, because a sentence written after composition cannot survive the composer. The
        turn that is nothing but a number is therefore answered here, from the draft the Backend holds, before the
        composer's sentence can stand in for it. Anything else in the message (a name, an address, a product) is
        left exactly as it was, and nothing about the draft is written or renumbered.
        """
        if not self._only_a_phone(text):
            return execution
        draft = getattr(self._data, "order_draft", None)
        if draft is None or not getattr(draft, "items", None):
            return execution
        if getattr(understood.meaning, "language", "ar") != "ar":
            return execution
        response = execution.response
        return replace(execution, response=response.model_copy(
            update={"reply": "تمام، الرقم اتسجل.", "requiresReview": False, "orderCandidate": None}))

    @staticmethod
    def _only_a_phone(text):
        """True when the message is nothing but the number: no name, no address, no product beside it."""
        said = normalize(str(text or ""))
        said = re.sub(r"[\d\s+\-()]", " ", said)
        words = [word for word in said.split() if word not in
                 {"رقمي", "رقم", "موبايل", "تليفون", "هاتف", "phone", "number", "هو", "ده", "دا", "هي",
                  "على", "علي", "بتاعي", "الجديد", "جديد", "كمان"}]
        if words:
            return False
        return bool(re.search(r"\d{8,}", str(text or "").replace(" ", "")))

    async def reset(self):
        async with self._lock:
            self.selection = Selection()

    async def send(self, text: str, *, context_token: str, message_id=None, prepared_understanding=None,
                   prepared_history=None) -> ChatTurn:
        """One customer turn.

        `prepared_history` is the conversation the caller already read for this message. It is handed to the
        pipeline when the turn is about a product, because a line on that product may already be settled there -
        the size she chose before another product came between them - and the planner can only read that from the
        conversation. It is the caller's own read, so it costs no extra Backend call.
        """
        async with self._lock:
            previous_shown = self.selection.shown
            understood = prepared_understanding or await self.interpreter.understand(text, self.selection)
            if (prepared_understanding is None and self.selection.products
                    and (is_deictic_reference(text)
                         or (_wants_to_buy(text) and not understood.inquiry.product_ids
                             # "عايزة أطلب اسورة خرز ملون" names a product: the name decides, not the list
                             and not search_terms(text)))):
                # "وده مقاسه ايه" or "عايزه اشتريها": the customer is pointing at the product already
                # in front of them, so bind the current selection instead of asking which product.
                understood = replace(understood, inquiry=understood.inquiry.model_copy(
                    update={"product_ids": (self.selection.products[0].id,),
                            "option_values": {**(understood.inquiry.option_values or {}),
                                              **dict(self.selection.options)}}))
            _previous_selection = self.selection

            def _pipeline(_understood):
                return StandalonePipeline(self._data, self._responder, planner=ConversationPlanner(
                    _understood,self.selection,repeat_current_price=self._repeat_current_price,
                    store_facts=tuple(self.store_facts),
                    allow_stock_quantity_disclosure=((asks_stock_quantity(text) or _bare_price_question(text)) and
                        str(self.scope.business_id) in self.interpreter.settings.stock_quantity_disclosure_businesses)),
                    expander=self._expander)

            pipeline = _pipeline(understood)
            # "اي المنتجات التانية" can only be answered next to what this conversation already listed.
            _needs_history = bool(asks_for_the_rest(text))
            _message_id = message_id or uuid4()
            # The conversation the caller already prepared, bound to this turn. A history the pipeline will not
            # accept is dropped below rather than costing the customer her answer.
            _history = (BoundHistory(TurnBinding(scope=self.scope, message_id=_message_id, products_only=False),
                                     prepared_history)
                        if prepared_history is not None and getattr(prepared_history, "failure", None) is None
                        else None)
            execution = await pipeline.execute(understood.inquiry, scope=self.scope,
                message_id=_message_id, context_token=context_token, history=_history,
                prepare_history=_needs_history)
            if _history is not None and execution.retrieval.failure is not None:
                # A supplied history the pipeline refuses (too long, wrong binding) is not an answer: the turn is
                # re-run without it, exactly as it ran before this history was handed down.
                execution = await pipeline.execute(understood.inquiry, scope=self.scope,
                    message_id=_message_id, context_token=context_token, prepare_history=_needs_history)
            if understood.source == "model" and _found_nothing(execution.plan):
                # A model reading the catalogue could not place is not an answer: the deterministic engine
                # reads the same message and answers it, and only if that finds nothing does a fallback go out.
                _rules = await self.interpreter.understand_rules(text, _previous_selection)
                if _rules is not None and _rules.source != "model":
                    _retry = await _pipeline(_rules).execute(_rules.inquiry, scope=self.scope,
                        message_id=_message_id, context_token=context_token, prepare_history=_needs_history)
                    if not _found_nothing(_retry.plan):
                        understood, execution = _rules, _retry
            # Intent, language and quantity are semantic customer requests, not
            # Backend facts. Keep the planner's safety decisions authoritative.
            # Quantity extraction from canonical text is checked by regression tests.
            if execution.retrieval.failure is not None:
                self.selection = Selection()
            elif execution.retrieval.candidates:
                products = tuple(p.model_copy(deep=True) for p in execution.retrieval.candidates)
                options = ()
                if len(products) == 1:
                    options = resolve_options(products[0], understood.inquiry.text,
                                              understood.inquiry.option_values).values
                alternatives=(tuple((key,tuple(values)) for key,values in understood.inquiry.option_alternatives.items())
                              if understood.meaning.act=="compare" else ())
                self.selection = Selection(products, options, understood.meaning.quantity,alternatives)
            elif understood.meaning.act != "other" or understood.inquiry.intent_hint == "PRODUCT_GUESS":
                self.selection = Selection()
            elif declines_selection(text):
                self.selection = Selection()
            elif ((execution.retrieval.decision == RetrievalDecision.CLARIFY or
                   (execution.retrieval.decision == RetrievalDecision.BUSINESS and
                    Intent.UNKNOWN in route_current_inquiry(text).intents))
                  and extract_entities(text).product_tokens):
                # An unresolved new topic must not leave an old purchase ready
                # for an accidental subsequent "one of it" reference.
                self.selection = Selection()
            if (execution.plan.resolution == Resolution.BUSINESS_INFO
                    and getattr(execution.plan.statements, "__len__", lambda: 0)()):
                _said = execution.plan.statements[0].text
                if _said and _said not in self.store_facts:
                    self.store_facts = (self.store_facts + [_said])[-3:]
            self.selection = replace(self.selection, shown=self._shown_after(execution, previous_shown))
            execution = self._a_phone_is_a_field_value(text, execution, understood)
            tools = tuple(dict.fromkeys(out.envelope.tool for out in execution.retrieval.evidence if out.envelope))
            return ChatTurn(execution, understood, tools)

    @staticmethod
    def _shown_after(execution, previous_shown):
        """The ordered list of products this reply put in front of the customer, else the list they last saw.

        Ordinals ("the first one") refer to it. It is rebuilt from fresh Backend products and the plan's own
        display order, never from assistant prose.
        """
        plan, retrieval = execution.plan, execution.retrieval
        if retrieval.failure is not None:
            return previous_shown
        if plan.resolution == Resolution.CATALOG_LISTING and plan.products and retrieval.catalog_sample:
            by_id = {p.id: p for p in retrieval.catalog_sample}
            listed = tuple(by_id[fact.product_id].model_copy(deep=True) for fact in plan.products
                           if fact.product_id in by_id)
            if len(listed) > 1:
                return listed
        elif len(retrieval.candidates) > 1:
            return tuple(p.model_copy(deep=True) for p in retrieval.candidates)
        return previous_shown


class ConversationPlanner(EvidencePlanner):
    """Per-turn language/quantity from interpretation, facts from the base planner."""
    def __init__(self, understood, previous=None, *, repeat_current_price=False,allow_stock_quantity_disclosure=False,
                 store_facts=()):
        self._understood = understood
        self._store_facts = tuple(store_facts)
        self._meaning = understood.meaning
        self._previous = previous or Selection()
        self._repeat_current_price=repeat_current_price
        self._allow_stock_quantity_disclosure=allow_stock_quantity_disclosure

    def plan(self, inquiry, result, history=None):
        plan = super().plan(inquiry, result, history)
        if plan.resolution == Resolution.BUSINESS_INFO and self._store_facts:
            said = plan.statements[0].text if plan.statements else ""
            if not said or "مش مسجل" in said or "معنديش معلومة" in said or "not recorded" in said.lower():
                # A store fact already given in this conversation answers the follow-up: "للجيزة" after the
                # delivery answer is that same delivery answer, not "nothing recorded".
                carried = next((fact for fact in reversed(self._store_facts)
                                if _topic_overlap(fact, inquiry.text)), self._store_facts[-1])
                if carried:
                    plan = replace(plan, statements=(GroundedStatement(
                        "business_identity", carried,
                        (EvidenceSource("deterministic_template", None, "read_only_safety"),)),))
        if getattr(self._understood, 'model_reply', None):
            plan = replace(plan, model_reply=self._understood.model_reply)
        if declines_selection(inquiry.text):
            reply = ("تمام، نسيب الاختيار ده. لو احتجت أي حاجة أنا موجود." if self._meaning.language == "ar"
                     else "Okay, we'll leave that option. Let me know if you need anything.")
            return replace(plan, intent=E03Intent.OTHER, language=self._meaning.language,
                           resolution=Resolution.SIMPLE_RESPONSE, requires_clarification=False,
                           requested_quantity=None, statements=(GroundedStatement("hard_rule", reply,
                               (EvidenceSource("deterministic_template", None, "read_only_safety"),)),))
        if self._meaning.act == "other":
            return plan
        plan = replace(plan, language=self._meaning.language,
                       requested_quantity=_count_that_is_really_an_option(self._meaning.quantity, plan),
                       intent=(E03Intent.PURCHASE_INTENT if self._meaning.act == "purchase" and not plan.comparison
                               and plan.resolution == Resolution.SINGLE_VARIANT
                               and not is_price_comparison(inquiry.text)
                               and not named_comparison(inquiry.text) else plan.intent),
                       allow_stock_quantity_disclosure=self._allow_stock_quantity_disclosure,
                       comparison_metric=self._meaning.comparison_metric,
                       comparison_alternatives=tuple((key,tuple(values)) for key,values in inquiry.option_alternatives.items()),
                       comparison=self._meaning.act == "compare",reply_script=self._meaning.script,
                       reply_focus=("comparison" if self._meaning.act == "compare" else
                           "purchase" if self._meaning.act == "purchase" else "price" if self._meaning.act == "price" and self._meaning.focus == "discovery"
                           else self._meaning.focus))
        if self._meaning.act == "purchase" and self._meaning.product_handle is not None:
            previous_prices = {v.id:v.effectivePrice for p in self._previous.products for v in p.variants}
            # Earlier observations only determine whether a changed price needs
            # disclosing. All quoted values still come from the fresh plan.
            changed = any(previous_prices.get(v.variant_id) != v.effective_price for v in plan.variants
                          if v.variant_id in plan.matching_variant_ids)
            selections_changed = dict(inquiry.option_values) != dict(self._previous.options)
            plan = replace(plan,show_price=changed or selections_changed or self._repeat_current_price)
        if (plan.resolution == Resolution.SINGLE_VARIANT and not plan.missing_facts
                and not plan.ambiguities and not set(plan.limitations) - {
                    "recorded_observations_not_reservations", "no_stable_snapshot"} and not result.failure):
            variant = next(v for v in plan.variants if v.variant_id in plan.matching_variant_ids)
            # A complete read-only purchase enquiry doesn't need the legacy
            # generic clarification. Selection remains distinct from an order.
            selected = variant.variant_id if variant.inventory == InventoryState.RECORDED_POSITIVE else None
            plan = replace(plan, requires_clarification=False, selected_variant_id=selected)
        if compare_verified_pair(plan) is not None:
            plan = replace(plan,requires_clarification=False,selected_variant_id=None)
        matches=[v for v in plan.variants if v.variant_id in plan.matching_variant_ids]
        if (plan.intent==E03Intent.PURCHASE_INTENT and plan.resolution==Resolution.SINGLE_VARIANT
                and len(plan.products)==len(matches)==1 and not plan.ambiguities and not result.failure
                and not set(plan.limitations)-{"recorded_observations_not_reservations","no_stable_snapshot"}):
            variant=matches[0]
            if (variant.active and variant.parent_active and variant.options_verified
                    and variant.recorded_quantity is not None and plan.requested_quantity is not None
                    and plan.requested_quantity>variant.recorded_quantity):
                plan=replace(plan,requires_review=True,review_reason=ReviewReason.OUT_OF_STOCK_RISK)
        return plan
