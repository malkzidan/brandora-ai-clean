"""Request-local cart reconstruction from customer turns and fresh scoped evidence.

No model-generated identifiers, assistant prose, saved quotes, stock writes or
cross-request cache. The Backend remains authoritative for consumption/versioning.
"""
import re
from dataclasses import replace
from ..layer1 import layer1_intent
from ..nlu import normalize
from ..prompts.templates import t
from ..schemas.suggestions import CanonicalAiResponse, SuggestedItem, SuggestedOrder
from ..schemas.response import E03Intent
from ..pipeline.evidence_planner import Resolution
from ..data.search import search_terms
from ..data.routing import route_current_inquiry
from ..schemas import Intent
from ..schemas.order_draft import is_checkout_confirmation
from .understanding import Selection, rules_meaning



_CANCEL_ORDER = re.compile(r"(?:الغ(?:ي|ى)|الغاء|إلغاء)\s*(?:ال)?(?:اوردر|أوردر|اوردار|order|طلب)|"
                            r"(?:cancel|drop)\s+(?:the\s+)?(?:order|request)")


def draft_action(text):
    original = text
    # Cancelling an order is a real action, so it is recognised before the classifier can
    # file it as an unsupported policy question.
    if _CANCEL_ORDER.search(normalize(text)):
        return 'abandon'
    if layer1_intent(text) is not None:
        return None   # greetings, handoff, catalog / price-filter questions ... never edit the draft
    text = normalize(text)
    discount_request = bool(re.search(r'(?:can i|could i|give me|i want|please).{0,40}discount|discount please|(?:ممكن|عايز|عايزه|عاوز|عاوزه).{0,30}خصم|خصم لو سمحت', text))
    if any(intent in {Intent.GENERAL_INFO, Intent.RETURNS_POLICY} for intent in route_current_inquiry(text).intents) and not discount_request:
        return None
    if re.fullmatch(r'(?:انا )?(?:خلاص )?مش (?:عايز|عايزه|عاوز|عاوزه)(?: خلاص)?', text) \
            or re.fullmatch(r'(?:خلاص |لا خلاص )?مش (?:عايزه|عايز|عاوز|عاوزه|هكمل|اكمل|أكمل)(?: (?:اكمل|أكمل|خلاص|الطلب|الاوردر))?', text) \
            or re.fullmatch(r'بلاش(?: خلاص)?', text):
        return 'abandon'
    if re.fullmatch(r"(?:please )?(?:never ?mind|forget (?:the )?purchase|(?:i )?do not want to buy)|(?:انا )?(?:خلاص )?مش (?:عايز|عايزه|عاوز|عاوزه) اشتري(?: خلاص)?", text):
        return 'abandon'
    # Confirmation is intentionally conservative: a confirmation token only
    # applies when it is clearly directed at the currently presented order.
    # The canonical contract still emits a read-only candidate; Backend remains
    # responsible for any persisted order and owner-review decision.
    if is_checkout_confirmation(original):
        return 'confirm'
    if re.search(r"\b(?:clear|remove) all (?:items|products)\b|امسح كل (?:المنتجات|العناصر)", text):
        return 'clear'
    if re.search(r"\b(?:remove|drop)\b|(?:امسح|شيل|احذف)", text):
        return 'remove'
    if re.search(r"\b(?:replace|instead|change|make it)\b|(?:بدل|غير|خليها|خليهم)", text):
        return 'replace'
    if re.search(r"\b(?:add|also)\b|(?:ضيف|اضف|زود|كمان)", text):
        return 'add'
    if discount_request and not (set(search_terms(text)) - {'خصم', 'discount', 'كميه', 'quantity', 'كمية'}):
        return 'discount'
    if rules_meaning(text, Selection()).act == 'purchase':
        return 'set'
    return 'discount' if discount_request else None


def split_items(text):
    # Conjunctions only split explicit purchase clauses; unresolved clauses veto
    # the whole snapshot rather than dropping a customer's requested line.
    parts = re.split(r"\s+(?:and|و|وكمان)\s+", text, flags=re.I)
    return parts if 1 < len(parts) <= 50 else [text]


class DraftCart:
    def __init__(self):
        self.items = {}
        self.labels = {}
        self.products = {}
        self.invalid = False
        self.ambiguous = False
        # Items the customer has asked for but not finished choosing, in the order they were named:
        # [{"productId": str, "variantId": str | None, "quantity": int | None}]. None is an order line
        # until every part is known. A message that names two products holds two of these.
        self.pending_lines = []
        # A product she asked for while another line was still half-built: named back to her, never silently
        # dropped, and never opened as a second half-built line the replay cannot keep.
        self.deferred = None
        # The half-built line the last question was about: the answer to that question belongs to it, even
        # when the product in view is another line.
        self.asked_line = None
        # A line whose count is above that exact variant's recorded stock, held so the answer can name it.
        self.stock_short = None

    async def seed(self, draft, data, scope, token):
        from fastapi import HTTPException
        from ..schemas.backend import RetrievalStatus
        from ..data.options import variant_options_valid
        for item in draft.items:
            product = await data.get_product_details(item.productId, scope=scope, context_token=token)
            variant = await data.get_variant_details(item.productId, item.variantId, scope=scope, context_token=token)
            for outcome in (product, variant):
                if outcome.status in {RetrievalStatus.AUTHORIZATION_FAILED, RetrievalStatus.SCOPE_MISMATCH}:
                    raise HTTPException(403, 'Backend draft authorization rejected')
            if product.envelope is None or variant.envelope is None:
                self.invalid = True
                return
            parent, selected = product.envelope.data, variant.envelope.data
            if not parent.isActive or not selected.isActive or selected.effectivePrice is None or not variant_options_valid(parent, selected):
                self.invalid = True
                return
            self.items[item.variantId] = SuggestedItem(productId=item.productId, variantId=item.variantId, quantity=item.quantity)
            self.labels[item.variantId] = set(search_terms(parent.name + ' ' + ' '.join(selected.optionValues.values())))
            # The separately attested variant need not be in the embedded first page.
            variants = [v for v in parent.variants if v.id != selected.id] + [selected]
            self.products[parent.id] = parent.model_copy(update={"variants": variants})

    @property
    def pending(self):
        """The first half-built line, so a single-line draft reads exactly as it always did."""
        return self.pending_lines[0] if self.pending_lines else None

    @pending.setter
    def pending(self, value):
        if value is None:
            if self.pending_lines:
                self.pending_lines.pop(0)
        elif self.pending_lines:
            self.pending_lines[0] = value
        else:
            self.pending_lines.append(value)

    def hold(self, product_id, variant_id=None, quantity=None):
        """Hold a half-built line, appending unless the same product is already held."""
        for line in self.pending_lines:
            if str(line.get("productId")) == str(product_id):
                if variant_id is not None:
                    line["variantId"] = variant_id
                if quantity is not None:
                    line["quantity"] = quantity
                return line
        line = {"productId": product_id, "variantId": variant_id, "quantity": quantity}
        self.pending_lines.append(line)
        return line

    def _target(self, text):
        words = set(search_terms(text))
        filler = set(search_terms('remove drop it that one please make change quantity to add replace size color colour شيل امسح دي ده خليها خليهم بدل غير مقاس لون'))
        selectors = {word for word in words - filler if not word.isdigit()}
        scored = [(len(words & label), key) for key, label in self.labels.items() if selectors <= label]
        best = max((score for score, _ in scored), default=0)
        found = [key for score, key in scored if score == best and score > 0]
        if not found and len(self.items) == 1:
            # Pronouns only: a new unrecognized product must not select an old one.
            if not selectors:
                return next(iter(self.items))
        return found[0] if len(found) == 1 else None

    def apply(self, text, turn, action=None):
        # The caller may already know this turn continues a pending purchase ("البيج" answering "which colour?").
        action = action or draft_action(text)
        if action in {'add', 'set'} and self.pending_lines:
            plan = turn.execution.plan
            pending_id = str(self.pending_lines[0].get("productId"))
            new_ids = {str(getattr(product, "product_id", "")) for product in plan.products}
            if new_ids and pending_id not in new_ids:
                # One half-built line at a time: a second product named before the first is finished is said
                # back to her and taken next, instead of opening a line the replay cannot carry.
                name = next((getattr(p, "name", "") for p in (turn.execution.retrieval.candidates or ())
                             if str(getattr(p, "id", "")) in new_ids), None) or ""
                self.deferred = name or None
                return 'deferred'
        if action in {'abandon', 'clear'}:
            self.items.clear(); self.labels.clear(); self.invalid = False; self.pending_lines.clear()
            return action
        # A confirmation refers to the already validated current draft. Do not
        # send a confirmation-only turn back through catalog resolution: it has
        # no new product name or variant for the planner to resolve.
        if action == 'confirm':
            self.invalid = not bool(self.items)
            return action
        if action == 'remove':
            target = self._target(text)
            if target is None:
                self.invalid = True
                self.ambiguous = True
                return None
            self.items.pop(target); self.labels.pop(target)
            return action
        if action is None:
            return None
        if action == 'discount':
            self.invalid = not bool(self.items)
            return action
        if action == 'replace' and len(self.items) > 1 and self._target(text) is None:
            self.invalid = True
            self.ambiguous = True
            return None
        # The variant this turn resolved belongs on the pending line, whatever the plan's resolution says: without
        # it the next turn thinks the size was never chosen and asks for it again.
        selection = getattr(turn.response, "selection", None)
        chosen_variant = getattr(selection, "variantId", None)
        if (self.pending and chosen_variant
                and str(getattr(selection, "productId", "")) == str(self.pending.get("productId"))):
            self.pending["variantId"] = chosen_variant
            for candidate in turn.execution.retrieval.candidates:
                self.products[candidate.id] = candidate
        plan = turn.execution.plan
        matches = [v for v in plan.variants if v.variant_id in plan.matching_variant_ids]
        if (len(plan.products) == 1 and len(matches) != 1
                and plan.resolution in {Resolution.MULTIPLE_VARIANTS, Resolution.CLARIFY, Resolution.MISSING_DETAIL}):
            # "عايزة أطلب شنطة كروشيه": the product is chosen, the colour is not.
            # Hold it as a pending item so the next answer can finish it.
            if action == 'replace':
                # Switching product mid-draft replaces the line being built: the new product is what the
                # customer wants, so the old line does not survive next to it.
                self.items.clear(); self.labels.clear(); self.pending_lines.clear()
            self.hold(plan.products[0].product_id, None, plan.requested_quantity)
            self.invalid = False
            for candidate in turn.execution.retrieval.candidates:
                self.products[candidate.id] = candidate
            return action
        if (turn.execution.retrieval.failure or plan.resolution != Resolution.SINGLE_VARIANT or len(matches) != 1
                or len(plan.products) != 1 or plan.ambiguities or 'partial_catalog_not_globally_unique' in plan.limitations):
            self.invalid = True
            return None
        variant, product = matches[0], plan.products[0]
        if not (variant.active and variant.parent_active and variant.options_verified and variant.effective_price is not None):
            self.invalid = True
            return None
        quantity = plan.requested_quantity
        previous = [key for key, item in self.items.items() if item.productId == product.product_id]
        target = self._target(text) if action == 'replace' else None
        if action == 'replace' and (len(previous) == 1 or target in previous):
            old = previous[0] if len(previous) == 1 else target
            if quantity is None:
                quantity = self.items[old].quantity  # explicitly requested in this scoped history
            self.items.pop(old); self.labels.pop(old)
        elif action == 'replace' and len(self.items) > 1:
            self.invalid = True
            return None
        if action == 'add' and quantity is None:
            # "وعايزة كمان شمعة صويا لافندر": a second line the customer just asked for. The count can follow,
            # so the line starts at one and stays open for the next number she sends.
            quantity = 1
            self.hold(product.product_id, variant.variant_id, None)
        if type(quantity) is not int or not 1 <= quantity <= 100:
            self.invalid = True
            return None
        if action == 'add' and variant.variant_id in self.items:
            quantity += self.items[variant.variant_id].quantity
        if (quantity > 100 or (variant.recorded_quantity is not None and quantity > variant.recorded_quantity)
                or (variant.variant_id not in self.items and len(self.items) >= 50)):
            self.invalid = True
            return None
        self.items[variant.variant_id] = SuggestedItem(productId=product.product_id, variantId=variant.variant_id, quantity=quantity)
        self.labels[variant.variant_id] = set(search_terms(product.name + ' ' + ' '.join(value for _, value in variant.option_values)))
        for candidate in turn.execution.retrieval.candidates:
            self.products[candidate.id] = candidate
        return action


    def absorb(self, text, turn):
        """Finish a pending item from an answer that carries no draft action.

        "الوردي" chooses the variant, "اتنين" sets the quantity; whichever the
        customer sends, the item becomes a real line only when both are known.
        """
        if not self.pending:
            return None
        plan = turn.execution.plan
        matches = [v for v in plan.variants if v.variant_id in plan.matching_variant_ids]
        if (len(matches) == 1 and plan.products and plan.products[0].product_id == self.pending["productId"]
                and plan.resolution == Resolution.SINGLE_VARIANT):
            variant = matches[0]
            if variant.active and variant.parent_active and variant.effective_price is not None:
                self.pending["variantId"] = variant.variant_id
                for candidate in turn.execution.retrieval.candidates:
                    self.products[candidate.id] = candidate
        if not self.pending.get("variantId"):
            # The variant this turn resolved is on the response selection even when the plan came back as a
            # clarification: write it onto the pending line, so the next turn knows the size is chosen.
            selection = getattr(turn.response, "selection", None)
            chosen = getattr(selection, "variantId", None)
            owner = getattr(selection, "productId", None)
            if chosen and owner and str(owner) == str(self.pending.get("productId")):
                self.pending["variantId"] = chosen
                for candidate in turn.execution.retrieval.candidates:
                    self.products[candidate.id] = candidate
        from ..nlu import extract_entities
        quantity = plan.requested_quantity
        if quantity is None:
            quantity = extract_entities(text).quantity
        if quantity is not None and 1 <= quantity <= 100:
            self.pending["quantity"] = quantity
        if self.pending["variantId"] and self.pending["quantity"]:
            product = self.products.get(self.pending["productId"])
            variant = next((v for v in (product.variants if product else []) if v.id == self.pending["variantId"]), None)
            if product is not None and variant is not None:
                self.items[variant.id] = SuggestedItem(productId=product.id, variantId=variant.id,
                                                       quantity=self.pending["quantity"])
                self.labels[variant.id] = set(search_terms(product.name + ' ' + ' '.join(variant.optionValues.values())))
                line = self.pending
                self.pending_lines = [held for held in self.pending_lines if held is not line]
                return "set"
        return None

    def complete_from_context(self, text, turn, known_quantity=None):
        """Build the line when the product in view, one variant and a quantity are all known.

        The variant is the one this turn resolved against the product in view; the quantity is the one the
        customer named, here or earlier. Nothing is invented: with any of the three missing, this returns None.
        """
        plan = turn.execution.plan
        matches = [v for v in plan.variants if v.variant_id in plan.matching_variant_ids]
        if len(plan.products) != 1 or len(matches) != 1 or plan.resolution != Resolution.SINGLE_VARIANT:
            return None
        quantity = plan.requested_quantity if plan.requested_quantity is not None else known_quantity
        if type(quantity) is not int or not 1 <= quantity <= 100:
            return None
        variant, product = matches[0], plan.products[0]
        if not (variant.active and variant.parent_active and variant.effective_price is not None):
            return None
        self.items[variant.variant_id] = SuggestedItem(productId=product.product_id, variantId=variant.variant_id,
                                                       quantity=quantity)
        self.labels[variant.variant_id] = set(search_terms(product.name + ' ' +
                                                          ' '.join(value for _, value in variant.option_values)))
        for candidate in turn.execution.retrieval.candidates:
            self.products[candidate.id] = candidate
        if product.product_id not in self.products:
            self.products[product.product_id] = product
        self.invalid = self.ambiguous = False
        return 'set'

    def selection(self):
        if len(self.items) != 1:
            return None
        item = next(iter(self.items.values()))
        product = self.products.get(item.productId)
        if product is None:
            return None
        variant = next((v for v in product.variants if v.id == item.variantId), None)
        if variant is None:
            return None
        # A line the customer actually asked for: this is the chosen kind of selection, not a shown one.
        return Selection((product,), tuple(variant.optionValues.items()), item.quantity, chosen=True)

    def open_question(self, line, language):
        """The one question that unblocks a half-built line, naming the line it belongs to."""
        product = self.products.get(line.get("productId"))
        name = getattr(product, "name", "") or ""
        if product is not None and line.get("variantId") is None and getattr(product, "options", None):
            key = next(iter(product.options))
            values = [str(value) for value in product.options[key]][:2]
            return (f"تحب أنهي {key} في {name}: " + " ولا ".join(values) + "؟" if language == 'ar'
                    else f"Which {key} for {name}: " + " or ".join(values) + "?")
        if line.get("quantity") is None:
            return (f"محتاج كام قطعة من {name}؟" if language == 'ar' else f"How many of {name}?")
        return None

    def response(self, text, turn, action, complete):
        candidate = None
        # The selection is conversation state for the next turn, so it survives this re-validation even
        # though the E0-3 body deliberately excludes it.
        payload = {**turn.response.model_dump(mode='json'), 'selection': turn.response.selection}
        language = turn.understanding.meaning.language
        if action == 'deferred':
            # One line at a time, said plainly: finish what she started, then take the next product.
            line = self.pending_lines[0] if self.pending_lines else None
            product = self.products.get(line.get("productId")) if line is not None else None
            open_name = getattr(product, "name", "") or ""
            question = self.open_question(line, language) if line is not None else None
            payload['intent'] = E03Intent.OTHER.value
            lead = (f"خلينا نكمل {open_name} الأول، وبعد كده نضيف {self.deferred}."
                    if language == 'ar' else
                    f"Let us finish {open_name} first, then I will add {self.deferred}.")
            payload['reply'] = (lead + " " + question).strip() if question else lead
            payload['orderCandidate'] = None
            return replace(turn, execution=replace(turn.execution, response=CanonicalAiResponse.model_validate(payload)))
        if action in {'abandon', 'clear'}:
            candidate = SuggestedOrder(items=[], abandoned=action == 'abandon')
            payload['intent'] = E03Intent.OTHER.value
            if not self.items and _CANCEL_ORDER.search(normalize(text)):
                # Nothing selected: cancelling an order is the owner's call, so say that plainly.
                payload['reply'] = ('مفيش طلب مفتوح عندي ألغيه. لو فيه طلب مسجل وعايزة تلغيه، ابعتيلي رقمه وأنا أراجعه مع صاحب المحل.'
                                    if turn.understanding.meaning.language == 'ar' else
                                    'There is no open order here for me to cancel. If you have a registered order you want cancelled, send me its number and I will check it with the owner.')
            else:
                payload['reply'] = ('تمام، نسيب الاختيار ده ونمسح مسودة الاختيارات فقط؛ لم يتم تغيير أي طلب فعلي.' if turn.understanding.meaning.language == 'ar'
                                    else 'The draft selection is cleared; no actual order was changed.')
        elif action is not None and complete and not self.invalid:
            discount = text[:500] if re.search(r'discount|خصم|تخفيض', normalize(text)) else None
            # A confirmation is not a new order candidate: the draft the Backend already holds is the order,
            # and restating the cart as a candidate would replace that draft with a stripped copy.
            candidate = None if action == 'confirm' else SuggestedOrder(items=list(self.items.values()),
                                                                        discountRequest=discount)
            payload['intent'] = E03Intent.PURCHASE_INTENT.value
            if action == 'confirm':
                payload['reply'] = ('هراجع تفاصيل الطلب قبل تسجيله؛ تأكيد الاستلام بيكون بعد نتيجة المتجر.'
                                    if turn.understanding.meaning.language == 'ar' else
                                    'I will check the order details before registration; creation must be confirmed by the store Backend.')
            elif action in {'remove', 'discount'}:
                payload['reply'] = ('تم تحديث مسودة الاختيارات فقط؛ أي خصم يحتاج موافقة المالك ولم يتم تغيير سعر أو طلب فعلي.'
                                    if turn.understanding.meaning.language == 'ar' else
                                    'Only the draft selection is updated. Discounts need owner approval; no price or actual order was changed.')
        elif action is not None:
            clarification = ('ممكن توضحلي أنهي منتج وكام قطعة؟' if turn.understanding.meaning.language == 'ar'
                                else 'Which product, and how many?')
            if action == 'confirm' and not self.items and not self.ambiguous and self.pending:
                # A confirm while a line is half-built is a confirm of that line: ask for the one field it is
                # missing instead of answering "تحت أمرك" as if no order existed.
                product = self.products.get(self.pending.get("productId"))
                missing_option = self.pending.get("variantId") is None
                if missing_option and product is not None and getattr(product, "options", None):
                    key = next(iter(product.options))
                    values = [str(value) for value in product.options[key]][:2]
                    question = (f"تحب أنهي {key}: " + " ولا ".join(values) + "؟") if values else f"تحب أنهي {key}؟"
                    payload['intent'] = E03Intent.OTHER.value
                    payload['reply'] = 'تمام، لسه محتاجين ' + str(key) + ' الأول. ' + question
                elif not missing_option:
                    payload['intent'] = E03Intent.OTHER.value
                    payload['reply'] = 'تمام، لسه محتاجين الكمية الأول. محتاج كام قطعة؟'
                else:
                    payload['intent'] = E03Intent.OTHER.value
                    payload['reply'] = 'تمام، لسه محتاجين نكمل تفاصيل الطلب الأول. تحب نكمل؟'
            elif action == 'confirm' and not self.items and complete and not self.ambiguous:
                payload['intent'] = E03Intent.OTHER.value
                # A plain "تمام" is an acknowledgement, not an attempt to confirm an order that does not exist.
                from ..layer1 import closing_kind
                from ..nlu import is_pure_confirmation
                if closing_kind(text) is not None or is_pure_confirmation(text):
                    payload['reply'] = ('تمام، تحت أمرك. لو حبيت تسأل عن حاجة أو تبدأ طلب أنا موجود.'
                                        if language == 'ar' else
                                        "Sure, I'm here if you want to ask about something or start an order.")
                else:
                    payload['reply'] = t(language, 'NO_DRAFT')
            elif self.ambiguous or not complete:
                payload['reply'] = clarification
            # otherwise the plan's own reply already asks for the missing colour / quantity or explains the result
        # An item still being chosen is not a candidate: an empty draft must never look like an order.
        # An explicit clear/remove must still say "empty cart" on the wire; an item still
        # being chosen must not look like one.
        if self.pending_lines and self.items and not self.invalid and action not in {'clear', 'abandon', 'remove'}:
            # A line was completed while another product is still half-built: the open line is the next
            # question, so the customer is never told about an order that silently lost a product.
            line = self.pending_lines[0]
            question = self.open_question(line, language)
            if question is not None:
                self.asked_line = line
                reply = (payload.get('reply') or '').rstrip()
                # The question that names its line replaces the generic one instead of following it.
                for generic in ("محتاج كام قطعة؟", "How many would you like?"):
                    if question != generic and reply.endswith(generic):
                        reply = reply[:-len(generic)].rstrip()
                payload['intent'] = E03Intent.PURCHASE_INTENT.value
                payload['reply'] = (reply + " " + question).strip()
        empty_allowed = action in {'clear', 'remove', 'abandon'}
        payload['orderCandidate'] = (candidate.model_dump(mode='json')
                                     if candidate is not None and (candidate.items or empty_allowed) else None)
        return replace(turn, execution=replace(turn.execution, response=CanonicalAiResponse.model_validate(payload)))
