def _already_asked(reply, question):
    """True when the reply already asks what this question asks, by its option word."""
    from ..nlu import normalize
    said, asked = normalize(reply or ""), normalize(question or "")
    # The markers are normalized too: normalize() rewrites ة to ه, so a raw "كام قطعة" never matched the
    # normalized reply and this guard silently never fired - which is how one message asked the count twice.
    for marker in ("اللون", "لون", "المقاس", "مقاس", "الكمية", "كام قطعة", "الرائحة", "رائحة"):
        marker = normalize(marker)
        if marker and marker in asked and marker in said:
            return True
    return False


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
from ..data.search import names_its_own_subject, search_terms
from ..data.routing import route_current_inquiry
from ..schemas import Intent
from ..schemas.order_draft import is_checkout_confirmation
from .understanding import Selection, rules_meaning



def answers_the_line_in_view(text, product=None):
    """Whether this message is about the product in view, not a subject of its own.

    "عايزة أطلبها", "الاخضر", "2" and "بكام؟" refer to the line the conversation is on. "هل عندكم قمصان؟"
    brings a subject of its own - a product the store may not have - and answering it with the line's count
    question answers a question she never asked, whatever the plan said about the search. A message that names
    its own subject is still about the line when the subject it names is the product in view ("عايزة أطلب مكرمية
    بوهو قطن بعقد زخرفية" for that same product): then the hold builds the line she asked for.
    """
    if not names_its_own_subject(text or ""):
        return True
    if product is None:
        return False
    said = {term for term in search_terms(text or "") if len(term) >= 3}
    name = {term for term in search_terms(str(getattr(product, "name", "") or "")) if len(term) >= 3}
    shared = said & name
    if not shared:
        return False
    # One shared word is not the product: "مكرمية" is in five names, and "عايزة مكرمية تانية" asks for another
    # one. Two shared words, or the whole name said, is the line in view.
    return len(shared) >= 2 or len(name) <= 1 or shared == name


# "ابعتلي تأكيد الطلب" is a customer confirming the order, not asking to look at it: the same sentence family as
# "تمام كده؟". Without it the completed order sat at a summary and was never registered.
_CONFIRM_THE_ORDER = re.compile(r"(?:ابعتلي|ابعتلى|ابعتها|هات|عايز|عاوز|أكد|اكد|أكدي|اكدي)\s*(?:لي|لى)?\s*"
                                r"(?:تأكيد|تاكيد)\s*(?:ال)?(?:طلب|أوردر|اوردر|order)|"
                                r"(?:confirm|place|create)\s+(?:the\s+)?order", re.I)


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
    # "تمام كده؟" is a person checking before she commits, and it is more of a yes than a bare "تمام". The
    # question mark stopped the confirm action, so the yes was read as a question and the order never moved.
    if (is_checkout_confirmation(original) or is_checkout_confirmation(re.sub(r"[\s؟?]+$", "", original or ""))
            or _CONFIRM_THE_ORDER.search(normalize(original))):
        return 'confirm'
    if re.search(r"\b(?:clear|remove) all (?:items|products)\b|امسح كل (?:المنتجات|العناصر)", text):
        return 'clear'
    if re.search(r"\b(?:remove|drop)\b|(?:امسح|شيل|احذف)|(?:الغى|الغي|ألغي|الغيه|الغيها|الغيهم|الغوا|"
                 r"استنى الغي|بلاش|cancel)\b", text):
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


_NOT_A_PRODUCT_START = {
    'شكرا', 'كمان', 'لو', 'انا', 'انت', 'انتي', 'بعد', 'قبل', 'بس', 'برضه', 'ده', 'دي', 'دول', 'هو', 'هي',
    'ممكن', 'عايز', 'عايزه', 'عاوز', 'عاوزه', 'هاخد', 'مش', 'لا', 'اه', 'ايوه', 'تمام', 'خلاص', 'كده',
    'وكده', 'بكام', 'فين', 'ازاي', 'امتى', 'ليه', 'يعني', 'please', 'and', 'also',
    # Quantities and fillers that merely start with the conjunction letter.
    'واحدة', 'واحده', 'اتنين', 'تلاتة', 'تلاته', 'اربعة', 'خمسة', 'عشرة', 'نفسه', 'نفسها', 'بس',
}


def split_items(text):
    # Conjunctions only split explicit purchase clauses; unresolved clauses veto
    # the whole snapshot rather than dropping a customer's requested line.
    parts = re.split(r"\s+(?:and|و|وكمان)\s+", text, flags=re.I)
    if len(parts) == 1:
        # Arabic attaches the conjunction: "و شنطة" and "وشنطة" are the same sentence. Split before a word
        # that reads like another product, never before a function word ("وشكرا", "وكمان").
        pieces = re.split(r"\s+و(?=[\u0600-\u06FF]{3,})", text)
        if len(pieces) > 1 and all(
                # The conjunction is consumed by the split, so the first word is checked both with it and
                # without it: "واحدة" must not read as a product.
                (index == 0 or (piece.split()[0] not in _NOT_A_PRODUCT_START
                                and 'و' + piece.split()[0] not in _NOT_A_PRODUCT_START))
                for index, piece in enumerate(pieces) if piece.split()):
            parts = pieces
    return parts if 1 < len(parts) <= 50 else [text]


def _quantity_or_none(quantity, product):
    """A number that is one of the product's declared options is that option, never a quantity.

    "تمام 18" picks size 18 on a bracelet whose sizes are 16 and 18; it does not order eighteen bracelets, and
    reading it as a count produced a false out-of-stock against a stock of 3.
    """
    if quantity is None or product is None:
        return quantity
    declared = set()
    for entry in (getattr(product, "declared_options", ()) or ()):
        values = entry[1] if isinstance(entry, tuple) and len(entry) > 1 else ()
        for value in (values or ()):
            declared |= set(re.findall(r"\d+", normalize(str(value))))
    for values in (getattr(product, "options", None) or {}).values():
        for value in (values or ()):
            declared |= set(re.findall(r"\d+", normalize(str(value))))
    return None if str(quantity) in declared else quantity


# The one definition of "she asked for a total". Two regexes for this question existed, one here and one in the
# bill branch, and the phrase customers use most - "كام بقى", which normalises to "كام بقي" - matched only this
# one. Everything that needs to know whether a turn asks for a total asks this.
TOTAL_ASK = re.compile(
    # THE one definition of "she asked for the total": the cart's composition and the bill branch in
    # conversation_api both read this, because two definitions of the same question drifted apart and the
    # phrase she uses most ("كام بقى", normalised to "كام بقي") matched only one of them.
    r"(?:كام|بكام|بكم)\s+(?:بقي|بقى|بقا|بقه|دلوقتي|دلوقت|الكل|الاتنين|الاثنين|مع بعض)"
    r"|(?:بقي|بقى|بقا|يبقي|يبقى)\s*(?:كام|بكام|بكم)"
    r"|(?:الاتنين|الاثنين|مع بعض)\s*(?:كام|بكام)"
    r"|(?:ال)?(?:إجمالي|اجمالي)"
    r"|(?:ال)?(?:فاتوره|فاتورة)"
    r"|احسبلي|احسب\s*لي"
    r"|(?:اكتبلي|اكتبلى|اكتب|اعملي|اعمللي|هات|وريني)\s*(?:لي|لى|ليا)?\s*(?:ال)?(?:حساب|فاتوره|فاتورة)"
    r"|(?:ال)?حساب(?:ي)?\s*(?:كام|بكام)"
    r"|\btotal\b|\bbill\b", re.I)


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
        # dropped, and taken as soon as the open line is finished.
        self.deferred = None
        self.removal_note = None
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

    def hold(self, product_id, variant_id=None, quantity=None, name=None):
        """Hold a half-built line, appending unless the same product is already held."""
        for line in self.pending_lines:
            if str(line.get("productId")) == str(product_id):
                if variant_id is not None:
                    line["variantId"] = variant_id
                if quantity is not None:
                    line["quantity"] = quantity
                if name:
                    line["name"] = name
                return line
        line = {"productId": product_id, "variantId": variant_id, "quantity": quantity, "name": name}
        self.pending_lines.append(line)
        return line

    def _target(self, text):
        words = set(search_terms(text))
        filler = set(search_terms('remove drop it that one please make change quantity to add replace size color colour '
                                  'شيل شيله شيلها شيلهم شيلوها امسح امسحه امسحها احذف احذفها دي ده خليها خليهم بدل غير مقاس لون'))
        selectors = {word for word in words - filler if not word.isdigit()}
        scored = [(len(words & label), key) for key, label in self.labels.items() if selectors <= label]
        best = max((score for score, _ in scored), default=0)
        found = [key for score, key in scored if score == best and score > 0]
        if not found and len(self.items) == 1:
            # Pronouns only: a new unrecognized product must not select an old one.
            if not selectors:
                return next(iter(self.items))
        return found[0] if len(found) == 1 else None

    def apply(self, text, turn, action=None, defer=False):
        # The caller may already know this turn continues a pending purchase ("البيج" answering "which colour?").
        action = action or draft_action(text)
        if defer and action in {'add', 'set'} and self.pending_lines:
            plan = turn.execution.plan
            pending_id = str(self.pending_lines[0].get("productId"))
            new_ids = {str(getattr(product, "product_id", "")) for product in plan.products}
            if new_ids and pending_id not in new_ids:
                # One half-built line at a time: a second product named in the same message is said back to her
                # and taken next, instead of opening a line the replay cannot carry.
                _open_id = str(self.pending_lines[0].get("productId"))
                name = next((getattr(p, "name", "") for p in (turn.execution.retrieval.candidates or ())
                             if str(getattr(p, "id", "")) in new_ids and str(getattr(p, "id", "")) != _open_id), None) or ""
                if name and normalize(name) == normalize(self.line_name(self.pending_lines[0])):
                    # The "next" product is the line already open: there is nothing to defer, and saying the
                    # same name twice in one sentence reads as two of the same thing in the order.
                    self.deferred = None
                    self.deferred_line = None
                    return None
                self.deferred = name or None
                deferred_id = next((pid for pid in new_ids if pid == str(self.pending_lines[0].get("productId")) is False), None)
                self.deferred_line = (next(iter(new_ids)), name) if new_ids else None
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
                # Nothing in the order matches: if the product is the line still being built, say the order
                # is empty and ask what that line is missing - never "which product and how many?".
                spoken = normalize(text)
                for line in self.pending_lines:
                    product = self.products.get(line.get("productId"))
                    words = [word for word in re.findall(
                                 r"[\w\u0600-\u06FF]+",
                                 normalize(getattr(product, "name", "") or line.get("name") or ""))
                             if len(word) >= 3]
                    if words and any(word in spoken for word in words):
                        # She is dropping the line that is still being built. Drop it and take the product that
                        # was waiting next, instead of answering that the order is empty: an item she named must
                        # not disappear because it was half-built when she changed her mind.
                        self.pending_lines = [held for held in self.pending_lines if held is not line]
                        self.removed_name = getattr(product, "name", "") or line.get("name") or ""
                        waiting = getattr(self, "deferred_line", None)
                        if waiting is not None:
                            self.hold(waiting[0], None, None, waiting[1])
                            self.deferred_line = None
                            self.deferred = None
                        self.invalid = False
                        return 'remove'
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
            _held_name = getattr(plan.products[0], "name", None) or next(
                (getattr(candidate, "name", None) for candidate in (turn.execution.retrieval.candidates or ())
                 if str(getattr(candidate, "id", "")) == str(plan.products[0].product_id)), None)
            # One rule for every number that could become a count: a number that matches one of this product's
            # declared options is that option, not a quantity. "تمام 18" picks size 18 and does not order
            # eighteen bracelets. The same function decides it here, on the single-variant path and in the
            # checkout state, so no entry point can read an option value as a count.
            _hold_qty = _quantity_or_none(plan.requested_quantity, plan.products[0])
            self.hold(plan.products[0].product_id, None, _hold_qty, _held_name)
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
        _qty_product = (plan.products[0] if plan.products else
                        (self.products.get(self.pending.get("productId")) if self.pending else None))
        quantity = _quantity_or_none(plan.requested_quantity, _qty_product)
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
            self.hold(product.product_id, variant.variant_id, None, product.name)
        if quantity is None and action != 'add':
            # The variant is chosen and the count is not. That is a line with one field still open, not a failed
            # turn: holding it here is what stops "كام بقى" answering "مفيش حاجة في الطلب لسه" after she picked
            # the beige bracelet, and it lets the count question come from the line itself.
            self.hold(product.product_id, variant.variant_id, None, product.name)
            self.invalid = False
            for candidate in turn.execution.retrieval.candidates:
                self.products[candidate.id] = candidate
            return 'set'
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
        quantity = _quantity_or_none(plan.requested_quantity, plan.products[0] if plan.products else None)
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
        quantity = _quantity_or_none(
            plan.requested_quantity if plan.requested_quantity is not None else known_quantity,
            plan.products[0] if plan.products else None)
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

    def line_name(self, line):
        """The name of a pending line: the catalog product when it is loaded, else the name it was held with."""
        if not line:
            return ""
        product = self.products.get(line.get("productId"))
        return (getattr(product, "name", "") or "") or (line.get("name") or "")

    def open_question(self, line, language):
        """The one question that unblocks a half-built line, naming the line it belongs to."""
        product = self.products.get(line.get("productId"))
        name = getattr(product, "name", "") or line.get("name") or ""
        if product is not None and line.get("variantId") is None and getattr(product, "options", None):
            key = next(iter(product.options))
            values = [str(value) for value in product.options[key]][:2]
            return (f"تحب أنهي {key} في {name}: " + " ولا ".join(values) + "؟" if language == 'ar'
                    else f"Which {key} for {name}: " + " or ".join(values) + "?")
        if line.get("quantity") is None:
            # Name the variant too when one is chosen: "من علاقة نبات مكرمية" alone leaves out the colour she
            # just picked, and the sentence then reads as if the choice was not kept.
            _variant = next((v for v in (getattr(product, "variants", ()) or ())
                             if str(getattr(v, "id", "")) == str(line.get("variantId"))), None)
            _label = ""
            if _variant is not None:
                _values = [str(value) for value in (getattr(_variant, "optionValues", {}) or {}).values()]
                _label = (" (" + " / ".join(_values) + ")") if _values else ""
            return (f"محتاج كام قطعة من {name}{_label}؟" if language == 'ar'
                    else f"How many of {name}{_label}?")
        return None

    def response(self, text, turn, action, complete):
        candidate = None
        # The selection is conversation state for the next turn, so it survives this re-validation even
        # though the E0-3 body deliberately excludes it.
        payload = {**turn.response.model_dump(mode='json'), 'selection': turn.response.selection}
        language = turn.understanding.meaning.language
        if (getattr(self, "held_from_selection", False) and self.pending_lines
                and self.pending_lines[0].get("variantId")
                and answers_the_line_in_view(text, self.products.get(self.pending_lines[0].get("productId")))):
            # The line came from the Backend's selection, not from a catalogue search. When the plan answers a
            # pronoun phrase with a failed search or a "which product" question, that answer is wrong for this
            # turn: the line is in view and the count is what it still needs.
            _said = payload.get('reply') or ""
            if not _said.strip() or re.search(r"مش لاقي|not find|couldn.t find|ممكن توضحلي|تقصد أنهي منتج", _said):
                _line = self.pending_lines[0]
                _question = self.open_question(_line, language)
                payload['intent'] = E03Intent.PURCHASE_INTENT.value
                payload['orderCandidate'] = None
                payload['reply'] = _question or ('محتاج كام قطعة؟' if language == 'ar' else 'How many would you like?')
                payload['selection'] = {'productId': str(_line.get("productId")),
                                        'variantId': str(_line.get("variantId"))}
                return replace(turn, execution=replace(turn.execution,
                                                       response=CanonicalAiResponse.model_validate(payload)))
        _total_ask = TOTAL_ASK.search(normalize(text or ""))
        if _total_ask and not self.items and not self.pending_lines:
            # The bill branch in conversation_api owns every total question, and it prices a line that is in the
            # cart - a counted line or a half-built one. With neither, there is nothing to price, and this is the
            # only honest sentence left: the order is empty. It is not a second total answer, it is the answer for
            # the state the bill cannot price. The bill branch overrides it whenever a line exists.
            payload['intent'] = E03Intent.OTHER.value
            # Never "مفيش إجمالي لسه": an empty order is said as an empty order, and the next step is asked.
            payload['reply'] = ('مفيش حاجة في الطلب لسه. تحبي نبدأ بإيه؟' if language == 'ar'
                                else 'There is nothing in your order yet. What would you like to start with?')
            payload['orderCandidate'] = None
            return replace(turn, execution=replace(turn.execution, response=CanonicalAiResponse.model_validate(payload)))
        if action == 'remove' and not self.items and not self.pending_lines:
            # Nothing is in the order and nothing is half-built: say that, instead of asking which product
            # and how many as if a line existed.
            payload['intent'] = E03Intent.OTHER.value
            payload['reply'] = ('مفيش حاجة في الطلب تتشال لسه. تحبي نبدأ من الأول؟' if language == 'ar'
                                else 'There is nothing in your order to remove yet. Shall we start again?')
            payload['orderCandidate'] = None
            return replace(turn, execution=replace(turn.execution, response=CanonicalAiResponse.model_validate(payload)))
        if action == 'remove' and getattr(self, "removed_name", None):
            line = self.pending_lines[0] if self.pending_lines else None
            question = self.open_question(line, language) if line is not None else None
            payload['intent'] = E03Intent.OTHER.value
            lead = (("شيلنا " + self.removed_name + " من الطلب.") if language == 'ar'
                    else ("Removed " + self.removed_name + " from your order."))
            tail = (("نكمل " + (self.line_name(line) or "") + "؟")
                    if language == 'ar' and line is not None and not question else "")
            payload['reply'] = " ".join(part for part in (lead, tail, question) if part).strip()
            payload['orderCandidate'] = None
            self.removed_name = None
            return replace(turn, execution=replace(turn.execution, response=CanonicalAiResponse.model_validate(payload)))
        if action == 'remove' and getattr(self, "removal_note", None) == 'empty':
            line = self.pending_lines[0] if self.pending_lines else None
            question = self.open_question(line, language) if line is not None else None
            payload['intent'] = E03Intent.OTHER.value
            lead = ("مفيش حاجة في الطلب تتشال." if language == 'ar'
                    else "There is nothing in the order yet to remove.")
            payload['reply'] = (lead + (". " + question if question else ".")).strip()
            payload['orderCandidate'] = None
            self.removal_note = None
            return replace(turn, execution=replace(turn.execution, response=CanonicalAiResponse.model_validate(payload)))
        if action == 'deferred':
            # One line at a time, said plainly: finish what she started, then take the next product.
            line = self.pending_lines[0] if self.pending_lines else None
            product = self.products.get(line.get("productId")) if line is not None else None
            open_name = getattr(product, "name", "") or ""
            question = self.open_question(line, language) if line is not None else None
            payload['intent'] = E03Intent.OTHER.value
            _next_name = self.deferred
            if _next_name and normalize(str(_next_name)) == normalize(open_name):
                _next_name = None
            lead = (f"خلينا نكمل {open_name} الأول، وبعد كده نضيف {_next_name}."
                    if language == 'ar' and _next_name else
                    f"Let us finish {open_name} first, then I will add {_next_name}."
                    if _next_name else
                    f"خلينا نكمل {open_name} الأول." if language == 'ar' else f"Let us finish {open_name} first.")
            # The turn's own reply may already ask for what this line is missing: appending it again asks the
            # same question twice in one message.
            if question and _already_asked(payload.get('reply') or "", question):
                question = None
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
                    # The line being built is named, with the colour already chosen: a bare "محتاج كام قطعة؟"
                    # leaves her guessing which item and reads as if the colour had been dropped.
                    _variant = next((v for v in (getattr(product, "variants", ()) or ())
                                     if str(getattr(v, "id", "")) == str(self.pending.get("variantId") or "")), None)
                    _values = [str(value) for value in (getattr(_variant, "optionValues", {}) or {}).values()]
                    _label = (" (" + " / ".join(_values) + ")") if _values else ""
                    _name = getattr(product, "name", "") or ""
                    payload['reply'] = ('تمام، لسه محتاجين الكمية الأول. '
                                        + (f"محتاج كام قطعة من {_name}{_label}؟" if _name else "محتاج كام قطعة؟")
                                        if language == 'ar' else
                                        'Sure, we still need the quantity. '
                                        + (f"How many of {_name}{_label}?" if _name else "How many would you like?"))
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
                # A partial history is not a reason to ask which product when the plan already resolved one:
                # that is what turned "عايزة أطلب علاقة نبات" into "ممكن توضحلي أنهي منتج" on a partial page.
                _plan_products = tuple(getattr(getattr(turn, "execution", None), "plan", None).products or ())
                _pid = str(getattr(_plan_products[0], "product_id", "")) if len(_plan_products) == 1 else ""
                _named = self.products.get(_pid) if _pid else None
                if _named is None and _pid:
                    _named = next((candidate for candidate in (getattr(getattr(turn, "execution", None),
                                                                       "retrieval", None).candidates or ())
                                   if str(getattr(candidate, "id", "")) == _pid), None)
                _carried_variant = next((variant for variant in (getattr(_named, "variants", ()) or ())
                                         if str(getattr(variant, "id", "")) == str((self.pending or {}).get("variantId") or "")),
                                        None) if _named is not None else None
                if _named is not None:
                    _options = {} if _carried_variant is not None else (getattr(_named, "options", None) or {})
                    if _options:
                        _key = next(iter(_options))
                        _values = [str(v) for v in _options[_key]][:2]
                        payload['reply'] = (f"{_named.name}: تحب أنهي {_key} يناسبك أكتر: " + " ولا ".join(_values) + "؟"
                                            if language == 'ar' else
                                            f"{_named.name}: which {_key} would you like: " + " or ".join(_values) + "?")
                    else:
                        # The colour she already picked belongs in the question: leaving it out reads as if
                        # the choice was dropped, and she has to say it again.
                        _values = [str(value) for value in (getattr(_carried_variant, "optionValues", {}) or {}).values()]
                        _label = (" (" + " / ".join(_values) + ")") if _values else ""
                        payload['reply'] = (f"محتاج كام قطعة من {_named.name}{_label}؟" if language == 'ar'
                                            else f"How many of {_named.name}{_label} would you like?")
                    payload['selection'] = {'productId': str(_named.id),
                                            'variantId': (str(_carried_variant.id) if _carried_variant is not None else None)}
                else:
                    payload['reply'] = clarification
        # An item still being chosen is not a candidate: an empty draft must never look like an order.
        # An explicit clear/remove must still say "empty cart" on the wire; an item still
        # being chosen must not look like one.
        if self.pending_lines and self.items and not self.invalid and action not in {'clear', 'abandon', 'remove'}:
            # A line was completed while another product is still half-built: the open line is the next
            # question, so the customer is never told about an order that silently lost a product.
            line = self.pending_lines[0]
            question = self.open_question(line, language)
            # The question must belong to the product this reply priced. When the sentence answered another
            # product, naming this line asks her for a count of something the reply never mentioned - one
            # sentence, two products - so the count is asked with no name at all and this line is asked about on
            # its own turn.
            _sel_now = payload.get('selection')
            _answered_pid = (str(getattr(_sel_now, "productId", "") or "")
                             if _sel_now is not None and not isinstance(_sel_now, dict)
                             else str((_sel_now or {}).get('productId') or ""))
            _line_pid = str(line.get('productId') or "")
            if question is not None and _answered_pid and _line_pid and _answered_pid != _line_pid:
                question = ('محتاج كام قطعة؟' if language == 'ar' else 'How many would you like?')
            if question is not None:
                self.asked_line = line
                reply = (payload.get('reply') or '').rstrip()
                # The question that names its line replaces the generic one instead of following it.
                # Any generic question the named one supersedes goes, wherever it sits in the reply: the
                # named question asks the same thing and adds which line it is about.
                if "كام قطعة" in question or "How many" in question:
                    reply = re.sub(r"(?:محتاج\s+)?كام قطعة\؟", "", reply)
                    reply = re.sub(r"How many would you like\?", "", reply)
                reply = re.sub(r"\s{2,}", " ", reply).strip()
                # The generic option question is replaced the same way: it asks the same thing without naming
                # the line, and asking twice in one message reads like a bot.
                reply = re.sub(r"(?:تحب|تحبي) أنهي [^.؟?]*يناسبك أكتر\؟", "", reply)
                # Removing the generic question can leave the word that introduced it ("... جنيه. تحب").
                reply = re.sub(r"(?:تحب|تحبي)\s*$", "", reply).strip()
                reply = re.sub(r"Which [^.??]*would you like\?", "", reply).strip()
                reply = re.sub(r"\s{2,}", " ", reply).strip()
                payload['intent'] = E03Intent.PURCHASE_INTENT.value
                payload['reply'] = (reply + " " + question).strip()
        empty_allowed = action in {'clear', 'remove', 'abandon'}
        payload['orderCandidate'] = (candidate.model_dump(mode='json')
                                     if candidate is not None and (candidate.items or empty_allowed) else None)
        return replace(turn, execution=replace(turn.execution, response=CanonicalAiResponse.model_validate(payload)))
