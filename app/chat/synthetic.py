"""Synthetic six-tool Backend transport. This module cannot make network calls."""
from copy import deepcopy
import json
import re
from uuid import UUID

import httpx

from ..clients.backend_client import BackendClient
from ..data.backend import BackendDataAccess
from ..schemas.backend import ExpectedScope


def identifier(group, number):
    return str(UUID(f"{group:08d}-0000-4000-8000-{number:012d}"))


def page(items, limit=20, offset=0):
    end = offset + limit
    return {"items": deepcopy(items[offset:end]), "pagination": {
        "limit": limit, "offset": offset, "totalCount": len(items),
        "hasMore": end < len(items), "nextOffset": end if end < len(items) else None}}


def catalog(business=1):
    bid, pid = identifier(1, business), identifier(4, business * 10)
    variants = []
    for i, (color, size, price, stock, active) in enumerate([
            ("Black", "M", "250.00", 5, True), ("Black", "L", "275.00", 4, True),
            ("White", "L", "285.00", 8, True), ("White", "M", "225.00", None, True),
            ("Blue", "M", "0.00", 0, True), ("Blue", "L", "205.00", 9, False)]):
        variants.append({"id": identifier(5, business * 100 + i), "businessId": bid,
                         "catalogItemId": pid, "optionValues": {"color": color, "size": size},
                         "unitPrice": price, "effectivePrice": price, "trackInventory": stock is not None,
                         "stockQuantity": stock, "isActive": active})
    primary = {"id": pid, "businessId": bid, "name": "تيشيرت قطن Cotton T-Shirt",
               "description": "Synthetic demonstration product", "basePrice": "200.00",
               "options": {"color": ["Black", "White", "Blue"], "size": ["M", "L"]},
               "attributes": {}, "isActive": True, "isSellable": True,
               "variants": variants, "variantsPagination": page(variants)["pagination"]}
    cap = deepcopy(primary)
    cap.update(id=identifier(4, business * 10 + 1), name="كاب Cap", basePrice=None, options={}, isSellable=False)
    cap["variants"] = [{"id": identifier(5, business * 100 + 10), "businessId": bid,
                        "catalogItemId": cap["id"], "optionValues": {}, "unitPrice": None,
                        "effectivePrice": None, "trackInventory": False, "stockQuantity": None, "isActive": True}]
    cap["variantsPagination"] = page(cap["variants"])["pagination"]
    return [primary, cap]


# The Backend's confirmation allowlist as the contract records it (schemas/order_draft.CONFIRMATION_PHRASES),
# plus the loose form: yes-words and filler around an explicit confirm verb. Copied here as data rather than
# imported so the harness reads the same list the AI does and a phrase the AI treats as a yes is exercised.
from ..schemas.order_draft import CONFIRMATION_PHRASES as PHRASES


def _phrase_ok(text):
    """The Backend's confirmation check, as customer-checkout.service.ts applies it.

    Copied from the Backend's rule rather than from the AI's mirror of it: a harness that reads the AI's own
    check can only ever agree with the AI. A question is not a yes, and an exact phrase is a yes.
    """
    cleaned = re.sub(r"[.!،؟?]", "", (text or "").strip().lower()).strip()
    if not cleaned or (text or "").strip().endswith(("?", "؟")):
        return False
    if cleaned in PHRASES:
        return True
    tokens = cleaned.split()
    verbs = {"اكد", "أكد", "اكدي", "تأكيد", "confirm", "موافق"}
    filler = {"الطلب", "الاوردر", "الأوردر", "order", "the", "it"}
    yes = {"نعم", "ايوه", "أيوه", "تمام", "yes", "ok", "اه"}
    return any(t in verbs for t in tokens) and all(t in verbs | filler | yes for t in tokens)


class SyntheticBackend:
    """Instance-owned mutable fixtures support offline stock-change testing only."""
    def __init__(self):
        self.products = {i: catalog(i) for i in (1, 2)}
        self.business_info = {i: {"business": {"id": identifier(1, i), "name": f"Synthetic shop {i}"}} for i in (1, 2)}
        self.calls = []
        self.status_code = None
        # Order drafts and confirmed orders, so the offline path can exercise the whole checkout.
        self.order_drafts = {}
        self.orders = []
        # The customer's current message, set by the harness on each turn: the Backend's confirmation check reads
        # the words the customer actually sent, and a harness that skipped that check turned every refusal into a
        # created order (a green that meant nothing on the live stack).
        self.current_message = None

    def scope(self, business=1, customer=1):
        if business not in (1, 2) or customer not in (1, 2):
            raise ValueError("Choose synthetic business/customer 1 or 2")
        return ExpectedScope(business_id=identifier(1, business), customer_id=identifier(2, customer),
                             conversation_id=identifier(3, business * 10 + customer))

    def data(self):
        return BackendDataAccess(BackendClient("https://synthetic.invalid", "synthetic-service",
                                              transport=httpx.MockTransport(self._handle)))

    def token(self, scope):
        return f"synthetic:{scope.business_id}:{scope.customer_id}:{scope.conversation_id}"

    def _handle(self, request):
        if self.status_code:
            return httpx.Response(self.status_code)
        payload = json.loads(request.content)
        tool, args = payload["tool"], payload["arguments"]
        token = request.headers.get("X-AI-Context", "")
        selected = next((i for i in (1, 2) for c in (1, 2) if token == self.token(self.scope(i, c))), None)
        if selected is None or request.headers.get("Authorization") != "Bearer synthetic-service":
            return httpx.Response(403)
        self.calls.append(tool)  # Tool names only; no headers or message content.
        products = self.products[selected]
        if tool == "get_products":
            data = page(products, args.get("limit", 20), args.get("offset", 0))
        elif tool == "get_business_info":
            data = self.business_info[selected]
        elif tool == "get_conversation_history":
            data = page([], args.get("limit", 20), args.get("offset", 0))
        elif tool == "confirm_customer_order":
            # Mirrors the Backend: the snapshot and revision it stored must match, and the customer must
            # have said a confirming phrase on the current message.
            draft = self.order_drafts.get(selected)
            same = bool(draft) and (draft.get("confirmationSnapshot") == args.get("confirmationSnapshot")
                                    and draft.get("revision") == args.get("draftRevision")
                                    and str(draft.get("stage")) == "CONFIRMING")
            if not same:
                # The live stack answers a draft it cannot match with CONFIRMATION_REQUIRED (its own refusal),
                # which is the code the AI's reply path already handles.
                data = {"created": False, "code": "CONFIRMATION_REQUIRED"}
            elif not _phrase_ok(self.current_message):
                # customer-checkout.service.ts: a draft the Backend holds is not a confirmation until the
                # customer's own message parses as one.
                data = {"created": False, "code": "CONFIRMATION_REQUIRED"}
            else:
                self.orders.append({"businessId": str(self.scope(selected, 1).business_id), **args,
                                    "status": "PENDING_APPROVAL", "orderId": identifier(8, 900000 + len(self.orders))})
                data = {"created": True, "orderId": self.orders[-1]["orderId"], "status": "PENDING_APPROVAL",
                        "total": "0.00"}
        else:
            product = next((p for p in products if p["id"] == args.get("productId")), None)
            if product is None:
                return httpx.Response(404)
            if tool == "get_product_details":
                data = product
            elif tool == "get_product_variants":
                data = page(product["variants"], args.get("limit", 20), args.get("offset", 0))
            else:
                data = next((v for v in product["variants"] if v["id"] == args.get("variantId")), None)
                if data is None:
                    return httpx.Response(404)
        return httpx.Response(200, json={"tool": tool, "data": deepcopy(data)})
