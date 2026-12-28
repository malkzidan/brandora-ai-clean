"""AI-side checkout draft contract.

This is request/state reconstruction data, not a persisted order. Product IDs,
variant IDs and prices must originate from Backend catalog evidence; the model
never provides a substitute for Backend authorization or final order creation.
"""
from __future__ import annotations

from decimal import Decimal
from enum import Enum
import os
import re
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StrictStr, BeforeValidator, field_serializer, field_validator, model_validator

CONFIRMATION_PHRASES = frozenset({
    "نعم", "ايوه", "أيوه", "اكد", "أكد", "تأكيد", "موافق", "تمام", "confirm", "yes",
    "نعم أكد الطلب", "نعم اكد الطلب", "yeah", "yep", "ok", "okay", "confirmed", "approve",
    "اه", "آه", "أوكي", "اوكي", "اوكى", "أوكى", "اكدي", "أكدي", "اتفقنا", "ماشي يلا ابعت", "توكلنا على الله", "توكلنا علي الله", "زي الفل ابعت",
    # The same confirmation with the dialect's "كده" attached: "تمام كده" confirms the summary on screen.
    "تمام كده", "تمام كدا", "كده تمام", "كدا تمام", "تمام يا فندم", "ماشي كده", "ماشي كدا", "اوكي كده", "أوكي كده",
})


_CONFIRM_VERBS = frozenset({"اكد", "أكد", "اكدي", "أكدي", "تأكيد", "تاكيد", "confirm", "confirmed", "approve", "موافق"})
_CONFIRM_FILLER = frozenset({"الطلب", "الاوردر", "الأوردر", "the", "order", "it", "please", "my"})


def _confirmation_text(text: str) -> str:
    return re.sub(r"[.!،؟?]", "", text.strip().lower()).strip()


def _strict_backend_confirmation(text: str) -> bool:
    return _confirmation_text(text) in CONFIRMATION_PHRASES


def _is_a_question(text: str) -> bool:
    """Whether the customer asked something rather than answered something.

    A question mark is the whole difference between "تمام كده" and "تمام كده؟", and it is hers: a build that
    normalised it away registered an order on a question the customer asked, and the backend went from no order
    to a pending one on the strength of it.
    """
    return (text or "").strip().endswith(("?", "؟"))


def is_backend_checkout_confirmation(text: str) -> bool:
    """The persisted customer message must be accepted by the Backend's confirmation check.

    Flexible by default ("أيوه أكد الأوردر"), which needs the Backend patch in backend_patch/. If the Backend is
    still unpatched, set BACKEND_LOOSE_CONFIRMATION=false to accept only its exact phrase allowlist.
    """
    if _is_a_question(text):
        return False
    if _strict_backend_confirmation(text):
        return True
    return (os.getenv("BACKEND_LOOSE_CONFIRMATION", "true").strip().lower() not in {"0", "false", "no"}
            and is_checkout_confirmation(text))


def is_checkout_confirmation(text: str) -> bool:
    # A question is not a yes: "تمام كده؟" asks whether the order is right, and answering it with a
    # registered order is the bot acting on a question.
    if _is_a_question(text):
        return False
    # A message that states a quantity ("قطعتين") is filling the order in, never confirming it.
    from ..nlu import extract_entities
    if extract_entities(text or "").quantity is not None:
        return False
    cleaned = _confirmation_text(text)
    if _strict_backend_confirmation(text):
        return True
    # "أيوه تمام أكد الطلب": only yes-words and filler around an explicit confirm verb. Anything with other
    # content ("تمام بس غير اللون", "أكد الطلب بس عايز خصم") still goes through the normal draft flow.
    tokens = cleaned.split()
    words = {w for phrase in CONFIRMATION_PHRASES for w in phrase.split() if len(phrase.split()) == 1}
    return (bool(tokens) and len(tokens) <= 6 and any(t in _CONFIRM_VERBS for t in tokens)
            and all(t in words or t in _CONFIRM_FILLER for t in tokens))


def _money(value):
    if isinstance(value, Decimal):
        return value
    if not isinstance(value, str) or re.fullmatch(r"[0-9]{1,10}\.[0-9]{2}", value) is None:
        raise ValueError("Expected a two-decimal price string")
    return Decimal(value)


Money = Annotated[Decimal, BeforeValidator(_money), Field(ge=0, decimal_places=2, max_digits=12)]


class OrderStage(str, Enum):
    COLLECTING = "COLLECTING"
    CONFIRMING = "CONFIRMING"
    CONFIRMED = "CONFIRMED"
    CANCELLED = "CANCELLED"


class OrderDraftItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    productId: UUID
    variantId: UUID
    productName: StrictStr = Field(min_length=1, max_length=200)
    variantLabel: StrictStr = Field(max_length=2000)
    unitPrice: Money
    quantity: StrictInt = Field(ge=1, le=100)

    @field_serializer("unitPrice")
    def price_text(self, value):
        return f"{value:.2f}"


_CHECKOUT_PHONE = re.compile(r"[1-9][0-9]{7,14}")


def missing_checkout_fields(items, customer_name, customer_phone, shipping_address) -> tuple[str, ...]:
    """The one completeness rule for a checkout.

    The draft and the Backend client both call this, so a payload can never be posted from a
    caller that skipped the rule: the client refuses anything this function rejects.
    """
    missing: list[str] = []
    if not items:
        missing.append("items")
    if any(int(getattr(item, "quantity", 1)) < 1 for item in items):
        missing.append("quantity")
    if not customer_name or len(str(customer_name).split()) < 1:
        missing.append("customerName")
    if not customer_phone or _CHECKOUT_PHONE.fullmatch(str(customer_phone)) is None:
        missing.append("customerPhone")
    if not shipping_address or len(str(shipping_address).strip()) < 10:
        missing.append("shippingAddress")
    return tuple(missing)


class OrderDraft(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: OrderStage = OrderStage.COLLECTING
    items: tuple[OrderDraftItem, ...] = Field(max_length=50)
    customerName: StrictStr | None = Field(default=None, max_length=200)
    customerPhone: StrictStr | None = Field(default=None, max_length=20)
    shippingAddress: StrictStr | None = Field(default=None, max_length=1000)
    notes: StrictStr | None = Field(default=None, max_length=500)
    revision: StrictInt = Field(default=1, ge=1, le=2**53-1)
    confirmationSnapshot: StrictStr | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    @field_validator('customerName', 'customerPhone', 'shippingAddress', 'notes')
    @classmethod
    def nonblank_detail(cls, value):
        if value is not None and not value.strip():
            raise ValueError('Customer details must be null or nonblank')
        return value

    @model_validator(mode="after")
    def valid_state(self) -> "OrderDraft":
        variants = [item.variantId for item in self.items]
        if len(set(variants)) != len(variants):
            raise ValueError("Duplicate order variant")
        if self.stage == OrderStage.CONFIRMING and self.missing_fields():
            raise ValueError("Cannot confirm a draft with missing fields")
        if self.stage == OrderStage.CONFIRMED and self.missing_fields():
            raise ValueError("Cannot confirm an incomplete draft")
        if self.stage == OrderStage.CONFIRMED and not self.confirmationSnapshot:
            raise ValueError("Confirmed draft requires a confirmation snapshot")
        return self

    def subtotal(self) -> Decimal:
        return sum((item.unitPrice * item.quantity for item in self.items), Decimal("0.00")).quantize(Decimal("0.01"))

    def missing_fields(self) -> tuple[str, ...]:
        return missing_checkout_fields(self.items, self.customerName, self.customerPhone, self.shippingAddress)


class CheckoutItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    productId: UUID
    variantId: UUID
    quantity: StrictInt = Field(ge=1, le=100)


class ConfirmedOrder(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    items: tuple[CheckoutItem, ...] = Field(min_length=1, max_length=50)
    customerName: StrictStr = Field(min_length=1, max_length=200)
    customerPhone: StrictStr = Field(pattern=r"^[1-9][0-9]{7,14}$")
    shippingAddress: StrictStr = Field(min_length=10, max_length=1000)
    notes: StrictStr | None = Field(max_length=500)
    confirmationSnapshot: StrictStr = Field(pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def valid_details(self):
        if not self.customerName.strip() or len(self.shippingAddress.strip()) < 10 or (self.notes is not None and not self.notes.strip()):
            raise ValueError("Blank customer details")
        if len({item.variantId for item in self.items}) != len(self.items):
            raise ValueError("Duplicate variant")
        return self


class CheckoutConfirmation(ConfirmedOrder):
    draftRevision: StrictInt = Field(ge=1, le=2**53-1)


class CheckoutSuccess(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    created: Literal[True]
    orderId: UUID
    status: Literal["PENDING_APPROVAL", "IN_PROGRESS", "COMPLETED", "CANCELLED"]
    total: Money

    @model_validator(mode='before')
    @classmethod
    def boolean_success(cls, value):
        if isinstance(value, dict) and type(value.get('created')) is not bool:
            raise ValueError('Expected a boolean creation result')
        return value


class CheckoutFailure(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    created: Literal[False]
    code: StrictStr = Field(min_length=1, max_length=100)

    @model_validator(mode='before')
    @classmethod
    def boolean_failure(cls, value):
        if isinstance(value, dict) and type(value.get('created')) is not bool:
            raise ValueError('Expected a boolean creation result')
        return value


CheckoutResult = Annotated[CheckoutSuccess | CheckoutFailure, Field(discriminator="created")]


class OrderCancellation(BaseModel):
    """What the Backend reports after a customer asks to cancel their own order."""
    model_config = ConfigDict(extra="ignore")
    found: StrictBool
    orderId: StrictStr | None = None
    status: StrictStr | None = None
    alreadyCancelled: StrictBool | None = None
    cancellable: StrictBool | None = None
    cancelledAt: StrictStr | None = None
    cancelReason: StrictStr | None = None
    version: StrictInt | None = None
    refused: StrictStr | None = None
