"""Response contract: E0-3 Structured Order Candidate JSON Contract, Schema 1.0, implemented literally.

Every model forbids extra fields (additionalProperties:false in the contract). The AI never sends prices, totals,
stock or status; the Backend fills those from the database.
"""
from __future__ import annotations
import re

from enum import Enum
from uuid import UUID

from .backend import SelectionRef
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator

from ..whatsapp_format import to_whatsapp


class E03Intent(str, Enum):
    INQUIRY = "INQUIRY"
    PURCHASE_INTENT = "PURCHASE_INTENT"
    CONFIRMED_ORDER = "CONFIRMED_ORDER"
    OTHER = "OTHER"


class ReviewReason(str, Enum):
    LOW_ITEM_CONFIDENCE = "LOW_ITEM_CONFIDENCE"   # decided by the Backend threshold, never set by the AI
    UNMATCHED_ITEM = "UNMATCHED_ITEM"
    VARIANT_UNCLEAR = "VARIANT_UNCLEAR"
    OUT_OF_STOCK_RISK = "OUT_OF_STOCK_RISK"
    AMBIGUOUS_QUANTITY = "AMBIGUOUS_QUANTITY"
    OTHER = "OTHER"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class OrderCandidateItem(_Strict):
    catalogItemId: UUID | None
    variantId: UUID | None = None
    rawText: str = Field(min_length=1, max_length=300)
    quantity: int = Field(ge=1, le=100)
    selectedAttributes: dict[str, str] = Field(default_factory=dict)
    notes: str | None = Field(default=None, max_length=500)
    confidence: float = Field(ge=0, le=1)


class OrderCandidate(_Strict):
    sourceMessageId: UUID
    confidence: float = Field(ge=0, le=1)
    reviewReasons: list[ReviewReason] = Field(default_factory=list)
    notes: str | None = Field(default=None, max_length=1000)
    items: list[OrderCandidateItem] = Field(min_length=1, max_length=50)


# The raw value a variant carries for an option it does not set. It is a database value, never a customer-facing
# one, and it reached customers in five different sentences ("باللون Unspecified", "Unspecified الرايحة لافندر").
_RAW_OPTION_VALUE = re.compile(r"\s*(?:باللون|اللون|lolor|color|colour)?\s*Unspecified\s*", re.I)


def _no_raw_option_value(reply: str) -> str:
    """Strip the raw "Unspecified" option value from any sentence, whatever composed it."""
    if not reply or "Unspecified" not in reply and "unspecified" not in reply.lower():
        return reply
    cleaned = _RAW_OPTION_VALUE.sub(" ", reply)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([،,.؛:])", r"\1", cleaned)
    cleaned = re.sub(r"([،,])\s*([،,])", r"\1", cleaned)
    cleaned = re.sub(r"\s*([:؛])\s*([.،])", r"\2", cleaned)
    cleaned = re.sub(r"\s*([:؛])\s*$", "", cleaned)
    return cleaned.strip()


class AiResponse(_Strict):
    intent: E03Intent
    reply: str = Field(min_length=1)
    requiresReview: bool
    orderCandidate: OrderCandidate | None
    # Conversation state for the next turn. Never part of the E0-3 body: the v1 contract is fixed,
    # so the canonical v2 response reads it directly and the E0-3 dump stays exactly as published.
    selection: SelectionRef | None = Field(default=None, exclude=True)
    # A real handoff, not the review marker: the Backend switches the AI off for this conversation and tells the
    # owner once. Excluded from the published E0-3 body, like the selection above.
    handoffReason: str | None = Field(default=None, exclude=True)

    @field_validator("reply", mode="after")
    @classmethod
    def _whatsapp_ready(cls, value: str) -> str:
        # Every reply (template, evidence, FAQ/owner text, LLM) leaves through this model: real line breaks and
        # WhatsApp formatting (*bold*) are guaranteed here, whatever produced the text.
        return to_whatsapp(_no_raw_option_value(value)) or _no_raw_option_value(value)

    @model_validator(mode="after")
    def _v2(self) -> "AiResponse":
        # V2: orderCandidate is null unless intent == CONFIRMED_ORDER, and present when it is.
        if (self.intent == E03Intent.CONFIRMED_ORDER) != (self.orderCandidate is not None):
            raise ValueError("orderCandidate must be present exactly when intent is CONFIRMED_ORDER")
        # V9: the review flag can only be raised by reasons, never hidden.
        if self.orderCandidate and self.orderCandidate.reviewReasons and not self.requiresReview:
            raise ValueError("requiresReview must be true when reviewReasons is not empty")
        return self

