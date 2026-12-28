"""Run the customer-conversation corpus on the signed /v2/ai/respond path and write a scorecard.

The corpus (tests/corpus/conversations.json) holds realistic Egyptian-Arabic, Franco, English and
mixed conversations, including the starter dialogues Bosla and Roddely publish on their own pages.

Every turn goes through the real ASGI app: RS256 context token, the six-tool Backend contract,
history replay and the order-draft state machine. The Backend is the repository's synthetic
transport (app/offline_demo.py) so the run is deterministic and needs no network or model key.
The catalogue is the store's own handmade product line (tests/handmade_store.handmade_catalog)
plus the deployed demo-store rows (tests/railway_data.py) for the no-size-field cases.

Usage:
    python tools/run_customer_corpus.py                       # human summary
    python tools/run_customer_corpus.py --json OUT.json --markdown OUT.md
    python tools/run_customer_corpus.py --only C01,C14       # subset
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from app.chat.synthetic import identifier, page  # noqa: E402
from app.offline_demo import OfflineHarness  # noqa: E402
from handmade_store import handmade_catalog  # noqa: E402

CORPUS_PATH = ROOT / "tests" / "corpus" / "conversations.json"

BUSINESS_ID = identifier(1, 1)
BUSINESS_INFO = {
    "business": {"id": BUSINESS_ID, "name": "Brandora Test", "address": "Cairo, Egypt", "phone": "01012345678",
                 "description": "متجر منتجات هاند ميد: مكرمية وشموع وإسورات وشنط كروشيه"},
    # The deployed store settings (tests/railway_data.py, copied from Railway): cash accepted,
    # delivery switched off, branch pickup on. The bot must never invent shipping or COD policy.
    # This fixture keeps no returnPolicy, the way a store with a null one behaves. Her deployed store does record
    # "الاسترجاع خلال 14 يوم بشرط إن المنتج بحالته.", and C57 (business 2) is the row that asserts a stored policy
    # is quoted word for word. C31 covers the null store; the two rows are about two stores, not two rules.
    "settings": {"businessId": BUSINESS_ID, "acceptsCash": True, "acceptsOnlinePayment": False,
                 "deliveryEnabled": False, "pickupEnabled": True},
    # The deployed opening hours (tests/railway_data.py, copied from the Railway Backend).
    "workingHours": [
        {"businessId": BUSINESS_ID, "dayOfWeek": day, "isOpen": open_, "opensAt": opens, "closesAt": closes}
        for day, open_, opens, closes in [
            ("MONDAY", True, "09:00", "21:00"), ("TUESDAY", True, "09:00", "21:00"),
            ("WEDNESDAY", True, "09:00", "21:00"), ("THURSDAY", True, "09:00", "21:00"),
            ("FRIDAY", False, None, None), ("SATURDAY", True, "10:00", "22:00"),
            ("SUNDAY", True, "09:00", "21:00")]],
    "faqs": [],
}

DEPLOYED_BUSINESS_ID = identifier(1, 2)


def _deployed_catalog(business=2):
    """The deployed demo-store rows (tests/railway_data.py) with one variant each and no size option."""
    bid = identifier(1, business)
    rows = [("SKU-EXISTING", "Updated Hoodie", "450.00", 7, "Fleece", "Hoodies"),
            ("SKU-NEW-001", "T-Shirt", "299.99", 10, "Cotton", "Shirts"),
            ("SKU-ZERO", "Zero Stock Item", "100.00", 0, "Cotton", "Test")]
    out = []
    for no, (key, name, price, stock, material, category) in enumerate(rows, start=1):
        pid = identifier(4, business * 100 + no)
        variant = {"id": identifier(5, business * 100 + no), "businessId": bid, "catalogItemId": pid,
                   "optionValues": {}, "unitPrice": price, "effectivePrice": price, "trackInventory": True,
                   "stockQuantity": stock, "isActive": True}
        out.append({"id": pid, "businessId": bid, "name": name, "description": f"{key} {material}",
                    "basePrice": price, "options": {}, "attributes": {"material": material, "category": category},
                    "isActive": True, "isSellable": True, "variants": [variant],
                    "variantsPagination": page([variant])["pagination"]})
    return out


class CorpusHarness(OfflineHarness):
    """The repository's offline harness, with the store catalogue and AI turns kept in history."""

    def __init__(self, business=1, customer=1, **patch):
        super().__init__(**patch)
        self.backend.products[1] = handmade_catalog(1)
        self.backend.business_info[1] = deepcopy(BUSINESS_INFO)
        self.backend.products[2] = _deployed_catalog(2)
        self.backend.business_info[2] = {"business": {"id": DEPLOYED_BUSINESS_ID, "name": "Brandora Demo Store",
                                                      "address": "Cairo, Egypt"},
                                         "settings": {"businessId": DEPLOYED_BUSINESS_ID, "acceptsCash": True,
                                                      "acceptsOnlinePayment": False, "deliveryEnabled": False,
                                                      "pickupEnabled": True},
                                         # The deployed opening hours (tests/railway_data.py, copied from the Railway Backend).
    "workingHours": [
        {"businessId": DEPLOYED_BUSINESS_ID, "dayOfWeek": day, "isOpen": open_, "opensAt": opens, "closesAt": closes}
        for day, open_, opens, closes in [
            ("MONDAY", True, "09:00", "21:00"), ("TUESDAY", True, "09:00", "21:00"),
            ("WEDNESDAY", True, "09:00", "21:00"), ("THURSDAY", True, "09:00", "21:00"),
            ("FRIDAY", False, None, None), ("SATURDAY", True, "10:00", "22:00"),
            ("SUNDAY", True, "09:00", "21:00")]], "faqs": []}
        self.business, self.customer = business, customer
        self.turn_no = 0

    def turn(self, text, history_status="complete"):
        self.turn_no += 1
        # A case can ask for the live shape: the AI is handed the turn as the live service receives it, with the
        # conversation marked partial, so a fix that only works on a full history is caught here.
        body = self.body(text, business=self.business, customer=self.customer,
                         history_status=history_status)
        start = len(self.calls)
        response = self.send(body)
        tools = [call["tool"] for call in self.calls[start:]]
        scope = (body["businessId"], body["customerId"], body["conversationId"])
        if response.status_code != 200:
            return {"status": response.status_code, "error": response.text, "tools": tools}
        payload = response.json()
        # Keep the assistant's own words in history: real customers say "عايزة ده" about them.
        self.store(scope, {"id": identifier(9, 500000 + self.turn_no), "senderType": "AI",
                           "content": payload["reply"][:2000]})
        # The order the Backend actually created on this turn. A created order deliberately does not put
        # confirmedOrder on the wire (that field makes the Backend replay the confirmation and fail it as stale),
        # so the only witness to a registered order is the Backend's own list of them.
        return {"status": 200, **payload, "tools": tools,
                "orders_created": len(getattr(self.backend, "orders", []))}


def _flat(text):
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def _availability_words(text):
    """The availability phrasing in a reply, so two replies about one product can be compared."""
    import re as _re
    found = _re.findall(r"(?:المتاح\s*\d+|مش متاح(?:ة)? دلوقتي|غير متاح(?:ة)?|متاح(?:ة)?)", text or "")
    return tuple(sorted(set(found)))


def grade(reply, checks, earlier=()):
    """Return (passed, list of failed check descriptions)."""
    failures = []
    text = _flat(reply.get("reply"))
    # Applies to every reply in the corpus, not to one case: internal state never reaches a customer.
    from app.pipeline.evidence_planner import looks_internal
    if looks_internal(text):
        failures.append("internal state leaked into the reply")
    import re as _re
    # The reply's own language decides: an English answer that names an Arabic product is still English.
    if (len(_re.findall(r"[\u0600-\u06FF]", text)) > len(_re.findall(r"[a-z]", text))
            and _re.search(r"\begp\b", text)):
        failures.append("Latin currency code inside an Arabic reply")
    # A review block is the order's own text: the currency is the customer's word, and a variant is written the
    # way the chat writes it ("بمقاس 16"), never as a bracketed code "(16)".
    if _re.search(r"(?:الإجمالي|المجموع|ملخص طلبك|total|order summary)", text):
        if _re.search(r"\begp\b", text):
            failures.append("review block carries the Latin currency code")
        if _re.search(r"\(\s*[\d٠-٩][^()]{0,20}\)", text):
            failures.append("review block carries a bracketed variant value")
    for fragment in checks.get("contains", []):
        if _flat(fragment) not in text:
            failures.append(f"missing {fragment!r}")
    for group in checks.get("contains_any", []):
        if not any(_flat(option) in text for option in group):
            failures.append("none of " + repr(group))
    for fragment in checks.get("not_contains", []):
        if _flat(fragment) in text:
            failures.append(f"unwanted {fragment!r}")
    # A fact cannot flip inside one conversation: the same product asked twice gets the same availability words.
    if checks.get("same_availability_as") is not None:
        index = int(checks["same_availability_as"]) - 1
        if 0 <= index < len(earlier):
            now, before = _availability_words(text), _availability_words(_flat(earlier[index]))
            if now != before:
                failures.append(f"availability changed inside the conversation: {before!r} -> {now!r}")
    if "intent" in checks and reply.get("intent") != checks["intent"]:
        failures.append(f"intent {reply.get('intent')} != {checks['intent']}")
    if "review" in checks and reply.get("requiresReview") is not checks["review"]:
        failures.append(f"requiresReview {reply.get('requiresReview')} != {checks['review']}")
    if "order_items" in checks:
        candidate = reply.get("orderCandidate") or {}
        if len(candidate.get("items") or []) != checks["order_items"]:
            failures.append(f"orderCandidate items {len(candidate.get('items') or [])} != {checks['order_items']}")
    if checks.get("confirmed_present"):
        # The conversation ends with a registered order on the wire, not a summary at some revision. This is the
        # one thing no corpus conversation has ever asserted, which is how a build that never created an order
        # stayed green.
        if not reply.get("confirmedOrder"):
            failures.append("no confirmed order on the wire")
    if checks.get("order_created"):
        # An order exists on the Backend's side, not a summary at some revision: the one claim a reply cannot make.
        if not reply.get("orders_created"):
            failures.append("no order was created")
    if checks.get("confirmed_absent"):
        # A blocked or incomplete checkout must not put a confirmation on the wire at all.
        if reply.get("confirmedOrder"):
            failures.append("a confirmation was emitted for a draft that must not confirm")
    if "draft_stage_not" in checks:
        if (reply.get("orderDraft") or {}).get("stage") == checks["draft_stage_not"]:
            failures.append(f"draft stage is {checks['draft_stage_not']}")
    if "draft_contains" in checks or "draft_not_contains" in checks:
        # A state assertion on the stored draft: what the line is, not only what the reply says it is.
        draft = reply.get("orderDraft") or {}
        lines = " ".join(_flat(str(item.get("productName") or "") + " " + str(item.get("variantLabel") or ""))
                         for item in (draft.get("items") or []))
        if "draft_contains" in checks and _flat(checks["draft_contains"]) not in lines:
            failures.append(f"draft line missing {checks['draft_contains']!r}")
        for fragment in checks.get("draft_contains_all", []):
            if _flat(fragment) not in lines:
                failures.append(f"draft line missing {fragment!r}")
        if "draft_not_contains" in checks and _flat(checks["draft_not_contains"]) in lines:
            failures.append(f"draft line still carries {checks['draft_not_contains']!r}")
    if "draft_item_count" in checks:
        # A line the customer never counted must not exist at all: an item in the draft always carries a
        # quantity, so an invented count shows up here as an item that should not be there.
        actual = len((reply.get("orderDraft") or {}).get("items") or [])
        if actual != checks["draft_item_count"]:
            failures.append(f"draft items {actual} != {checks['draft_item_count']}")
    if "draft_fields" in checks:
        # A field-level state assertion: which slot the message filled, and that it filled no other.
        draft = reply.get("orderDraft") or {}
        for field, expected in checks["draft_fields"].items():
            actual = draft.get(field)
            if (actual or None) != (expected or None):
                failures.append(f"draft {field} is {actual!r}, expected {expected!r}")
    if "selection_variant" in checks:
        # A state assertion, not a reply one: the variant the customer chose must be on the wire selection, so the
        # next turn knows the size is settled instead of asking for it again.
        selection = reply.get("selection") or {}
        if bool(selection.get("variantId")) is not checks["selection_variant"]:
            failures.append(f"selection.variantId set {bool(selection.get('variantId'))} != {checks['selection_variant']}")
    if "abandoned" in checks:
        candidate = reply.get("orderCandidate") or {}
        if bool(candidate.get("abandoned")) is not checks["abandoned"]:
            failures.append(f"abandoned {candidate.get('abandoned')} != {checks['abandoned']}")
    if "max_chars" in checks and len(reply.get("reply") or "") > checks["max_chars"]:
        failures.append(f"reply longer than {checks['max_chars']} chars")
    return (not failures), failures


def run(corpus, only=None):
    results = []
    for conversation in corpus["conversations"]:
        if only and conversation["id"] not in only:
            continue
        harness = CorpusHarness(business=conversation.get("business", 1),
                                starter_suggestions_on_greeting=bool(conversation.get("starters")))
        # A case may state the store's recorded policy it is testing: settings, hours and FAQs are merged over the
        # fixture for that business, so a delivery-notes case and an empty-notes case run side by side.
        _override = conversation.get("business_info")
        if _override:
            _business = conversation.get("business", 1)
            _info = deepcopy(harness.backend.business_info[_business])
            for _section, _value in _override.items():
                _info[_section] = _value
            harness.backend.business_info[_business] = _info
        turns = []
        for index, turn in enumerate(conversation["turns"], start=1):
            reply = harness.turn(turn["customer"], turn.get("history_status", "complete"))
            earlier = [row["reply"] for row in turns]
            passed, failures = (grade(reply, turn.get("checks", {}), earlier)
                                if reply.get("status") == 200 else (False, ["http error"]))
            turns.append({"turn": index, "customer": turn["customer"], "expected": turn.get("expected", ""),
                          "reply": reply.get("reply", ""), "intent": reply.get("intent"),
                          "requiresReview": reply.get("requiresReview"),
                          "orderCandidate": reply.get("orderCandidate"),
                          "tools": reply.get("tools", []), "passed": passed, "failures": failures,
                          "status": reply.get("status")})
        results.append({"id": conversation["id"], "topic": conversation["topic"],
                        "lang": conversation.get("lang", "ar"), "source": conversation.get("source", "own"),
                        "business": conversation.get("business", 1), "turns": turns,
                        "passed": all(turn["passed"] for turn in turns),
                        "passed_turns": sum(1 for turn in turns if turn["passed"]), "turn_count": len(turns)})
    return results


STAGE_ERROR_BASELINE = 7


def stage_failures():
    """Every stage that raised and was caught, counted. A dead branch and an empty state produce the same reply,
    so a row-based suite cannot see a stage that fails on every turn: the count is reported with the score."""
    from app.conversation_api import STAGE_FAILURES
    counted = {}
    for stage, kind, where in STAGE_FAILURES:
        counted[(stage, kind, where)] = counted.get((stage, kind, where), 0) + 1
    return {"count": len(STAGE_FAILURES),
            "unique": [{"stage": stage, "type": kind, "at": where, "count": total}
                       for (stage, kind, where), total in sorted(counted.items(), key=lambda item: -item[1])]}


def summary(results):
    conversations = len(results)
    passed = sum(1 for row in results if row["passed"])
    turns = sum(row["turn_count"] for row in results)
    passed_turns = sum(row["passed_turns"] for row in results)
    return {"conversations": conversations, "conversations_passed": passed,
            "turns": turns, "turns_passed": passed_turns,
            "pass_rate_turns": round(100.0 * passed_turns / turns, 1) if turns else 0.0,
            "stage_errors": stage_failures()}


def markdown(results, stats, title):
    lines = [f"# {title}", "",
             f"Conversations: {stats['conversations_passed']}/{stats['conversations']} fully passing. "
             f"Turns: {stats['turns_passed']}/{stats['turns']} ({stats['pass_rate_turns']}%).", "",
             "| # | Topic | Lang | Source | Turn | Customer said | Expected behaviour | Bot replied | Result |",
             "|---|-------|------|--------|------|---------------|--------------------|-------------|--------|"]
    for row in results:
        for turn in row["turns"]:
            said = turn["customer"].replace("|", "/")
            said = said if len(said) <= 70 else said[:67] + "..."
            reply = (turn["reply"] or "").replace("|", "/").replace("\n", " ")
            reply = reply if len(reply) <= 160 else reply[:157] + "..."
            expected = turn["expected"].replace("|", "/")
            mark = "PASS" if turn["passed"] else "FAIL"
            lines.append(f"| {row['id']} | {row['topic']} | {row['lang']} | {row['source']} | {turn['turn']} | "
                         f"{said} | {expected} | {reply} | {mark} |")
    lines.append("")
    failing = [(row["id"], turn["turn"], turn["failures"]) for row in results for turn in row["turns"] if not turn["passed"]]
    if failing:
        lines.append("## Failed checks")
        for cid, turn, failures in failing:
            lines.append(f"- {cid} turn {turn}: " + "; ".join(failures))
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(CORPUS_PATH))
    parser.add_argument("--json", help="write the full scorecard JSON here")
    parser.add_argument("--markdown", help="write the scorecard markdown here")
    parser.add_argument("--title", default="Brandora corpus scorecard")
    parser.add_argument("--only", help="comma separated conversation ids")
    args = parser.parse_args(argv)
    corpus = json.loads(Path(args.corpus).read_text(encoding="utf-8"))
    only = set(args.only.split(",")) if args.only else None
    results = run(corpus, only)
    stats = summary(results)
    if args.json:
        Path(args.json).write_text(json.dumps({"stats": stats, "results": results}, ensure_ascii=False, indent=1),
                                   encoding="utf-8")
    if args.markdown:
        Path(args.markdown).write_text(markdown(results, stats, args.title), encoding="utf-8")
    # The model-first layer's own numbers travel with every run: a sentence dropped for an unattested number and
    # a turn that fell back to the deterministic engine are safety-net events, and a rise in either is a signal.
    from app.chat.model_turn import COUNTERS
    stats["model_first"] = COUNTERS.snapshot()
    print(json.dumps(stats, ensure_ascii=False))
    for row in results:
        for turn in row["turns"]:
            if not turn["passed"]:
                print(f"FAIL {row['id']}.{turn['turn']} {turn['customer']!r} -> {turn['reply']!r} | {turn['failures']}")
    # The ratchet: a stage that raises and is caught leaves the reply looking like a correct empty state, so the
    # corpus asserts that no NEW stage fails and that the count does not grow. The baseline is what the tree
    # carried when the check was added, and it only ever goes down.
    if stats["stage_errors"]["count"] > STAGE_ERROR_BASELINE:
        print(f"STAGE ERRORS {stats['stage_errors']['count']} > baseline {STAGE_ERROR_BASELINE}: "
              f"{stats['stage_errors']['unique']}")
        return 1
    return 0 if stats["conversations_passed"] == stats["conversations"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
