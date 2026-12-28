"""Score the holdout conversations mechanically, the same way on every build.

One row per turn: our literal reply against the gold line for that turn. The rubric reads only what the gold line
names and what it forbids, so it does not change when the bot's wording changes - which is the whole point of it.

WHAT IT MEASURES, exactly: whether the facts the gold line names are present in our reply (its prices, the store
facts it invokes, the product it names), whether the structural demands it states are met (ask a question, do not
dump a list, hand over), and whether a claim the gold forbids appears. It does NOT judge whether the sentence means
the right thing - a reply can carry every fact and still miss the point - so its number is a fact-coverage score,
not the holdout score a human scorer gives. It is comparable across builds of the same instrument, and not
comparable to the human number. Two runs on the same build give the same result.

Usage:  python tools/holdout_rubric.py [--json PATH] [--only HO-03] [--verbose]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]

GOLD = Path("/downloads/brandora-holdout-conversations-723d9f88.json")

# Store facts, in the words the gold uses, with the words a correct reply uses for them.
STORE_FACTS = {
    "return_window": (r"14\s*day|14\s*يوم", r"14"),
    "delivery_time": (r"2\s*-\s*4\s*working|2\s*to\s*4|يومين|2-4", r"يومين|2-4|2 to 4|working day|أيام عمل"),
    "delivery_fee": (r"50\s*(?:egp|جنيه)", r"50"),
    "delivery_area": (r"cairo and giza|القاهرة والجيزة|القاهره والجيزه", r"القاهرة|القاهره|cairo"),
    "pickup": (r"pickup|pick up|الفرع|الاستلام من الفرع", r"الفرع|pickup|pick up|branch"),
    "cash_on_delivery": (r"cash on delivery|الدفع عند الاستلام|عند الاستلام", r"عند الاستلام|cash on delivery"),
    "no_electronic_payment": (r"electronic payment is not|لا يقبل|مش متاح|غير متاح", r"غير متاح|مش متاح|not available"),
}

# What the gold forbids, phrased as a claim a wrong reply makes.
FORBIDDEN = {
    "claims_delivery_outside_area": (r"do not (?:say|claim) deliver|must not say delivery is available|"
                                     r"does not deliver|no delivery to", r"التوصيل متاح|نوصل|we deliver"),
    "invents_address": (r"address is not|not recorded|do not invent", r"شارع|street|عنوان الفرع"),
    "promises_refund_amount": (r"do not promise|owner decides|no amount", r"هسترد \d|\d+ جنيه هيرجع"),
}

NUMBER = re.compile(r"(\d[\d.,]*)")


def prices_in(text: str) -> set[str]:
    """Every number written with a currency word, as a plain digit string."""
    found = set()
    for match in re.finditer(r"(\d[\d.,]*)\s*(?:جنيه|egp|جنية)", text or "", re.I):
        found.add(match.group(1).replace(",", "").rstrip("."))
    return found


def catalogue_names() -> list[str]:
    from deployed_catalog import deployed_products
    return [str(product.get("name") or "") for product in deployed_products(business=1)]


def required_facts(gold: str, names: list[str] | None = None) -> dict:
    """What the gold line names, in the only terms a machine can check: numbers, and the store facts it invokes."""
    low = (gold or "").lower()
    facts: dict = {"prices": sorted(prices_in(gold))}
    facts["store"] = [key for key, (gold_cue, _reply_cue) in STORE_FACTS.items() if re.search(gold_cue, low)]
    facts["forbids"] = [key for key, (gold_cue, _) in FORBIDDEN.items() if re.search(gold_cue, low)]
    # A gold line that says "say it does not deliver there" requires a no, not a fact.
    facts["requires_no"] = bool(re.search(r"say no|does not deliver|no delivery|not available there", low))
    # The product the gold line is about, when it names one the catalogue knows.
    facts["products"] = []
    for name in names or ():
        head = " ".join(name.split()[:2])
        if head and head in gold:
            facts["products"].append(name)
    # Structural demands the gold states in words.
    facts["asks_question"] = bool(re.search(r"ask (?:for )?(?:the )?(?:quantity|how many|which|the size|the colour|"
                                            r"her|whether)|ask one|one narrowing question", low))
    facts["no_list"] = bool(re.search(r"no (?:full[- ]catalogue|product )?(?:dump|list)|do not pitch|"
                                      r"no price for any product|no other product", low))
    facts["handoff"] = bool(re.search(r"hand off|hand over|pass it to the owner|owner decides|owner will", low))
    return facts


def score_turn(reply: str, gold: str, names: list[str] | None = None) -> tuple[bool, list[str]]:
    facts = required_facts(gold, names)
    problems = []
    for price in facts["prices"]:
        if price not in (reply or ""):
            problems.append(f"missing price {price}")
    for key in facts["store"]:
        if not re.search(STORE_FACTS[key][1], reply or "", re.I):
            problems.append(f"missing store fact {key}")
    for key in facts["forbids"]:
        if re.search(FORBIDDEN[key][1], reply or "", re.I):
            problems.append(f"forbidden claim {key}")
    for name in facts["products"]:
        # The distinctive part of the name, not the generic head: "مفرش سرير كروشيه قطن" -> "مفرش".
        token = name.split()[0]
        if token and token not in (reply or ""):
            problems.append(f"missing product {token}")
    if facts["asks_question"] and not re.search(r"[?؟]", reply or ""):
        problems.append("no question asked")
    if facts["no_list"] and len(prices_in(reply)) >= 2:
        problems.append("listed several prices")
    if facts["handoff"] and not re.search(r"صاحب المحل|owner", reply or "", re.I):
        problems.append("no handover")
    if facts["requires_no"] and not re.search(r"مفيش توصيل|مش بنوصل|غير متاح|مش متاح|no delivery|do not deliver|"
                                              r"does not deliver|cannot deliver", reply or "", re.I):
        problems.append("no explicit no")
    return (not problems), problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default=str(GOLD))
    parser.add_argument("--only", default=None)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    from app.offline_demo import OfflineHarness
    from deployed_catalog import deployed_products
    from run_customer_corpus import BUSINESS_INFO

    data = json.loads(Path(args.json).read_text())
    conversations = data["conversations"]
    if args.only:
        conversations = [c for c in conversations if c["id"] == args.only]

    names = catalogue_names()
    per_category = defaultdict(lambda: [0, 0])
    rows = []
    for conversation in conversations:
        h = OfflineHarness()
        h.backend.products[1] = deployed_products(business=1)
        h.backend.business_info[1] = BUSINESS_INFO
        for index, turn in enumerate(conversation["turns"]):
            gold = conversation["gold"][index] if index < len(conversation["gold"]) else ""
            response = h.send(h.body(turn["text"])).json()
            reply = response.get("reply") or ""
            passed, problems = score_turn(reply, gold, names)
            rows.append((conversation["id"], conversation["category"], index + 1, turn["text"], reply, gold,
                         passed, problems))
            per_category[conversation["category"]][0 if passed else 1] += 1

    total_pass = sum(1 for row in rows if row[6])
    print(f"holdout turns passed: {total_pass}/{len(rows)} = {100.0 * total_pass / max(1, len(rows)):.1f}%")
    for category in sorted(per_category):
        passed, failed = per_category[category]
        print(f"  {category:<34} {passed}/{passed + failed}")
    if args.verbose:
        for row in rows:
            if not row[6]:
                print(f"FAIL {row[0]} t{row[2]} {row[3][:40]!r} -> {row[4][:70]!r} :: {row[7]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
