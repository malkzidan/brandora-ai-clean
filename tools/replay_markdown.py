"""Replay the captured live turns from a capture document.

The capture is what the AI service actually received: a small request body (no history, no draft) plus
the conversation the Backend serves for it. The harness is given exactly that - the rows as history,
the lastSelection, and NO draft - so the turn rebuilds its context through the same tool calls the live
service makes. Nothing is reconstructed from my own guesses.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, '/tmp/wip')
sys.path.insert(0, '/tmp/wip/tests')

from app.offline_demo import OfflineHarness  # noqa: E402
from deployed_catalog import deployed_products  # noqa: E402


class Harness(OfflineHarness):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.backend.products[1] = deployed_products()


def parse(path):
    text = Path(path).read_text()
    blocks = re.split(r"^## ", text, flags=re.M)[1:]
    captures = []
    for block in blocks:
        title = block.splitlines()[0].strip()
        body_match = re.search(r"```json\n(.*?)```", block, re.S)
        if not body_match:
            continue
        body = json.loads(body_match.group(1))
        rows = []
        for line in block.splitlines():
            line = line.strip()
            if line.startswith("C: "):
                rows.append(("CUSTOMER", line[3:]))
            elif line.startswith("B: "):
                rows.append(("AI", line[3:]))
        captures.append({"title": title, "body": body, "rows": rows})
    return captures


def _match_variant(h, selection, rows):
    """The live variant id is not in this catalogue dump, so map it by the option the last answer showed."""
    product = next((p for p in h.backend.products[1] if str(p.get("id")) == str(selection.get("productId"))), None)
    if product is None:
        return selection
    last_answer = next((content for role, content in reversed(rows) if role == "AI"), "")
    variants = product.get("variants") or []
    chosen = next((v for v in variants
                   if any(str(value) in last_answer for value in (v.get("optionValues") or {}).values())), None)
    if chosen is None and len(variants) == 1:
        chosen = variants[0]
    if chosen is not None:
        return {**selection, "variantId": chosen.get("id")}
    return selection


def replay(capture):
    h = Harness()
    scope = h.backend.scope(1, 1)
    key = tuple(str(v) for v in (scope.business_id, scope.customer_id, scope.conversation_id))
    rows = list(capture["rows"])
    message = capture["body"]["message"]
    # The capture's tail is this turn itself: the customer message and the reply it produced. Both are
    # dropped - the harness stores the message on send and must not see its own answer as history.
    for index in range(len(rows) - 1, -1, -1):
        if rows[index][0] == "CUSTOMER" and rows[index][1].strip() == message.strip():
            rows = rows[:index]
            break
    for index, (role, content) in enumerate(rows):
        h.store(key, {"id": f"cap-{index}", "senderType": role, "content": content})
    if capture["body"].get("lastSelection") is not None:
        h.ai_selections[key] = _match_variant(h, capture["body"]["lastSelection"], rows)
    print(f"REPLAY {capture['title']}")
    print(f"  message: {message!r}  rows={len(rows)}  draft=null (as live)")
    response = h.send(h.body(message))
    payload = response.json() if response.status_code == 200 else {}
    print("  status:", response.status_code)
    print("  reply:", (payload.get("reply") or response.text or "").replace("\n", " / ")[:260])
    print("  draft:", json.dumps(payload.get("orderDraft"), ensure_ascii=False)[:220])
    print()
    return payload


if __name__ == "__main__":
    for capture in parse(sys.argv[1]):
        replay(capture)
