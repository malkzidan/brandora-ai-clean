"""Replay a captured live turn exactly as the AI service received it.

The capture is the deploy agent's record of one turn: the AI request body, the history rows the
Backend served for it, and the orderDraft the Backend held. Nothing is reconstructed here - if the
capture does not carry a piece, the replay says so instead of guessing, because a replay built from
guesses is what keeps passing while the live turn fails.

Usage: python tools/replay_capture.py capture.json [capture2.json ...]
"""
import json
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


def _rows(capture):
    """History rows exactly as served, in the shape the harness stores them."""
    history = capture.get("history") or capture.get("historyRows") or []
    if isinstance(history, dict):
        history = history.get("items") or []
    return history


def replay(path):
    capture = json.loads(Path(path).read_text())
    request = capture.get("request") or capture.get("body") or capture
    missing = [key for key in ("message", "messageId") if not request.get(key)]
    if missing:
        print(f"{Path(path).name}: capture is missing {missing} - cannot replay without guessing")
        return None
    h = Harness()
    scope = h.backend.scope(1, 1)
    key = tuple(str(v) for v in (scope.business_id, scope.customer_id, scope.conversation_id))
    rows = _rows(capture)
    for row in rows:
        h.store(key, dict(row))
    draft = capture.get("orderDraft") or capture.get("purchaseDraft")
    if draft is not None:
        h.purchase_drafts[key] = draft
    if request.get("lastSelection") is not None:
        h.ai_selections[key] = request["lastSelection"]
    print(f"REPLAY {Path(path).name} | rows={len(rows)} | draft={'yes' if draft else 'no'} "
          f"| message={request['message']!r}")
    response = h.send(h.body(request["message"]))
    payload = response.json() if response.status_code == 200 else {}
    print("  status:", response.status_code)
    print("  reply:", (payload.get("reply") or response.text or "")[:300].replace("\n", " / "))
    print("  draft:", json.dumps(payload.get("orderDraft"), ensure_ascii=False)[:300])
    print("  confirmedOrder:", payload.get("confirmedOrder"))
    return payload


if __name__ == "__main__":
    for argument in sys.argv[1:]:
        replay(argument)
        print()
