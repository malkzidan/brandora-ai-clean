"""Replay each corpus journey as one conversation, in order.

The validation corpus records multi-turn journeys (order flow, changing mind,
handover, complaints). Graded one message at a time they look like failures,
because the turn they answer never arrived. This replays each journey in a
single conversation, one fresh harness per journey so no state leaks between
them, and writes the replies to after_journeys.json next to the corpus.

    python tools/replay_journeys.py [corpus.jsonl] [out.json]
"""
import json, sys
from pathlib import Path
sys.path.insert(0, "/downloads/brandora/brandora-ai")
import httpx
from app.http import create_app
from tests.handmade_store import HandmadeHarness, report_catalog

class H(HandmadeHarness):
    def __init__(self, **patch):
        super().__init__(**patch)
        self.backend.products[1] = report_catalog(1)
        self.app = create_app(self.settings, products_transport=httpx.MockTransport(self._backend),
                              products_model_client=None)

rows = [json.loads(l) for l in Path(sys.argv[1] if len(sys.argv) > 1 else "docs/REPORT_CASE_VALIDATION.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
off = [r for r in rows if r.get("source") == "offline"]
journeys = {}
for r in off:
    if r["category"].startswith("رحلة"):
        journeys.setdefault(r["category"], []).append(r)
out = []
for category, cases in journeys.items():
    h = H()                      # one conversation per journey: no state leaks between journeys
    for case in sorted(cases, key=lambda r: int(r["case"])):
        reply = (h.ask(case["message"]) or {}).get("reply")
        out.append({"case": int(case["case"]), "category": category, "message": case["message"],
                    "expected": case.get("expected"), "reply": reply})
Path(sys.argv[2] if len(sys.argv) > 2 else "after_journeys.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
print("journeys:", len(journeys), "cases:", len(out), "answered:", sum(1 for r in out if (r["reply"] or "").strip()))
