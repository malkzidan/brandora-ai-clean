"""Run the 414-case corpus against the real /v2/ai/respond path with live Groq.

Local evaluation harness only. Nothing here is imported by the release service.
Usage: GROQ_API_KEY=... python tools/eval_corpus.py --limit 5 --out /tmp/base.json
"""
import argparse, json, os, sys, time, traceback
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.http import create_app
from app.providers.failover import ProviderChain
from app.providers.groq import GroqClient
from tests.handmade_store import HandmadeHarness, report_catalog

CORPUS = Path(__file__).resolve().parents[1] / "docs" / "REPORT_CASE_VALIDATION.jsonl"


class LiveHarness(HandmadeHarness):
    """Handmade catalog + synthetic backend, real Groq over the network."""

    def __init__(self, **patch):
        patch.setdefault("chat_provider_timeout_seconds", 25.0)
        patch.setdefault("chat_total_timeout_seconds", 40.0)
        patch.setdefault("humanizer_enabled", True)
        super().__init__(**patch)
        self.backend.products[1] = report_catalog(1)
        self.app = create_app(
            self.settings,
            products_transport=httpx.MockTransport(self._backend),
            products_model_client=ProviderChain([("groq", GroqClient(self.settings))], self.settings),
        )


def load_cases(source="offline"):
    rows = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    return [r for r in rows if r.get("source") == source]


def run_case(case, key):
    harness = LiveHarness(groq_api_key=key)
    setup = [m for m in (case.get("replay_precondition") or "").split("\n") if m.strip()]
    if case.get("replay_setup_message"):
        setup.append(case["replay_setup_message"])   # the turn the case says must come first
    turns = []
    started = time.time()
    try:
        for prior in setup:
            harness.ask(prior)
            turns.append({"role": "setup", "message": prior})
        result = harness.ask(case["message"])
        return {"case": case["case"], "category": case.get("category"), "message": case["message"],
                "expected": case.get("expected"), "setup": setup, "status": 200,
                "reply": result.get("reply"), "intent": result.get("intent"),
                "requiresReview": result.get("requiresReview"),
                "orderCandidate": result.get("orderCandidate"),
                "old_model_rating": case.get("original_model_rating"),
                "old_model_reply": case.get("original_model"),
                "seconds": round(time.time() - started, 1)}
    except Exception as exc:  # keep going: one bad case must not stop the run
        return {"case": case["case"], "category": case.get("category"), "message": case["message"],
                "expected": case.get("expected"), "setup": setup, "status": 0,
                "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-800:],
                "seconds": round(time.time() - started, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--out", default="/tmp/brandora_eval.json")
    ap.add_argument("--source", default="offline")
    ap.add_argument("--cases", default="")
    args = ap.parse_args()
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise SystemExit("GROQ_API_KEY is required")
    cases = [c for c in load_cases(args.source) if c["case"] >= args.start]
    if args.cases:
        wanted = {int(x) for x in args.cases.split(",") if x.strip()}
        cases = [c for c in cases if c["case"] in wanted]
    if args.limit:
        cases = cases[: args.limit]
    out = []
    for i, case in enumerate(cases, 1):
        row = run_case(case, key)
        out.append(row)
        print(json.dumps({"i": i, "case": row["case"], "status": row.get("status"),
                          "secs": row.get("seconds"), "reply": (row.get("reply") or row.get("error") or "")[:120]},
                         ensure_ascii=False), flush=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
