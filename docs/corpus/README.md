# Customer-conversation corpus and scorecard

`tests/corpus/conversations.json` holds 36 realistic conversations (49 turns) in Egyptian Arabic, Franco, English and
mixed Arabic/English, plus the starter dialogues Bosla and Roddely publish on their own pages (bosla.io/ai-sales-agent,
roddely.com) and the four starter questions from Roddely's test console. Each turn carries the expected behaviour and the
machine checks used for grading.

Run it on the real signed path:

    python tools/run_customer_corpus.py --json docs/corpus/scorecard_after.json --markdown docs/corpus/SCORECARD_AFTER.md

Every turn goes through the FastAPI app's `/v2/ai/respond` route with an RS256 context token, the six-tool Backend
contract, history replay and the order-draft state machine. The Backend is the repository's synthetic transport
(`app/offline_demo.py`), so the run is deterministic and needs no network or model key. Business 1 is the store's
handmade line; business 2 is the deployed demo-store catalogue (no size field).

## Results

| | Conversations | Turns |
|---|---|---|
| Before (repo as pushed) | 24/36 | 33/49 (67.3%) |
| After  | 36/36 | 49/49 (100%) |

Repo test suite: 40 failed / 1213 passed / 16 collection errors, against 42 failed / 1211 passed / 16 errors on the
unmodified repo. No test regressed; two that were failing now pass. Four tests were updated because they pinned
behaviour this work intentionally changes (greeting turns may now read the catalogue once to build the starter
questions, and the order line carries a total, so a bare digit no longer proves a stock leak).

## Fixed in this pass

1. A quantity or colour answer after a clarifying question completes the pending purchase: the customer's own earlier
   request and the new answer are read together, so the draft carries product and quantity in both orders
   (quantity then colour, colour then quantity).
2. The order line states the total ("الإجمالي 700 جنيه").
3. "أعرف أطلب إزاي؟" is answered from the store's own help text, which explains the ordering flow.
4. Starter questions on the first reply of a new conversation, on by default (STARTER_SUGGESTIONS_ON_GREETING).

## Known gaps

1. An English noun the catalogue does not contain ("sunflower") reaches the right two products and asks which one; the
   deterministic layer cannot translate it, the LLM expander does that in production.
2. The total is stated for a single-variant order; a multi-line order has no combined total yet.
3. Interactive WhatsApp buttons are not implemented: the suggestions are a numbered list in the reply text, which every
   channel renders. Interactive reply buttons or a list message would be a Backend/Meta-side change.
