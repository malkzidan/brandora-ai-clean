# Brandora AI Service

The conversational layer of Brandora, a graduation project: a store owner manages a catalogue, and their customers talk to the shop on WhatsApp in Egyptian Arabic. This service reads the customer's message, grounds every answer in the shop's live catalogue and policies, and carries the conversation through to a confirmed order.

The service never invents a product, a price or a policy. Every fact in a reply comes from the backend, and the reply is checked against that evidence before it is sent.

## What it does

- **Understands the customer's language.** Egyptian Arabic, English and franco-Arabic, including the shorthand people actually type: pronouns ("هاخد 2 منها"), ordinals ("عايزة أول منتج ظهر ده"), bare sizes and colours, and corrections mid-checkout.
- **Grounds every answer in the shop.** Products, variants, prices, stock, working hours, delivery rules and return policy are read from the backend on each turn. When the shop has no answer, the reply says so rather than guessing.
- **Runs the checkout.** Collects name, phone and address one field at a time, keeps a draft the customer can change, shows a summary with the delivery fee stated separately, and creates the order only on an explicit confirmation.
- **Hands over to the owner.** Repeated misunderstanding, a complaint, or a request the shop has no answer for switches the conversation to the owner instead of looping.
- **Speaks in the shop's voice.** Replies are generated from the shop's own wording and are checked for language, numbers and claims before they leave the service.

## Architecture

```
WhatsApp Cloud API
        │  webhook (signed)
        ▼
NestJS backend  ──  catalogue, orders, conversations, auth, PostgreSQL
        │  /v2/ai/respond  (service token, signed customer context)
        ▼
Brandora AI service (this repository)
```

Inside the service a turn moves through four stages:

| Stage | Module | Responsibility |
| --- | --- | --- |
| Understand | `app/chat`, `app/nlu.py`, `app/layer1.py` | intent, slots, references to earlier turns |
| Retrieve | `app/data`, `app/clients` | catalogue search, business rules, conversation history from the backend |
| Plan | `app/pipeline` | which facts the reply may use, order draft state, evidence guard |
| Respond | `app/providers`, `app/prompts`, `app/whatsapp_format.py` | model or rules reply, then formatting for WhatsApp |

Supporting packages: `app/schemas` (request, response and order-draft contracts), `app/config.py` (settings and secrets), `app/ingress.py` (signature and proxy checks).

## Stack

- Python 3.13, FastAPI, Pydantic v2
- Groq and Gemini behind one provider interface, with a deterministic rules path when no model is configured
- httpx for the internal backend client
- pytest for the test suite
- Railway for deployment (`railway.json`, RAILPACK builder, `/health/live` healthcheck)

## Running locally

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

cp .env.example .env.local         # then fill in the values below
python -m app.local --env-file .env.local
```

The service listens on `http://127.0.0.1:8000`, with interactive docs at `/docs`.

Required settings in `.env.local`:

| Variable | Purpose |
| --- | --- |
| `GROQ_API_KEY` | model provider key, leave empty to run on the rules path |
| `BACKEND_BASE_URL` | the NestJS backend, `http://127.0.0.1:3000` locally |
| `AI_SERVICE_TOKEN` | token the backend presents to this service |
| `BACKEND_SERVICE_TOKEN` | token this service presents to the backend |
| `BACKEND_CONTEXT_PUBLIC_KEY` | public key used to verify the signed customer context |

Generate the three local secrets with `python tools/gen_dev_keys.py`, and check the setup with `python tools/check_setup.py`.

## Tests

```bash
pytest
python tools/run_customer_corpus.py
```

`pytest` covers the units and the regressions. The corpus runs 150 Arabic, franco and English conversations, 413 turns in all, through the real request path without network access or a model key.

## Deployment

The service runs as `python -m app.server` and exposes `/health/live` and `/ready`. Configuration is entirely through environment variables; nothing is read from disk. `main.py` exposes the same application as an ASGI object for platforms that expect one.

## Team

Brandora is a graduation project built by four students:

- **Malak Zidan**: AI service (this repository)
- **Shrouq Shaker**: backend, NestJS API, database and WhatsApp integration
- **Yomna Abu Zeid**: backend, NestJS API, database and WhatsApp integration
- **Yasmin Hosam**: Android application for the store owner
