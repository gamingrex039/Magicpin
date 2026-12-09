# Vera AI Challenge — Grounded 4-Context Merchant & Customer Assistant

## Approach
We built a deterministic, context-grounded composition and multi-turn orchestration engine (`bot.py`, `composer.py`, `conversation_handlers.py`) powered by `gemini-3.5-flash-lite` (with automatic failover across `gemini-3.1-flash-lite`, `gemini-4-hydrogen`, and `gemini-3.8-flash`) via the modern `google-genai` Interactions API (`store=False`, `thinking_level="low"`, `seed=20260426`, Pydantic `response_format` JSON schema).

### Architecture
1. **Stateful Versioned Context Store (`POST /v1/context`, `GET /v1/healthz`, `POST /v1/teardown`)**:
   Enforces strict `(scope, context_id)` idempotency (`409 stale_version` on `version <= current`), `400` validation on invalid scopes, and atomic version replacement so mid-test adaptive injections (Phase 3 digest additions, performance shifts, new customer profiles) take effect immediately.
2. **Pre-LLM Grounded Brief Extraction (`build_grounded_brief`)**:
   Before prompting Gemini, Python deterministically extracts verified comparisons against `peer_stats`, matches `trigger.payload` references to `category.digest`, flags placeholder triggers (`is_placeholder_trigger`) to prevent fabrication, separates active `merchant.offers` from suggested `category.offer_catalog` templates, enforces customer opt-in consent (`is_customer_eligible`), and resolves language preferences (`hi-en mix`, `hi`, `en`).
3. **Concurrent Async Composition (`POST /v1/tick`)**:
   Filters out already-suppressed `suppression_key`s, opted-out customers/merchants, and duplicates; ranks triggers by `urgency`; caps at 20 actions/tick; executes up to 8 Gemini calls concurrently within an 11.5s budget (well under the 15s/30s timeouts); validates against `vocab_taboo` and hallucinated URLs; and retains a zero-hallucination deterministic fallback if any upstream call times out.
4. **Replay-Safe Multi-Turn State Machine (`POST /v1/reply`)**:
   Resolves full merchant/category/customer/trigger context even when `merchant_id` is omitted; handles WhatsApp auto-reply streaks (`send` owner nudge -> `wait` -> `end`); triggers immediate action-mode execution on explicit commitment without re-qualifying; gracefully exits + suppresses 30d on hostility; redirects off-topic curveballs; matches Hinglish/English mid-conversation; and guarantees anti-repetition.

## Tradeoffs Made
- **In-memory State + Deterministic Payload Caching**: Fast, atomic, and clean for single-instance evaluation; production deployment across multiple workers would move `contexts`, `conversations`, and suppression sets to Redis/PostgreSQL.
- **Structured Single-Pass + Corrective Taboo Retry**: Using JSON Schema structured outputs with `thinking_level="low"` keeps latency under 2–3s per message while preserving high decision quality and strict schema validity.

## What Additional Context Would Help Most
1. **Structured Appointment / Slot Availability Feed**: Real-time open booking slots per merchant so recall/winback messages don't have to fall back to open-ended time requests when trigger payloads are minimal.
2. **Historical Campaign Conversion Telemetry**: Per-locality, per-vertical reply/conversion rates by message framing (curiosity vs. loss aversion vs. social proof) to adapt compulsion lever selection per merchant segment.

## Running Locally & Deploying
```powershell
# 1. Install dependencies & run automated unit/integration tests
pip install -r requirements.txt
python -m unittest tests/test_bot.py -v

# 2. Set GEMINI_API_KEY (and optional BOT_TEAM_NAME / BOT_CONTACT_EMAIL) in .env
# 3. Generate canonical 30-pair submission.jsonl
python generate_submission.py

# 4. Run local HTTP server + simulator
uvicorn bot:app --host 0.0.0.0 --port 8080
python judge_simulator.py
```
For Render deployment, push to GitHub and deploy with `uvicorn bot:app --host 0.0.0.0 --port $PORT` (configured in `render.yaml`), setting `GEMINI_API_KEY` and `BOT_CONTACT_EMAIL` in Render Environment Variables.
