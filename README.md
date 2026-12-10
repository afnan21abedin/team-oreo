# Night Watch — Real-Time Bank Fraud Rule Engine

Single-worker FastAPI + Python 3.11 HTTP service implementing Byte City Bank's **Night Watch** real-time fraud rule engine.

## Architecture

```text
                    +-------------------------------------------------------+
  HTTP Requests     |                 FastAPI (uvicorn --workers 1)         |
  GET  /health  --->|  Instant liveness probe -> 200 {"status": "ok"}       |
  POST /decide  --->|                                                       |
                    |  1. validation.py   (raw JSON -> strict per-type 400) |
                    |           |                                           |
                    |  2. ordering.py     (per-session asyncio.Lock,        |
                    |           |          seq buffer, 1500ms gap timer,    |
                    |           |          409 STALE_SEQ / PAYLOAD_MISMATCH)|
                    |           |                                           |
                    |  3. session.py      (isolated Session per session_id) |
                    |      +----+-----------------------------------+       |
                    |      |                                        |       |
                    |  rules/compiler.py                      pipeline.py   |
                    |  - sha256(text) cache                   1. Money-in   |
                    |  - §1.7 fast-path parser                2. Frozen     |
                    |  - concurrent LLM API (temp=0, 5s)      3. Funds      |
                    |  - 422 COMPILATION_FAILED semantics     4. Evaluator  |
                    |                                         5. Hold cap   |
                    |  rules/evaluator.py + builtins.py       6. Freeze     |
                    |  features/engine.py (49 f.* + bisect)   7. Ledger     |
                    +-------------------------------------------------------+
```

## Build Phases

- **Phase 1 — Basic Backend**: FastAPI endpoints, raw JSON parser, table-driven strict validation (`MALFORMED_JSON`, `UNKNOWN_TYPE`, `MISSING_FIELD`, `INVALID_FIELD`, `UNKNOWN_SESSION`, `UNKNOWN_ACCOUNT`), JSON-only error handlers, `Dockerfile`.
- **Phase 2 — Banking System**: Pure-integer `Ledger`, 7-step money pipeline, Dhaka-clock hourly hold capacity (never refunded), irreversible `FREEZE` (money-in still credits), `INTERNAL` transfer mechanics, `ANALYST_VERDICT` release/capture/confirmed-fraud registration.
- **Phase 3 — Rule Engine**: Complete §2 keyword table, LLM compiler (`temperature=0`, 1 retry, 5s concurrent budget, `sha256` cache, §1.7 fast-path, §1.8 `422` preservation), strict §1.4 leaf evaluator (strict JSON types, `not`+missing, Bangla/NFC `contains_any`), all 8 built-in facts.
- **Phase 4 — Feature Engine**: Declarative registry for all 49 `f.*` features with `bisect`-indexed per-session history (`O(log n + k)`), retroactive `RULES_UPDATE` visibility, and exact Night 0 `facts` parity.
- **Phase 5 — Reliability**: Per-session `asyncio.Lock` sequencer, out-of-order buffering with `gap_timeout_ms=1500`, `409 STALE_SEQ` / `PAYLOAD_MISMATCH`, shared-Future duplicate waiting, async-offloaded compilation, structured logging, and post-`SESSION_END` TTL eviction.
- **Phase 6 — Testing & Deployment**: Wave-aware Night 0 replay harness, 1,000-night randomized differential suite against an independent oracle, 20×30 burst load test, 40-rule compiler benchmark, CI workflow, and multi-cloud deploy configs.

## How Rules Are Compiled

1. **Cache lookup**: `sha256(rule.text)` avoids recompiling identical rule texts across `RULES_UPDATE`s or sessions.
2. **Deterministic §1.7 fast-path**: Exact high-precision parser for regular desk sentences compiles in <1ms with zero network overhead.
3. **LLM fallback**: Unfamiliar phrasings compile concurrently (5s budget, `temperature=0`, JSON output, 1 retry) via `httpx` using the full §2 keyword table, §1.7 conventions, and both worked §1.7 examples. Out-of-table concepts map to `undefined.*` facts (evaluating as missing) rather than guessing nearby keywords.
4. **Failure semantics (§1.8)**: Uncompilable rulesets return `422 {"error": "COMPILATION_FAILED"}`, consume `seq`, keep `SESSION_START` alive with default rules, and keep the previous ruleset active on `RULES_UPDATE`.

## Key Assumptions

- **Multi-rule decision combination** (`combine()` in `app/rules/evaluator.py`): When multiple rules match (because earlier matched rules had `stop: false`), the final decision takes the strictest severity **`DECLINE > HOLD > APPROVE`** (aligned with Problem Statement §10.2 step 6: *"The final decision is DECLINE and any matched DECLINE rule has `freeze: true`"*). `matched_rules` preserves evaluation order, and `reason_codes` collects distinct non-`NONE` reasons in evaluation order (falling back to `["NONE"]`).
- **Duplicate fingerprinting**: `received_at` is excluded from canonical payload equality checks because §7.2 specifies no rule or pipeline step uses `received_at`.
- **Single-worker state**: All session state is in-memory per `session_id`; deployment MUST run with `--workers 1` and `numInstances/numReplicas: 1`.

## Local Setup & Testing

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your GEMINI_API_KEY / OPENAI_API_KEY / GROQ_API_KEY

# Run single-worker server
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1

# Run full pytest suite (all 6 phases)
pytest -v

# Run Night 0 wave replay harness (in-process or against deployed HTTPS URL)
python tests/replay.py
python tests/replay.py --url https://<your-deployed-url>

# Run 1,000-night randomized differential oracle test
python tests/gen_night.py --nights 1000 --messy 25

# Run burst load test (20 concurrent sessions x 30 requests)
python tests/load_test.py --sessions 20 --burst 30
python tests/load_test.py --url https://<your-deployed-url> --sessions 20 --burst 30
```

## Deployment (Public HTTPS, Single Worker, Always-On)

Ready-to-deploy configs are included for:
- **Render** (`render.yaml`): Connect this GitHub repo as a Blueprint -> set `GEMINI_API_KEY` (or `OPENAI_API_KEY` / `GROQ_API_KEY`) as a secret env var -> use Starter (always-on) plan with 1 instance.
- **Railway** (`railway.json`): New Project -> Deploy from GitHub repo -> set secret API key env var -> 1 replica, restart policy `ALWAYS`.
- **Fly.io** (`fly.toml`): `fly launch --no-deploy`, `fly secrets set GEMINI_API_KEY=...`, `fly deploy` (`min_machines_running = 1`, `auto_stop_machines = "off"`).
- **Koyeb**: Deploy from GitHub using `Dockerfile`, 1 instance, port `8000`, health check `/health`.

Verify live deployment immediately:
```bash
curl https://<your-deployed-url>/health
python tests/replay.py --url https://<your-deployed-url>
python tests/load_test.py --url https://<your-deployed-url> --sessions 20 --burst 30
```

## Pre-10:00 PM Submission Checklist

- [ ] Public HTTPS base URL deployed (`GET /health` returns `200 {"status":"ok"}` within seconds).
- [ ] LLM API key configured as a secret env var (never committed to Git).
- [ ] `python tests/replay.py --url https://<your-deployed-url>` passes **100%**.
- [ ] `python tests/load_test.py --url https://<your-deployed-url>` passes (`p99 < 2s`, `0` 5xx, `0` overdrafts).
- [ ] Always-on tier OR external keep-alive monitor (e.g., UptimeRobot / Cron-Job pinging `GET /health` every 5 min) active until **12 Dec, 10:00 PM BST**.
- [ ] GitHub repo (`https://github.com/afnan21abedin/team-oreo`) public or shared with organizers, CI green.
- [ ] Short explanation video recorded (tie-break) and submission form completed before **10:00 PM**.
