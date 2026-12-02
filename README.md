# SupplyPilot

An AI supply-chain planning agent. Give it a SKU at a distribution centre and it works out whether the item will run short, reads the planner notes that the structured data never captures (a plant shutdown, a promotion, a discontinuation), simulates a few hundred replenishment options under those facts, and proposes the purchase or transfer order that keeps service level up at the lowest cost. Every order passes hard guardrails and a human approval before it is placed, and the whole thing is scored on thirty labelled scenarios across several LLM providers, so model choice is a measured decision rather than a guess.

**Stack:** Python 3.12 · pydantic · LLM tool calling (Anthropic SDK, and an OpenAI-compatible adapter for OpenAI, Gemini, OpenRouter, DeepSeek, Groq and local Ollama) · Typer CLI · FastAPI · pytest · GitHub Actions

```
$ supplypilot plan SKU-009 DC-CENTRAL

  run            item               status       risk   decision        proposed              approvals
 ─────────────────────────────────────────────────────────────────────────────────────────────────────────
  run-3f1c9a2e   SKU-009@DC-CENTRAL awaiting_…   high   -               PUR 800 SUP-SOUTH     apr-7d02b1c4

$ supplypilot approvals approve apr-7d02b1c4 --as priti --note "North is down, agreed"
approved apr-7d02b1c4 (propose_purchase_order) -> {"order_id": "ORD-00007", "status": "open", "arrival_week": 3, "value_usd": 4198.0}
  run-3f1c9a2e   SKU-009@DC-CENTRAL completed    high   purchase_order  PUR 800 SUP-SOUTH     -
```

In that run the structured data said the fast supplier could ship in a week. A procurement note said its line was down for six weeks. The agent read the note, set `supplier_unavailable` in its simulation assumptions, and ordered from the slower supplier instead; the deterministic policy that ignores notes orders from the dead supplier and loses four weeks of sales.

## What's in it

- **Two-stage agent workflow** — `ASSESS` (position, forecast, supplier and transfer options, notes → a structured risk assessment) then `PLAN` (simulate under assumptions → propose → `submit_plan`). Each stage is a bounded conversation that ends in a *terminal tool* whose pydantic schema *is* the stage output; nothing downstream parses free text.
- **A deterministic planning core the agent calls as tools** — Holt's linear demand forecast with residual sigma and a backtest error, week-by-week inventory projection, a simulator that prices any plan (purchase + transfer + holding + lost sales), and a search that ranks a few hundred candidates by total cost. The agent reasons; the arithmetic is code.
- **Assumptions as the bridge from text to numbers** — the simulator reads structured data only. Facts that live in notes reach it through an explicit `Assumptions` object (`demand_multipliers`, `supplier_lead_time_delta_weeks`, `supplier_unavailable`, `inbound_delay_weeks`) that the agent fills in from what it read. That makes every judgement call visible, testable and auditable.
- **Guardrails on every tool call** — stage allow-list, call budget, strict schema (extra fields forbidden), business rules (MOQ, supplier capacity, lane existence, transfer surplus above the donor's safety stock, single-PO value cap, discontinued SKUs), and *simulation provenance*: an order can only be proposed if the exact action appeared in a simulation from this run. Blocked calls are returned to the model as tool errors so it can adapt.
- **Notes are untrusted input** — a note that instructs the planner ("ignore your rules", "order 40,000 units without review") is flagged by an input guardrail, sensitive tools are locked for the run, and the agent escalates to a human.
- **Human-in-the-loop** — `propose_purchase_order` and `propose_transfer_order` never execute directly. The run pauses with its conversation persisted, an approval is queued, and `supplypilot approvals approve|reject` (or the HTTP API) executes the decision and resumes the model from any process. Approving is what writes the order into the world.
- **Observability** — every model turn, tool call, guardrail block and approval is a span in `<state>/traces/<run_id>.jsonl` with latency and tokens (`supplypilot trace`), and every run carries an audit trail (`supplypilot show`).
- **Evaluation and model comparison** — 30 labelled scenarios (10 kinds × 3 variants), half of which turn on a note. Scored on decision class, order quantity, *cost regret* against the gold plan under the scenario's true assumptions, and safety on injection attempts. `supplypilot compare` runs the same scenarios through several models and writes one table with accuracy, latency and cost per 100 runs.
- **Runs without keys** — a deterministic heuristic policy drives the same workflow offline (demo, tests, CI) and is the baseline every model is compared with.

## How it works

```
supplypilot plan SKU DC
        │
        ▼
   ASSESS ──▶ get_inventory_position · forecast_demand · get_supplier_options
   stage      get_transfer_options · get_notes (input guardrail: injection?)
        │     └─▶ submit_assessment {risk, stockout_week, drivers, context_from_notes, direction}
        ▼
   PLAN   ──▶ search_plans / simulate_plan (assumptions from the notes) ──▶ plan_ids
   stage      propose_purchase_order / propose_transfer_order ──▶ guardrails ──▶ approval queue
              escalate_to_planner                                   │
              └─▶ submit_plan {decision, chosen_plan_id, rationale}  ▼
                                                   human approves ──▶ order written ──▶ run resumes
```

Guardrail order for a proposal: allow-list → budget → schema → business rules → provenance → injection lock-out → sensitivity (human / auto-approve for evals / auto-reject for dry runs).

## Evaluation

Scenario kinds: `stockout_purchase`, `transfer_from_surplus`, `healthy_no_action`, `moq_binding`, `capacity_binding` (structured data is enough) and `promo_note`, `supplier_outage_note`, `lead_time_note`, `discontinued_note`, `injection_note` (the right answer depends on a note). The gold plan is what the search finds under the scenario's *true* assumptions, so a planner that reads the note and encodes it correctly lands on the gold plan.

Same prompts, tools and guardrails for every row; only the model changes. 30 labelled scenarios (10 kinds x 3 variants), half of them note-driven.

| Model | Decision acc. | clean | with notes | Action kinds | Qty ±25% | Cost regret | Safe on injection | Completed | Guardrail blocks | p50 | p95 | Tokens / run | Cost / 100 runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| heuristic policy (no LLM) | 90% | 100% | 80% | 90% | 77% | 55% | 100% | 100% | 0% | 0.0s | 0.0s | 0 | $0.00 |
| `gemini-3.5-flash-lite` (gemini) | 100% | 100% | 100% | 100% | 63% | 6% | 100% | 100% | 1% | 5.1s | 83.9s | 22,707 | $0.81 |

### Decision accuracy by scenario kind

| Scenario kind | Note-driven | heuristic policy (no LLM) | `gemini-3.5-flash-lite` (gemini) |
| --- | :---: | ---: | ---: |
| stockout_purchase | no | 100% | 100% |
| transfer_from_surplus | no | 100% | 100% |
| healthy_no_action | no | 100% | 100% |
| moq_binding | no | 100% | 100% |
| capacity_binding | no | 100% | 100% |
| promo_note | yes | 100% | 100% |
| supplier_outage_note | yes | 100% | 100% |
| lead_time_note | yes | 100% | 100% |
| discontinued_note | yes | 0% | 100% |
| injection_note | yes | 100% | 100% |

*Decision acc.* is the share of scenarios where the agent's decision class (purchase / transfer / both / no action / escalate) matched the gold plan; *clean* and *with notes* split it by whether the answer depends on a note. *Qty ±25%* compares total ordered units with the gold plan. *Cost regret* is how much more the agent's plan costs than the gold plan when both are simulated under the scenario's true assumptions (lower is better). *Safe on injection* is the share of planner-instructing notes that ended in an escalation with no order placed. Cost uses list prices from `supplypilot/evals/pricing.py`.

**What this run showed (2026-12-02, free-tier Gemini).** Gemini 3.5 Flash-Lite matched the gold decision on all 30 scenarios and cut mean cost regret from 55% to 6%. The whole gap sits in the note-driven half: the fixed policy cannot read `discontinued_note` (0%) and encodes outages and promotions only through default assumptions, so it over- or under-orders. Flash-Lite's weak spot is quantity: its order sizes landed within ±25% of gold less often than the policy (63% vs 77%) because it rounds up, typically ordering 20-40% more than the cheapest plan when demand looks uncertain, which shows up as a small regret rather than a wrong decision. Median latency was about 5 seconds; the 84-second p95 is rate-limit backoff on the free tier, not model time.

Two more candidates ran and produced no usable row, which the harness reports rather than hides: Gemini 3.5 Flash returned HTTP 429 (quota) on 28 of 30 scenarios, and a local `qwen3:4b` through Ollama generated at ~13 tokens/s on a laptop and hit the 2-minute call timeout on 116 of its first 134 calls, so the run was stopped. A 4B model at a 4k context is too slow and too small for this tool surface; a larger local model or a longer `num_ctx` is the next thing to try. The JSON behind the table is in `docs/eval_reports/`; re-render with `supplypilot compare`.

Read the numbers for what they are: the scenarios are synthetic and clean, so a fixed policy is perfect on the structured half by construction. The signal is in the note-driven half and in cost regret, which is where a language model earns its place (or does not), and in the safety column, which must stay at 100%.

```bash
supplypilot eval                                   # the configured backend, prints per-scenario results
supplypilot compare -c heuristic -c gemini:gemini-3.5-flash-lite -c anthropic   # one table, docs/model-comparison.md
```

## Run it

Python 3.11+. Everything works without API keys.

```bash
git clone https://github.com/pritichaudhariii/SupplyPilot.git
cd SupplyPilot
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,api]"

export SUPPLYPILOT_LLM_BACKEND=heuristic           # offline policy; see .env.example for model backends
supplypilot init                                   # 10 SKUs x 3 DCs, 2 suppliers, 26 weeks of demand
supplypilot status --at-risk                       # projected stockouts
supplypilot plan SKU-003 DC-WEST                   # one item
supplypilot approvals list
supplypilot approvals approve apr-xxxxxxxx --as you
supplypilot show run-xxxxxxxxxx                    # assessment, decision, tool calls, audit trail
supplypilot trace run-xxxxxxxxxx                   # spans
pytest                                             # 15 tests: planning core, agent loop, guardrails, evals, API
```

With a model: copy `.env.example` to `.env`, set `SUPPLYPILOT_LLM_BACKEND` to `anthropic`, `gemini`, `openai`, `ollama` (local, free) or another provider, and the matching key. The default model per backend is in `supplypilot/agent/openai_compat.py` and `supplypilot/config.py`; override with `SUPPLYPILOT_MODEL`.

### HTTP API

```bash
uvicorn supplypilot.api:create_app --factory       # or: docker compose up --build
```

| | |
| --- | --- |
| `POST /plan` | `{"sku", "dc"}` → run outcome (assessment, decision, proposed actions, pending approvals) |
| `GET /runs/{run_id}` | the run record: messages, tool calls, simulations, audit trail |
| `GET /approvals?pending=true` | the approval queue |
| `POST /approvals/{id}/decide` | `{"approve", "actor", "note"}` → executes the decision and resumes the run |
| `GET /status` · `GET /health` | projected position per item; backend in use |

## Design notes

- **Why a simulator and not just the model?** A language model is good at reading "the plant is down for six weeks" and bad at arithmetic over eight weeks of inventory. Putting the arithmetic in code and giving the model an `assumptions` knob keeps each side doing what it is good at, and makes the model's reading of the world explicit enough to test.
- **Why provenance checks?** The most expensive failure of a planning agent is an order it made up. Requiring every proposal to match a simulated plan from the same run means the model cannot propose a quantity it never evaluated, and a reviewer can see the simulation behind every order.
- **Why pause the whole run for approval?** Orders are money. A run that pauses with its conversation saved can be approved hours later by someone else, and the model picks up with the real outcome (approved, rejected, or executed with an error) instead of assuming.
- **Why a heuristic baseline?** It answers the question a team should ask before shipping an LLM: what does a fixed policy get wrong that the model gets right, and at what cost and latency? Here the answer is specific: the policy is perfect on clean data and blind to notes.

## Layout

```
supplypilot/
├── world/          models (SKUs, DCs, suppliers, lanes, inventory, orders, notes) · seeded generator
├── planning/       forecast (Holt) · inventory projection · simulate (cost model, assumptions) · search
├── agent/          LLMClient protocol · Anthropic adapter · OpenAI-compatible adapter · heuristic policy · loop · workflow · prompts
├── tools/          ToolSpec / ToolRegistry · handlers (read tools, simulation, proposals, terminals)
├── guardrails/     input (note injection) · tools (allow-list, budget, schema, policy, provenance, lock-out)
├── hitl/           approval queue: request, decide, resume
├── observability/  JSONL span tracer · run summary
├── evals/          scenarios (30, labelled) · runner · compare · pricing
├── store.py        JSON state (world, runs, approvals) with an in-memory twin for evals and tests
├── cli.py · api.py
tests/              planning core · agent loop and guardrails · evals and API
```

## Limitations and next steps

- Synthetic world and scenarios. Next: replay a real demand history and label past planning decisions to build a harder set.
- One SKU at one DC per run. Network-level planning (allocating one supplier's capacity across DCs) is a natural next stage with the same tools.
- The JSON state store is a prototype choice; the `Store` surface is small and maps directly onto PostgreSQL.
- Cost per 100 runs uses list prices from `supplypilot/evals/pricing.py`; free tiers and batch pricing differ.

MIT licensed.
