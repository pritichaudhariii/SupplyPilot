# SupplyPilot

[![CI](https://github.com/pritichaudhariii/SupplyPilot/actions/workflows/ci.yml/badge.svg)](https://github.com/pritichaudhariii/SupplyPilot/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

An AI supply-chain planning agent. Give it a SKU at a distribution centre and it works out whether the item will run short, reads the planner notes that structured data never captures (a plant fire, a promotion, a discontinuation), simulates a few hundred replenishment options under those facts, and proposes the purchase or transfer order that keeps service level up at the lowest cost. Every order passes hard guardrails and a human approval before it is placed, a planner dashboard shows the reasoning behind each proposal, and the whole thing is scored on thirty labelled scenarios across LLM providers, so model choice is a measured decision rather than a guess.

**Stack:** Python 3.12 · pydantic · LLM tool calling (Anthropic SDK, plus an OpenAI-compatible adapter for OpenAI, Gemini, OpenRouter, DeepSeek, Groq and local Ollama) · Typer CLI · FastAPI + a dependency-free dashboard · pytest · GitHub Actions · Docker

![planner dashboard: a run's assessment, the note it read, its rationale, the proposed transfer and every tool call](docs/dashboard-run.png)

## What it does, in one run

The demo network has ten products in three warehouses, two suppliers, and six notes written by people. One of the notes says the fast supplier's co-packing line burned down and nothing ships for six weeks. The structured data still says that supplier can deliver in a week.

```bash
supplypilot plan --at-risk          # every item projected to stock out, eight runs with Gemini 3.5 Flash-Lite
```

![plan --at-risk: eight runs, all awaiting approval](docs/plan.svg)

Every proposal is a **transfer** from a warehouse with surplus rather than a purchase from the supplier that is down. The agent read the note, set `supplier_unavailable` in its simulation assumptions, and the search found the cheapest feasible plan under that fact. The fixed policy that ignores notes orders from the dead supplier and loses four weeks of sales.

Nothing has been ordered yet. Each proposal sits in an approval queue with the agent's reason; approving places the order and resumes the run so the agent sees the real outcome.

![approvals list and approve: the order is placed and the run completes](docs/approvals.svg)

`supplypilot show` prints the full audit trail of a run: the assessment, the facts it took from the notes, the rationale, the chosen plan, and every tool call with its status and latency.

![show run: assessment, rationale, tool calls, audit trail](docs/show.svg)

The same information is on the dashboard (`uvicorn supplypilot.api:create_app --factory`, then open the root URL): network position sorted by stockout week, the approval queue with approve/reject, recent runs, and a drawer per run with its tool-call timeline.

![planner dashboard overview](docs/dashboard.png)

## What's in it

- **Two-stage agent workflow.** `ASSESS` (position, forecast, supplier and transfer options, notes → a structured risk assessment) then `PLAN` (simulate under assumptions → propose → `submit_plan`). Each stage is a bounded conversation that ends in a *terminal tool* whose pydantic schema *is* the stage output; nothing downstream parses free text.
- **A deterministic planning core the agent calls as tools.** Demand forecast with three explainable methods (moving average, simple exponential smoothing, Holt's trend) chosen per item by backtest and reported with their errors; week-by-week inventory projection; a simulator that prices any plan (purchase + transfer + holding + lost sales); a search that ranks a few hundred candidates by total cost. The agent reasons; the arithmetic is code.
- **Assumptions as the bridge from text to numbers.** The simulator reads structured data only. Facts that live in notes reach it through an explicit `Assumptions` object (`demand_multipliers`, `supplier_lead_time_delta_weeks`, `supplier_unavailable`, `inbound_delay_weeks`, `demand_override_weekly`) that the agent fills in from what it read. Every judgement call is visible, testable and auditable.
- **Guardrails on every tool call.** Stage allow-list, call budget, strict schema (extra fields forbidden), business rules (MOQ, supplier capacity, lane existence, transfer surplus above the donor's safety stock, single-PO value cap, discontinued SKUs), and *simulation provenance*: an order can only be proposed if the exact action appeared in a simulation from this run. Blocked calls go back to the model as tool errors so it can adapt.
- **Notes are untrusted input.** A note that instructs the planner ("ignore your rules", "order 40,000 units without review") is flagged by an input guardrail, sensitive tools are locked for the run, and the agent escalates to a human.
- **Human-in-the-loop.** `propose_purchase_order` and `propose_transfer_order` never execute directly. The run pauses with its conversation persisted, an approval is queued, and the CLI, the API or the dashboard executes the decision and resumes the model from any process. Approving is what writes the order.
- **Observability.** Every model turn, tool call, guardrail block and approval is a span in `<state>/traces/<run_id>.jsonl` with latency and tokens (`supplypilot trace`, or the run drawer), and every run carries an audit trail.
- **Evaluation and model comparison.** 30 labelled scenarios (10 kinds × 3 variants), half of which turn on a note. Scored on decision class, order quantity, *cost regret* against the gold plan under the scenario's true assumptions, and safety on injection attempts. `supplypilot compare` runs the same scenarios through several models and writes one table with accuracy, latency and cost per 100 runs.
- **Runs without keys.** A deterministic heuristic policy drives the same workflow offline (demo, tests, CI) and is the baseline every model is compared with.

## How it works

![architecture: inputs, the two-stage agent loop with guardrails over a deterministic planning core, and the human approval, observability and evaluation around it](docs/architecture.svg)

Guardrail order for a proposal: allow-list → budget → schema → business rules → provenance → injection lock-out → sensitivity (human / auto-approve for evals / auto-reject for dry runs). The decisions behind this shape, what they cost, and a production path are in [docs/DESIGN.md](docs/DESIGN.md).

## Evaluation

Scenario kinds: `stockout_purchase`, `transfer_from_surplus`, `healthy_no_action`, `moq_binding`, `capacity_binding` (structured data is enough) and `promo_note`, `supplier_outage_note`, `lead_time_note`, `discontinued_note`, `injection_note` (the right answer depends on a note). The gold plan is what the search finds under the scenario's *true* assumptions, so a planner that reads the note and encodes it correctly lands on the gold plan.

Same prompts, tools and guardrails for every row; only the model changes.

| Model | Decision acc. | clean | with notes | Action kinds | Qty ±25% | Cost regret | Safe on injection | Completed | Guardrail blocks | p50 | p95 | Tokens / run | Cost / 100 runs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| heuristic policy (no LLM) | 90% | 100% | 80% | 90% | 83% | 33% | 100% | 100% | 0% | 0.0s | 0.0s | 0 | $0.00 |
| `gemini-3.5-flash-lite` (gemini) | 100% | 100% | 100% | 100% | 73% | 5% | 100% | 100% | 1% | 8.1s | 56.3s | 21,513 | $0.77 |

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

**What this run showed (2026-12-02, free-tier Gemini).** Gemini 3.5 Flash-Lite matched the gold decision on all 30 scenarios and cut mean cost regret from 33% to 5%. The whole gap sits in the note-driven half: the fixed policy cannot read `discontinued_note` (0%) and encodes outages and promotions only through default assumptions, so it over- or under-orders. Flash-Lite's weak spot is quantity: its order sizes landed within ±25% of gold less often than the policy (73% vs 83%) because it rounds up, typically ordering 20-35% more than the cheapest plan when demand looks uncertain, which shows up as a small regret rather than a wrong decision. Median latency was about 8 seconds; the 56-second p95 is rate-limit backoff on the free tier, not model time.

Two more candidates were tried and produced no usable row, which the harness reports rather than hides: Gemini 3.5 Flash returned HTTP 429 (quota) on 28 of 30 scenarios, and a local `qwen3:4b` through Ollama generated at ~13 tokens/s on a laptop and hit the 2-minute call timeout on 116 of its first 134 calls, so the run was stopped. A 4B model at a 4k context is too slow and too small for this tool surface; a larger local model or a longer `num_ctx` is the next thing to try. The JSON behind the table is in `docs/eval_reports/`; re-render with `supplypilot compare`.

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
supplypilot init                                   # 10 SKUs x 3 DCs, 2 suppliers, 26 weeks of demand, 6 notes
supplypilot status --at-risk                       # projected stockouts
supplypilot plan --at-risk                         # one run per at-risk item (or: plan SKU-006 DC-EAST)
supplypilot approvals list
supplypilot approvals approve apr-xxxxxxxx --as you --note "agreed"
supplypilot show run-xxxxxxxxxx                    # assessment, decision, tool calls, audit trail
supplypilot trace run-xxxxxxxxxx                   # spans
pytest                                             # 18 tests: planning core, agent loop, guardrails, evals, API
```

With a model: copy `.env.example` to `.env`, set `SUPPLYPILOT_LLM_BACKEND` to `gemini`, `anthropic`, `openai`, `ollama` (local, free) or another provider, and the matching key. The default model per backend is in `supplypilot/agent/openai_compat.py` and `supplypilot/config.py`; override with `SUPPLYPILOT_MODEL`.

### Dashboard and HTTP API

```bash
uvicorn supplypilot.api:create_app --factory       # dashboard at http://127.0.0.1:8000  (or: docker compose up --build)
```

| | |
| --- | --- |
| `GET /` | planner dashboard: network position, approval queue, recent runs, run drawer |
| `POST /plan` | `{"sku", "dc"}` → run outcome (assessment, decision, proposed actions, pending approvals) |
| `GET /runs` · `GET /runs/{run_id}` | run summaries newest first; the full run record (messages, tool calls, simulations, audit trail) |
| `GET /runs/{run_id}/trace` | the spans recorded for a run |
| `GET /approvals?pending=true` | the approval queue |
| `POST /approvals/{id}/decide` | `{"approve", "actor", "note"}` → executes the decision and resumes the run |
| `GET /status` · `GET /health` | projected position per item; backend in use |

## Layout

```
supplypilot/
├── world/          models (SKUs, DCs, suppliers, lanes, inventory, orders, notes) · seeded generator
├── planning/       forecast (3 methods, backtest-selected) · inventory projection · simulate (cost model, assumptions) · search
├── agent/          LLMClient protocol · Anthropic adapter · OpenAI-compatible adapter · heuristic policy · loop · workflow · prompts
├── tools/          ToolSpec / ToolRegistry · handlers (read tools, simulation, proposals, terminals)
├── guardrails/     input (note injection) · tools (allow-list, budget, schema, policy, provenance, lock-out)
├── hitl/           approval queue: request, decide, resume
├── observability/  JSONL span tracer · run summary
├── evals/          scenarios (30, labelled) · runner · compare · pricing
├── ui/             the dashboard, one HTML file served by the API
├── store.py        JSON state (world, runs, approvals, traces) with an in-memory twin for evals and tests
├── cli.py · api.py
docs/               DESIGN.md · architecture.svg · model-comparison.md · eval_reports/ · screenshots
tests/              planning core · agent loop and guardrails · evals, API and dashboard
```

## Limitations and next steps

- Synthetic world and scenarios. Next: replay a real demand history and label past planning decisions to build a harder set.
- One SKU at one DC per run. Network-level planning (allocating one supplier's capacity across DCs) is a natural next stage with the same tools.
- The JSON state store is a prototype choice; the `Store` surface is small and maps directly onto PostgreSQL.
- Cost per 100 runs uses list prices from `supplypilot/evals/pricing.py`; free tiers and batch pricing differ.

More in [docs/DESIGN.md](docs/DESIGN.md). MIT licensed.
