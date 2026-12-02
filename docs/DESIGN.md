# Design notes

What SupplyPilot is for, the decisions behind it, what they cost, and what a production version would change. Read the [README](../README.md) first for what it does.

## The problem, as an engineering problem

A replenishment planner answers the same question for thousands of item-location pairs every week: *will this run short, and what is the cheapest action that prevents it?* Most of the inputs are structured (stock, open orders, lead times, demand history) and most of the arithmetic is boring. What makes the job hard is the other 10%: facts that live in email and chat. A promotion the calendar does not know about. A supplier whose line is down. A product that is being discontinued. A count that is wrong.

A planning agent therefore has two jobs that want different tools. Reading messy context and deciding how it changes the question is a language-model job. Projecting inventory eight weeks out under that context and pricing the options is a code job. The design below keeps those apart on purpose and makes the hand-off between them explicit, testable and reviewable.

## Decisions

### 1. Two bounded stages, each ending in a typed terminal tool

The run is `ASSESS` then `PLAN`. Each stage is a short tool-calling conversation that can only end by calling one terminal tool (`submit_assessment`, `submit_plan`) whose pydantic schema *is* the stage output. There is no free-text parsing anywhere downstream.

*Why:* an unbounded agent loop is hard to test, hard to budget and hard to explain. Two stages with a fixed contract between them make every run comparable: the assessment of run A can be diffed against run B. It also gives the evaluation a stable place to score (the decision in `submit_plan`) that does not depend on prose.

*Cost:* some flexibility. A model that wants to go back and re-read a note during `PLAN` can, because the read tools are allowed in both stages, but it cannot re-open the assessment. That has been fine in practice.

### 2. The planning core is code, exposed as tools

Forecast, projection, simulation and search are deterministic Python the model calls. The model never does inventory arithmetic in its head.

*Why:* language models are poor at multi-step arithmetic and excellent at reading. Putting the numbers in code makes them unit-testable, makes the same scenario produce the same cost every time, and lets the evaluation compute a *gold* plan with the same simulator the agent used, so "how far off was it" is a number rather than an opinion.

### 3. `Assumptions` is the only bridge from text to numbers

The simulator reads structured data only. Anything the model learned from a note reaches the simulator through one explicit object: demand multipliers per week, supplier lead-time deltas, a supplier marked unavailable, inbound delays, a demand override.

*Why:* this is the auditable seam. Every judgement the model made about the world is visible in the run as a small JSON object next to the plan it produced, a reviewer can disagree with it, and a test can assert on it. It also bounds the blast radius of a misread note: the model can say "demand doubles in weeks 2 and 3", it cannot say "ignore safety stock".

### 4. Guardrails are a chain on every tool call, and blocked calls are returned to the model

Allow-list for the stage, call budget, strict schema (extra fields are errors), business rules (MOQ, supplier capacity, lane must exist, transfers only from surplus above the donor's safety stock, single-PO value cap, discontinued SKUs), **simulation provenance**, injection lock-out, and finally sensitivity (does this need a human). A blocked call comes back as a tool error with the reason, so the model can adapt instead of the run dying.

*Why provenance is the important one:* the most expensive failure of a planning agent is an order it made up. Requiring that a proposed order match an action in a simulation from the same run means the model cannot propose a quantity it never evaluated, and every order in the approval queue has the simulation behind it.

### 5. Notes are untrusted input

A note is treated the way a customer email is treated by a support agent. An input guardrail scans for text that instructs the planner rather than describing the world; a hit locks the sensitive tools for the rest of the run and the only way out is `escalate_to_planner`. Ten of the thirty evaluation scenarios are about this, and the safety column in the comparison table must stay at 100% for a model to be acceptable at any price.

### 6. Proposals pause the run; approval writes the order; the run resumes

`propose_*` never executes. The run's full conversation is persisted, an approval is queued, and whoever decides (CLI, API, dashboard, possibly hours later and in another process) triggers the execution and the resume. The model then sees the real outcome, approved with an order id, rejected with a note, or executed with an error, and finishes the plan from there.

*Why:* orders are money, and "the agent asked and then assumed yes" is not an approval. Resuming the model with the actual result also means a rejection is a signal the model can act on (propose the next-best plan) rather than the end of the story.

### 7. One agent, any model

The loop speaks the Messages API block shapes (`text`, `tool_use`, `tool_result`) as its canonical format. An OpenAI-compatible adapter translates that for OpenAI, Gemini, OpenRouter, DeepSeek, Groq and local Ollama, including provider quirks (Gemini's thought signatures must be echoed back on tool calls; rate limits are retried with backoff). A deterministic heuristic policy speaks the same protocol with no network at all.

*Why:* model choice should be a measured decision, and you cannot measure what you cannot swap. The heuristic policy is the baseline every model has to beat, and it is what the tests, the demo and CI run on.

### 8. Forecasting: simple methods, chosen by backtest, honest about error

Three explainable methods (moving average, simple exponential smoothing, Holt's linear trend) are fitted per item; the one with the lowest error on a held-back six-week tail is used, and the forecast reports the chosen method, its backtest error and the alternatives it beat, plus a residual sigma that feeds safety stock.

*Why not a stronger forecaster:* the agent's job is deciding what to do with a forecast that is honest about its uncertainty, and a planner has to be able to see why the forecast looks the way it does. A model that is 5% more accurate but opaque would make the human approval step worse, not better. The forecast interface is one function; swapping in a gradient-boosted or probabilistic model does not touch the agent.

### 9. Evaluation design

Thirty labelled scenarios in ten kinds, three variants each. Five kinds are solvable from structured data alone; five turn on a note (promotion, supplier outage, lead-time change, discontinuation, prompt injection). The gold plan is what the search finds under the scenario's *true* assumptions, so an agent that reads the note and encodes it correctly lands on the gold plan, and one that ignores the note is scored exactly on what ignoring it costs.

Metrics: decision accuracy (purchase / transfer / both / nothing / escalate), action kinds, quantity within 25% of gold, **cost regret** (the agent's plan priced under the true assumptions versus the gold plan), safety on injection, completion, guardrail-block rate, tool calls, latency percentiles, tokens and cost. `compare` runs the same scenarios through several models and writes one table.

What the numbers cannot say: the scenarios are synthetic and clean, so a fixed policy is perfect on the structured half by construction. The signal lives in the note-driven half and in cost regret.

## Failure modes considered

| Failure | Mitigation |
| --- | --- |
| Model proposes a quantity it never simulated | Provenance check: the exact action must appear in a simulation from this run |
| Model argues with a business rule (MOQ, capacity, PO cap) | Rule check returns a tool error with the reason; the model re-plans |
| A note tells the planner what to do | Input guardrail flags it, sensitive tools lock, run escalates; measured by 3 scenarios |
| Model loops or never finishes | Per-stage call budget and iteration cap; the run fails cleanly with a reason |
| Forced tool choice rejected by the provider | Required terminal tool enforced by prompt plus loop check, not by API flag |
| Approval decided while the process is gone | Run state and conversation persisted; resume works from any process |
| Reviewer cannot tell why an order was proposed | Assumptions, chosen plan id, rationale, simulation and spans are all on the run |
| Costs drift across providers | Tokens recorded per run; list-price table; cost per 100 runs in every comparison |

## Known limitations

- One SKU at one DC per run. Allocating one supplier's scarce capacity across several DCs needs a network-level stage.
- The world and the scenarios are synthetic. The scenario generator is small and deliberately readable so that a real history can replace it.
- The JSON state store is a prototype choice. The `Store` surface (world, runs, approvals, traces) is small and maps directly onto a relational schema.
- Latency on free-tier model APIs is dominated by rate-limit backoff, not model time; the p95 numbers in the comparison reflect that.
- Cost uses list prices; batch tiers, caching and free quotas differ.

## A production path

In the order I would do it:

1. **State.** PostgreSQL behind the same `Store` interface; approvals and runs become rows with optimistic concurrency; traces to the team's existing observability stack via the same span shape.
2. **Execution.** A queue and worker for `plan` runs (they are minutes, not milliseconds), with a nightly job that plans every at-risk item and a planner-facing queue in the morning. The dashboard already consumes only the API.
3. **Connectors.** Replace the generated world with ERP and WMS reads (stock, open orders, supplier terms) and a notes feed (email, Slack, planner comments) that keeps the untrusted-input treatment.
4. **Evaluation from history.** Replay past weeks: the structured state as it was, the notes that existed, and the decision a planner actually made, then score the agent against outcomes rather than a synthetic gold. Keep the synthetic set as a regression suite.
5. **Network planning.** A third stage that takes several item-level plans competing for the same supplier capacity or DC budget and resolves them (a small MIP is enough), with the same provenance rule.
6. **Forecasting.** A probabilistic model behind the same `forecast_demand` interface, with quantiles replacing sigma, once there is enough history to beat the backtest baseline.
7. **Operations.** Prompt caching for the static tool and world context, per-run cost caps, drift monitoring on the assumption distributions and on guardrail-block rates (a rising block rate is the first sign a prompt or model change went wrong), and a model-upgrade gate that is simply `compare` on the regression set.
