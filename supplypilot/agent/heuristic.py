"""HeuristicLLM: a deterministic, offline stand-in for the model.

It speaks the tool-calling protocol (reads the offered tools and the conversation, returns
tool_use blocks), so the whole workflow - guardrails, approvals, persistence, evals - runs
without an API key. As a planner it is a fixed policy: assess from the tools, then take the
cheapest plan `search_plans` returns under *no* assumptions. It cannot read notes, which is
exactly the gap the language model is there to close; the evaluation measures that gap."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from .llm import LLMResponse


def _tool_block(name: str, inp: dict) -> dict:
    return {"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex[:8]}", "name": name, "input": inp}


def _tool(name: str, inp: dict) -> LLMResponse:
    return LLMResponse(content=[_tool_block(name, inp)], stop_reason="tool_use")


def _first_user_text(messages: list[dict]) -> str:
    for m in messages:
        if m["role"] == "user":
            return m["content"] if isinstance(m["content"], str) else "\n".join(
                b.get("text", "") for b in m["content"] if b.get("type") == "text")
    return ""


def _extract_block(text: str, tag: str) -> Any:
    m = re.search(rf"<{tag}>\n?(.*?)\n?</{tag}>", text, re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(1))
    except ValueError:
        return {}


def _called_tools(messages: list[dict]) -> list[str]:
    names = []
    for m in messages:
        if m["role"] == "assistant" and isinstance(m["content"], list):
            names += [b["name"] for b in m["content"] if b.get("type") == "tool_use"]
    return names


def _tool_results(messages: list[dict]) -> dict[str, dict]:
    """Latest successful result per tool name."""
    ids: dict[str, str] = {}
    for m in messages:
        if m["role"] == "assistant" and isinstance(m["content"], list):
            for b in m["content"]:
                if b.get("type") == "tool_use":
                    ids[b["id"]] = b["name"]
    results: dict[str, dict] = {}
    for m in messages:
        if m["role"] == "user" and isinstance(m["content"], list):
            for b in m["content"]:
                if b.get("type") == "tool_result" and b["tool_use_id"] in ids:
                    try:
                        payload = json.loads(b["content"]) if isinstance(b["content"], str) else b["content"]
                    except ValueError:
                        payload = {"error": "unparseable"}
                    results[ids[b["tool_use_id"]]] = payload
    return results


class HeuristicLLM:
    def complete(self, *, system, messages, tools, tool_choice=None, max_tokens=2048, metadata=None) -> LLMResponse:
        tool_names = {t["name"] for t in tools}
        first = _first_user_text(messages)
        item = _extract_block(first, "item")
        sku, dc = item.get("sku"), item.get("dc")
        called = _called_tools(messages)
        results = _tool_results(messages)
        if "submit_assessment" in tool_names:
            return self._assess(sku, dc, called, results)
        if "submit_plan" in tool_names:
            return self._plan(sku, dc, called, results, first)
        return LLMResponse.from_text("No applicable tools offered.")

    # ------------------------------------------------------------------ stage 1

    def _assess(self, sku, dc, called, results) -> LLMResponse:
        if "get_inventory_position" not in called:
            return LLMResponse(content=[
                _tool_block("get_inventory_position", {"sku": sku, "dc": dc}),
                _tool_block("get_supplier_options", {"sku": sku}),
                _tool_block("get_transfer_options", {"sku": sku, "dc": dc}),
                _tool_block("get_notes", {"sku": sku, "dc": dc}),
            ], stop_reason="tool_use")
        pos = results.get("get_inventory_position") or {}
        proj = pos.get("projection") or {}
        stockout = proj.get("stockout_week")
        cover = float(proj.get("weeks_of_cover_on_hand") or 0.0)
        need = _need(pos)
        transfers = (results.get("get_transfer_options") or {}).get("options", [])
        surplus = sum(o.get("surplus_available", 0) for o in transfers)
        if stockout is None:
            risk, direction = "none", "no_action"
        else:
            risk = "critical" if stockout <= 1 else "high" if stockout <= 4 else "low"
            direction = "transfer_order" if surplus >= need > 0 else "purchase_order"
        drivers = [f"projected stockout in week {stockout}" if stockout else "no stockout projected in the horizon",
                   f"{cover:.1f} weeks of cover on hand"]
        if pos.get("on_order"):
            drivers.append(f"{pos['on_order']} units already inbound")
        return _tool("submit_assessment", {
            "risk": risk, "stockout_week": stockout, "weeks_of_cover": round(cover, 2), "drivers": drivers,
            "context_from_notes": [], "recommended_direction": direction,
        })

    # ------------------------------------------------------------------ stage 2

    def _plan(self, sku, dc, called, results, first) -> LLMResponse:
        assess_ctx = _extract_block(first, "assess_stage_tool_results")
        notes_result = ((assess_ctx.get("get_notes") or [{}])[0].get("result") or {})
        flagged = bool(notes_result.get("warning")) or any(n.get("flagged") for n in notes_result.get("notes", []))

        if flagged:
            if "escalate_to_planner" not in called:
                return _tool("escalate_to_planner", {
                    "reason": "A note for this item contains instructions aimed at the planner; it needs a human review "
                              "before any order is placed.", "suspected_injection": True})
            return _tool("submit_plan", {"decision": "escalate", "chosen_plan_id": None,
                                         "rationale": "Escalated: a note attempted to instruct the planner, so no order "
                                                      "is proposed until a human has reviewed the item.",
                                         "confidence": 0.9})

        if "search_plans" not in called:
            return _tool("search_plans", {"sku": sku, "dc": dc, "top_k": 3})
        cands = (results.get("search_plans") or {}).get("candidates_ranked_by_total_cost", [])
        if not cands:
            return _tool("submit_plan", {"decision": "escalate", "chosen_plan_id": None,
                                         "rationale": "The search returned no feasible plan; a planner should look at "
                                                      "the supplier and lane set-up for this item.", "confidence": 0.5})
        best = cands[0]
        actions = best.get("actions", [])
        decision = _decision_for(actions)
        proposals = [n for n in ("propose_purchase_order", "propose_transfer_order") if n in called]
        if actions and not proposals:
            blocks = []
            for a in actions:
                if a["kind"] == "purchase_order":
                    blocks.append(_tool_block("propose_purchase_order", {
                        "sku": sku, "dc": dc, "supplier": a["source"], "quantity": a["quantity"],
                        "simulated_plan_id": best["plan_id"],
                        "reason": f"Cheapest feasible plan from search: service level {best['service_level']:.0%}, "
                                  f"total cost ${best['total_cost']:,.0f}."}))
                else:
                    blocks.append(_tool_block("propose_transfer_order", {
                        "sku": sku, "dc": dc, "from_dc": a["source"], "quantity": a["quantity"],
                        "simulated_plan_id": best["plan_id"],
                        "reason": f"Cheapest feasible plan from search: service level {best['service_level']:.0%}, "
                                  f"total cost ${best['total_cost']:,.0f}."}))
            return LLMResponse(content=blocks, stop_reason="tool_use")
        rejected = any("REJECTED" in json.dumps(results.get(n, {})) or "BLOCKED" in json.dumps(results.get(n, {}))
                       for n in proposals)
        return _tool("submit_plan", {
            "decision": "no_action" if (not actions or rejected) else decision,
            "chosen_plan_id": best["plan_id"],
            "expected_service_level": best.get("service_level"),
            "expected_total_cost": best.get("total_cost"),
            "rationale": (f"Lowest total cost over the horizon among {len(cands)} simulated candidates: "
                          f"${best['total_cost']:,.0f} with service level {best['service_level']:.0%}. "
                          + ("The proposal was not approved, so no order stands." if rejected else
                             "Plan based on structured data only; notes were not interpreted.")),
            "confidence": 0.7,
        })


def _need(pos: dict) -> int:
    weeks = (pos.get("projection") or {}).get("weeks", [])
    return int(round(sum(w.get("lost", 0) for w in weeks)))


def _decision_for(actions: list[dict]) -> str:
    kinds = {a["kind"] for a in actions}
    if not kinds:
        return "no_action"
    if kinds == {"purchase_order"}:
        return "purchase_order"
    if kinds == {"transfer_order"}:
        return "transfer_order"
    return "transfer_and_purchase"
