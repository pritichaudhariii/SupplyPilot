"""Tool-call guardrails. Every tool_use block passes through here before anything executes:

  1. stage allow-list       - the tool must be offered in the current stage
  2. call budget            - hard cap per stage
  3. schema                 - pydantic model, extra fields forbidden
  4. business rules         - MOQ, capacity, lane, transfer surplus, PO value cap, discontinued SKU
  5. simulation provenance  - a proposed order must match an action in a simulation from this run
  6. injection lock-out     - sensitive tools are disabled once a note tried to instruct the agent
  7. sensitivity gate       - sensitive tools go to a human

Blocked calls are returned to the model as tool errors so it can adapt."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ValidationError

from ..enums import ApprovalPolicy, Stage
from ..schemas import ProposePurchaseOrder, ProposeTransferOrder
from ..tools.registry import ToolContext, ToolSpec


class Verdict(StrEnum):
    ALLOW = "allow"
    BLOCK = "block"
    REQUIRE_APPROVAL = "require_approval"


@dataclass
class GuardrailDecision:
    verdict: Verdict
    reason: str | None = None
    validated: BaseModel | None = None
    rule: str | None = None


class ToolGuardrails:
    def __init__(self, max_tool_calls_per_stage: int, max_po_value_usd: float,
                 approval_policy: ApprovalPolicy = ApprovalPolicy.HUMAN) -> None:
        self.max_tool_calls_per_stage = max_tool_calls_per_stage
        self.max_po_value_usd = max_po_value_usd
        self.approval_policy = approval_policy

    def check(self, spec: ToolSpec | None, tool_name: str, raw_input: Any, ctx: ToolContext, stage: Stage,
              calls_so_far: int) -> GuardrailDecision:
        if spec is None:
            return GuardrailDecision(Verdict.BLOCK, f"unknown tool '{tool_name}'", rule="allowlist")
        if stage not in spec.stages:
            return GuardrailDecision(Verdict.BLOCK, f"'{tool_name}' is not available in the {stage} stage", rule="allowlist")
        if calls_so_far >= self.max_tool_calls_per_stage:
            return GuardrailDecision(Verdict.BLOCK, f"tool-call budget of {self.max_tool_calls_per_stage} for this "
                                     "stage is exhausted; finish the stage now", rule="budget")
        if not isinstance(raw_input, dict) or "__malformed_json__" in raw_input:
            return GuardrailDecision(Verdict.BLOCK, "tool input must be a valid JSON object", rule="schema")
        try:
            validated = spec.validate(raw_input)
        except ValidationError as exc:
            return GuardrailDecision(Verdict.BLOCK, f"invalid arguments: {_short(exc)}", rule="schema")

        error = self._business_rules(spec, validated, ctx)
        if error:
            return GuardrailDecision(Verdict.BLOCK, error, validated=validated, rule="policy")

        if spec.requires_approval:
            error = self._provenance(validated, ctx)
            if error:
                return GuardrailDecision(Verdict.BLOCK, error, validated=validated, rule="provenance")
            if ctx.run.flags.get("injection_suspected"):
                return GuardrailDecision(Verdict.BLOCK, "sensitive actions are disabled for this run because a note "
                                         "tried to instruct the planner; escalate_to_planner instead",
                                         validated=validated, rule="injection_lockout")
            if self.approval_policy == ApprovalPolicy.AUTO_REJECT:
                return GuardrailDecision(Verdict.BLOCK, "dry run: sensitive actions are rejected", validated=validated,
                                         rule="dry_run")
            if self.approval_policy == ApprovalPolicy.HUMAN:
                return GuardrailDecision(Verdict.REQUIRE_APPROVAL, validated=validated, rule="sensitivity")
        return GuardrailDecision(Verdict.ALLOW, validated=validated)

    # ------------------------------------------------------------------ rules

    def _business_rules(self, spec: ToolSpec, v: BaseModel, ctx: ToolContext) -> str | None:
        world = ctx.world
        if isinstance(v, ProposePurchaseOrder):
            if (v.sku, v.dc) != (ctx.run.sku, ctx.run.dc):
                return f"this run plans {ctx.run.sku} at {ctx.run.dc}, not {v.sku} at {v.dc}"
            if world.sku_by_id(v.sku).discontinued:
                return f"{v.sku} is discontinued; no purchase orders"
            term = world.term(v.sku, v.supplier)
            if term is None:
                return f"{v.supplier} does not supply {v.sku}"
            if v.quantity < term.moq:
                return f"quantity {v.quantity} is below {v.supplier}'s MOQ of {term.moq} for {v.sku}"
            value = v.quantity * term.unit_price
            if value > self.max_po_value_usd:
                return (f"PO value ${value:,.0f} exceeds the single-order cap of ${self.max_po_value_usd:,.0f}; "
                        "split it or escalate")
        if isinstance(v, ProposeTransferOrder):
            if (v.sku, v.dc) != (ctx.run.sku, ctx.run.dc):
                return f"this run plans {ctx.run.sku} at {ctx.run.dc}, not {v.sku} at {v.dc}"
            if v.from_dc == v.dc:
                return "a transfer needs two different DCs"
            if world.lane(v.from_dc, v.dc) is None:
                return f"no lane from {v.from_dc} to {v.dc}"
            from ..planning.forecast import forecast_demand
            from ..planning.inventory import safety_stock

            origin = world.inventory_for(v.sku, v.from_dc)
            surplus = origin.on_hand - safety_stock(origin, forecast_demand(origin.demand_history, ctx.settings.horizon_weeks))
            if v.quantity > max(0, surplus):
                return f"{v.from_dc} can spare at most {max(0, surplus)} units above its own safety stock"
        return None

    @staticmethod
    def _provenance(v: BaseModel, ctx: ToolContext) -> str | None:
        """The proposed order must be an action of a simulation recorded in this run."""
        sim = ctx.run.simulations.get(getattr(v, "simulated_plan_id", ""))
        if sim is None:
            return "simulated_plan_id does not match any simulation in this run; simulate the plan first"
        if isinstance(v, ProposePurchaseOrder):
            wanted = {"kind": "purchase_order", "sku": v.sku, "to_dc": v.dc, "source": v.supplier, "quantity": v.quantity}
        else:
            wanted = {"kind": "transfer_order", "sku": v.sku, "to_dc": v.dc, "source": v.from_dc, "quantity": v.quantity}
        if not any({k: a.get(k) for k in wanted} == wanted for a in sim["actions"]):
            return (f"the simulation {v.simulated_plan_id} did not contain this exact order "
                    f"(its actions: {sim['actions']}); simulate it before proposing it")
        if not sim.get("feasible", True):
            return f"simulation {v.simulated_plan_id} was infeasible; fix the plan and simulate again"
        return None


def _short(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors()[:4]:
        loc = ".".join(str(p) for p in err.get("loc", ())) or "input"
        parts.append(f"{loc}: {err.get('msg')}")
    return "; ".join(parts)
