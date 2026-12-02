"""Candidate search: enumerate replenishment options for one SKU at one DC, simulate each,
rank by total cost. A few hundred simulations per call, well under a second.

The search is the deterministic reference the agent is measured against: given the right
assumptions it finds the cheapest feasible plan, so an agent that reads the notes
correctly and encodes them as assumptions should land on (or near) the same plan."""

from __future__ import annotations

from dataclasses import dataclass

from ..world.models import Action, ActionKind, World
from .forecast import forecast_demand
from .inventory import safety_stock
from .simulate import Assumptions, PlanResult, simulate


@dataclass
class Candidate:
    plan_id: str
    result: PlanResult

    def as_dict(self) -> dict:
        return {"plan_id": self.plan_id, **self.result.as_dict()}


def _round_up(qty: int, step: int) -> int:
    return int(-(-qty // step) * step) if step > 1 else qty


def candidate_quantities(need: int, moq: int, step: int = 50) -> list[int]:
    """Quantities around the projected need: MOQ, the need itself, and a spread above it."""
    base = max(need, 1)
    options = {moq, _round_up(base, step)}
    for f in (0.75, 1.0, 1.25, 1.5, 2.0, 3.0):
        options.add(max(moq, _round_up(int(base * f), step)))
    return sorted(q for q in options if q >= moq)


def search_plans(world: World, sku: str, dc: str, horizon: int = 8, assumptions: Assumptions | None = None,
                 top_k: int = 5, include_no_action: bool = True) -> list[Candidate]:
    assumptions = assumptions or Assumptions()
    record = world.inventory_for(sku, dc)
    fc = forecast_demand(record.demand_history, horizon)
    demand_total = sum(d * assumptions.demand_multipliers.get(i, 1.0) for i, d in enumerate(fc.weekly, start=1))
    on_order = sum(o.quantity for o in world.open_orders(sku, dc))
    need = int(round(demand_total + safety_stock(record, fc) - record.on_hand - on_order))

    plans: list[list[Action]] = []
    if include_no_action:
        plans.append([])
    purchase_options: list[Action] = []
    for term in world.terms_for(sku):
        if term.supplier in assumptions.supplier_unavailable:
            continue
        for qty in candidate_quantities(max(need, 0), term.moq):
            purchase_options.append(Action(kind=ActionKind.PURCHASE, sku=sku, to_dc=dc, source=term.supplier, quantity=qty))
    transfer_options: list[Action] = []
    for other in world.dcs:
        if other.dc == dc or world.lane(other.dc, dc) is None:
            continue
        origin = world.inventory_for(sku, other.dc)
        surplus = origin.on_hand - safety_stock(origin, forecast_demand(origin.demand_history, horizon))
        if surplus <= 0:
            continue
        for frac in (0.25, 0.5, 0.75, 1.0):
            qty = int(surplus * frac)
            if qty >= 10:
                transfer_options.append(Action(kind=ActionKind.TRANSFER, sku=sku, to_dc=dc, source=other.dc, quantity=qty))
    plans += [[a] for a in purchase_options] + [[t] for t in transfer_options]
    # Combinations: a transfer to bridge the lead time plus a purchase to restock.
    for t in transfer_options:
        for p in purchase_options:
            plans.append([t, p])

    seen: set[tuple] = set()
    scored: list[Candidate] = []
    for plan in plans:
        key = tuple(sorted(a.key() for a in plan))
        if key in seen:
            continue
        seen.add(key)
        result = simulate(world, sku, dc, plan, horizon, assumptions)
        if result.feasible:
            scored.append(Candidate(plan_id="", result=result))
    scored.sort(key=lambda c: (c.result.total_cost, len(c.result.actions)))
    return scored[:top_k]
