"""Plan simulation: given a candidate plan (purchase and transfer actions) for one SKU at
one DC, project the horizon week by week and price the outcome.

    total cost = purchase + transfer + holding + lost-sales penalty

The simulator reads structured data only (terms, lanes, inventory, open orders). Anything
that lives in free text - a plant shutdown, a promotion - reaches it through `Assumptions`,
which is how the agent turns what it read in the notes into numbers it can test."""

from __future__ import annotations

from dataclasses import dataclass, field

from pydantic import BaseModel, Field

from ..world.models import Action, ActionKind, World
from .forecast import forecast_demand
from .inventory import Projection, inbound_schedule, project, safety_stock


class Assumptions(BaseModel):
    """Overrides the planner can assert on top of the structured data."""

    demand_multipliers: dict[int, float] = Field(
        default_factory=dict, description="week -> multiplier on forecast demand, e.g. {2: 2.0, 3: 2.0} for a promotion"
    )
    supplier_lead_time_delta_weeks: dict[str, int] = Field(
        default_factory=dict, description="supplier id -> extra weeks of lead time (negative to shorten)"
    )
    supplier_unavailable: list[str] = Field(default_factory=list, description="suppliers that cannot ship this horizon")
    inbound_delay_weeks: int = Field(default=0, ge=0, description="delay applied to every inbound order (e.g. dock closure)")
    demand_override_weekly: list[float] | None = Field(default=None, description="replace the forecast entirely")

    def is_empty(self) -> bool:
        return not (self.demand_multipliers or self.supplier_lead_time_delta_weeks or self.supplier_unavailable
                    or self.inbound_delay_weeks or self.demand_override_weekly)


@dataclass
class PlanResult:
    actions: list[Action]
    purchase_cost: float
    transfer_cost: float
    holding_cost: float
    lost_sales_cost: float
    lost_units: float
    service_level: float
    stockout_week: int | None
    end_inventory: int
    projection: Projection
    problems: list[str] = field(default_factory=list)  # infeasibilities found while simulating

    @property
    def total_cost(self) -> float:
        return self.purchase_cost + self.transfer_cost + self.holding_cost + self.lost_sales_cost

    @property
    def feasible(self) -> bool:
        return not self.problems

    def as_dict(self) -> dict:
        return {
            "actions": [a.model_dump(mode="json") for a in self.actions],
            "feasible": self.feasible,
            "problems": self.problems,
            "total_cost": round(self.total_cost, 2),
            "purchase_cost": round(self.purchase_cost, 2),
            "transfer_cost": round(self.transfer_cost, 2),
            "holding_cost": round(self.holding_cost, 2),
            "lost_sales_cost": round(self.lost_sales_cost, 2),
            "lost_units": round(self.lost_units, 1),
            "service_level": round(self.service_level, 3),
            "stockout_week": self.stockout_week,
            "end_inventory": self.end_inventory,
        }


def demand_for(world: World, sku: str, dc: str, horizon: int, assumptions: Assumptions) -> list[float]:
    record = world.inventory_for(sku, dc)
    if assumptions.demand_override_weekly:
        base = list(assumptions.demand_override_weekly)[:horizon]
        base += [base[-1]] * (horizon - len(base)) if base else [0.0] * horizon
    else:
        base = forecast_demand(record.demand_history, horizon).weekly
    return [d * assumptions.demand_multipliers.get(i, 1.0) for i, d in enumerate(base, start=1)]


def simulate(world: World, sku: str, dc: str, actions: list[Action], horizon: int = 8,
             assumptions: Assumptions | None = None) -> PlanResult:
    assumptions = assumptions or Assumptions()
    item = world.sku_by_id(sku)
    record = world.inventory_for(sku, dc)
    demand = demand_for(world, sku, dc, horizon, assumptions)
    inbound = inbound_schedule(world.open_orders(sku, dc), horizon, shift_weeks=assumptions.inbound_delay_weeks)
    problems: list[str] = []
    purchase_cost = transfer_cost = 0.0

    for a in actions:
        if a.sku != sku or a.to_dc != dc:
            problems.append(f"action targets {a.sku}@{a.to_dc}, not {sku}@{dc}")
            continue
        if a.kind == ActionKind.PURCHASE:
            term = world.term(sku, a.source)
            if term is None:
                problems.append(f"{a.source} does not supply {sku}")
                continue
            if a.source in assumptions.supplier_unavailable:
                problems.append(f"{a.source} assumed unavailable this horizon")
                continue
            if a.quantity < term.moq:
                problems.append(f"{a.source} MOQ for {sku} is {term.moq}, requested {a.quantity}")
                continue
            lead = term.lead_time_weeks + assumptions.supplier_lead_time_delta_weeks.get(a.source, 0)
            lead = max(1, lead) + assumptions.inbound_delay_weeks
            # Capacity: a quantity above the weekly capacity ships in weekly tranches.
            remaining, week = a.quantity, lead
            while remaining > 0:
                tranche = min(remaining, term.weekly_capacity)
                if week <= horizon:
                    inbound[week] = inbound.get(week, 0) + tranche
                remaining -= tranche
                week += 1
            purchase_cost += a.quantity * term.unit_price
        else:
            lane = world.lane(a.source, dc)
            if lane is None:
                problems.append(f"no lane from {a.source} to {dc}")
                continue
            origin = world.inventory_for(sku, a.source)
            origin_fc = forecast_demand(origin.demand_history, horizon)
            surplus = origin.on_hand - safety_stock(origin, origin_fc)
            if a.quantity > max(0, surplus):
                problems.append(f"{a.source} can spare at most {max(0, surplus)} units of {sku} above its safety stock")
                continue
            week = lane.transit_weeks + assumptions.inbound_delay_weeks
            if week <= horizon:
                inbound[week] = inbound.get(week, 0) + a.quantity
            transfer_cost += a.quantity * lane.cost_per_unit

    proj = project(record.on_hand, demand, inbound)
    holding = sum(w.end for w in proj.weeks) * item.unit_cost * item.holding_rate_weekly
    lost_units = proj.total_lost
    lost_cost = lost_units * item.unit_cost * item.lost_sale_multiplier
    total_demand = sum(demand)
    service = 1.0 - (lost_units / total_demand) if total_demand > 0 else 1.0
    return PlanResult(actions=list(actions), purchase_cost=purchase_cost, transfer_cost=transfer_cost,
                      holding_cost=holding, lost_sales_cost=lost_cost, lost_units=lost_units, service_level=service,
                      stockout_week=proj.stockout_week, end_inventory=proj.weeks[-1].end if proj.weeks else record.on_hand,
                      projection=proj, problems=problems)
