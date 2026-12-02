"""Inventory position and week-by-week projection."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..world.models import InventoryRecord, Order, OrderStatus, World
from .forecast import Forecast, forecast_demand


@dataclass
class ProjectedWeek:
    week: int
    start: int
    inbound: int
    demand: float
    lost: float
    end: int


@dataclass
class Projection:
    weeks: list[ProjectedWeek]
    stockout_week: int | None  # first week with lost sales, None if none in the horizon
    total_lost: float
    weeks_of_cover: float  # on hand (not counting inbound) over the next-week forecast

    def as_dict(self) -> dict:
        return {
            "stockout_week": self.stockout_week,
            "total_lost_units": round(self.total_lost, 1),
            "weeks_of_cover_on_hand": round(self.weeks_of_cover, 2),
            "weeks": [vars(w) | {"demand": round(w.demand, 1), "lost": round(w.lost, 1)} for w in self.weeks],
        }


@dataclass
class Position:
    on_hand: int
    on_order: int
    open_orders: list[Order]
    safety_stock: int
    forecast: Forecast
    projection: Projection

    def as_dict(self) -> dict:
        return {
            "on_hand": self.on_hand,
            "on_order": self.on_order,
            "inventory_position": self.on_hand + self.on_order,
            "safety_stock": self.safety_stock,
            "open_orders": [o.model_dump(mode="json") for o in self.open_orders],
            "forecast": {"weekly": self.forecast.weekly, "sigma": self.forecast.sigma,
                         "backtest_mape": self.forecast.backtest_mape, "method": self.forecast.method,
                         "backtest": self.forecast.backtest,
                         "notes": self.forecast.notes},
            "projection": self.projection.as_dict(),
        }


def safety_stock(record: InventoryRecord, forecast: Forecast) -> int:
    """Target buffer: `safety_weeks` of next-week demand plus ~1.65 sigma (about 95% service)."""
    base = forecast.weekly[0] if forecast.weekly else 0.0
    return int(round(record.safety_weeks * base + 1.65 * forecast.sigma))


def project(on_hand: int, demand: list[float], inbound_by_week: dict[int, int]) -> Projection:
    weeks: list[ProjectedWeek] = []
    stock = on_hand
    stockout_week = None
    total_lost = 0.0
    for i, d in enumerate(demand, start=1):
        inbound = inbound_by_week.get(i, 0)
        available = stock + inbound
        lost = max(0.0, d - available)
        end = int(round(max(0.0, available - d)))
        if lost > 0 and stockout_week is None:
            stockout_week = i
        total_lost += lost
        weeks.append(ProjectedWeek(week=i, start=stock, inbound=inbound, demand=d, lost=lost, end=end))
        stock = end
    cover = on_hand / demand[0] if demand and demand[0] > 0 else float("inf")
    return Projection(weeks=weeks, stockout_week=stockout_week, total_lost=total_lost,
                      weeks_of_cover=min(cover, 99.0))


def inbound_schedule(orders: list[Order], horizon: int, shift_weeks: int = 0) -> dict[int, int]:
    schedule: dict[int, int] = {}
    for o in orders:
        if o.status != OrderStatus.OPEN:
            continue
        week = max(1, o.arrival_week + shift_weeks)
        if week <= horizon:
            schedule[week] = schedule.get(week, 0) + o.quantity
    return schedule


def inventory_position(world: World, sku: str, dc: str, horizon: int = 8) -> Position:
    record = world.inventory_for(sku, dc)
    fc = forecast_demand(record.demand_history, horizon)
    open_orders = world.open_orders(sku, dc)
    proj = project(record.on_hand, fc.weekly, inbound_schedule(open_orders, horizon))
    return Position(on_hand=record.on_hand, on_order=sum(o.quantity for o in open_orders), open_orders=open_orders,
                    safety_stock=safety_stock(record, fc), forecast=fc, projection=proj)
