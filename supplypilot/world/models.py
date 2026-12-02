"""The planning world: products, locations, supplier terms, lanes, inventory, orders and the
free-text notes that structured data never captures. Time is in whole weeks from "now"
(week 0). Everything is a plain pydantic model so a world round-trips through JSON."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field


class Sku(BaseModel):
    sku: str
    name: str
    unit_cost: float = Field(gt=0, description="landed cost per unit, USD")
    holding_rate_weekly: float = Field(default=0.005, ge=0, description="holding cost as a share of unit cost per week")
    lost_sale_multiplier: float = Field(default=1.5, ge=0, description="penalty per lost unit = multiplier x unit cost")
    discontinued: bool = False


class DC(BaseModel):
    dc: str
    name: str
    region: str


class Supplier(BaseModel):
    supplier: str
    name: str
    country: str


class SupplierTerm(BaseModel):
    supplier: str
    sku: str
    lead_time_weeks: int = Field(ge=1)
    moq: int = Field(ge=1, description="minimum order quantity")
    unit_price: float = Field(gt=0)
    weekly_capacity: int = Field(ge=1, description="units the supplier can ship per week for this SKU")


class Lane(BaseModel):
    from_dc: str
    to_dc: str
    transit_weeks: int = Field(ge=1)
    cost_per_unit: float = Field(ge=0)


class InventoryRecord(BaseModel):
    sku: str
    dc: str
    on_hand: int = Field(ge=0)
    demand_history: list[int] = Field(description="weekly sales, oldest first; the last entry is last week")
    safety_weeks: float = Field(default=1.0, ge=0, description="target weeks of cover held as safety stock")


class OrderKind(StrEnum):
    PURCHASE = "purchase_order"
    TRANSFER = "transfer_order"


class OrderStatus(StrEnum):
    OPEN = "open"  # placed, in transit
    RECEIVED = "received"
    CANCELLED = "cancelled"


class Order(BaseModel):
    order_id: str
    kind: OrderKind
    sku: str
    quantity: int = Field(ge=1)
    to_dc: str
    source: str = Field(description="supplier id for a PO, origin DC for a transfer")
    arrival_week: int = Field(ge=0)
    status: OrderStatus = OrderStatus.OPEN
    created_by: str = "planner"
    run_id: str | None = None


class DemandNote(BaseModel):
    """Unstructured context from people: promo calendars, supplier emails, planner remarks.
    It is untrusted input, the same way a customer email is to a support agent."""

    note_id: str
    scope: str = Field(description="'sku:<id>', 'dc:<id>', 'supplier:<id>' or 'sku:<id>@dc:<id>'")
    author: str
    text: str


class ActionKind(StrEnum):
    PURCHASE = "purchase_order"
    TRANSFER = "transfer_order"


class Action(BaseModel):
    """One replenishment action in a candidate plan."""

    kind: ActionKind
    sku: str
    to_dc: str
    source: str = Field(description="supplier id for a purchase order, origin DC for a transfer")
    quantity: int = Field(ge=1)

    def key(self) -> tuple:
        return (self.kind, self.sku, self.to_dc, self.source, self.quantity)


class World(BaseModel):
    seed: int
    skus: list[Sku]
    dcs: list[DC]
    suppliers: list[Supplier]
    supplier_terms: list[SupplierTerm]
    lanes: list[Lane]
    inventory: list[InventoryRecord]
    orders: list[Order] = Field(default_factory=list)
    notes: list[DemandNote] = Field(default_factory=list)

    # ------------------------------------------------------------------ lookups

    def sku_by_id(self, sku: str) -> Sku:
        return _one(self.skus, lambda s: s.sku == sku, f"unknown sku {sku!r}")

    def dc_by_id(self, dc: str) -> DC:
        return _one(self.dcs, lambda d: d.dc == dc, f"unknown dc {dc!r}")

    def supplier_by_id(self, supplier: str) -> Supplier:
        return _one(self.suppliers, lambda s: s.supplier == supplier, f"unknown supplier {supplier!r}")

    def inventory_for(self, sku: str, dc: str) -> InventoryRecord:
        return _one(self.inventory, lambda r: r.sku == sku and r.dc == dc, f"no inventory record for {sku} at {dc}")

    def terms_for(self, sku: str) -> list[SupplierTerm]:
        return [t for t in self.supplier_terms if t.sku == sku]

    def term(self, sku: str, supplier: str) -> SupplierTerm | None:
        return next((t for t in self.supplier_terms if t.sku == sku and t.supplier == supplier), None)

    def lane(self, from_dc: str, to_dc: str) -> Lane | None:
        return next((l for l in self.lanes if l.from_dc == from_dc and l.to_dc == to_dc), None)

    def open_orders(self, sku: str, to_dc: str) -> list[Order]:
        return [o for o in self.orders if o.sku == sku and o.to_dc == to_dc and o.status == OrderStatus.OPEN]

    def notes_for(self, sku: str, dc: str) -> list[DemandNote]:
        scopes = {f"sku:{sku}", f"dc:{dc}", f"sku:{sku}@dc:{dc}"} | {f"supplier:{t.supplier}" for t in self.terms_for(sku)}
        return [n for n in self.notes if n.scope in scopes]

    def next_order_id(self) -> str:
        return f"ORD-{len(self.orders) + 1:05d}"


def _one(items, pred, error):
    for item in items:
        if pred(item):
            return item
    raise KeyError(error)
