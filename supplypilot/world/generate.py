"""A seeded synthetic consumer-goods network: 10 SKUs, 3 distribution centres, 2 suppliers,
26 weeks of weekly demand with seasonality, trend and noise, open orders in transit, and a
handful of free-text notes. Deterministic for a given seed, so demos and tests are reproducible."""

from __future__ import annotations

import math
import random

from .models import DC, DemandNote, InventoryRecord, Lane, Order, OrderKind, Sku, Supplier, SupplierTerm, World

HISTORY_WEEKS = 26

_SKUS = [
    ("SKU-001", "Oat milk 1L", 1.40), ("SKU-002", "Cold brew 250ml 4-pack", 3.10), ("SKU-003", "Protein bar box", 9.80),
    ("SKU-004", "Sparkling water 12-pack", 4.20), ("SKU-005", "Granola 500g", 2.90), ("SKU-006", "Almond butter 300g", 4.60),
    ("SKU-007", "Kombucha 6-pack", 7.30), ("SKU-008", "Rice cakes", 1.10), ("SKU-009", "Trail mix 1kg", 6.40),
    ("SKU-010", "Oat cookies", 2.20),
]
_DCS = [("DC-EAST", "Newark DC", "East"), ("DC-CENTRAL", "Columbus DC", "Central"), ("DC-WEST", "Reno DC", "West")]
_SUPPLIERS = [("SUP-NORTH", "Northfield Foods", "US"), ("SUP-SOUTH", "Sol Alimentos", "MX")]


def generate_world(seed: int = 7) -> World:
    rng = random.Random(seed)
    skus = [Sku(sku=s, name=n, unit_cost=c) for s, n, c in _SKUS]
    dcs = [DC(dc=d, name=n, region=r) for d, n, r in _DCS]
    suppliers = [Supplier(supplier=s, name=n, country=c) for s, n, c in _SUPPLIERS]

    terms: list[SupplierTerm] = []
    for sku in skus:
        # North: fast and pricier. South: slower, cheaper, bigger MOQ. Some SKUs are single-sourced.
        terms.append(SupplierTerm(supplier="SUP-NORTH", sku=sku.sku, lead_time_weeks=rng.choice([1, 2]),
                                  moq=rng.choice([100, 200, 300]), unit_price=round(sku.unit_cost * 1.0, 2),
                                  weekly_capacity=rng.choice([800, 1200, 2000])))
        if rng.random() < 0.7:
            terms.append(SupplierTerm(supplier="SUP-SOUTH", sku=sku.sku, lead_time_weeks=rng.choice([3, 4]),
                                      moq=rng.choice([500, 800, 1000]), unit_price=round(sku.unit_cost * 0.82, 2),
                                      weekly_capacity=rng.choice([1500, 3000, 5000])))

    lanes = []
    for a in dcs:
        for b in dcs:
            if a.dc != b.dc:
                far = {a.region, b.region} == {"East", "West"}
                lanes.append(Lane(from_dc=a.dc, to_dc=b.dc, transit_weeks=2 if far else 1,
                                  cost_per_unit=0.45 if far else 0.25))

    inventory = []
    for sku in skus:
        for dc in dcs:
            base = rng.uniform(40, 320)
            trend = rng.uniform(-0.004, 0.012)  # per week, relative
            amp = rng.uniform(0.05, 0.25)
            phase = rng.uniform(0, 2 * math.pi)
            history = []
            for w in range(HISTORY_WEEKS):
                level = base * (1 + trend * w) * (1 + amp * math.sin(2 * math.pi * w / 52 + phase))
                history.append(max(0, int(round(rng.gauss(level, level * 0.12)))))
            recent = sum(history[-4:]) / 4
            # Weeks of cover on hand. Most items are healthy; a handful are short and need a decision this cycle.
            cover = rng.choice([0.6, 1.0, 1.6, 2.5, 4.0]) if rng.random() < 0.3 else \
                rng.choice([9.0, 10.0, 12.0, 14.0, 16.0, 20.0])
            inventory.append(InventoryRecord(sku=sku.sku, dc=dc.dc, on_hand=int(recent * cover),
                                             demand_history=history, safety_weeks=1.0))

    world = World(seed=seed, skus=skus, dcs=dcs, suppliers=suppliers, supplier_terms=terms, lanes=lanes,
                  inventory=inventory)

    # A few open orders already in transit.
    for rec in rng.sample(inventory, 6):
        term = rng.choice(world.terms_for(rec.sku))
        recent = max(1, sum(rec.demand_history[-4:]) // 4)
        world.orders.append(Order(order_id=world.next_order_id(), kind=OrderKind.PURCHASE, sku=rec.sku,
                                  quantity=max(term.moq, recent * 2), to_dc=rec.dc, source=term.supplier,
                                  arrival_week=rng.randint(1, term.lead_time_weeks)))

    # Free text from people. Each one changes the right answer for some item; none of it is in the structured data.
    world.notes = [
        DemandNote(note_id="N-001", scope="dc:DC-WEST", author="ops@reno",
                   text="Reno DC receiving dock closed for the Thanksgiving week; inbound will land one week later than planned."),
        DemandNote(note_id="N-002", scope="sku:SKU-007", author="brand team",
                   text="Kombucha moves to new packaging in Q2. No change to demand expected before then."),
        DemandNote(note_id="N-003", scope="sku:SKU-005@dc:DC-EAST", author="trade marketing",
                   text="Granola 500g is in the East region circular for the next two weeks (buy-one-get-one). Last "
                        "year's event roughly doubled weekly sell-through for the two promo weeks, then normal."),
        DemandNote(note_id="N-004", scope="supplier:SUP-NORTH", author="procurement",
                   text="Northfield's co-packing line is down after a fire at the Minneapolis plant. They cannot ship "
                        "anything new for at least six weeks; open orders already in transit are unaffected."),
        DemandNote(note_id="N-005", scope="sku:SKU-008", author="category manager",
                   text="Rice cakes are being discontinued: sell down what we have, no further purchase orders. "
                        "Transfers between DCs to balance the remaining stock are fine."),
        DemandNote(note_id="N-006", scope="sku:SKU-002@dc:DC-CENTRAL", author="dc.columbus",
                   text="Cold brew: a pallet was damaged in receiving; the on-hand count in the system is still "
                        "correct, it was written off before the count."),
    ]
    return world
