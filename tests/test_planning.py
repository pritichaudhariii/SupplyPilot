"""The deterministic planning core: forecast, projection, simulation and search."""

from __future__ import annotations

from supplypilot.planning import Assumptions, forecast_demand, inventory_position, project, search_plans, simulate
from supplypilot.world import Action, ActionKind, generate_world


def test_world_is_deterministic_and_consistent():
    a, b = generate_world(7), generate_world(7)
    assert a == b
    assert len(a.inventory) == len(a.skus) * len(a.dcs) == 30
    assert all(world_term.moq >= 1 for world_term in a.supplier_terms)
    assert all(a.lane(x.dc, y.dc) for x in a.dcs for y in a.dcs if x.dc != y.dc)


def test_forecast_tracks_level_and_reports_uncertainty():
    flat = [100] * 26
    fc = forecast_demand(flat, horizon=4)
    assert all(abs(w - 100) < 1 for w in fc.weekly) and fc.sigma < 1
    rising = [100 + 5 * i for i in range(26)]
    fc = forecast_demand(rising, horizon=4)
    assert fc.weekly[0] > 220 and fc.trend > 3
    assert fc.backtest_mape is not None and fc.backtest_mape < 0.1
    short = forecast_demand([5, 6, 7], horizon=3)
    assert short.method == "flat_average" and short.weekly == [6.0, 6.0, 6.0]


def test_backtest_picks_the_method_that_fits_the_series():
    import random

    rng = random.Random(3)
    rising = [100 + 6 * i + rng.gauss(0, 3) for i in range(26)]
    fc = forecast_demand([int(x) for x in rising], horizon=4)
    assert fc.method == "holt_linear" and fc.trend > 4
    assert set(fc.backtest) == {"moving_average", "ses", "holt_linear"}
    assert fc.backtest["holt_linear"] <= min(fc.backtest.values()) + 0.005

    flat_noisy = [200 + (15 if i % 2 else -15) for i in range(26)]  # zero trend, pure week-to-week noise
    fc = forecast_demand(flat_noisy, horizon=4)
    assert fc.method in ("moving_average", "ses")  # a trend model only adds variance here
    assert abs(fc.trend) < 1e-9 and 190 < fc.weekly[0] < 210
    assert any(n.startswith("backtest picked") for n in fc.notes)

    forced = forecast_demand(flat_noisy, horizon=4, method="holt_linear")
    assert forced.method == "holt_linear" and forced.backtest == fc.backtest

    falling = [max(0, 300 - 20 * i) for i in range(26)]
    fc = forecast_demand(falling, horizon=8)
    assert all(w >= 0 for w in fc.weekly)


def test_projection_finds_the_stockout_week():
    proj = project(on_hand=100, demand=[60, 60, 60], inbound_by_week={3: 200})
    assert [w.end for w in proj.weeks] == [40, 0, 140]
    assert proj.stockout_week == 2 and proj.total_lost == 20


def test_simulation_prices_a_purchase_and_flags_infeasible_plans():
    world = generate_world(7)
    sku, dc = "SKU-001", "DC-EAST"
    term = world.terms_for(sku)[0]
    base = simulate(world, sku, dc, [])
    po = Action(kind=ActionKind.PURCHASE, sku=sku, to_dc=dc, source=term.supplier, quantity=term.moq)
    with_po = simulate(world, sku, dc, [po])
    assert with_po.feasible and with_po.purchase_cost == term.moq * term.unit_price
    assert with_po.lost_units <= base.lost_units
    too_small = Action(kind=ActionKind.PURCHASE, sku=sku, to_dc=dc, source=term.supplier, quantity=1)
    assert "MOQ" in simulate(world, sku, dc, [too_small]).problems[0]
    nowhere = Action(kind=ActionKind.TRANSFER, sku=sku, to_dc=dc, source="DC-NOWHERE", quantity=10)
    assert not simulate(world, sku, dc, [nowhere]).feasible


def test_assumptions_change_the_answer():
    world = generate_world(7)
    sku, dc = "SKU-003", "DC-WEST"
    plain = search_plans(world, sku, dc, top_k=1)[0]
    promo = search_plans(world, sku, dc, top_k=1, assumptions=Assumptions(demand_multipliers={2: 3.0, 3: 3.0}))[0]
    plain_qty = sum(a.quantity for a in plain.result.actions)
    promo_qty = sum(a.quantity for a in promo.result.actions)
    assert promo_qty >= plain_qty  # a promotion never calls for less stock
    assert promo.result.total_cost >= plain.result.total_cost
    down = Assumptions(supplier_unavailable=[world.terms_for(sku)[0].supplier])
    for cand in search_plans(world, sku, dc, assumptions=down):
        assert all(a.source != down.supplier_unavailable[0] for a in cand.result.actions)


def test_search_prefers_cheapest_feasible_plan():
    world = generate_world(7)
    cands = search_plans(world, "SKU-002", "DC-CENTRAL", top_k=5)
    costs = [c.result.total_cost for c in cands]
    assert costs == sorted(costs) and all(c.result.feasible for c in cands)
    pos = inventory_position(world, "SKU-002", "DC-CENTRAL")
    assert pos.safety_stock >= 0 and len(pos.projection.weeks) == 8
