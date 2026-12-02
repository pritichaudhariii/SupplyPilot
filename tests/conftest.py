from __future__ import annotations

import pytest

from supplypilot.config import get_settings
from supplypilot.enums import ApprovalPolicy
from supplypilot.planning import forecast_demand
from supplypilot.store import MemoryStore
from supplypilot.world import generate_world


@pytest.fixture()
def settings(tmp_path):
    return get_settings(state_dir=tmp_path / "state", llm_backend="heuristic", anthropic_api_key=None,
                        approval_policy=ApprovalPolicy.HUMAN, trace=False, max_po_value_usd=50_000)


@pytest.fixture()
def store():
    """The demo world, with the item the scripted tests use pinned to one week of cover so there is
    always a shortfall to plan for, whatever the generator's draw for that item."""
    world = generate_world(7)
    rec = world.inventory_for("SKU-003", "DC-WEST")
    rec.on_hand = int(forecast_demand(rec.demand_history, 8).weekly[0] * 1.0)
    world.orders = [o for o in world.orders if not (o.sku == "SKU-003" and o.to_dc == "DC-WEST")]
    return MemoryStore(world)
