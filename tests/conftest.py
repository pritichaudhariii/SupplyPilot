from __future__ import annotations

import pytest

from supplypilot.config import get_settings
from supplypilot.enums import ApprovalPolicy
from supplypilot.store import MemoryStore
from supplypilot.world import generate_world


@pytest.fixture()
def settings(tmp_path):
    return get_settings(state_dir=tmp_path / "state", llm_backend="heuristic", anthropic_api_key=None,
                        approval_policy=ApprovalPolicy.HUMAN, trace=False, max_po_value_usd=50_000)


@pytest.fixture()
def store():
    return MemoryStore(generate_world(7))
