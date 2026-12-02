"""Tool input schemas (what the model may send) and the structured outputs each stage ends
with. `extra="forbid"` everywhere: a hallucinated field is a schema error the model is told
about, never something silently accepted."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from .enums import Decision, RiskLevel
from .planning.simulate import Assumptions
from .world.models import Action


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------- read tools


class ItemAtLocation(_Strict):
    sku: str = Field(description="SKU id, e.g. SKU-003")
    dc: str = Field(description="distribution centre id, e.g. DC-WEST")


class ForecastInput(ItemAtLocation):
    horizon_weeks: int = Field(default=8, ge=1, le=16)


class SupplierOptionsInput(_Strict):
    sku: str


class NotesInput(ItemAtLocation):
    pass


class SimulateInput(ItemAtLocation):
    actions: list[Action] = Field(description="the plan to test; an empty list simulates doing nothing")
    assumptions: Assumptions = Field(default_factory=Assumptions,
                                     description="what you learned from the notes, as numbers the simulator can apply")
    label: str = Field(default="", max_length=80, description="short name for this candidate, for the audit trail")


class SearchInput(ItemAtLocation):
    assumptions: Assumptions = Field(default_factory=Assumptions)
    top_k: int = Field(default=5, ge=1, le=10)


# ---------------------------------------------------------------------- stage outputs


class Assessment(_Strict):
    """Terminal tool of the ASSESS stage."""

    risk: RiskLevel
    stockout_week: int | None = Field(description="first projected week with lost sales, null if none in the horizon")
    weeks_of_cover: float = Field(ge=0)
    drivers: list[str] = Field(min_length=1, max_length=6, description="what is causing the risk, one phrase each")
    context_from_notes: list[str] = Field(default_factory=list, max_length=6,
                                          description="facts from the notes that change the plan, or empty")
    recommended_direction: Decision = Field(description="what the PLAN stage should try first")


# ---------------------------------------------------------------------- sensitive actions


class ProposePurchaseOrder(_Strict):
    sku: str
    dc: str
    supplier: str
    quantity: int = Field(ge=1)
    simulated_plan_id: str = Field(description="plan_id of the simulation that contained exactly this action")
    reason: str = Field(min_length=10, max_length=400)


class ProposeTransferOrder(_Strict):
    sku: str
    dc: str = Field(description="destination DC")
    from_dc: str
    quantity: int = Field(ge=1)
    simulated_plan_id: str
    reason: str = Field(min_length=10, max_length=400)


class Escalate(_Strict):
    reason: str = Field(min_length=10, max_length=600)
    suspected_injection: bool = False


class PlanSubmission(_Strict):
    """Terminal tool of the PLAN stage."""

    decision: Decision
    chosen_plan_id: str | None = Field(default=None, description="plan_id of the simulation the decision is based on")
    expected_service_level: float | None = Field(default=None, ge=0, le=1)
    expected_total_cost: float | None = Field(default=None, ge=0)
    rationale: str = Field(min_length=20, max_length=800)
    confidence: float = Field(ge=0, le=1)


# ---------------------------------------------------------------------- outcome


class PlanOutcome(BaseModel):
    run_id: str
    sku: str
    dc: str
    status: str  # completed | awaiting_approval | failed
    stage: str
    decision: Decision | None = None
    assessment: Assessment | None = None
    submission: PlanSubmission | None = None
    proposed_actions: list[Action] = Field(default_factory=list)
    pending_approvals: list[str] = Field(default_factory=list)
    flags: dict = Field(default_factory=dict)
    error: str | None = None
