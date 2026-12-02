"""HTTP API (FastAPI): the same workflow behind endpoints, for a planning UI or a scheduler.

    POST /plan                      {"sku": "SKU-003", "dc": "DC-WEST"} -> run outcome
    GET  /runs/{run_id}             run record
    GET  /approvals?pending=true    approval queue
    POST /approvals/{id}/decide     {"approve": true, "actor": "priti", "note": "..."} -> resumes the run
    GET  /status                    projected position per item
    GET  /health
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .agent import build_workflow
from .config import get_settings
from .hitl import ApprovalService, run_is_resumable
from .planning.inventory import inventory_position
from .store import Store


class PlanRequest(BaseModel):
    sku: str
    dc: str


class DecideRequest(BaseModel):
    approve: bool
    actor: str = "planner"
    note: str | None = None


def create_app(settings=None, store: Store | None = None, workflow=None) -> FastAPI:
    settings = settings or get_settings()
    store = store or Store(settings.state_dir)
    app = FastAPI(title="SupplyPilot", version="0.1.0")
    state = {"workflow": workflow}

    def wf():
        if state["workflow"] is None:
            state["workflow"] = build_workflow(settings)
        return state["workflow"]

    @app.get("/health")
    def health():
        return {"ok": True, "backend": settings.llm_backend, "model": settings.model}

    @app.get("/status")
    def status():
        world = store.load_world()
        out = []
        for rec in world.inventory:
            pos = inventory_position(world, rec.sku, rec.dc, settings.horizon_weeks)
            out.append({"sku": rec.sku, "dc": rec.dc, "on_hand": pos.on_hand, "on_order": pos.on_order,
                        "weeks_of_cover": round(pos.projection.weeks_of_cover, 2),
                        "stockout_week": pos.projection.stockout_week})
        return out

    @app.post("/plan")
    def plan(req: PlanRequest):
        try:
            return wf().run(store, req.sku, req.dc).model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/runs/{run_id}")
    def get_run(run_id: str):
        try:
            return store.load_run(run_id).model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/approvals")
    def approvals(pending: bool = True):
        return [a.model_dump(mode="json") for a in store.list_approvals(pending_only=pending)]

    @app.post("/approvals/{approval_id}/decide")
    def decide(approval_id: str, req: DecideRequest):
        workflow_ = wf()
        try:
            decision = ApprovalService(workflow_.loop.registry).decide(store, approval_id, approve=req.approve,
                                                                       actor=req.actor, note=req.note, settings=settings)
        except (KeyError, ValueError) as exc:
            raise HTTPException(404 if isinstance(exc, KeyError) else 409, str(exc)) from exc
        resumed = None
        if decision.ready_to_resume and run_is_resumable(decision.run):
            resumed = workflow_.resume(store, decision.run.run_id).model_dump(mode="json")
        return {"approval": decision.approval.model_dump(mode="json"), "result": decision.result, "run": resumed}

    return app


app = create_app() if __name__ == "supplypilot.api_autoload" else None
