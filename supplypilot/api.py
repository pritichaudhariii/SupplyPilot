"""HTTP API (FastAPI): the same workflow behind endpoints, for a planning UI or a scheduler.

    GET  /                          planner dashboard (supplypilot/ui/index.html)
    POST /plan                      {"sku": "SKU-003", "dc": "DC-WEST"} -> run outcome
    GET  /runs                      run summaries, newest first
    GET  /runs/{run_id}             run record
    GET  /runs/{run_id}/trace       spans recorded for the run
    GET  /approvals?pending=true    approval queue
    POST /approvals/{id}/decide     {"approve": true, "actor": "priti", "note": "..."} -> resumes the run
    GET  /status                    projected position per item
    GET  /health
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .agent import build_workflow
from .config import get_settings
from .enums import Decision
from .hitl import ApprovalService, run_is_resumable
from .observability.tracing import load_trace
from .planning.inventory import inventory_position
from .store import AgentRun, Store

UI_DIR = Path(__file__).parent / "ui"


class PlanRequest(BaseModel):
    sku: str
    dc: str


class DecideRequest(BaseModel):
    approve: bool
    actor: str = "planner"
    note: str | None = None


def run_summary(run: AgentRun, pending_by_run: dict[str, int]) -> dict:
    """The fields a run list needs, without the conversation and tool payloads."""
    submission = run.stage_outputs.get("plan") or {}
    assessment = run.stage_outputs.get("assess") or {}
    decision = submission.get("decision")
    if decision is None and run.flags.get("escalated"):
        decision = str(Decision.ESCALATE)
    return {"run_id": run.run_id, "sku": run.sku, "dc": run.dc, "status": str(run.status), "stage": run.stage,
            "decision": decision, "risk": assessment.get("risk"), "stockout_week": assessment.get("stockout_week"),
            "started_at": run.started_at, "finished_at": run.finished_at,
            "pending_approvals": pending_by_run.get(run.run_id, 0), "error": run.error}


def create_app(settings=None, store: Store | None = None, workflow=None) -> FastAPI:
    settings = settings or get_settings()
    store = store or Store(settings.state_dir)
    app = FastAPI(title="SupplyPilot", version="0.1.0")
    state = {"workflow": workflow}

    def wf():
        if state["workflow"] is None:
            state["workflow"] = build_workflow(settings)
        return state["workflow"]

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard():
        page = UI_DIR / "index.html"
        if not page.exists():
            raise HTTPException(404, "dashboard not installed")
        return HTMLResponse(page.read_text(encoding="utf-8"))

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

    @app.get("/runs")
    def list_runs(limit: int = 50):
        pending_by_run: dict[str, int] = {}
        for a in store.list_approvals(pending_only=True):
            pending_by_run[a.run_id] = pending_by_run.get(a.run_id, 0) + 1
        # list_runs() is ascending by started_at (seconds); reversing it keeps the later-created
        # run first when two share a timestamp, which a reverse sort would not.
        runs = store.list_runs()[::-1]
        return [run_summary(r, pending_by_run) for r in runs[:max(limit, 0)]]

    @app.get("/runs/{run_id}")
    def get_run(run_id: str):
        try:
            return store.load_run(run_id).model_dump(mode="json")
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.get("/runs/{run_id}/trace")
    def get_trace(run_id: str):
        # 404 only for an unknown run; a known run without spans (tracing off, in-memory
        # store) answers with an empty list so the UI can say "no trace" instead of erroring.
        try:
            store.load_run(run_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        return load_trace(store.traces_dir, run_id)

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
