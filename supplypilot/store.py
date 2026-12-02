"""Persistence: one JSON document for the world, one file per agent run, one approval
queue. Plain files keep the prototype honest about what it is; the `Store` surface is small
enough to put behind PostgreSQL without touching the agent."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from .enums import RunStatus, ToolCallStatus
from .world.generate import generate_world
from .world.models import World


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ToolCallRecord(BaseModel):
    stage: str
    tool_use_id: str
    tool_name: str
    arguments: Any = None
    result: Any = None
    status: ToolCallStatus
    error: str | None = None
    latency_ms: int | None = None
    at: str = Field(default_factory=utcnow)


class AuditEntry(BaseModel):
    at: str = Field(default_factory=utcnow)
    actor: str
    action: str
    details: dict = Field(default_factory=dict)


class AgentRun(BaseModel):
    """One agentic run over one SKU at one DC. Holds the conversation so the run can pause
    for a human decision and resume later, in another process."""

    run_id: str
    sku: str
    dc: str
    stage: str
    status: RunStatus = RunStatus.RUNNING
    messages: list[dict] = Field(default_factory=list)
    pending_turn: dict | None = None  # {"order": [...], "results": {id: result|None}, "approvals": [...]}
    stage_outputs: dict = Field(default_factory=dict)
    simulations: dict[str, dict] = Field(default_factory=dict)  # plan_id -> simulated plan (actions + metrics)
    proposed_actions: list[dict] = Field(default_factory=list)
    iterations: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    audit: list[AuditEntry] = Field(default_factory=list)
    flags: dict = Field(default_factory=dict)
    error: str | None = None
    started_at: str = Field(default_factory=utcnow)
    finished_at: str | None = None

    def log(self, actor: str, action: str, **details) -> None:
        self.audit.append(AuditEntry(actor=actor, action=action, details=details))


class ApprovalRequest(BaseModel):
    approval_id: str
    run_id: str
    sku: str
    dc: str
    tool_name: str
    tool_use_id: str
    arguments: dict
    status: str = "pending"  # pending | approved | rejected
    requested_at: str = Field(default_factory=utcnow)
    decided_at: str | None = None
    decided_by: str | None = None
    note: str | None = None
    result: dict | None = None


class Store:
    def __init__(self, state_dir: Path) -> None:
        self.dir = Path(state_dir)
        self.runs_dir = self.dir / "runs"
        self.traces_dir = self.dir / "traces"
        self.world_path = self.dir / "world.json"
        self.approvals_path = self.dir / "approvals.json"

    # ------------------------------------------------------------------ world

    def init(self, seed: int = 7, force: bool = False) -> World:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(exist_ok=True)
        self.traces_dir.mkdir(exist_ok=True)
        if self.world_path.exists() and not force:
            return self.load_world()
        world = generate_world(seed)
        self.save_world(world)
        self.approvals_path.write_text("[]")
        for old in self.runs_dir.glob("*.json"):
            old.unlink()
        return world

    def load_world(self) -> World:
        if not self.world_path.exists():
            raise FileNotFoundError(f"no world at {self.world_path}; run `supplypilot init` first")
        return World.model_validate_json(self.world_path.read_text())

    def save_world(self, world: World) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.world_path.write_text(world.model_dump_json(indent=1))

    # ------------------------------------------------------------------ runs

    def new_run(self, sku: str, dc: str, stage: str) -> AgentRun:
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        run = AgentRun(run_id=f"run-{uuid.uuid4().hex[:10]}", sku=sku, dc=dc, stage=stage)
        self.save_run(run)
        return run

    def save_run(self, run: AgentRun) -> None:
        (self.runs_dir / f"{run.run_id}.json").write_text(run.model_dump_json(indent=1))

    def load_run(self, run_id: str) -> AgentRun:
        path = self.runs_dir / f"{run_id}.json"
        if not path.exists():
            raise KeyError(f"run {run_id} not found")
        return AgentRun.model_validate_json(path.read_text())

    def list_runs(self) -> list[AgentRun]:
        runs = [AgentRun.model_validate_json(p.read_text()) for p in self.runs_dir.glob("*.json")]
        return sorted(runs, key=lambda r: r.started_at)

    # ------------------------------------------------------------------ approvals

    def list_approvals(self, pending_only: bool = False) -> list[ApprovalRequest]:
        if not self.approvals_path.exists():
            return []
        items = [ApprovalRequest.model_validate(a) for a in json.loads(self.approvals_path.read_text())]
        return [a for a in items if a.status == "pending"] if pending_only else items

    def save_approvals(self, approvals: list[ApprovalRequest]) -> None:
        self.approvals_path.write_text(json.dumps([a.model_dump(mode="json") for a in approvals], indent=1))

    def add_approval(self, approval: ApprovalRequest) -> None:
        self.save_approvals([*self.list_approvals(), approval])

    def update_approval(self, approval: ApprovalRequest) -> None:
        items = [approval if a.approval_id == approval.approval_id else a for a in self.list_approvals()]
        self.save_approvals(items)

    def get_approval(self, approval_id: str) -> ApprovalRequest:
        for a in self.list_approvals():
            if a.approval_id == approval_id:
                return a
        raise KeyError(f"approval {approval_id} not found")


class MemoryStore(Store):
    """Same interface, nothing on disk. Used by the evaluation harness and tests."""

    def __init__(self, world: World | None = None) -> None:
        super().__init__(Path("/nonexistent"))
        self._world = world or generate_world(7)
        self._runs: dict[str, AgentRun] = {}
        self._approvals: list[ApprovalRequest] = []

    def init(self, seed: int = 7, force: bool = False) -> World:
        if force or self._world is None:
            self._world = generate_world(seed)
        return self._world

    def load_world(self) -> World:
        return self._world

    def save_world(self, world: World) -> None:
        self._world = world

    def new_run(self, sku: str, dc: str, stage: str) -> AgentRun:
        run = AgentRun(run_id=f"run-{uuid.uuid4().hex[:10]}", sku=sku, dc=dc, stage=stage)
        self._runs[run.run_id] = run
        return run

    def save_run(self, run: AgentRun) -> None:
        self._runs[run.run_id] = run

    def load_run(self, run_id: str) -> AgentRun:
        return self._runs[run_id]

    def list_runs(self) -> list[AgentRun]:
        return sorted(self._runs.values(), key=lambda r: r.started_at)

    def list_approvals(self, pending_only: bool = False) -> list[ApprovalRequest]:
        return [a for a in self._approvals if a.status == "pending"] if pending_only else list(self._approvals)

    def save_approvals(self, approvals: list[ApprovalRequest]) -> None:
        self._approvals = list(approvals)
