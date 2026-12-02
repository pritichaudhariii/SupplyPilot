"""Human-in-the-loop approvals. A sensitive tool call never executes directly: the run
pauses with its conversation saved, an approval request is written, and a person decides.
Approving executes the tool (which writes the order into the world) and the run resumes
from the saved conversation; rejecting tells the model and the run resumes without it."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from pydantic import BaseModel

from ..enums import RunStatus, ToolCallStatus
from ..store import AgentRun, ApprovalRequest, Store
from ..tools.registry import ToolContext, ToolRegistry, ToolSpec


@dataclass
class ApprovalDecision:
    approval: ApprovalRequest
    run: AgentRun
    result: dict
    ready_to_resume: bool


class ApprovalService:
    def __init__(self, registry: ToolRegistry) -> None:
        self.registry = registry

    def request(self, ctx: ToolContext, spec: ToolSpec, validated: BaseModel, tool_use_id: str) -> ApprovalRequest:
        approval = ApprovalRequest(approval_id=f"apr-{uuid.uuid4().hex[:8]}", run_id=ctx.run.run_id, sku=ctx.run.sku,
                                   dc=ctx.run.dc, tool_name=spec.name, tool_use_id=tool_use_id,
                                   arguments=validated.model_dump(mode="json"))
        ctx.store.add_approval(approval)
        ctx.run.log(ctx.actor, "approval_requested", approval_id=approval.approval_id, tool=spec.name,
                    arguments=approval.arguments)
        return approval

    def decide(self, store: Store, approval_id: str, approve: bool, actor: str, note: str | None, settings) -> ApprovalDecision:
        approval = store.get_approval(approval_id)
        if approval.status != "pending":
            raise ValueError(f"approval {approval_id} already {approval.status}")
        run = store.load_run(approval.run_id)
        world = store.load_world()
        spec = self.registry.get(approval.tool_name)
        assert spec is not None
        ctx = ToolContext(store=store, world=world, settings=settings, run=run, actor=actor)

        from ..store import utcnow

        approval.decided_at, approval.decided_by, approval.note = utcnow(), actor, note
        if approve:
            validated = spec.validate(approval.arguments)
            exec_result = self.registry.execute(spec, ctx, validated)
            result = dict(exec_result.output)
            if not exec_result.ok:
                result["error"] = exec_result.error
            approval.status = "approved"
            _mark_call(run, approval.tool_use_id, ToolCallStatus.OK if exec_result.ok else ToolCallStatus.ERROR,
                       result=result, error=exec_result.error)
            run.log(actor, "approval_granted", approval_id=approval_id, tool=spec.name, note=note, result=result)
        else:
            result = {"error": f"REJECTED by {actor}: {note or 'no reason given'}. Do not retry this action; "
                               "choose another plan or escalate."}
            approval.status = "rejected"
            _mark_call(run, approval.tool_use_id, ToolCallStatus.REJECTED, result=result)
            run.log(actor, "approval_rejected", approval_id=approval_id, tool=spec.name, note=note)
        approval.result = result
        store.update_approval(approval)

        pending = run.pending_turn or {}
        results = dict(pending.get("results", {}))
        results[approval.tool_use_id] = result
        run.pending_turn = {**pending, "results": results}
        store.save_run(run)
        ready = all(results.get(tid) is not None for tid in pending.get("order", []))
        return ApprovalDecision(approval=approval, run=run, result=result, ready_to_resume=ready)


def run_is_resumable(run: AgentRun) -> bool:
    if run.status != RunStatus.PAUSED or not run.pending_turn:
        return False
    results = run.pending_turn.get("results", {})
    return all(results.get(tid) is not None for tid in run.pending_turn.get("order", []))


def _mark_call(run: AgentRun, tool_use_id: str, status: ToolCallStatus, result=None, error=None) -> None:
    for call in run.tool_calls:
        if call.tool_use_id == tool_use_id:
            call.status, call.result, call.error = status, result, error
