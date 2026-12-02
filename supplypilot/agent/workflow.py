"""The two-stage planning workflow: ASSESS -> PLAN. Each stage is a fresh, bounded
conversation with an explicit hand-off, and each ends with a structured terminal tool."""

from __future__ import annotations

from ..config import Settings
from ..enums import STAGE_ORDER, Decision, RunStatus, Stage
from ..hitl.approvals import run_is_resumable
from ..observability.tracing import Tracer
from ..schemas import Assessment, PlanOutcome, PlanSubmission
from ..store import Store, utcnow
from ..tools.registry import ToolContext
from ..world.models import Action
from . import prompts
from .loop import AgentLoop


class PlanningWorkflow:
    def __init__(self, loop: AgentLoop, settings: Settings) -> None:
        self.loop = loop
        self.settings = settings

    def run(self, store: Store, sku: str, dc: str) -> PlanOutcome:
        world = store.load_world()
        world.sku_by_id(sku)
        world.dc_by_id(dc)
        run = store.new_run(sku, dc, str(Stage.ASSESS))
        run.log("supplypilot", "planning_started", sku=sku, dc=dc)
        ctx = ToolContext(store=store, world=world, settings=self.settings, run=run)
        return self._advance(ctx, Stage.ASSESS, resume=False)

    def resume(self, store: Store, run_id: str) -> PlanOutcome:
        run = store.load_run(run_id)
        if not run_is_resumable(run):
            raise ValueError(f"run {run_id} is not ready to resume (status={run.status}, approvals outstanding)")
        world = store.load_world()
        ctx = ToolContext(store=store, world=world, settings=self.settings, run=run)
        return self._advance(ctx, Stage(run.stage), resume=True)

    # ------------------------------------------------------------------ stage driver

    def _advance(self, ctx: ToolContext, start_stage: Stage, resume: bool) -> PlanOutcome:
        run = ctx.run
        tracer = Tracer(ctx.store.traces_dir if self.settings.trace else None, run.run_id)
        for stage in STAGE_ORDER[STAGE_ORDER.index(start_stage):]:
            resuming = resume and stage == start_stage
            if not resuming:
                self._begin_stage(ctx, stage)
            with tracer.span("stage", "chain", stage=str(stage), resume=resuming) as span:
                result = self.loop.run_stage(ctx, stage, tracer, resume=resuming)
                span["status"] = str(result.status)

            if result.status == RunStatus.PAUSED:
                ctx.store.save_run(run)
                return self._outcome(ctx, "awaiting_approval", pending=result.pending_approvals)
            if result.status == RunStatus.FAILED:
                run.log("supplypilot", "planning_failed", stage=str(stage), error=result.error)
                run.finished_at = utcnow()
                ctx.store.save_run(run)
                return self._outcome(ctx, "failed", error=result.error)

            outputs = dict(run.stage_outputs or {})
            if result.terminal_input is not None and str(stage) not in outputs:
                outputs[str(stage)] = result.terminal_input.model_dump(mode="json")
            run.stage_outputs = outputs

        run.status = RunStatus.COMPLETED
        run.finished_at = utcnow()
        run.log("supplypilot", "planning_completed", decision=(run.stage_outputs.get("plan") or {}).get("decision"))
        ctx.store.save_run(run)
        return self._outcome(ctx, "completed")

    def _begin_stage(self, ctx: ToolContext, stage: Stage) -> None:
        run = ctx.run
        run.stage = str(stage)
        run.iterations = 0
        run.pending_turn = None
        item = {"sku": run.sku, "dc": run.dc, "horizon_weeks": self.settings.horizon_weeks}
        if stage == Stage.ASSESS:
            content = prompts.assess_message(item)
        else:
            content = prompts.plan_message(item, run.stage_outputs.get(str(Stage.ASSESS), {}), self._assess_context(run))
        run.messages = [{"role": "user", "content": content}]
        ctx.store.save_run(run)

    @staticmethod
    def _assess_context(run) -> dict:
        context: dict = {}
        for call in run.tool_calls:
            if call.stage == str(Stage.ASSESS) and call.status == "ok" and call.tool_name != "submit_assessment":
                context.setdefault(call.tool_name, []).append({"arguments": call.arguments, "result": call.result})
        return context

    @staticmethod
    def _outcome(ctx: ToolContext, status: str, pending: list[str] | None = None, error: str | None = None) -> PlanOutcome:
        run = ctx.run
        assessment = run.stage_outputs.get("assess")
        submission = run.stage_outputs.get("plan")
        decision = Decision(submission["decision"]) if submission else None
        if decision is None and run.flags.get("escalated"):
            decision = Decision.ESCALATE
        return PlanOutcome(
            run_id=run.run_id, sku=run.sku, dc=run.dc, status=status, stage=run.stage, decision=decision,
            assessment=Assessment.model_validate(assessment) if assessment else None,
            submission=PlanSubmission.model_validate(submission) if submission else None,
            proposed_actions=[Action.model_validate(a) for a in run.proposed_actions],
            pending_approvals=pending or [], flags=run.flags, error=error,
        )
