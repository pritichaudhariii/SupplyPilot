"""The agentic loop for one stage:

    model turn -> tool_use blocks -> guardrails -> execute / block / park for approval
              -> tool_result blocks -> model turn ... until the stage's terminal tool runs.

The conversation lives on the run record so a stage can pause for a human decision and
resume later. Every model turn and tool call is traced."""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from pydantic import BaseModel

from ..config import Settings
from ..enums import RunStatus, Stage, ToolCallStatus
from ..guardrails.tools import GuardrailDecision, ToolGuardrails, Verdict
from ..hitl.approvals import ApprovalService
from ..observability.tracing import Tracer
from ..store import ToolCallRecord
from ..tools.registry import ToolContext, ToolRegistry
from .llm import LLMClient, LLMResponse, ToolUse
from .prompts import PROMPT_VERSION, SYSTEM_PROMPT, nudge_terminal


@dataclass
class StageResult:
    status: RunStatus
    terminal_input: BaseModel | None = None
    pending_approvals: list[str] = field(default_factory=list)
    error: str | None = None


@dataclass
class _TurnOutcome:
    order: list[str]
    results: dict[str, dict | None]
    pending_approvals: list[str]
    terminal_input: BaseModel | None


class AgentLoop:
    def __init__(self, llm: LLMClient, registry: ToolRegistry, guardrails: ToolGuardrails,
                 approvals: ApprovalService, settings: Settings) -> None:
        self.llm = llm
        self.registry = registry
        self.guardrails = guardrails
        self.approvals = approvals
        self.settings = settings

    def run_stage(self, ctx: ToolContext, stage: Stage, tracer: Tracer, resume: bool = False) -> StageResult:
        run = ctx.run
        ctx.stage = stage
        tools = self.registry.anthropic_tools(stage)
        terminal = self.registry.terminal_tool(stage)
        messages: list[dict] = list(run.messages or [])

        if resume:
            self._flush_pending_turn(run, messages)
        run.status = RunStatus.RUNNING
        nudged = False

        while run.iterations < self.settings.max_iterations_per_stage:
            with tracer.span("llm_turn", "llm", stage=str(stage), iteration=run.iterations + 1,
                             prompt_version=PROMPT_VERSION) as span:
                response = self.llm.complete(system=SYSTEM_PROMPT, messages=messages, tools=tools,
                                             tool_choice={"type": "auto"}, max_tokens=self.settings.max_tokens,
                                             metadata={"user_id": f"run-{run.run_id}"})
                span["input_tokens"], span["output_tokens"] = response.input_tokens, response.output_tokens
                span["stop_reason"] = response.stop_reason
                span["tool_uses"] = [tu.name for tu in response.tool_uses]
            run.iterations += 1
            run.input_tokens += response.input_tokens
            run.output_tokens += response.output_tokens
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "refusal":
                return self._fail(run, messages, f"model refused to continue the {stage} stage")

            tool_uses = response.tool_uses
            if not tool_uses:
                if nudged:
                    return self._fail(run, messages, f"model ended the {stage} stage without calling {terminal.name}")
                messages.append({"role": "user", "content": nudge_terminal(terminal.name)})
                nudged = True
                self._persist(ctx, messages)
                continue

            outcome = self._process_turn(ctx, stage, tool_uses, tracer)
            if outcome.pending_approvals:
                run.pending_turn = {"order": outcome.order, "results": outcome.results,
                                    "approvals": outcome.pending_approvals}
                run.status = RunStatus.PAUSED
                self._persist(ctx, messages)
                return StageResult(RunStatus.PAUSED, pending_approvals=outcome.pending_approvals)

            messages.append({"role": "user", "content": _tool_result_blocks(outcome.order, outcome.results)})
            self._persist(ctx, messages)
            if outcome.terminal_input is not None:
                return StageResult(RunStatus.COMPLETED, terminal_input=outcome.terminal_input)

        return self._fail(run, messages, f"iteration budget ({self.settings.max_iterations_per_stage}) exhausted in {stage}")

    # ------------------------------------------------------------------ tool handling

    def _process_turn(self, ctx: ToolContext, stage: Stage, tool_uses: list[ToolUse], tracer: Tracer) -> _TurnOutcome:
        order: list[str] = []
        results: dict[str, dict | None] = {}
        pending: list[str] = []
        terminal_input: BaseModel | None = None
        calls_so_far = sum(1 for c in ctx.run.tool_calls if c.stage == str(stage))

        decisions = []
        for tu in tool_uses:
            spec = self.registry.get(tu.name)
            decisions.append((tu, spec, self.guardrails.check(spec, tu.name, tu.input, ctx, stage, calls_so_far)))
            calls_so_far += 1
        needs_approval = any(d.verdict == Verdict.REQUIRE_APPROVAL for _, _, d in decisions)

        for tu, spec, decision in decisions:
            order.append(tu.id)
            if needs_approval and spec is not None and spec.terminal and decision.verdict == Verdict.ALLOW:
                decision = GuardrailDecision(
                    Verdict.BLOCK,
                    f"{spec.name} cannot be called in the same turn as an action that needs human approval; "
                    f"wait for the approval outcome, then call {spec.name}", rule="approval_ordering")

            if decision.verdict == Verdict.BLOCK:
                self._record(ctx, stage, tu, ToolCallStatus.BLOCKED, error=decision.reason)
                ctx.run.log(ctx.actor, "tool_blocked", tool=tu.name, rule=decision.rule, reason=decision.reason)
                tracer.event("tool_blocked", tool=tu.name, rule=decision.rule, reason=decision.reason)
                results[tu.id] = {"error": f"BLOCKED by guardrail [{decision.rule}]: {decision.reason}"}
                continue

            assert spec is not None and decision.validated is not None
            if decision.verdict == Verdict.REQUIRE_APPROVAL:
                approval = self.approvals.request(ctx, spec, decision.validated, tu.id)
                self._record(ctx, stage, tu, ToolCallStatus.PENDING_APPROVAL, arguments=decision.validated.model_dump(mode="json"))
                tracer.event("approval_requested", tool=tu.name, approval_id=approval.approval_id)
                results[tu.id] = None
                pending.append(approval.approval_id)
                continue

            with tracer.span("tool_call", "tool", tool=tu.name, input=decision.validated.model_dump(mode="json")) as span:
                exec_result = self.registry.execute(spec, ctx, decision.validated)
                span["ok"], span["error"] = exec_result.ok, exec_result.error
            payload = dict(exec_result.output)
            if not exec_result.ok:
                payload["error"] = exec_result.error
            self._record(ctx, stage, tu, ToolCallStatus.OK if exec_result.ok else ToolCallStatus.ERROR,
                         arguments=decision.validated.model_dump(mode="json"), result=_trim(payload),
                         error=exec_result.error, latency_ms=exec_result.latency_ms)
            results[tu.id] = payload
            if spec.terminal and exec_result.ok:
                terminal_input = decision.validated
        return _TurnOutcome(order, results, pending, terminal_input)

    def _flush_pending_turn(self, run, messages: list[dict]) -> None:
        pending = run.pending_turn or {}
        order, results = pending.get("order", []), pending.get("results", {})
        if any(results.get(tid) is None for tid in order):
            raise RuntimeError(f"run {run.run_id} still has undecided approvals")
        messages.append({"role": "user", "content": _tool_result_blocks(order, results)})
        run.pending_turn = None

    def _record(self, ctx: ToolContext, stage: Stage, tu: ToolUse, status: ToolCallStatus, *, arguments=None,
                result=None, error=None, latency_ms=None) -> None:
        ctx.run.tool_calls.append(ToolCallRecord(
            stage=str(stage), tool_use_id=tu.id, tool_name=tu.name,
            arguments=arguments if arguments is not None else _json_safe(tu.input), result=result, status=status,
            error=error, latency_ms=latency_ms))

    def _persist(self, ctx: ToolContext, messages: list[dict]) -> None:
        ctx.run.messages = list(messages)
        ctx.store.save_run(ctx.run)

    def _fail(self, run, messages: list[dict], error: str) -> StageResult:
        run.status = RunStatus.FAILED
        run.error = error
        run.messages = list(messages)
        return StageResult(RunStatus.FAILED, error=error)


def _tool_result_blocks(order: list[str], results: dict[str, dict | None]) -> list[dict]:
    blocks = []
    for tool_id in order:
        payload = results.get(tool_id) or {"error": "no result recorded"}
        blocks.append({"type": "tool_result", "tool_use_id": tool_id, "content": json.dumps(payload, default=str),
                       "is_error": "error" in payload})
    return blocks


def _trim(payload: dict, limit: int = 4000) -> dict:
    """Keep the run file readable: large tool outputs are summarised in the record (the model
    still received the full payload)."""
    text = json.dumps(payload, default=str)
    return payload if len(text) <= limit else {"_truncated": True, "preview": text[:limit]}


def _json_safe(value):
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return {"raw": str(value)}
