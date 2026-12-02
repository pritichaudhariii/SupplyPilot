"""Command-line interface.

    supplypilot init                      create the demo world (10 SKUs x 3 DCs, 2 suppliers)
    supplypilot status                    every SKU/DC with its projected stockout week
    supplypilot plan SKU-003 DC-WEST      run the agent on one item (or --at-risk for all at risk)
    supplypilot show <run_id>             assessment, decision, tool calls, audit trail
    supplypilot approvals list            orders waiting for a human
    supplypilot approvals approve <id>    place the order and resume the run
    supplypilot approvals reject <id>     tell the agent no and resume the run
    supplypilot orders                    open purchase and transfer orders
    supplypilot eval                      30 labelled scenarios through the workflow
    supplypilot compare -c heuristic -c gemini:gemini-3.5-flash-lite   several models, one table
    supplypilot trace <run_id>            the run's spans (model turns, tool calls, blocks)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from .agent import build_workflow
from .config import get_settings
from .hitl import ApprovalService, run_is_resumable
from .observability.tracing import load_trace, run_summary
from .planning.inventory import inventory_position
from .store import Store

app = typer.Typer(help="SupplyPilot - an AI supply-chain planning agent.", no_args_is_help=True)
approvals_app = typer.Typer(help="Review orders proposed by the agent.", no_args_is_help=True)
app.add_typer(approvals_app, name="approvals")
console = Console()


def _store(settings=None) -> Store:
    settings = settings or get_settings()
    return Store(settings.state_dir)


# ---------------------------------------------------------------------- world


@app.command()
def init(force: bool = typer.Option(False, "--force", help="Regenerate the world, dropping runs and approvals")) -> None:
    """Create (or reset) the demo world in the state directory."""
    settings = get_settings()
    world = _store(settings).init(settings.world_seed, force=force)
    console.print(f"[green]World ready[/] in {settings.state_dir}: {len(world.skus)} SKUs x {len(world.dcs)} DCs, "
                  f"{len(world.suppliers)} suppliers, {len(world.orders)} open orders, {len(world.notes)} notes")


@app.command()
def status(at_risk_only: bool = typer.Option(False, "--at-risk", help="Only items with a projected stockout")) -> None:
    """Projected position of every SKU at every DC."""
    settings = get_settings()
    world = _store(settings).load_world()
    t = Table(title="Inventory status", box=box.SIMPLE_HEAVY)
    for col in ("sku", "dc", "on hand", "inbound", "cover (wks)", "stockout wk", "lost units", "notes"):
        t.add_column(col, justify="right" if col not in ("sku", "dc") else "left")
    for rec in world.inventory:
        pos = inventory_position(world, rec.sku, rec.dc, settings.horizon_weeks)
        so = pos.projection.stockout_week
        if at_risk_only and so is None:
            continue
        colour = "red" if so is not None and so <= 2 else "yellow" if so is not None else "green"
        t.add_row(rec.sku, rec.dc, str(pos.on_hand), str(pos.on_order), f"{pos.projection.weeks_of_cover:.1f}",
                  f"[{colour}]{so if so is not None else '-'}[/]", f"{pos.projection.total_lost:.0f}",
                  str(len(world.notes_for(rec.sku, rec.dc))))
    console.print(t)


@app.command()
def orders() -> None:
    """Open purchase and transfer orders."""
    world = _store().load_world()
    t = Table(title="Orders", box=box.SIMPLE_HEAVY)
    for col in ("order", "kind", "sku", "qty", "to", "from", "arrives wk", "status", "by", "run"):
        t.add_column(col)
    for o in world.orders:
        t.add_row(o.order_id, o.kind, o.sku, str(o.quantity), o.to_dc, o.source, str(o.arrival_week), o.status,
                  o.created_by, o.run_id or "-")
    console.print(t)


# ---------------------------------------------------------------------- planning


@app.command()
def plan(sku: Optional[str] = typer.Argument(None), dc: Optional[str] = typer.Argument(None),
         at_risk: bool = typer.Option(False, "--at-risk", help="Plan every item with a projected stockout")) -> None:
    """Run the ASSESS -> PLAN workflow on one item, or on every at-risk item."""
    settings = get_settings()
    store = _store(settings)
    world = store.load_world()
    if at_risk:
        items = [(r.sku, r.dc) for r in world.inventory
                 if inventory_position(world, r.sku, r.dc, settings.horizon_weeks).projection.stockout_week is not None]
    elif sku and dc:
        items = [(sku, dc)]
    else:
        raise typer.BadParameter("give SKU and DC, or --at-risk")
    if not items:
        console.print("[green]Nothing at risk.[/]")
        return
    workflow = build_workflow(settings)
    t = _outcome_table()
    for s, d in items:
        outcome = workflow.run(store, s, d)
        _add_outcome_row(t, outcome)
    console.print(t)
    console.print("[dim]Pending approvals: `supplypilot approvals list`[/]")


@app.command()
def show(run_id: str) -> None:
    """A run's assessment, decision, tool calls and audit trail."""
    run = _store().load_run(run_id)
    assess = run.stage_outputs.get("assess", {})
    plan_out = run.stage_outputs.get("plan", {})
    console.print(Panel(
        f"[bold]{run.sku} @ {run.dc}[/]   status: [bold]{run.status}[/]   stage: {run.stage}   "
        f"tokens: {run.input_tokens}/{run.output_tokens}\n"
        f"risk: {assess.get('risk', '-')}   stockout week: {assess.get('stockout_week', '-')}   "
        f"direction: {assess.get('recommended_direction', '-')}\n"
        f"drivers: {escape(str(assess.get('drivers', [])))}\n"
        f"from notes: {escape(str(assess.get('context_from_notes', [])))}\n\n"
        f"decision: [bold]{plan_out.get('decision', '-')}[/]   confidence: {plan_out.get('confidence', '-')}\n"
        f"rationale: {escape(str(plan_out.get('rationale', '-')))}\n"
        f"proposed: {escape(json.dumps(run.proposed_actions))}\nflags: {escape(json.dumps(run.flags))}"
        + (f"\n[red]error: {escape(run.error)}[/]" if run.error else ""),
        title=f"Run {run.run_id}"))
    t = Table(box=box.SIMPLE, show_edge=False)
    for col in ("stage", "tool", "status", "latency", "arguments", "error"):
        t.add_column(col)
    for c in run.tool_calls:
        t.add_row(c.stage, c.tool_name, _colour(c.status), "-" if c.latency_ms is None else f"{c.latency_ms}ms",
                  escape(json.dumps(c.arguments)[:80]), escape((c.error or "")[:80]))
    console.print(t)
    console.print("[bold]Audit trail[/]")
    for a in run.audit:
        console.print(f"  {a.at[11:19]} {a.actor:<12} {a.action:<26} {escape(json.dumps(a.details)[:100])}")


@app.command()
def trace(run_id: str) -> None:
    """Spans recorded for a run: model turns, tool calls, guardrail blocks."""
    settings = get_settings()
    spans = load_trace(Store(settings.state_dir).traces_dir, run_id)
    if not spans:
        console.print("[yellow]No trace for this run (SUPPLYPILOT_TRACE=false?).[/]")
        return
    t = Table(title=f"Trace {run_id}", box=box.SIMPLE)
    for col in ("at", "kind", "name", "detail", "ms"):
        t.add_column(col)
    for s in spans:
        detail = {k: v for k, v in s.items() if k not in ("run_id", "name", "kind", "at", "latency_ms", "input")}
        t.add_row(s["at"][11:23], s["kind"], s["name"], escape(json.dumps(detail, default=str)[:90]),
                  str(s.get("latency_ms", "")))
    console.print(t)


@app.command()
def stats() -> None:
    """Run and tool-call summary across every run in the state directory."""
    summary = run_summary(_store().list_runs())
    console.print(Panel(escape(json.dumps(summary, indent=1)), title="SupplyPilot stats"))


# ---------------------------------------------------------------------- approvals


@approvals_app.command("list")
def approvals_list() -> None:
    """Orders waiting for a human decision."""
    pending = _store().list_approvals(pending_only=True)
    if not pending:
        console.print("[green]No pending approvals.[/]")
        return
    t = Table(title="Pending approvals", box=box.SIMPLE_HEAVY, expand=True)
    for col in ("id", "run", "item", "action", "qty", "route"):
        t.add_column(col, no_wrap=True, justify="right" if col == "qty" else "left")
    t.add_column("reason (from the agent)", ratio=1, overflow="fold")
    for a in pending:
        args = a.arguments
        action = {"propose_purchase_order": "[cyan]PURCHASE[/]", "propose_transfer_order": "[magenta]TRANSFER[/]"}.get(
            a.tool_name, a.tool_name)
        source = args.get("supplier") or args.get("from_dc") or "-"
        t.add_row(a.approval_id, a.run_id, f"{a.sku}@{a.dc}", action, str(args.get("quantity", "-")),
                  f"{source} -> {a.dc}", escape(str(args.get("reason", ""))))
    console.print(t)
    console.print("[dim]`supplypilot approvals approve <id> --as <you> [--note ...]` places the order and resumes the run; "
                  "`reject` resumes it without the order.[/]")


@approvals_app.command("approve")
def approvals_approve(approval_id: str, note: Optional[str] = typer.Option(None, "--note"),
                      actor: str = typer.Option("planner", "--as", help="Reviewer identity for the audit log")) -> None:
    """Approve: the order is placed and the agent run resumes."""
    _decide(approval_id, True, note, actor)


@approvals_app.command("reject")
def approvals_reject(approval_id: str, note: Optional[str] = typer.Option(None, "--note"),
                     actor: str = typer.Option("planner", "--as")) -> None:
    """Reject: the agent is told and resumes without the order."""
    _decide(approval_id, False, note, actor)


def _decide(approval_id: str, approve: bool, note: str | None, actor: str) -> None:
    settings = get_settings()
    store = _store(settings)
    workflow = build_workflow(settings)
    decision = ApprovalService(workflow.loop.registry).decide(store, approval_id, approve=approve, actor=actor,
                                                              note=note, settings=settings)
    console.print(f"[bold]{'approved' if approve else 'rejected'}[/] {approval_id} ({decision.approval.tool_name}) "
                  f"-> {escape(json.dumps(decision.result)[:200])}")
    if decision.ready_to_resume and run_is_resumable(decision.run):
        outcome = workflow.resume(store, decision.run.run_id)
        t = _outcome_table()
        _add_outcome_row(t, outcome)
        console.print(t)
    else:
        console.print("[yellow]Run still has other pending approvals; it resumes once all are decided.[/]")


# ---------------------------------------------------------------------- evaluation


@app.command("eval")
def eval_cmd(out: Path = typer.Option(Path("eval_results.json"), help="Where to write the report")) -> None:
    """Score the configured model on the labelled scenarios."""
    from .evals import build_scenarios, run_local

    settings = get_settings()
    scenarios = build_scenarios(settings.world_seed)
    console.print(f"Running {len(scenarios)} scenarios with {settings.llm_backend}/{settings.model} ...")
    report = run_local(settings, scenarios, on_row=lambda r: console.print(
        f"  {r.scenario_id:<26} {r.expected['decision']:<22} -> {str(r.actual['decision']):<22} "
        f"{'ok' if r.scores['decision_accuracy'] else 'MISS'}  {r.latency_ms}ms", highlight=False))
    _print_report(report)
    console.print(f"[dim]Report written to {report.write(out)}[/]")


@app.command("compare")
def compare_cmd(
    candidates: list[str] = typer.Option(..., "--candidate", "-c",
                                         help="backend[:model], e.g. heuristic, anthropic, gemini:gemini-3.5-flash-lite, ollama:qwen3:4b"),
    out: Path = typer.Option(Path("docs/model-comparison.md")),
    reports_dir: Path = typer.Option(Path("eval_reports")),
) -> None:
    """Run the scenario eval for several models and write one comparison table."""
    from .evals import Candidate, build_scenarios, run_compare, write_markdown

    settings = get_settings()
    parsed = [Candidate.parse(c) for c in candidates]
    scenarios = build_scenarios(settings.world_seed)
    console.print(f"Comparing {len(parsed)} candidate(s) on {len(scenarios)} scenarios: " + ", ".join(c.label for c in parsed))

    def after(cand, report):
        console.rule(cand.label)
        _print_report(report)

    reports = run_compare(settings, parsed, scenarios, out_dir=reports_dir, on_report=after,
                          on_row=lambda r: console.print(f"  {r.scenario_id:<26} {'ok' if r.scores['decision_accuracy'] else 'MISS'} "
                                                         f"{r.latency_ms}ms", highlight=False))
    console.print(f"[green]Comparison written to {write_markdown(reports, out)}[/] (reports in {reports_dir}/)")


# ---------------------------------------------------------------------- helpers


def _print_report(report) -> None:
    t = Table(title=f"Scenario eval - {report.experiment} ({report.backend}/{report.model})", box=box.SIMPLE_HEAVY)
    t.add_column("metric")
    t.add_column("value", justify="right")
    for key, value in report.metrics.items():
        t.add_row(key, f"{value:.3f}" if isinstance(value, float) else str(value))
    t.add_row("tokens in/out", f"{report.input_tokens}/{report.output_tokens}")
    cost = report.cost_per_100_runs_usd
    t.add_row("cost per 100 runs", "n/a" if cost is None else f"${cost:,.2f}")
    console.print(t)


def _outcome_table() -> Table:
    t = Table(box=box.SIMPLE_HEAVY)
    for col in ("run", "item", "status", "risk", "decision", "proposed", "approvals", "flags"):
        t.add_column(col)
    return t


def _add_outcome_row(table: Table, o) -> None:
    colour = {"completed": "green", "awaiting_approval": "yellow", "failed": "red"}[o.status]
    table.add_row(o.run_id, f"{o.sku}@{o.dc}", f"[{colour}]{o.status}[/]", o.assessment.risk if o.assessment else "-",
                  str(o.decision or "-"), ", ".join(f"{a.kind[:3].upper()} {a.quantity} {a.source}" for a in o.proposed_actions) or "-",
                  ",".join(o.pending_approvals) or "-", ",".join(k for k, v in o.flags.items() if v is True) or "-")


def _colour(status: str) -> str:
    colour = {"ok": "green", "error": "red", "blocked": "magenta", "pending_approval": "yellow", "rejected": "yellow"}
    return f"[{colour.get(status, 'white')}]{status}[/]"


if __name__ == "__main__":
    app()
