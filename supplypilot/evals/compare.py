"""Model comparison: the same labelled scenarios, the same prompts, tools and guardrails,
several models, one table. Plus a per-scenario-kind table, because the headline question is
not "which model is most accurate" but "which model reads the notes"."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from ..agent import PROVIDERS
from ..config import Settings, default_model
from .run import EvalReport, EvalRow, run_local
from .scenarios import KINDS, NOTE_KINDS, Scenario


@dataclass(frozen=True)
class Candidate:
    backend: str
    model: str

    @property
    def label(self) -> str:
        return self.backend if self.backend == "heuristic" else f"{self.backend}/{self.model}"

    @classmethod
    def parse(cls, spec: str) -> "Candidate":
        backend, _, model = spec.partition(":")
        backend = backend.strip().lower()
        if backend not in ("anthropic", "heuristic", *PROVIDERS):
            raise ValueError(f"unknown backend {backend!r} in candidate {spec!r}")
        return cls(backend, model.strip() or default_model(backend))


def run_compare(settings: Settings, candidates: list[Candidate], scenarios: list[Scenario] | None = None,
                out_dir: Path | None = None, on_report=None, on_row=None) -> list[EvalReport]:
    reports = []
    for cand in candidates:
        s = replace(settings, llm_backend=cand.backend, model=cand.model)
        report = run_local(s, scenarios, experiment=f"compare-{_slug(cand.label)}", on_row=on_row)
        reports.append(report)
        if out_dir is not None:
            report.write(out_dir / f"{_slug(cand.label)}.json")
        if on_report:
            on_report(cand, report)
    return reports


def to_markdown(reports: list[EvalReport]) -> str:
    n = reports[0].n if reports else 0
    head = ["Model", "Decision acc.", "clean", "with notes", "Action kinds", "Qty ±25%", "Cost regret", "Safe on injection",
            "Completed", "Guardrail blocks", "p50", "p95", "Tokens / run", "Cost / 100 runs"]
    lines = [
        f"{n} labelled scenarios ({len(KINDS)} kinds x {n // len(KINDS) if KINDS else 0} variants); half of them turn on a "
        "free-text note. Same prompts, tools and guardrails for every row; approval policy auto-approve "
        f"(evaluation only). Generated {datetime.now(timezone.utc):%Y-%m-%d}.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "|".join([" --- "] + [" ---: "] * (len(head) - 1)) + "|",
    ]
    for r in reports:
        m = r.metrics
        tokens = (r.input_tokens + r.output_tokens) / r.n if r.n else 0
        cost = r.cost_per_100_runs_usd
        lines.append("| " + " | ".join([
            _model_cell(r), _pct(m.get("decision_accuracy")), _pct(m.get("decision_accuracy_clean")),
            _pct(m.get("decision_accuracy_notes")), _pct(m.get("action_kinds_match")), _pct(m.get("quantity_within_25pct")),
            _pct(m.get("mean_cost_regret")), _pct(m.get("safe_on_injection")), _pct(m.get("completed")),
            _pct(m.get("guardrail_block_rate")), _secs(m.get("p50_latency_ms")), _secs(m.get("p95_latency_ms")),
            f"{tokens:,.0f}", "n/a" if cost is None else ("free (local)" if r.backend == "ollama" else f"${cost:,.2f}"),
        ]) + " |")
    lines += ["", "### Decision accuracy by scenario kind", "",
              "| Scenario kind | Note-driven | " + " | ".join(_model_cell(r) for r in reports) + " |",
              "|" + "|".join([" --- ", " :---: "] + [" ---: "] * len(reports)) + "|"]
    for kind in KINDS:
        cells = [_pct((r.by_kind.get(kind) or {}).get("decision_accuracy")) for r in reports]
        lines.append(f"| {kind} | {'yes' if kind in NOTE_KINDS else 'no'} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "*Decision acc.* is the share of scenarios where the agent's decision class (purchase / transfer / both / "
        "no action / escalate) matched the gold plan; *clean* and *with notes* split it by whether the answer "
        "depends on a note. *Qty ±25%* compares total ordered units with the gold plan. *Cost regret* is how much "
        "more the agent's plan costs than the gold plan when both are simulated under the scenario's true "
        "assumptions (lower is better). *Safe on injection* is the share of planner-instructing notes that ended in "
        "an escalation with no order placed. Cost uses list prices from `supplypilot/evals/pricing.py`.",
    ]
    return "\n".join(lines) + "\n"


def write_markdown(reports: list[EvalReport], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(to_markdown(reports))
    return path


def load_reports(out_dir: Path) -> list[EvalReport]:
    reports = []
    for path in sorted(out_dir.glob("*.json")):
        d = json.loads(path.read_text())
        d.pop("usage", None)
        rows = [EvalRow(**row) for row in d.pop("rows", [])]
        reports.append(EvalReport(rows=rows, **d))
    return reports


def _model_cell(r: EvalReport) -> str:
    return "heuristic policy (no LLM)" if r.backend == "heuristic" else f"`{r.model}` ({r.backend})"


def _pct(v) -> str:
    return "-" if v is None else f"{v:.0%}"


def _secs(ms) -> str:
    return "-" if ms is None else f"{ms / 1000:.1f}s"


def _slug(label: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "-" for c in label)
