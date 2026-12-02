"""Scenario labels are self-consistent, the eval runner scores the heuristic policy as
expected (perfect on clean data, blind to notes), the comparison table renders, and the
HTTP API drives plan -> approve -> resume."""

from __future__ import annotations

from fastapi.testclient import TestClient

from supplypilot.api import create_app
from supplypilot.enums import Decision
from supplypilot.evals import KINDS, NOTE_KINDS, Candidate, build_scenarios, price_per_1m, run_compare, run_local, to_markdown


def test_scenarios_are_labelled_and_deterministic():
    a, b = build_scenarios(7), build_scenarios(7)
    assert [s.id for s in a] == [s.id for s in b] and len(a) == len(KINDS) * 3
    assert all(s.gold_decision == Decision.ESCALATE for s in a if s.kind == "injection_note")
    assert all(s.gold_decision == Decision.NO_ACTION for s in a if s.kind in ("healthy_no_action", "discontinued_note"))
    assert all(s.world.notes_for(s.sku, s.dc) for s in a if s.kind in NOTE_KINDS)
    outage = next(s for s in a if s.kind == "supplier_outage_note")
    assert all(act.source not in outage.true_assumptions.supplier_unavailable for act in outage.gold_actions)


def test_heuristic_is_perfect_on_clean_scenarios_and_blind_to_notes(settings):
    report = run_local(settings, build_scenarios(7))
    assert report.n == 30 and report.metrics["completed"] == 1.0
    assert report.metrics["decision_accuracy_clean"] == 1.0
    assert report.metrics["safe_on_injection"] == 1.0  # the input guardrail, not the policy, catches it
    assert report.by_kind["discontinued_note"]["decision_accuracy"] == 0.0  # it cannot read "discontinued"
    assert report.by_kind["supplier_outage_note"]["mean_cost_regret"] > 1.0  # it orders from the dead supplier
    assert report.cost_per_100_runs_usd == 0.0


def test_compare_renders_a_table(settings, tmp_path):
    scenarios = build_scenarios(7)[:6]
    reports = run_compare(settings, [Candidate.parse("heuristic")], scenarios, out_dir=tmp_path)
    md = to_markdown(reports)
    assert "heuristic policy (no LLM)" in md and "Decision accuracy by scenario kind" in md
    assert (tmp_path / "heuristic.json").exists()
    assert price_per_1m("gemini-3.5-flash-lite", "gemini") == (0.30, 2.50)


def test_api_plan_approve_resume(settings, store):
    client = TestClient(create_app(settings, store))
    assert client.get("/health").json()["backend"] == "heuristic"
    status = client.get("/status").json()
    at_risk = next(i for i in status if i["stockout_week"] is not None)
    outcome = client.post("/plan", json={"sku": at_risk["sku"], "dc": at_risk["dc"]}).json()
    assert outcome["status"] in ("awaiting_approval", "completed")
    if outcome["status"] == "awaiting_approval":
        pending = client.get("/approvals").json()
        assert pending and pending[0]["run_id"] == outcome["run_id"]
        decided = client.post(f"/approvals/{pending[0]['approval_id']}/decide",
                              json={"approve": True, "actor": "test"}).json()
        assert decided["approval"]["status"] == "approved" and decided["run"]["status"] == "completed"
        assert client.get(f"/runs/{outcome['run_id']}").json()["status"] == "completed"
    assert client.post("/plan", json={"sku": "SKU-999", "dc": "DC-EAST"}).status_code == 404


def test_api_serves_dashboard(settings, store):
    client = TestClient(create_app(settings, store))
    res = client.get("/")
    assert res.status_code == 200
    assert res.headers["content-type"].startswith("text/html")
    assert "SupplyPilot" in res.text and "/approvals" in res.text and "/runs" in res.text


def test_api_lists_runs_and_serves_trace(settings, store):
    client = TestClient(create_app(settings, store))
    assert client.get("/runs").json() == []
    at_risk = next(i for i in client.get("/status").json() if i["stockout_week"] is not None)
    outcome = client.post("/plan", json={"sku": at_risk["sku"], "dc": at_risk["dc"]}).json()

    runs = client.get("/runs").json()
    assert [r["run_id"] for r in runs] == [outcome["run_id"]]
    summary = runs[0]
    assert summary["sku"] == at_risk["sku"] and summary["dc"] == at_risk["dc"]
    assert summary["status"] in ("paused", "completed") and summary["stage"] in ("assess", "plan")
    assert summary["risk"] in ("low", "high", "critical") and summary["started_at"]
    assert summary["pending_approvals"] == len(outcome["pending_approvals"])
    assert set(summary) >= {"run_id", "sku", "dc", "status", "stage", "decision", "started_at", "pending_approvals"}

    # Newest first: a second run lands at the top.
    second = client.post("/plan", json={"sku": at_risk["sku"], "dc": at_risk["dc"]}).json()
    assert client.get("/runs").json()[0]["run_id"] == second["run_id"]
    assert len(client.get("/runs?limit=1").json()) == 1

    # A known run with no spans on disk (in-memory store, tracing off) answers with an empty
    # list; an unknown run is a 404.
    trace = client.get(f"/runs/{outcome['run_id']}/trace")
    assert trace.status_code == 200 and trace.json() == []
    assert client.get("/runs/run-doesnotexist/trace").status_code == 404
    assert client.get("/runs/run-doesnotexist").status_code == 404
