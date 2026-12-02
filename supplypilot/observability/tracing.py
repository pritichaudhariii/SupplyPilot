"""Run tracing without a vendor: every model turn and tool call is appended as a JSON span to
`<state>/traces/<run_id>.jsonl`, so a run can be replayed step by step (`supplypilot trace`)
and the same spans can be shipped to LangSmith / Langfuse / OTLP by swapping the sink."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class Tracer:
    def __init__(self, sink_dir: Path | None, run_id: str, enabled: bool = True) -> None:
        self.enabled = enabled and sink_dir is not None
        self.path = (sink_dir / f"{run_id}.jsonl") if self.enabled else None
        self.run_id = run_id
        self.spans: list[dict] = []
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def span(self, name: str, kind: str, **attrs):
        started = time.perf_counter()
        record: dict[str, Any] = {"run_id": self.run_id, "name": name, "kind": kind,
                                  "at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), **attrs}
        try:
            yield record
        except Exception as exc:  # noqa: BLE001 - record then re-raise
            record["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            record["latency_ms"] = int((time.perf_counter() - started) * 1000)
            self._emit(record)

    def event(self, name: str, **attrs) -> None:
        self._emit({"run_id": self.run_id, "name": name, "kind": "event",
                    "at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), **attrs})

    def _emit(self, record: dict) -> None:
        self.spans.append(record)
        if self.path is not None:
            with self.path.open("a") as fh:
                fh.write(json.dumps(record, default=str) + "\n")


def load_trace(sink_dir: Path, run_id: str) -> list[dict]:
    path = sink_dir / f"{run_id}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_summary(runs) -> dict:
    by_status: dict[str, int] = {}
    tokens_in = tokens_out = 0
    calls = {"total": 0, "ok": 0, "error": 0, "blocked": 0, "pending_approval": 0, "rejected": 0}
    for r in runs:
        by_status[str(r.status)] = by_status.get(str(r.status), 0) + 1
        tokens_in += r.input_tokens
        tokens_out += r.output_tokens
        for c in r.tool_calls:
            calls["total"] += 1
            calls[str(c.status)] = calls.get(str(c.status), 0) + 1
    executed = calls["ok"] + calls["error"]
    return {"runs_by_status": by_status, "input_tokens": tokens_in, "output_tokens": tokens_out, "tool_calls": calls,
            "tool_call_failure_rate": (calls["error"] / executed) if executed else 0.0,
            "guardrail_block_rate": (calls["blocked"] / calls["total"]) if calls["total"] else 0.0}
