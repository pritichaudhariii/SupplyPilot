"""Tool registry: the single source of truth for what the agent can do. Each ToolSpec
carries the input model (its JSON Schema goes to the model), the handler, the stages in
which the tool is offered, and a sensitivity that decides whether a call executes at once
or waits for a human."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, ValidationError

from ..config import Settings
from ..enums import Sensitivity, Stage
from ..store import AgentRun, Store
from ..world.models import World


@dataclass
class ToolContext:
    store: Store
    world: World
    settings: Settings
    run: AgentRun
    stage: Stage | None = None
    actor: str = "supplypilot"


class ToolExecutionError(Exception):
    """Expected, model-facing failures (unknown SKU, no such lane...)."""


@dataclass
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[[ToolContext, Any], dict]
    sensitivity: Sensitivity
    stages: frozenset[Stage]
    terminal: bool = False

    def anthropic_schema(self) -> dict:
        return {"name": self.name, "description": self.description,
                "input_schema": _clean_schema(self.input_model.model_json_schema())}

    def validate(self, raw: dict) -> BaseModel:
        return self.input_model.model_validate(raw)

    @property
    def requires_approval(self) -> bool:
        return self.sensitivity == Sensitivity.SENSITIVE


@dataclass
class ToolResult:
    ok: bool
    output: dict
    error: str | None = None
    latency_ms: int = 0


@dataclass
class ToolRegistry:
    _tools: dict[str, ToolSpec] = field(default_factory=dict)

    def register(self, spec: ToolSpec) -> ToolSpec:
        if spec.name in self._tools:
            raise ValueError(f"tool already registered: {spec.name}")
        self._tools[spec.name] = spec
        return spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return list(self._tools)

    def for_stage(self, stage: Stage) -> list[ToolSpec]:
        return [t for t in self._tools.values() if stage in t.stages]

    def anthropic_tools(self, stage: Stage) -> list[dict]:
        return [t.anthropic_schema() for t in self.for_stage(stage)]

    def terminal_tool(self, stage: Stage) -> ToolSpec:
        terminals = [t for t in self.for_stage(stage) if t.terminal]
        if len(terminals) != 1:
            raise RuntimeError(f"stage {stage} must have exactly one terminal tool, found {len(terminals)}")
        return terminals[0]

    def execute(self, spec: ToolSpec, ctx: ToolContext, validated: BaseModel) -> ToolResult:
        """Run a handler with timing and error capture. Never raises."""
        started = time.perf_counter()
        try:
            output = spec.handler(ctx, validated)
            json.dumps(output, default=str)  # must be serialisable for the model and the run log
            return ToolResult(ok=True, output=output, latency_ms=_ms(started))
        except (ToolExecutionError, KeyError) as exc:
            return ToolResult(ok=False, output={}, error=str(exc).strip("'\""), latency_ms=_ms(started))
        except ValidationError as exc:
            return ToolResult(ok=False, output={}, error=f"invalid input: {exc}", latency_ms=_ms(started))
        except Exception as exc:  # noqa: BLE001 - a tool failure must not crash the agent loop
            return ToolResult(ok=False, output={}, error=f"{type(exc).__name__}: {exc}", latency_ms=_ms(started))


def _ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _clean_schema(schema: dict) -> dict:
    """Drop pydantic's `title` keys (noise for the model) and inline $defs for providers that
    do not resolve references in tool schemas."""
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node and node["$ref"].startswith("#/$defs/"):
                target = defs[node["$ref"].split("/")[-1]]
                merged = {**target, **{k: v for k, v in node.items() if k != "$ref"}}
                return walk(merged)
            return {k: walk(v) for k, v in node.items() if k not in ("title", "$defs")}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)
