"""LLM client abstraction.

`LLMClient` is the narrow interface the agent loop depends on. `AnthropicLLM` adapts the
official SDK (Messages API with tools), `OpenAICompatibleLLM` (openai_compat.py) covers every
other provider, tests use `ScriptedLLM`, and the offline demo / eval uses `HeuristicLLM`. Keeping the loop independent of the SDK
makes the workflow unit-testable without network access."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolUse:
    id: str
    name: str
    input: dict


@dataclass
class LLMResponse:
    content: list[dict]  # raw blocks in Messages-API shape, appended verbatim as the assistant turn
    stop_reason: str = "end_turn"
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def tool_uses(self) -> list[ToolUse]:
        return [ToolUse(b["id"], b["name"], b.get("input") or {}) for b in self.content if b.get("type") == "tool_use"]

    @property
    def text(self) -> str:
        return "\n".join(b.get("text", "") for b in self.content if b.get("type") == "text").strip()

    @classmethod
    def from_tool_use(cls, name: str, input: dict, tool_id: str, text: str | None = None) -> "LLMResponse":
        blocks: list[dict] = []
        if text:
            blocks.append({"type": "text", "text": text})
        blocks.append({"type": "tool_use", "id": tool_id, "name": name, "input": input})
        return cls(content=blocks, stop_reason="tool_use")

    @classmethod
    def from_text(cls, text: str) -> "LLMResponse":
        return cls(content=[{"type": "text", "text": text}], stop_reason="end_turn")


class LLMClient(Protocol):
    def complete(
        self,
        *,
        system: str,
        messages: list[dict],
        tools: list[dict],
        tool_choice: dict | None = None,
        max_tokens: int = 2048,
        metadata: dict | None = None,
    ) -> LLMResponse: ...


class AnthropicLLM:
    """Adapter over `anthropic.Anthropic().messages.create` with tool use."""

    def __init__(self, model: str, api_key: str | None = None, client: Any = None, trace: bool = False) -> None:
        self.model = model
        if client is None:
            from anthropic import Anthropic

            client = Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"), max_retries=3)
            if trace:
                client = _try_wrap_for_langsmith(client)
        self._client = client

    def complete(self, *, system, messages, tools, tool_choice=None, max_tokens=2048, metadata=None) -> LLMResponse:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=messages,
            tools=tools,
        )
        if tool_choice and tool_choice.get("type") in ("auto", "none"):
            kwargs["tool_choice"] = tool_choice
        # Forced choices ("any" / "tool") are rejected by current Anthropic models; the stage
        # prompt names the required tool and the agent loop enforces it instead.
        if metadata and metadata.get("user_id"):
            kwargs["metadata"] = {"user_id": str(metadata["user_id"])}
        response = self._client.messages.create(**kwargs)
        content: list[dict] = []
        for block in response.content:
            if block.type == "text":
                content.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                content.append({"type": "tool_use", "id": block.id, "name": block.name, "input": dict(block.input or {})})
            elif block.type in ("thinking", "redacted_thinking"):
                # Thinking blocks must be replayed unchanged on the next turn of the same
                # conversation; dropping them breaks the model's history check.
                content.append(block.model_dump(exclude_none=True))
        usage = getattr(response, "usage", None)
        return LLMResponse(
            content=content,
            stop_reason=response.stop_reason or "end_turn",
            input_tokens=getattr(usage, "input_tokens", 0) or 0,
            output_tokens=getattr(usage, "output_tokens", 0) or 0,
        )


def _try_wrap_for_langsmith(client: Any) -> Any:
    """Wrap the SDK client so raw API calls appear as LLM runs in LangSmith.

    Best effort: the agent loop already records every model turn as an `llm_turn` span
    (messages, content, stop reason, token usage), so if the wrapper does not support the
    installed SDK version we keep the plain client rather than lose tracing altogether."""
    try:
        from langsmith.wrappers import wrap_anthropic

        return wrap_anthropic(client)
    except Exception:  # noqa: BLE001 - wrapper/SDK version mismatch
        return client


@dataclass
class ScriptedLLM:
    """Deterministic client for tests: returns queued responses and records every call."""

    responses: list[LLMResponse]
    calls: list[dict] = field(default_factory=list)

    def complete(self, *, system, messages, tools, tool_choice=None, max_tokens=2048, metadata=None) -> LLMResponse:
        self.calls.append({
            "system": system,
            "messages": [dict(m) for m in messages],
            "tools": [t["name"] for t in tools],
            "tool_choice": tool_choice,
        })
        if not self.responses:
            raise AssertionError("ScriptedLLM ran out of responses")
        return self.responses.pop(0)
