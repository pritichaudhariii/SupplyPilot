"""OpenAI-compatible chat-completions adapter.

One adapter covers every provider that speaks the OpenAI chat-completions protocol with
tools: OpenAI, Google Gemini (its OpenAI-compatible endpoint), OpenRouter, DeepSeek, Groq
and a local Ollama server. The agent loop keeps talking in Messages-API shape (text /
tool_use / tool_result blocks); this module translates both directions, so swapping the
model under the workflow is a configuration change, not a code change."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any

from .llm import LLMResponse

_THINK_TAGS = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


@dataclass(frozen=True)
class Provider:
    """Where an OpenAI-compatible endpoint lives and which env var holds its key."""

    name: str
    base_url: str | None  # None = the SDK default (api.openai.com)
    api_key_env: str
    default_model: str
    local: bool = False  # local servers need no key and cost nothing per token


PROVIDERS: dict[str, Provider] = {
    "openai": Provider("openai", None, "OPENAI_API_KEY", "gpt-4.1-mini"),
    "gemini": Provider("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY",
                       "gemini-3.5-flash-lite"),
    "openrouter": Provider("openrouter", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY",
                           "deepseek/deepseek-chat-v3-0324"),
    "deepseek": Provider("deepseek", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", "deepseek-chat"),
    "groq": Provider("groq", "https://api.groq.com/openai/v1", "GROQ_API_KEY", "llama-3.3-70b-versatile"),
    "ollama": Provider("ollama", "http://localhost:11434/v1", "OLLAMA_API_KEY", "qwen3:4b", local=True),
}


class OpenAICompatibleLLM:
    """Adapter over `client.chat.completions.create` with function tools."""

    def __init__(self, model: str, provider: Provider, api_key: str | None = None, client: Any = None,
                 base_url: str | None = None, timeout: float = 120.0) -> None:
        self.model = model
        self.provider = provider
        if client is None:
            from openai import OpenAI

            key = api_key or os.getenv(provider.api_key_env) or ("ollama" if provider.local else None)
            if not key:
                raise RuntimeError(
                    f"{provider.api_key_env} is not set. Export it to use the '{provider.name}' backend, "
                    "or run with SUPPLYPILOT_LLM_BACKEND=heuristic for an offline demo."
                )
            client = OpenAI(api_key=key, base_url=base_url or provider.base_url, max_retries=3, timeout=timeout)
        self._client = client

    def complete(self, *, system, messages, tools, tool_choice=None, max_tokens=2048, metadata=None) -> LLMResponse:
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, *to_chat_messages(messages)],
        )
        if tools:
            kwargs["tools"] = [to_function_tool(t) for t in tools]
            kwargs["tool_choice"] = to_tool_choice(tool_choice)
        response = self._create_with_backoff(kwargs)
        return from_chat_completion(response)

    def _create_with_backoff(self, kwargs: dict, attempts: int = 6):
        """Free tiers meter requests per minute; the SDK's own retries give up within seconds.
        Wait out a 429 with a longer, capped backoff before failing the run."""
        from openai import RateLimitError

        delay = 10.0
        for attempt in range(attempts):
            try:
                return self._client.chat.completions.create(**kwargs)
            except RateLimitError:
                if attempt == attempts - 1:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 90.0)


# ---------------------------------------------------------------------- request translation


def to_function_tool(tool: dict) -> dict:
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "parameters": tool.get("input_schema") or {"type": "object", "properties": {}},
        },
    }


def to_tool_choice(tool_choice: dict | None) -> Any:
    if not tool_choice or tool_choice.get("type") == "auto":
        return "auto"
    if tool_choice.get("type") == "none":
        return "none"
    if tool_choice.get("type") == "any":
        return "required"
    return {"type": "function", "function": {"name": tool_choice["name"]}}


def to_chat_messages(messages: list[dict]) -> list[dict]:
    """Messages-API turns -> chat-completions turns.

    assistant: text blocks become `content`, tool_use blocks become `tool_calls`.
    user:      text blocks become a user message; each tool_result block becomes its own
               `tool` message (the protocol wants one message per result, in order)."""
    out: list[dict] = []
    for m in messages:
        role, content = m["role"], m["content"]
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if role == "assistant":
            text = "\n".join(b.get("text", "") for b in content if b.get("type") == "text").strip()
            calls = []
            for b in content:
                if b.get("type") != "tool_use":
                    continue
                call = {"id": b["id"], "type": "function",
                        "function": {"name": b["name"], "arguments": json.dumps(b.get("input") or {})}}
                if b.get("extra_content"):
                    # Gemini 3.x returns a thought signature with each tool call and expects it back
                    # on the next turn; other providers never set it.
                    call["extra_content"] = b["extra_content"]
                calls.append(call)
            msg: dict = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
            continue
        text_parts = [b.get("text", "") for b in content if b.get("type") == "text"]
        if text_parts:
            out.append({"role": "user", "content": "\n".join(text_parts)})
        for b in content:
            if b.get("type") == "tool_result":
                body = b.get("content")
                if not isinstance(body, str):
                    body = json.dumps(body, default=str)
                out.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": body})
    return out


# ---------------------------------------------------------------------- response translation


def from_chat_completion(response: Any) -> LLMResponse:
    choice = response.choices[0]
    message = choice.message
    content: list[dict] = []
    text = _strip_thinking(message.content or "")
    if text:
        content.append({"type": "text", "text": text})
    for call in message.tool_calls or []:
        block = {
            "type": "tool_use",
            "id": call.id or f"call_{uuid.uuid4().hex[:12]}",
            "name": call.function.name,
            "input": _parse_arguments(call.function.arguments),
        }
        extra = getattr(call, "extra_content", None) or (call.model_extra or {}).get("extra_content") \
            if hasattr(call, "model_extra") else getattr(call, "extra_content", None)
        if extra:
            block["extra_content"] = extra
        content.append(block)
    finish = choice.finish_reason or "stop"
    stop_reason = {"tool_calls": "tool_use", "stop": "end_turn", "length": "max_tokens",
                   "content_filter": "refusal"}.get(finish, finish)
    if any(b["type"] == "tool_use" for b in content):
        stop_reason = "tool_use"
    usage = getattr(response, "usage", None)
    return LLMResponse(
        content=content,
        stop_reason=stop_reason,
        input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        output_tokens=getattr(usage, "completion_tokens", 0) or 0,
    )


def _parse_arguments(raw: Any) -> dict:
    """Function arguments arrive as a JSON string. Malformed JSON is passed on as a non-dict so
    the schema guardrail blocks the call and tells the model, rather than crashing the loop."""
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return {"__malformed_json__": str(raw)[:200]}
    return parsed if isinstance(parsed, dict) else {"__malformed_json__": str(raw)[:200]}


def _strip_thinking(text: str) -> str:
    """Local reasoning models (Qwen3 and friends) may emit <think> blocks in the content."""
    return _THINK_TAGS.sub("", text).strip()
