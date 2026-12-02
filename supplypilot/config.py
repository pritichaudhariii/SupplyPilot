"""Runtime configuration from environment variables (and a .env file next to the project
or one directory up, so several projects can share keys)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from .enums import ApprovalPolicy

for candidate in (Path.cwd() / ".env", Path.cwd().parent / ".env"):
    if candidate.exists():
        load_dotenv(candidate, override=False)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    return default if raw is None else raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    state_dir: Path
    world_seed: int
    # anthropic | heuristic | openai | gemini | openrouter | deepseek | groq | ollama
    llm_backend: str
    model: str
    anthropic_api_key: str | None
    llm_base_url: str | None
    llm_api_key: str | None
    approval_policy: ApprovalPolicy
    horizon_weeks: int
    max_iterations_per_stage: int
    max_tool_calls_per_stage: int
    max_po_value_usd: float  # a single PO above this is blocked outright, approval or not
    max_tokens: int
    trace: bool


DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-5-5"


def default_model(backend: str) -> str:
    if backend == "anthropic":
        return DEFAULT_ANTHROPIC_MODEL
    if backend == "heuristic":
        return "heuristic"
    from .agent.openai_compat import PROVIDERS

    provider = PROVIDERS.get(backend)
    return provider.default_model if provider else ""


def get_settings(**overrides) -> Settings:
    values = dict(
        state_dir=Path(os.getenv("SUPPLYPILOT_STATE_DIR", ".supplypilot")),
        world_seed=int(os.getenv("SUPPLYPILOT_WORLD_SEED", "7")),
        llm_backend=os.getenv("SUPPLYPILOT_LLM_BACKEND", "anthropic"),
        model=os.getenv("SUPPLYPILOT_MODEL", ""),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        llm_base_url=os.getenv("SUPPLYPILOT_LLM_BASE_URL"),
        llm_api_key=os.getenv("SUPPLYPILOT_LLM_API_KEY"),
        approval_policy=ApprovalPolicy(os.getenv("SUPPLYPILOT_APPROVAL_POLICY", "human")),
        horizon_weeks=int(os.getenv("SUPPLYPILOT_HORIZON_WEEKS", "8")),
        max_iterations_per_stage=int(os.getenv("SUPPLYPILOT_MAX_ITERATIONS", "10")),
        max_tool_calls_per_stage=int(os.getenv("SUPPLYPILOT_MAX_TOOL_CALLS", "16")),
        max_po_value_usd=float(os.getenv("SUPPLYPILOT_MAX_PO_VALUE_USD", "50000")),
        max_tokens=int(os.getenv("SUPPLYPILOT_MAX_TOKENS", "2048")),
        trace=_env_bool("SUPPLYPILOT_TRACE", True),
    )
    values.update(overrides)
    if not values["model"]:
        values["model"] = default_model(values["llm_backend"])
    values["state_dir"] = Path(values["state_dir"])
    return Settings(**values)
