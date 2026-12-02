"""Factory wiring for the planning workflow."""

from __future__ import annotations

from ..config import Settings, get_settings
from ..guardrails.tools import ToolGuardrails
from ..hitl.approvals import ApprovalService
from ..tools import ToolRegistry, build_registry
from .heuristic import HeuristicLLM
from .llm import AnthropicLLM, LLMClient, LLMResponse, ScriptedLLM
from .loop import AgentLoop, StageResult
from .openai_compat import PROVIDERS, OpenAICompatibleLLM
from .workflow import PlanningWorkflow


def build_llm(settings: Settings) -> LLMClient:
    if settings.llm_backend == "heuristic":
        return HeuristicLLM()
    if settings.llm_backend == "anthropic":
        if not settings.anthropic_api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set. Export it, or run with SUPPLYPILOT_LLM_BACKEND=heuristic "
                               "for an offline demo.")
        return AnthropicLLM(model=settings.model, api_key=settings.anthropic_api_key)
    provider = PROVIDERS.get(settings.llm_backend)
    if provider is not None:
        return OpenAICompatibleLLM(model=settings.model, provider=provider, api_key=settings.llm_api_key,
                                   base_url=settings.llm_base_url)
    raise ValueError(f"unknown SUPPLYPILOT_LLM_BACKEND: {settings.llm_backend!r} "
                     f"(expected anthropic, heuristic or one of {', '.join(PROVIDERS)})")


def build_workflow(settings: Settings | None = None, llm: LLMClient | None = None,
                   registry: ToolRegistry | None = None) -> PlanningWorkflow:
    settings = settings or get_settings()
    registry = registry or build_registry()
    llm = llm or build_llm(settings)
    guardrails = ToolGuardrails(max_tool_calls_per_stage=settings.max_tool_calls_per_stage,
                                max_po_value_usd=settings.max_po_value_usd, approval_policy=settings.approval_policy)
    loop = AgentLoop(llm=llm, registry=registry, guardrails=guardrails, approvals=ApprovalService(registry),
                     settings=settings)
    return PlanningWorkflow(loop=loop, settings=settings)


__all__ = ["AgentLoop", "AnthropicLLM", "HeuristicLLM", "LLMClient", "LLMResponse", "OpenAICompatibleLLM", "PROVIDERS",
           "PlanningWorkflow", "ScriptedLLM", "StageResult", "build_llm", "build_workflow"]
