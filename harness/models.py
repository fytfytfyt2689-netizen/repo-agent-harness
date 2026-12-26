from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class HarnessMode(str, Enum):
    """Ablation modes supported by RepoHarness.

    - B0: Honest Naive ReAct (dynamic step/tree in system prompt, full output dump,
          unstructured errors, no doom-loop guard, no Verifier, no HITL/fencing).
    - B1: B0 + Pydantic tool self-healing + Doom-Loop & budget guards.
    - B2: Full Lean Harness (strict static prefix for Prefix Cache, AGENTS.md/SKILL.md
          progressive disclosure, line-sliced reading, disk offloading, isolated
          Verifier subagent, path whitelist, untrusted-data fencing, HITL approval gate).
    """

    B0 = "B0"
    B1 = "B1"
    B2 = "B2"


class RunStatus(str, Enum):
    INIT = "INIT"
    RUNNING = "RUNNING"
    WAIT_HITL = "WAIT_HITL"
    VERIFYING = "VERIFYING"
    DONE = "DONE"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class LLMUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0
    estimated_cost_rmb: float = 0.0


class ToolCallRequest(BaseModel):
    id: str
    name: str
    arguments_raw: str = "{}"
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMResponse(BaseModel):
    content: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    finish_reason: str = "stop"
    usage: LLMUsage = Field(default_factory=LLMUsage)
    ttft_ms: float = 0.0
    latency_ms: float = 0.0
    tpot_ms: float = 0.0
    tokens_per_sec: float = 0.0
    model: str = ""
    provider: str = ""
    route_tier: str = ""
    route_reason: str = ""


class PendingApproval(BaseModel):
    call_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    diff_preview: str = ""
    reason: str = ""
    risk: str = "high"


class CheckItem(BaseModel):
    name: str
    passed: bool
    evidence: str = ""


class VerificationReport(BaseModel):
    passed: bool
    summary: str
    checks: list[CheckItem] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    blockers: list[str] = Field(default_factory=list)


class TraceSpan(BaseModel):
    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    role: Literal["executor", "verifier", "tool", "system"]
    step: int = 0
    event_type: str
    name: str = ""
    ttft_ms: float = 0.0
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    prompt_cache_hit_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_rmb: float = 0.0
    tool_ok: bool | None = None
    error_type: str | None = None
    offloaded_bytes: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=utc_now_iso)


class StreamEvent(BaseModel):
    seq: int = 0
    run_id: str
    event: str
    step: int = 0
    data: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=utc_now_iso)


class RunTelemetrySummary(BaseModel):
    total_steps: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    tool_errors: int = 0
    tool_self_healed: int = 0
    doom_loops_blocked: int = 0
    security_blocks: int = 0
    hitl_pauses: int = 0
    offloaded_count: int = 0
    offloaded_bytes: int = 0
    prompt_tokens: int = 0
    prompt_cache_hit_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_rate: float = 0.0
    estimated_cost_rmb: float = 0.0
    total_latency_ms: float = 0.0
    avg_ttft_ms: float = 0.0
    avg_tpot_ms: float = 0.0
    avg_tokens_per_sec: float = 0.0
    local_llm_calls: int = 0
    cloud_llm_calls: int = 0
    fallback_llm_calls: int = 0
    local_route_ratio: float = 0.0


class RunConfig(BaseModel):
    mode: HarnessMode = HarnessMode.B2
    model: str = "deepseek-chat"
    temperature: float = 0.2
    max_steps: int = 12
    max_total_tokens: int = 80_000
    max_consecutive_errors: int = 3
    offload_char_threshold: int = 8000
    offload_line_threshold: int = 160
    enable_verifier: bool = True
    enable_hitl: bool = True
    auto_approve_hitl: bool = False
    max_verifier_retries: int = 1
    skills_dir: str | None = None
    runs_dir: str = "runs"
    mcp_server_cmd: list[str] | None = None
    tool_timeout_sec: float = 35.0
    max_read_lines: int = 150


class RunState(BaseModel):
    run_id: str
    task: str
    workspace: str
    config: RunConfig = Field(default_factory=RunConfig)
    status: RunStatus = RunStatus.INIT
    step: int = 0
    messages: list[dict[str, Any]] = Field(default_factory=list)
    loaded_skills: list[str] = Field(default_factory=list)
    artifacts: list[dict[str, Any]] = Field(default_factory=list)
    pending_approval: PendingApproval | None = None
    verification: VerificationReport | None = None
    final_answer: str = ""
    final_json: dict[str, Any] | None = None
    error: str | None = None
    tool_history: list[dict[str, Any]] = Field(default_factory=list)
    telemetry: RunTelemetrySummary = Field(default_factory=RunTelemetrySummary)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
