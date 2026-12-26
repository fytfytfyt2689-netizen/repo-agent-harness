"""Hybrid Model Router for RepoHarness (self-hosted vLLM + strong cloud API escalation).

Routes low-complexity read-only retrieval and first-turn large-log triage to a
self-hosted open-source vLLM endpoint while escalating high-stakes verification,
tool-error self-healing failures, code-edit synthesis after failing tests, and
deep multi-step debugging to a stronger cloud model — with automatic runtime
fallback on local endpoint failures or malformed tool-call payloads.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from harness.llm import BaseLLMClient, DeltaCallback
from harness.models import LLMResponse

_TOOL_ERROR_MARKERS = (
    '"ok": false',
    '"ok":false',
    '"error_type":',
    "ValidationError",
    "JSONDecodeError",
    "DoomLoopBlocked",
    "AmbiguousMatch",
    "EditPreviewError",
)

_PYTEST_FAIL_MARKERS = (
    '"exit_code": 1',
    '"exit_code":1',
    "FAILED tests/",
    " failed",
)


class RouterConfig(BaseModel):
    """Declarative routing & fallback thresholds for HybridModelRouter."""

    local_model: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    cloud_model: str = "deepseek-chat"
    route_verifier_to_cloud: bool = True
    escalate_on_tool_errors: int = 1
    max_local_steps: int = 4
    large_context_chars: int = 4000
    escalate_on_edit_or_test_fail: bool = True
    fallback_to_cloud_on_error: bool = True
    fallback_on_malformed_tool_call: bool = True


class RoutingDecision(BaseModel):
    """Single-step routing decision with full observability fields."""

    tier: Literal["local", "cloud"]
    target_model: str
    reason: str
    assistant_turns: int = 0
    recent_tool_errors: int = 0
    total_tool_errors: int = 0
    context_chars: int = 0


class TierMetrics(BaseModel):
    calls: int = 0
    prompt_tokens: int = 0
    cache_hit_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_rmb: float = 0.0
    total_ttft_ms: float = 0.0
    total_tpot_ms: float = 0.0
    total_tps: float = 0.0
    total_latency_ms: float = 0.0

    def record(self, resp: LLMResponse) -> None:
        self.calls += 1
        self.prompt_tokens += resp.usage.prompt_tokens
        self.cache_hit_tokens += resp.usage.prompt_cache_hit_tokens
        self.completion_tokens += resp.usage.completion_tokens
        self.estimated_cost_rmb = round(self.estimated_cost_rmb + resp.usage.estimated_cost_rmb, 6)
        self.total_ttft_ms += resp.ttft_ms
        self.total_tpot_ms += resp.tpot_ms
        self.total_tps += resp.tokens_per_sec
        self.total_latency_ms += resp.latency_ms

    def to_summary(self) -> dict[str, Any]:
        c = self.calls
        cache_rate = (self.cache_hit_tokens / self.prompt_tokens) if self.prompt_tokens > 0 else 0.0
        return {
            "calls": c,
            "prompt_tokens": self.prompt_tokens,
            "cache_hit_tokens": self.cache_hit_tokens,
            "cache_hit_rate": round(cache_rate, 4),
            "completion_tokens": self.completion_tokens,
            "estimated_cost_rmb": round(self.estimated_cost_rmb, 6),
            "avg_ttft_ms": round(self.total_ttft_ms / c, 2) if c else 0.0,
            "avg_tpot_ms": round(self.total_tpot_ms / c, 2) if c else 0.0,
            "avg_tokens_per_sec": round(self.total_tps / c, 2) if c else 0.0,
            "avg_latency_ms": round(self.total_latency_ms / c, 2) if c else 0.0,
        }


class RouterTelemetry(BaseModel):
    total_calls: int = 0
    local_calls: int = 0
    cloud_calls: int = 0
    fallback_calls: int = 0
    decisions_by_reason: dict[str, int] = Field(default_factory=dict)
    local: TierMetrics = Field(default_factory=TierMetrics)
    cloud: TierMetrics = Field(default_factory=TierMetrics)

    def to_summary(self) -> dict[str, Any]:
        tot = self.total_calls
        return {
            "total_calls": tot,
            "local_calls": self.local_calls,
            "cloud_calls": self.cloud_calls,
            "fallback_calls": self.fallback_calls,
            "local_ratio": round(self.local_calls / tot, 4) if tot else 0.0,
            "cloud_ratio": round(self.cloud_calls / tot, 4) if tot else 0.0,
            "fallback_ratio": round(self.fallback_calls / tot, 4) if tot else 0.0,
            "decisions_by_reason": dict(self.decisions_by_reason),
            "local": self.local.to_summary(),
            "cloud": self.cloud.to_summary(),
        }


def _is_tool_error_content(text: str) -> bool:
    if not text:
        return False
    # Exclude security policy blocks that are intentional refusals, not tool formatting errors
    if '"error_type": "SecurityError"' in text or '"error_type": "PathEscapeError"' in text:
        return False
    if '"error_type": "SensitiveFileError"' in text or '"error_type": "HITLRejected"' in text:
        return False
    return any(marker in text for marker in _TOOL_ERROR_MARKERS)


def _has_edit_or_failing_pytest(messages: list[dict[str, Any]]) -> bool:
    """Detect whether the trajectory has entered failing-test bugfix / file-edit synthesis."""
    saw_edit_tool = False
    saw_pytest_fail = False
    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                if fn.get("name") == "edit_file_block":
                    saw_edit_tool = True
        elif role == "tool":
            content = str(msg.get("content") or "")
            if '"exit_code":' in content and any(m in content for m in _PYTEST_FAIL_MARKERS):
                # Distinguish real test failures from read-only inspection tasks where edits aren't requested
                saw_pytest_fail = True
    if saw_edit_tool:
        return True
    if saw_pytest_fail:
        user_prompts = " ".join(
            str(m.get("content") or "").lower() for m in messages if m.get("role") == "user"
        )
        readonly_guard = "do not edit" in user_prompts or "do not modify" in user_prompts
        edit_intent = any(k in user_prompts for k in ("fix", "patch", "repair", "edit_file_block"))
        return edit_intent and not readonly_guard
    return False


def _has_malformed_tool_call(resp: LLMResponse) -> bool:
    return any("__raw_parse_error__" in tc.arguments for tc in resp.tool_calls)


class HybridModelRouter(BaseLLMClient):
    """Cost- and reliability-aware hybrid router across self-hosted vLLM and cloud API."""

    def __init__(
        self,
        *,
        local_client: BaseLLMClient,
        cloud_client: BaseLLMClient,
        config: RouterConfig | None = None,
        close_children: bool = True,
    ) -> None:
        self.local_client = local_client
        self.cloud_client = cloud_client
        self.config = config or RouterConfig()
        self._close_children = close_children
        self.stats = RouterTelemetry()
        self.decision_log: list[RoutingDecision] = []

    async def aclose(self) -> None:
        if self._close_children:
            await self.local_client.aclose()
            await self.cloud_client.aclose()

    def decide_route(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        role_hint: str = "executor",
    ) -> RoutingDecision:
        cfg = self.config
        assistant_turns = sum(1 for m in messages if m.get("role") == "assistant")
        tool_msgs = [str(m.get("content") or "") for m in messages if m.get("role") == "tool"]
        total_tool_errors = sum(1 for c in tool_msgs if _is_tool_error_content(c))

        # Count trailing tool messages since the last assistant turn that errored
        recent_tool_errors = 0
        for msg in reversed(messages):
            if msg.get("role") != "tool":
                break
            if _is_tool_error_content(str(msg.get("content") or "")):
                recent_tool_errors += 1

        context_chars = sum(len(str(m.get("content") or "")) for m in messages)

        def _make(tier: Literal["local", "cloud"], reason: str) -> RoutingDecision:
            return RoutingDecision(
                tier=tier,
                target_model=cfg.local_model if tier == "local" else cfg.cloud_model,
                reason=reason,
                assistant_turns=assistant_turns,
                recent_tool_errors=recent_tool_errors,
                total_tool_errors=total_tool_errors,
                context_chars=context_chars,
            )

        # 1. Zero-Trust Verifier always escalates to strong cloud model when configured
        if role_hint == "verifier" and cfg.route_verifier_to_cloud:
            return _make("cloud", "verifier_role")

        # 2. Recent tool execution/validation errors or repeated failures -> escalate
        if recent_tool_errors >= cfg.escalate_on_tool_errors or total_tool_errors >= max(
            2, cfg.escalate_on_tool_errors + 1
        ):
            return _make("cloud", "tool_error_escalation")

        # 3. Verifier feedback retry message in history -> escalate
        if any(
            m.get("role") == "user" and "[Verifier Report — FAILED]" in str(m.get("content") or "")
            for m in messages
        ):
            return _make("cloud", "verifier_retry_escalation")

        # 4. Deep multi-step reasoning past local turn budget -> escalate
        if assistant_turns >= cfg.max_local_steps:
            return _make("cloud", "deep_multistep_escalation")

        # 5. Entering multi-file bugfix / code-edit synthesis after failing pytest -> escalate
        if cfg.escalate_on_edit_or_test_fail and _has_edit_or_failing_pytest(messages):
            return _make("cloud", "code_edit_escalation")

        # 6. Large initial/log-triage context with zero errors -> keep local to save cloud input tokens
        if context_chars >= cfg.large_context_chars:
            return _make("local", "large_context_local_offload")

        # 7. Default: initial retrieval / read-only triage stays on self-hosted vLLM
        return _make("local", "local_retrieval_triage")

    def get_stats(self) -> dict[str, Any]:
        return self.stats.to_summary()

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        model: str = "deepseek-chat",
        temperature: float = 0.2,
        cancel_event: asyncio.Event | None = None,
        on_delta: DeltaCallback | None = None,
        role_hint: str = "executor",
    ) -> LLMResponse:
        decision = self.decide_route(messages, tools, role_hint=role_hint)
        self.decision_log.append(decision)

        if decision.tier == "cloud":
            resp = await self.cloud_client.stream_chat(
                messages=messages,
                tools=tools,
                model=decision.target_model,
                temperature=temperature,
                cancel_event=cancel_event,
                on_delta=on_delta,
                role_hint=role_hint,
            )
            resp.route_tier = "cloud"
            resp.route_reason = decision.reason
            self._record("cloud", decision.reason, resp)
            return resp

        # Local tier execution with optional resilient cloud fallback
        try:
            resp = await self.local_client.stream_chat(
                messages=messages,
                tools=tools,
                model=decision.target_model,
                temperature=temperature,
                cancel_event=cancel_event,
                on_delta=on_delta,
                role_hint=role_hint,
            )
        except asyncio.CancelledError:
            raise
        except (httpx.HTTPError, TimeoutError, ConnectionError, RuntimeError) as exc:
            if not self.config.fallback_to_cloud_on_error:
                raise
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError("Cancelled before cloud fallback.") from exc
            fb_reason = f"local_backend_error_fallback:{type(exc).__name__}"
            fb_resp = await self.cloud_client.stream_chat(
                messages=messages,
                tools=tools,
                model=self.config.cloud_model,
                temperature=temperature,
                cancel_event=cancel_event,
                on_delta=on_delta,
                role_hint=role_hint,
            )
            fb_resp.route_tier = "fallback"
            fb_resp.route_reason = fb_reason
            self._record("fallback", fb_reason, fb_resp)
            return fb_resp

        if self.config.fallback_on_malformed_tool_call and _has_malformed_tool_call(resp):
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError("Cancelled before malformed-tool fallback.")
            fb_reason = "local_malformed_tool_fallback"
            fb_resp = await self.cloud_client.stream_chat(
                messages=messages,
                tools=tools,
                model=self.config.cloud_model,
                temperature=temperature,
                cancel_event=cancel_event,
                on_delta=on_delta,
                role_hint=role_hint,
            )
            fb_resp.route_tier = "fallback"
            fb_resp.route_reason = fb_reason
            self._record("fallback", fb_reason, fb_resp)
            return fb_resp

        resp.route_tier = "local"
        resp.route_reason = decision.reason
        self._record("local", decision.reason, resp)
        return resp

    def _record(self, tier: Literal["local", "cloud", "fallback"], reason: str, resp: LLMResponse) -> None:
        self.stats.total_calls += 1
        self.stats.decisions_by_reason[reason] = self.stats.decisions_by_reason.get(reason, 0) + 1
        if tier == "local":
            self.stats.local_calls += 1
            self.stats.local.record(resp)
        else:
            self.stats.cloud_calls += 1
            if tier == "fallback":
                self.stats.fallback_calls += 1
            self.stats.cloud.record(resp)


def format_router_summary_markdown(stats: dict[str, Any]) -> str:
    """Render compact Markdown summary of HybridModelRouter distribution & latency."""
    loc = stats.get("local", {})
    cld = stats.get("cloud", {})
    lines = [
        "| Tier | Calls | Share | Avg TTFT (ms) | Avg TPOT (ms) | Avg Decode TPS | Prompt Tokens | Cache Hit | Cost (¥) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| Local (`vLLM`) | {loc.get('calls', 0)} | {stats.get('local_ratio', 0.0) * 100:.1f}% | "
        f"{loc.get('avg_ttft_ms', 0.0):.1f} | {loc.get('avg_tpot_ms', 0.0):.2f} | {loc.get('avg_tokens_per_sec', 0.0):.1f} | "
        f"{loc.get('prompt_tokens', 0):,} | {loc.get('cache_hit_rate', 0.0) * 100:.1f}% | ¥{loc.get('estimated_cost_rmb', 0.0):.4f} |",
        f"| Cloud (incl. {stats.get('fallback_calls', 0)} fallback) | {cld.get('calls', 0)} | {stats.get('cloud_ratio', 0.0) * 100:.1f}% | "
        f"{cld.get('avg_ttft_ms', 0.0):.1f} | {cld.get('avg_tpot_ms', 0.0):.2f} | {cld.get('avg_tokens_per_sec', 0.0):.1f} | "
        f"{cld.get('prompt_tokens', 0):,} | {cld.get('cache_hit_rate', 0.0) * 100:.1f}% | ¥{cld.get('estimated_cost_rmb', 0.0):.4f} |",
    ]
    return "\n".join(lines)
