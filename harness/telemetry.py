from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any, Literal

from harness.models import RunState, RunTelemetrySummary, TraceSpan, utc_now_iso


class TraceLogger:
    """Structured JSONL span logger + live RunTelemetrySummary aggregator."""

    def __init__(
        self,
        run_dir: Path,
        trace_id: str,
        summary: RunTelemetrySummary | None = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = self.run_dir / "trace.jsonl"
        self.trace_id = trace_id
        self.summary = summary if summary is not None else RunTelemetrySummary()
        self._ttft_samples: list[float] = []
        self._tpot_samples: list[float] = []
        self._tps_samples: list[float] = []

    @staticmethod
    def new_span_id() -> str:
        return uuid.uuid4().hex[:12]

    def log_span(
        self,
        *,
        role: Literal["executor", "verifier", "tool", "system"],
        step: int,
        event_type: str,
        name: str = "",
        parent_span_id: str | None = None,
        span_id: str | None = None,
        ttft_ms: float = 0.0,
        latency_ms: float = 0.0,
        prompt_tokens: int = 0,
        prompt_cache_hit_tokens: int = 0,
        completion_tokens: int = 0,
        estimated_cost_rmb: float = 0.0,
        tool_ok: bool | None = None,
        error_type: str | None = None,
        offloaded_bytes: int = 0,
        metadata: dict[str, Any] | None = None,
    ) -> TraceSpan:
        span = TraceSpan(
            trace_id=self.trace_id,
            span_id=span_id or self.new_span_id(),
            parent_span_id=parent_span_id,
            role=role,
            step=step,
            event_type=event_type,
            name=name,
            ttft_ms=round(ttft_ms, 2),
            latency_ms=round(latency_ms, 2),
            prompt_tokens=prompt_tokens,
            prompt_cache_hit_tokens=prompt_cache_hit_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_rmb=round(estimated_cost_rmb, 6),
            tool_ok=tool_ok,
            error_type=error_type,
            offloaded_bytes=offloaded_bytes,
            metadata=metadata or {},
            timestamp=utc_now_iso(),
        )
        with self.trace_path.open("a", encoding="utf-8") as fp:
            fp.write(span.model_dump_json() + "\n")
            fp.flush()

        self._accumulate(span)
        return span

    def _accumulate(self, span: TraceSpan) -> None:
        s = self.summary
        s.total_latency_ms = round(s.total_latency_ms + span.latency_ms, 2)

        if span.event_type == "llm_call":
            s.llm_calls += 1
            s.prompt_tokens += span.prompt_tokens
            s.prompt_cache_hit_tokens += span.prompt_cache_hit_tokens
            s.completion_tokens += span.completion_tokens
            s.estimated_cost_rmb = round(s.estimated_cost_rmb + span.estimated_cost_rmb, 6)
            if s.prompt_tokens > 0:
                s.cache_hit_rate = round(s.prompt_cache_hit_tokens / s.prompt_tokens, 4)
            if span.ttft_ms > 0:
                self._ttft_samples.append(span.ttft_ms)
                s.avg_ttft_ms = round(sum(self._ttft_samples) / len(self._ttft_samples), 2)
            tpot_val = float(span.metadata.get("tpot_ms") or 0.0)
            if tpot_val > 0:
                self._tpot_samples.append(tpot_val)
                s.avg_tpot_ms = round(sum(self._tpot_samples) / len(self._tpot_samples), 2)
            tps_val = float(span.metadata.get("tokens_per_sec") or 0.0)
            if tps_val > 0:
                self._tps_samples.append(tps_val)
                s.avg_tokens_per_sec = round(sum(self._tps_samples) / len(self._tps_samples), 2)
            tier = str(span.metadata.get("route_tier") or "")
            if tier == "local":
                s.local_llm_calls += 1
            elif tier == "cloud":
                s.cloud_llm_calls += 1
            elif tier == "fallback":
                s.cloud_llm_calls += 1
                s.fallback_llm_calls += 1
            routed_total = s.local_llm_calls + s.cloud_llm_calls
            if routed_total > 0:
                s.local_route_ratio = round(s.local_llm_calls / routed_total, 4)

        elif span.event_type == "tool_call":
            s.tool_calls += 1
            if span.tool_ok is False:
                s.tool_errors += 1
            if span.offloaded_bytes > 0:
                s.offloaded_count += 1
                s.offloaded_bytes += span.offloaded_bytes


def save_checkpoint_atomic(state: RunState, path: Path) -> None:
    """Atomically persist RunState JSON using tmp + os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state.updated_at = utc_now_iso()
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(
        json.dumps(state.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def load_checkpoint(path: Path) -> RunState:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return RunState.model_validate(raw)


def load_trace(path: Path) -> list[TraceSpan]:
    p = Path(path)
    if not p.exists():
        return []
    spans: list[TraceSpan] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            spans.append(TraceSpan.model_validate_json(line))
    return spans
