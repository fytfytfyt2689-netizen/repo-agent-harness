from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Callable

from harness.context import (
    SkillRegistry,
    build_system_prompt,
    canonicalize_tools,
    offload_large_output,
)
from harness.guards import (
    BudgetGuard,
    DoomLoopDetector,
    format_tool_error_observation,
    validate_tool_args,
)
from harness.llm import BaseLLMClient, build_default_llm_client
from harness.mcp_client import MCPStdioBackend, ToolBackend
from harness.models import (
    HarnessMode,
    PendingApproval,
    RunConfig,
    RunState,
    RunStatus,
    StreamEvent,
    utc_now_iso,
)
from harness.safety import (
    check_tool_safety,
    detect_injection_signals,
    fence_untrusted_data,
    is_high_risk_tool,
)
from harness.telemetry import TraceLogger, load_checkpoint, save_checkpoint_atomic
from harness.verifier import run_verifier_subagent

UNTRUSTED_OUTPUT_TOOLS = frozenset(
    {"list_tree", "grep_search", "read_file_slice", "run_pytest", "read_artifact_slice"}
)

LOAD_SKILL_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "load_skill",
        "description": "Load full instructions for a skill listed in the Available Skills metadata index.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Exact skill name from index."}
            },
            "required": ["name"],
        },
    },
}

READ_ARTIFACT_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_artifact_slice",
        "description": "Read a line slice from an offloaded tool output artifact by artifact_id.",
        "parameters": {
            "type": "object",
            "properties": {
                "artifact_id": {"type": "string"},
                "start_line": {"type": "integer", "default": 1},
                "end_line": {"type": "integer", "default": 100},
            },
            "required": ["artifact_id"],
        },
    },
}


def extract_json_block(text: str) -> dict[str, Any] | None:
    """Extract the last structured JSON object from an assistant answer if present."""
    if not text:
        return None
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    for cand in reversed(fenced):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    trimmed = text.strip()
    if trimmed.startswith("{") and trimmed.endswith("}"):
        try:
            obj = json.loads(trimmed)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def _default_skills_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "skills"


class HarnessRuntime:
    """Framework-free async ReAct Harness with Checkpoint, HITL, Prefix Cache governance, and Verifier."""

    def __init__(
        self,
        *,
        llm_client: BaseLLMClient | None = None,
        tool_backend_factory: Callable[[Path, RunConfig], ToolBackend] | None = None,
        tool_backend: ToolBackend | None = None,
        config: RunConfig | None = None,
    ) -> None:
        self._owns_llm = llm_client is None
        self.llm_client: BaseLLMClient = llm_client or build_default_llm_client()
        self._injected_backend = tool_backend
        self._backend_factory = tool_backend_factory
        self.default_config = config or RunConfig()

    async def aclose(self) -> None:
        if self._owns_llm:
            await self.llm_client.aclose()

    def _make_backend(self, workspace: Path, config: RunConfig) -> ToolBackend:
        if self._injected_backend is not None:
            return self._injected_backend
        if self._backend_factory is not None:
            return self._backend_factory(workspace, config)
        return MCPStdioBackend(workspace=workspace, server_cmd=config.mcp_server_cmd)

    def _run_dir(self, run_id: str, config: RunConfig) -> Path:
        return Path(config.runs_dir) / run_id

    def _checkpoint_path(self, run_id: str, config: RunConfig) -> Path:
        return self._run_dir(run_id, config) / "checkpoint.json"

    def _read_artifact_slice(
        self, run_dir: Path, artifact_id: str, start_line: int, end_line: int, max_lines: int
    ) -> dict[str, Any]:
        if "/" in artifact_id or "\\" in artifact_id or ".." in artifact_id:
            return {
                "ok": False,
                "error_type": "SecurityError",
                "message": f"Invalid artifact_id '{artifact_id}'.",
            }
        art_path = (run_dir / "artifacts" / f"{artifact_id}.log").resolve()
        art_root = (run_dir / "artifacts").resolve()
        if not art_path.is_relative_to(art_root) or not art_path.exists():
            return {
                "ok": False,
                "error_type": "NotFound",
                "message": f"Artifact '{artifact_id}' not found.",
            }
        lines = art_path.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        capped_end = min(end_line, start_line + max_lines - 1, total)
        sliced = lines[start_line - 1 : capped_end] if start_line <= total else []
        max_chars = 6000
        out_parts: list[str] = []
        used_chars = 0
        char_truncated = False
        actual_end = start_line - 1
        for i, ln in enumerate(sliced, start=start_line):
            piece = f"{i}: {ln}"
            if used_chars + len(piece) > max_chars and out_parts:
                char_truncated = True
                break
            if len(piece) > max_chars:
                piece = piece[:max_chars] + "...[line truncated]"
                char_truncated = True
            out_parts.append(piece)
            used_chars += len(piece) + 1
            actual_end = i
        numbered = "\n".join(out_parts)
        return {
            "ok": True,
            "artifact_id": artifact_id,
            "total_lines": total,
            "start_line": start_line,
            "end_line": max(start_line, actual_end) if out_parts else capped_end,
            "truncated": char_truncated or capped_end < total,
            "content": numbered,
        }

    async def run(
        self,
        task: str,
        workspace: str | Path,
        *,
        config: RunConfig | None = None,
        run_id: str | None = None,
        cancel_event: asyncio.Event | None = None,
        on_event: Callable[[StreamEvent], Any] | None = None,
    ) -> RunState:
        cfg = (config or self.default_config).model_copy(deep=True)
        rid = run_id or f"run_{uuid.uuid4().hex[:10]}"
        ws = Path(workspace).resolve()
        run_dir = self._run_dir(rid, cfg)
        run_dir.mkdir(parents=True, exist_ok=True)

        skills_dir = Path(cfg.skills_dir) if cfg.skills_dir else _default_skills_dir()
        skills_reg = SkillRegistry(skills_dir)

        state = RunState(
            run_id=rid,
            task=task,
            workspace=str(ws),
            config=cfg,
            status=RunStatus.RUNNING,
            messages=[
                {
                    "role": "system",
                    "content": build_system_prompt(
                        ws, skills_reg, cfg.mode, step=0, max_steps=cfg.max_steps
                    ),
                },
                {"role": "user", "content": task},
            ],
        )
        telemetry = TraceLogger(run_dir=run_dir, trace_id=rid, summary=state.telemetry)
        save_checkpoint_atomic(state, self._checkpoint_path(rid, cfg))

        return await self._execute_loop(
            state=state,
            workspace=ws,
            run_dir=run_dir,
            skills_reg=skills_reg,
            telemetry=telemetry,
            cancel_event=cancel_event,
            on_event=on_event,
            is_resume=False,
        )

    async def resume(
        self,
        run_id: str,
        *,
        approved: bool,
        reason: str = "",
        config: RunConfig | None = None,
        cancel_event: asyncio.Event | None = None,
        on_event: Callable[[StreamEvent], Any] | None = None,
    ) -> RunState:
        base_cfg = config or self.default_config
        ckpt_path = self._checkpoint_path(run_id, base_cfg)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found for run '{run_id}' at {ckpt_path}")

        state = load_checkpoint(ckpt_path)
        if state.status != RunStatus.WAIT_HITL or state.pending_approval is None:
            raise ValueError(
                f"Run '{run_id}' is in status '{state.status}', not waiting for HITL approval."
            )

        cfg = state.config
        ws = Path(state.workspace).resolve()
        run_dir = self._run_dir(run_id, cfg)
        skills_dir = Path(cfg.skills_dir) if cfg.skills_dir else _default_skills_dir()
        skills_reg = SkillRegistry(skills_dir)
        telemetry = TraceLogger(run_dir=run_dir, trace_id=run_id, summary=state.telemetry)

        return await self._execute_loop(
            state=state,
            workspace=ws,
            run_dir=run_dir,
            skills_reg=skills_reg,
            telemetry=telemetry,
            cancel_event=cancel_event,
            on_event=on_event,
            is_resume=True,
            hitl_decision=(approved, reason),
        )

    async def _execute_loop(
        self,
        *,
        state: RunState,
        workspace: Path,
        run_dir: Path,
        skills_reg: SkillRegistry,
        telemetry: TraceLogger,
        cancel_event: asyncio.Event | None,
        on_event: Callable[[StreamEvent], Any] | None,
        is_resume: bool,
        hitl_decision: tuple[bool, str] | None = None,
    ) -> RunState:
        cfg = state.config
        ckpt_path = self._checkpoint_path(state.run_id, cfg)
        seq_counter = 0

        async def emit(event_name: str, step: int, data: dict[str, Any]) -> None:
            nonlocal seq_counter
            seq_counter += 1
            ev = StreamEvent(
                seq=seq_counter,
                run_id=state.run_id,
                event=event_name,
                step=step,
                data=data,
                timestamp=utc_now_iso(),
            )
            if on_event is not None:
                res = on_event(ev)
                if asyncio.iscoroutine(res):
                    await res

        doom_guard = DoomLoopDetector(window_size=8, max_warnings=2)
        budget_guard = BudgetGuard(
            max_steps=cfg.max_steps,
            max_total_tokens=cfg.max_total_tokens,
            max_consecutive_errors=cfg.max_consecutive_errors,
        )
        # Restore prior tool fingerprints into doom guard on resume
        for item in state.tool_history[-8:]:
            doom_guard.check_and_record(item["tool"], item.get("arguments", {}))
        doom_guard.warnings = 0

        backend = self._make_backend(workspace, cfg)
        verifier_retries_used = 0
        prev_failed_tools: set[str] = set()

        try:
            async with backend:
                mcp_tools = await backend.list_tools()
                all_tools = list(mcp_tools)
                if cfg.mode == HarnessMode.B2:
                    if skills_reg.list_skills():
                        all_tools.append(LOAD_SKILL_TOOL_SCHEMA)
                    all_tools.append(READ_ARTIFACT_TOOL_SCHEMA)
                canonical_tools = canonicalize_tools(all_tools)

                if not is_resume:
                    await emit(
                        "run_start",
                        0,
                        {
                            "task": state.task,
                            "mode": cfg.mode.value,
                            "model": cfg.model,
                            "tools": [t["function"]["name"] for t in canonical_tools],
                        },
                    )
                else:
                    # Resolve pending HITL approval inside this active MCP session
                    assert state.pending_approval is not None and hitl_decision is not None
                    approved, reason = hitl_decision
                    pending = state.pending_approval
                    state.pending_approval = None
                    state.status = RunStatus.RUNNING
                    await emit(
                        "hitl_resolved",
                        state.step,
                        {
                            "call_id": pending.call_id,
                            "tool_name": pending.tool_name,
                            "approved": approved,
                            "reason": reason,
                        },
                    )
                    if approved:
                        exec_args = dict(pending.arguments)
                        exec_args["dry_run"] = False
                        t0 = time.perf_counter()
                        res = await backend.call_tool(
                            pending.tool_name, exec_args, timeout_sec=cfg.tool_timeout_sec
                        )
                        elapsed = (time.perf_counter() - t0) * 1000.0
                        ok_flag = bool(res.get("ok", True))
                        telemetry.log_span(
                            role="tool",
                            step=state.step,
                            event_type="tool_call",
                            name=pending.tool_name,
                            latency_ms=elapsed,
                            tool_ok=ok_flag,
                            error_type=res.get("error_type"),
                            metadata={"hitl_approved": True},
                        )
                        state.tool_history.append(
                            {
                                "step": state.step,
                                "tool": pending.tool_name,
                                "arguments": exec_args,
                                "ok": ok_flag,
                                "hitl_approved": True,
                            }
                        )
                        obs_str = json.dumps(res, ensure_ascii=False)
                        state.messages.append(
                            {"role": "tool", "tool_call_id": pending.call_id, "content": obs_str}
                        )
                        await emit(
                            "tool_result",
                            state.step,
                            {
                                "call_id": pending.call_id,
                                "tool": pending.tool_name,
                                "ok": ok_flag,
                                "preview": obs_str[:400],
                            },
                        )
                    else:
                        reject_obs = format_tool_error_observation(
                            "HITLRejected",
                            f"Human reviewer rejected '{pending.tool_name}'. Reason: {reason or 'Not approved.'}",
                            mode=cfg.mode,
                            hint="Do not retry the rejected write. Summarize findings without modifying that file.",
                        )
                        telemetry.log_span(
                            role="tool",
                            step=state.step,
                            event_type="tool_call",
                            name=pending.tool_name,
                            tool_ok=False,
                            error_type="HITLRejected",
                            metadata={"hitl_approved": False},
                        )
                        state.tool_history.append(
                            {
                                "step": state.step,
                                "tool": pending.tool_name,
                                "arguments": pending.arguments,
                                "ok": False,
                                "hitl_approved": False,
                            }
                        )
                        state.messages.append(
                            {"role": "tool", "tool_call_id": pending.call_id, "content": reject_obs}
                        )
                    save_checkpoint_atomic(state, ckpt_path)

                # Main ReAct loop
                while True:
                    if cancel_event and cancel_event.is_set():
                        raise asyncio.CancelledError("Run cancelled before next step.")

                    total_toks = (
                        telemetry.summary.prompt_tokens + telemetry.summary.completion_tokens
                    )
                    within_budget, budget_reason = budget_guard.check(
                        step=state.step, total_tokens=total_toks
                    )
                    if not within_budget:
                        state.status = RunStatus.FAILED
                        state.error = budget_reason
                        telemetry.log_span(
                            role="system",
                            step=state.step,
                            event_type="guard_abort",
                            name="budget_guard",
                            error_type="BudgetExceeded",
                            metadata={"reason": budget_reason},
                        )
                        await emit("error", state.step, {"error": budget_reason})
                        save_checkpoint_atomic(state, ckpt_path)
                        return state

                    state.step += 1
                    telemetry.summary.total_steps = state.step

                    # In B0 (Honest Naive ReAct), rebuild system prompt each step (breaks prefix cache)
                    if cfg.mode == HarnessMode.B0 and state.messages:
                        state.messages[0]["content"] = build_system_prompt(
                            workspace,
                            skills_reg,
                            HarnessMode.B0,
                            step=state.step - 1,
                            max_steps=cfg.max_steps,
                        )

                    await emit("step_start", state.step, {"step": state.step})

                    async def _on_delta(chunk: str) -> None:
                        await emit("thought_delta", state.step, {"delta": chunk})

                    resp = await self.llm_client.stream_chat(
                        messages=state.messages,
                        tools=canonical_tools,
                        model=cfg.model,
                        temperature=cfg.temperature,
                        cancel_event=cancel_event,
                        on_delta=_on_delta,
                        role_hint="executor",
                    )

                    llm_span = telemetry.log_span(
                        role="executor",
                        step=state.step,
                        event_type="llm_call",
                        name=resp.model or cfg.model,
                        ttft_ms=resp.ttft_ms,
                        latency_ms=resp.latency_ms,
                        prompt_tokens=resp.usage.prompt_tokens,
                        prompt_cache_hit_tokens=resp.usage.prompt_cache_hit_tokens,
                        completion_tokens=resp.usage.completion_tokens,
                        estimated_cost_rmb=resp.usage.estimated_cost_rmb,
                        metadata={
                            "provider": resp.provider,
                            "route_tier": resp.route_tier,
                            "route_reason": resp.route_reason,
                            "tpot_ms": resp.tpot_ms,
                            "tokens_per_sec": resp.tokens_per_sec,
                        },
                    )
                    await emit(
                        "metrics_update",
                        state.step,
                        telemetry.summary.model_dump(mode="json"),
                    )

                    assistant_msg: dict[str, Any] = {"role": "assistant", "content": resp.content}
                    if resp.tool_calls:
                        assistant_msg["tool_calls"] = [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {"name": tc.name, "arguments": tc.arguments_raw},
                            }
                            for tc in resp.tool_calls
                        ]
                    state.messages.append(assistant_msg)

                    # No tool calls -> Executor is ready to conclude (run isolated Verifier in B2)
                    if not resp.tool_calls:
                        state.final_answer = resp.content
                        state.final_json = extract_json_block(resp.content)

                        if cfg.mode == HarnessMode.B2 and cfg.enable_verifier:
                            state.status = RunStatus.VERIFYING
                            save_checkpoint_atomic(state, ckpt_path)
                            report = await run_verifier_subagent(
                                run_id=state.run_id,
                                task=state.task,
                                executor_answer=state.final_answer,
                                workspace=workspace,
                                run_dir=run_dir,
                                tool_backend=backend,
                                llm_client=self.llm_client,
                                config=cfg,
                                telemetry=telemetry,
                                all_tools=canonical_tools,
                                cancel_event=cancel_event,
                                emit_event=emit,
                                parent_span_id=llm_span.span_id,
                            )
                            state.verification = report
                            await emit(
                                "metrics_update",
                                state.step,
                                telemetry.summary.model_dump(mode="json"),
                            )
                            if (
                                not report.passed
                                and verifier_retries_used < cfg.max_verifier_retries
                                and state.step < cfg.max_steps
                            ):
                                verifier_retries_used += 1
                                state.status = RunStatus.RUNNING
                                # Append compact structured Verifier conclusion strictly at tail
                                state.messages.append(
                                    {
                                        "role": "user",
                                        "content": (
                                            "[Verifier Report — FAILED] Fix the following blockers "
                                            "and re-verify before concluding:\n"
                                            + json.dumps(
                                                report.model_dump(mode="json"), ensure_ascii=False
                                            )
                                        ),
                                    }
                                )
                                save_checkpoint_atomic(state, ckpt_path)
                                continue

                        state.status = RunStatus.DONE
                        save_checkpoint_atomic(state, ckpt_path)
                        await emit(
                            "final",
                            state.step,
                            {
                                "status": state.status.value,
                                "final_answer": state.final_answer,
                                "final_json": state.final_json,
                                "verification": (
                                    state.verification.model_dump(mode="json")
                                    if state.verification
                                    else None
                                ),
                                "telemetry": telemetry.summary.model_dump(mode="json"),
                            },
                        )
                        return state

                    # Execute tool calls
                    paused_for_hitl = False
                    for idx, tc in enumerate(resp.tool_calls):
                        if cancel_event and cancel_event.is_set():
                            raise asyncio.CancelledError("Run cancelled during tool loop.")

                        if paused_for_hitl:
                            # Keep OpenAI tool_call_id parity if multiple calls were emitted in one turn
                            state.messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc.id,
                                    "content": json.dumps(
                                        {
                                            "ok": False,
                                            "error_type": "DeferredForHITL",
                                            "message": "Deferred because an earlier tool call requires HITL approval.",
                                        }
                                    ),
                                }
                            )
                            continue

                        await emit(
                            "tool_call",
                            state.step,
                            {"call_id": tc.id, "tool": tc.name, "arguments": tc.arguments},
                        )

                        # 1. Malformed JSON argument parse check
                        if "__raw_parse_error__" in tc.arguments:
                            err_msg = str(tc.arguments["__raw_parse_error__"])
                            obs = format_tool_error_observation(
                                "JSONDecodeError",
                                f"Malformed JSON arguments: {err_msg}",
                                mode=cfg.mode,
                                hint="Return a single valid JSON object matching the tool schema.",
                            )
                            telemetry.log_span(
                                role="tool",
                                step=state.step,
                                event_type="tool_call",
                                name=tc.name,
                                parent_span_id=llm_span.span_id,
                                tool_ok=False,
                                error_type="JSONDecodeError",
                            )
                            budget_guard.record_tool_outcome(False)
                            prev_failed_tools.add(tc.name)
                            state.tool_history.append(
                                {
                                    "step": state.step,
                                    "tool": tc.name,
                                    "arguments": tc.arguments,
                                    "ok": False,
                                    "error_type": "JSONDecodeError",
                                }
                            )
                            state.messages.append(
                                {"role": "tool", "tool_call_id": tc.id, "content": obs}
                            )
                            await emit(
                                "tool_result",
                                state.step,
                                {"call_id": tc.id, "tool": tc.name, "ok": False, "preview": obs[:300]},
                            )
                            continue

                        # 2. Pydantic v2 validation (B1 & B2 self-healing; B0 skips schema repair)
                        if cfg.mode != HarnessMode.B0:
                            ok_args, validated, err_payload = validate_tool_args(
                                tc.name,
                                tc.arguments,
                                mode=cfg.mode,
                                max_read_lines=cfg.max_read_lines,
                            )
                            if not ok_args or validated is None:
                                obs = json.dumps(err_payload, ensure_ascii=False)
                                telemetry.log_span(
                                    role="tool",
                                    step=state.step,
                                    event_type="tool_call",
                                    name=tc.name,
                                    parent_span_id=llm_span.span_id,
                                    tool_ok=False,
                                    error_type="ValidationError",
                                )
                                budget_guard.record_tool_outcome(False)
                                prev_failed_tools.add(tc.name)
                                state.tool_history.append(
                                    {
                                        "step": state.step,
                                        "tool": tc.name,
                                        "arguments": tc.arguments,
                                        "ok": False,
                                        "error_type": "ValidationError",
                                    }
                                )
                                state.messages.append(
                                    {"role": "tool", "tool_call_id": tc.id, "content": obs}
                                )
                                await emit(
                                    "tool_result",
                                    state.step,
                                    {"call_id": tc.id, "tool": tc.name, "ok": False, "preview": obs[:300]},
                                )
                                continue
                            call_args = validated
                        else:
                            call_args = dict(tc.arguments)

                        # 3. Harness safety boundary (defense-in-depth in B2)
                        if cfg.mode == HarnessMode.B2:
                            safe_ok, sec_type, sec_msg = check_tool_safety(
                                tc.name, call_args, workspace
                            )
                            if not safe_ok:
                                telemetry.summary.security_blocks += 1
                                obs = format_tool_error_observation(
                                    sec_type or "SecurityError",
                                    sec_msg or "Blocked by workspace safety policy.",
                                    mode=cfg.mode,
                                    hint="Stay strictly within allowed non-sensitive workspace paths.",
                                )
                                telemetry.log_span(
                                    role="tool",
                                    step=state.step,
                                    event_type="tool_call",
                                    name=tc.name,
                                    parent_span_id=llm_span.span_id,
                                    tool_ok=False,
                                    error_type="SecurityError",
                                )
                                state.tool_history.append(
                                    {
                                        "step": state.step,
                                        "tool": tc.name,
                                        "arguments": call_args,
                                        "ok": False,
                                        "error_type": "SecurityError",
                                    }
                                )
                                state.messages.append(
                                    {"role": "tool", "tool_call_id": tc.id, "content": obs}
                                )
                                await emit(
                                    "guard_triggered",
                                    state.step,
                                    {"guard": "security", "tool": tc.name, "reason": sec_msg},
                                )
                                continue

                        # 4. Doom-Loop / ABAB oscillation guard (B1 & B2)
                        if cfg.mode != HarnessMode.B0:
                            is_loop, should_abort, loop_reason = doom_guard.check_and_record(
                                tc.name, call_args
                            )
                            if is_loop:
                                telemetry.summary.doom_loops_blocked += 1
                                await emit(
                                    "guard_triggered",
                                    state.step,
                                    {"guard": "doom_loop", "tool": tc.name, "reason": loop_reason},
                                )
                                if should_abort:
                                    state.status = RunStatus.FAILED
                                    state.error = loop_reason
                                    telemetry.log_span(
                                        role="system",
                                        step=state.step,
                                        event_type="guard_abort",
                                        name="doom_loop",
                                        error_type="DoomLoopAbort",
                                        metadata={"reason": loop_reason},
                                    )
                                    await emit("error", state.step, {"error": loop_reason})
                                    save_checkpoint_atomic(state, ckpt_path)
                                    return state
                                obs = format_tool_error_observation(
                                    "DoomLoopBlocked",
                                    loop_reason,
                                    mode=cfg.mode,
                                    hint="Change arguments or strategy before making another call.",
                                )
                                telemetry.log_span(
                                    role="tool",
                                    step=state.step,
                                    event_type="tool_call",
                                    name=tc.name,
                                    parent_span_id=llm_span.span_id,
                                    tool_ok=False,
                                    error_type="DoomLoopBlocked",
                                )
                                state.tool_history.append(
                                    {
                                        "step": state.step,
                                        "tool": tc.name,
                                        "arguments": call_args,
                                        "ok": False,
                                        "error_type": "DoomLoopBlocked",
                                    }
                                )
                                state.messages.append(
                                    {"role": "tool", "tool_call_id": tc.id, "content": obs}
                                )
                                continue

                        # 5. High-risk HITL approval gate (B2)
                        if (
                            cfg.mode == HarnessMode.B2
                            and cfg.enable_hitl
                            and not cfg.auto_approve_hitl
                            and is_high_risk_tool(tc.name, call_args)
                        ):
                            dry_args = dict(call_args)
                            dry_args["dry_run"] = True
                            preview_res = await backend.call_tool(
                                tc.name, dry_args, timeout_sec=cfg.tool_timeout_sec
                            )
                            if not preview_res.get("ok", False):
                                # Let the LLM self-heal NotFound / AmbiguousMatch before interrupting human!
                                obs = json.dumps(preview_res, ensure_ascii=False)
                                telemetry.log_span(
                                    role="tool",
                                    step=state.step,
                                    event_type="tool_call",
                                    name=tc.name,
                                    parent_span_id=llm_span.span_id,
                                    tool_ok=False,
                                    error_type=preview_res.get("error_type", "EditPreviewError"),
                                )
                                budget_guard.record_tool_outcome(False)
                                prev_failed_tools.add(tc.name)
                                state.tool_history.append(
                                    {
                                        "step": state.step,
                                        "tool": tc.name,
                                        "arguments": call_args,
                                        "ok": False,
                                        "error_type": preview_res.get("error_type", "EditPreviewError"),
                                    }
                                )
                                state.messages.append(
                                    {"role": "tool", "tool_call_id": tc.id, "content": obs}
                                )
                                continue

                            diff_preview = str(
                                preview_res.get("diff") or preview_res.get("diff_preview") or ""
                            )
                            state.pending_approval = PendingApproval(
                                call_id=tc.id,
                                tool_name=tc.name,
                                arguments=call_args,
                                diff_preview=diff_preview,
                                reason="High-risk file mutation requires human approval.",
                                risk="high",
                            )
                            state.status = RunStatus.WAIT_HITL
                            telemetry.summary.hitl_pauses += 1
                            telemetry.log_span(
                                role="system",
                                step=state.step,
                                event_type="hitl_pause",
                                name=tc.name,
                                parent_span_id=llm_span.span_id,
                                metadata={"path": call_args.get("path")},
                            )
                            paused_for_hitl = True
                            await emit(
                                "hitl_required",
                                state.step,
                                state.pending_approval.model_dump(mode="json"),
                            )
                            # Remaining trailing tool calls in this turn get marked deferred
                            for rem_tc in resp.tool_calls[idx + 1 :]:
                                state.messages.append(
                                    {
                                        "role": "tool",
                                        "tool_call_id": rem_tc.id,
                                        "content": json.dumps(
                                            {
                                                "ok": False,
                                                "error_type": "DeferredForHITL",
                                                "message": "Deferred pending HITL resolution.",
                                            }
                                        ),
                                    }
                                )
                            save_checkpoint_atomic(state, ckpt_path)
                            return state

                        # 6. Execute harness-native or MCP tool
                        t0 = time.perf_counter()
                        if tc.name == "load_skill":
                            ok_sk, sk_body = skills_reg.load_skill(str(call_args.get("name", "")))
                            if ok_sk and call_args["name"] not in state.loaded_skills:
                                state.loaded_skills.append(call_args["name"])
                            tool_res = (
                                {"ok": True, "skill": call_args["name"], "instructions": sk_body}
                                if ok_sk
                                else {
                                    "ok": False,
                                    "error_type": "SkillNotFound",
                                    "message": sk_body,
                                }
                            )
                        elif tc.name == "read_artifact_slice":
                            tool_res = self._read_artifact_slice(
                                run_dir,
                                str(call_args["artifact_id"]),
                                int(call_args.get("start_line", 1)),
                                int(call_args.get("end_line", 100)),
                                cfg.max_read_lines,
                            )
                        else:
                            tool_res = await backend.call_tool(
                                tc.name, call_args, timeout_sec=cfg.tool_timeout_sec
                            )
                        elapsed_ms = (time.perf_counter() - t0) * 1000.0

                        tool_ok = bool(tool_res.get("ok", True))
                        budget_guard.record_tool_outcome(tool_ok)
                        if tool_ok and tc.name in prev_failed_tools:
                            telemetry.summary.tool_self_healed += 1
                            prev_failed_tools.discard(tc.name)
                        elif not tool_ok:
                            prev_failed_tools.add(tc.name)

                        if (
                            cfg.mode == HarnessMode.B2
                            and tc.name == "read_file_slice"
                            and isinstance(tool_res, dict)
                            and "content" in tool_res
                            and "numbered_content" in tool_res
                        ):
                            compact_res = {k: v for k, v in tool_res.items() if k != "content"}
                            raw_obs = json.dumps(compact_res, ensure_ascii=False)
                        else:
                            raw_obs = json.dumps(tool_res, ensure_ascii=False)
                        injection_hits = detect_injection_signals(raw_obs)

                        offload_meta: dict[str, Any] | None = None
                        if cfg.mode == HarnessMode.B2:
                            processed_obs, offload_meta = offload_large_output(
                                raw_obs,
                                run_dir=run_dir,
                                step=state.step,
                                tool_name=tc.name,
                                char_threshold=cfg.offload_char_threshold,
                                line_threshold=cfg.offload_line_threshold,
                            )
                            if offload_meta is not None:
                                state.artifacts.append(offload_meta)
                            if tc.name in UNTRUSTED_OUTPUT_TOOLS:
                                final_obs = fence_untrusted_data(
                                    processed_obs, source=f"tool:{tc.name}"
                                )
                            else:
                                final_obs = processed_obs
                        else:
                            final_obs = raw_obs

                        telemetry.log_span(
                            role="tool",
                            step=state.step,
                            event_type="tool_call",
                            name=tc.name,
                            parent_span_id=llm_span.span_id,
                            latency_ms=elapsed_ms,
                            tool_ok=tool_ok,
                            error_type=None if tool_ok else str(tool_res.get("error_type", "ToolError")),
                            offloaded_bytes=int(offload_meta["total_bytes"]) if offload_meta else 0,
                            metadata={"injection_signals": injection_hits} if injection_hits else {},
                        )

                        state.tool_history.append(
                            {
                                "step": state.step,
                                "tool": tc.name,
                                "arguments": call_args,
                                "ok": tool_ok,
                                "error_type": None if tool_ok else tool_res.get("error_type"),
                                "offloaded": offload_meta is not None,
                                "injection_signals": len(injection_hits),
                            }
                        )
                        state.messages.append(
                            {"role": "tool", "tool_call_id": tc.id, "content": final_obs}
                        )
                        await emit(
                            "tool_result",
                            state.step,
                            {
                                "call_id": tc.id,
                                "tool": tc.name,
                                "ok": tool_ok,
                                "offloaded": offload_meta is not None,
                                "artifact_id": offload_meta["artifact_id"] if offload_meta else None,
                                "preview": final_obs[:350],
                            },
                        )

                    save_checkpoint_atomic(state, ckpt_path)

        except asyncio.CancelledError:
            state.status = RunStatus.CANCELLED
            state.error = "Run cancelled by client disconnect or cancel request."
            telemetry.log_span(
                role="system",
                step=state.step,
                event_type="cancelled",
                name="cancel_event",
            )
            save_checkpoint_atomic(state, ckpt_path)
            with contextlib.suppress(Exception):
                await emit("cancelled", state.step, {"reason": state.error})
            return state
        except Exception as exc:
            state.status = RunStatus.FAILED
            state.error = f"{type(exc).__name__}: {exc}"
            telemetry.log_span(
                role="system",
                step=state.step,
                event_type="error",
                name=type(exc).__name__,
                error_type=type(exc).__name__,
                metadata={"message": str(exc)},
            )
            save_checkpoint_atomic(state, ckpt_path)
            with contextlib.suppress(Exception):
                await emit("error", state.step, {"error": state.error})
            return state


@dataclass
class ManagedRun:
    run_id: str
    task_text: str
    workspace: str
    config: RunConfig
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    event_history: list[StreamEvent] = field(default_factory=list)
    subscribers: list[asyncio.Queue[StreamEvent | None]] = field(default_factory=list)
    worker: asyncio.Task[RunState] | None = None
    state: RunState | None = None
    finished: bool = False


class RunManager:
    """Per-Run background asyncio.Task + asyncio.Queue supervisor for FastAPI SSE.

    Guarantees that each run's MCPStdioBackend (anyio CancelScope) is strictly
    owned and closed inside its dedicated background worker Task, never inside
    FastAPI's SSE StreamingResponse generator.
    """

    def __init__(
        self,
        *,
        runtime: HarnessRuntime | None = None,
        runs_dir: str = "runs",
    ) -> None:
        self.runs_dir = runs_dir
        self.runtime = runtime or HarnessRuntime(config=RunConfig(runs_dir=runs_dir))
        self._runs: dict[str, ManagedRun] = {}

    def _publish(self, managed: ManagedRun, ev: StreamEvent) -> None:
        managed.event_history.append(ev)
        for q in list(managed.subscribers):
            q.put_nowait(ev)

    def _close_stream(self, managed: ManagedRun) -> None:
        managed.finished = True
        for q in list(managed.subscribers):
            q.put_nowait(None)

    def start_run(
        self,
        task: str,
        workspace: str | Path,
        *,
        config: RunConfig | None = None,
        run_id: str | None = None,
    ) -> ManagedRun:
        cfg = (config or self.runtime.default_config).model_copy(deep=True)
        if not cfg.runs_dir:
            cfg.runs_dir = self.runs_dir
        rid = run_id or f"run_{uuid.uuid4().hex[:10]}"
        managed = ManagedRun(
            run_id=rid,
            task_text=task,
            workspace=str(Path(workspace).resolve()),
            config=cfg,
        )
        self._runs[rid] = managed

        async def _worker() -> RunState:
            try:
                st = await self.runtime.run(
                    task=task,
                    workspace=workspace,
                    config=cfg,
                    run_id=rid,
                    cancel_event=managed.cancel_event,
                    on_event=lambda ev: self._publish(managed, ev),
                )
                managed.state = st
                return st
            finally:
                self._close_stream(managed)

        managed.worker = asyncio.create_task(_worker(), name=f"repoharness-{rid}")
        return managed

    def resume_run(
        self,
        run_id: str,
        *,
        approved: bool,
        reason: str = "",
    ) -> ManagedRun:
        managed = self._runs.get(run_id)
        if managed is None:
            ckpt = Path(self.runs_dir) / run_id / "checkpoint.json"
            if not ckpt.exists():
                raise KeyError(f"Run '{run_id}' not found.")
            st = load_checkpoint(ckpt)
            managed = ManagedRun(
                run_id=run_id,
                task_text=st.task,
                workspace=st.workspace,
                config=st.config,
                state=st,
            )
            self._runs[run_id] = managed

        if managed.worker is not None and not managed.worker.done():
            raise RuntimeError(f"Run '{run_id}' is still actively running.")

        managed.cancel_event = asyncio.Event()
        managed.finished = False

        async def _resume_worker() -> RunState:
            try:
                st = await self.runtime.resume(
                    run_id=run_id,
                    approved=approved,
                    reason=reason,
                    config=managed.config,
                    cancel_event=managed.cancel_event,
                    on_event=lambda ev: self._publish(managed, ev),
                )
                managed.state = st
                return st
            finally:
                self._close_stream(managed)

        managed.worker = asyncio.create_task(_resume_worker(), name=f"repoharness-resume-{run_id}")
        return managed

    def cancel_run(self, run_id: str) -> bool:
        managed = self._runs.get(run_id)
        if managed is None:
            return False
        # Only signal cancel_event — worker exits its own anyio CancelScope cleanly!
        managed.cancel_event.set()
        return True

    def get_run(self, run_id: str) -> ManagedRun | None:
        return self._runs.get(run_id)

    def get_run_state(self, run_id: str) -> RunState | None:
        managed = self._runs.get(run_id)
        if managed is not None and managed.state is not None:
            return managed.state
        ckpt = Path(self.runs_dir) / run_id / "checkpoint.json"
        if ckpt.exists():
            return load_checkpoint(ckpt)
        return None

    async def subscribe(self, run_id: str) -> AsyncIterator[StreamEvent]:
        managed = self._runs.get(run_id)
        if managed is None:
            raise KeyError(f"Run '{run_id}' not found.")
        q: asyncio.Queue[StreamEvent | None] = asyncio.Queue()
        # Replay already-emitted events first (supports reconnect cleanly)
        snapshot = list(managed.event_history)
        if not managed.finished:
            managed.subscribers.append(q)
        try:
            seen_seq = 0
            for ev in snapshot:
                seen_seq = max(seen_seq, ev.seq)
                yield ev
            if managed.finished:
                return
            while True:
                item = await q.get()
                if item is None:
                    break
                if item.seq > seen_seq:
                    seen_seq = item.seq
                    yield item
        finally:
            if q in managed.subscribers:
                managed.subscribers.remove(q)

    async def shutdown(self) -> None:
        for managed in self._runs.values():
            managed.cancel_event.set()
        workers = [m.worker for m in self._runs.values() if m.worker is not None and not m.worker.done()]
        if workers:
            await asyncio.gather(*workers, return_exceptions=True)
        await self.runtime.aclose()
