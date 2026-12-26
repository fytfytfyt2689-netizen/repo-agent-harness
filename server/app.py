"""FastAPI SSE server for RepoHarness with Per-Run Task isolation, disconnect cancellation, and HITL resume."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from harness import (
    HarnessMode,
    HarnessRuntime,
    ManagedRun,
    RunConfig,
    RunManager,
    RunState,
    RunStatus,
    StreamEvent,
    load_checkpoint,
)

load_dotenv()

UI_INDEX_PATH = Path(__file__).resolve().parent.parent / "ui" / "index.html"
TERMINAL_STATUSES = frozenset({RunStatus.DONE, RunStatus.FAILED, RunStatus.CANCELLED})


class CreateRunRequest(BaseModel):
    task: str = Field(..., min_length=1, description="Task prompt for the agent harness.")
    workspace: str = Field(default=".", description="Target repository workspace directory.")
    mode: HarnessMode = Field(default=HarnessMode.B2)
    model: str = Field(default_factory=lambda: os.getenv("DEEPSEEK_MODEL", "deepseek-chat"))
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_steps: int = Field(default=12, ge=1, le=50)
    max_total_tokens: int = Field(default=80_000, ge=1000, le=500_000)
    enable_verifier: bool = Field(default=True)
    enable_hitl: bool = Field(default=True)
    auto_approve_hitl: bool = Field(default=False)
    max_verifier_retries: int = Field(default=1, ge=0, le=5)
    tool_timeout_sec: float = Field(default=35.0, ge=1.0, le=120.0)
    run_id: str | None = Field(default=None)


class ApproveRunRequest(BaseModel):
    approved: bool
    reason: str = ""


def _is_parked_in_hitl(managed: ManagedRun, saw_hitl_required: bool) -> bool:
    if saw_hitl_required:
        # Check if a later hitl_resolved already resumed the run
        for ev in reversed(managed.event_history):
            if ev.event == "hitl_resolved":
                return False
            if ev.event == "hitl_required":
                return True
        return True
    if managed.state is not None and managed.state.status == RunStatus.WAIT_HITL:
        if managed.worker is None or managed.worker.done():
            return True
    for ev in reversed(managed.event_history):
        if ev.event == "hitl_resolved":
            return False
        if ev.event == "hitl_required":
            return True
    return False


def _should_cancel_on_disconnect(managed: ManagedRun, saw_hitl_required: bool) -> bool:
    if managed.finished:
        return False
    if managed.worker is None or managed.worker.done():
        return False
    if _is_parked_in_hitl(managed, saw_hitl_required):
        return False
    return True


def _cancel_managed_run(manager: RunManager, run_id: str, *, grace_sec: float = 0.15) -> bool:
    """Signal cancel_event immediately; escalate to in-task worker.cancel() if blocked in a tool call."""
    managed = manager.get_run(run_id)
    if managed is None:
        return False
    manager.cancel_run(run_id)
    worker = managed.worker
    if worker is not None and not worker.done():

        async def _escalate_if_stuck() -> None:
            await asyncio.sleep(grace_sec)
            if not worker.done() and managed.cancel_event.is_set():
                worker.cancel()

        asyncio.create_task(_escalate_if_stuck(), name=f"cancel-escalate-{run_id}")
    return True


def _format_sse(stream_id: int, ev: StreamEvent) -> str:
    payload = json.dumps(ev.model_dump(mode="json"), ensure_ascii=False)
    return f"id: {stream_id}\nevent: {ev.event}\ndata: {payload}\n\n"


def _latest_telemetry_from_events(managed: ManagedRun) -> dict[str, Any] | None:
    for ev in reversed(managed.event_history):
        if ev.event == "metrics_update":
            return dict(ev.data)
        if ev.event == "final" and isinstance(ev.data.get("telemetry"), dict):
            return dict(ev.data["telemetry"])
    return None


def _build_run_summary(
    run_id: str,
    manager: RunManager,
) -> dict[str, Any] | None:
    managed = manager.get_run(run_id)
    ckpt_path = Path(manager.runs_dir) / run_id / "checkpoint.json"
    disk_state: RunState | None = None
    if ckpt_path.exists():
        try:
            disk_state = load_checkpoint(ckpt_path)
        except Exception:
            disk_state = None

    if managed is None and disk_state is None:
        return None

    worker_active = (
        managed is not None and managed.worker is not None and not managed.worker.done()
    )

    if worker_active and managed is not None:
        base_state = disk_state or managed.state
        telemetry = _latest_telemetry_from_events(managed) or (
            base_state.telemetry.model_dump(mode="json") if base_state else {}
        )
        status_val = RunStatus.RUNNING.value
        if base_state is not None and base_state.status == RunStatus.VERIFYING:
            status_val = RunStatus.VERIFYING.value
        return {
            "run_id": run_id,
            "status": status_val,
            "step": base_state.step if base_state else 0,
            "task": managed.task_text,
            "workspace": managed.workspace,
            "mode": managed.config.mode.value,
            "model": managed.config.model,
            "telemetry": telemetry,
            "pending_approval": None,
            "verification": (
                base_state.verification.model_dump(mode="json")
                if base_state and base_state.verification
                else None
            ),
            "final_answer": base_state.final_answer if base_state else "",
            "final_json": base_state.final_json if base_state else None,
            "error": None,
            "event_count": len(managed.event_history),
            "updated_at": base_state.updated_at if base_state else None,
        }

    state = (managed.state if managed and managed.state is not None else None) or disk_state
    if state is None and managed is not None:
        return {
            "run_id": run_id,
            "status": RunStatus.INIT.value,
            "step": 0,
            "task": managed.task_text,
            "workspace": managed.workspace,
            "mode": managed.config.mode.value,
            "model": managed.config.model,
            "telemetry": _latest_telemetry_from_events(managed) or {},
            "pending_approval": None,
            "verification": None,
            "final_answer": "",
            "final_json": None,
            "error": None,
            "event_count": len(managed.event_history),
            "updated_at": None,
        }

    assert state is not None
    return {
        "run_id": state.run_id,
        "status": state.status.value,
        "step": state.step,
        "task": state.task,
        "workspace": state.workspace,
        "mode": state.config.mode.value,
        "model": state.config.model,
        "telemetry": state.telemetry.model_dump(mode="json"),
        "pending_approval": (
            state.pending_approval.model_dump(mode="json") if state.pending_approval else None
        ),
        "verification": (
            state.verification.model_dump(mode="json") if state.verification else None
        ),
        "final_answer": state.final_answer,
        "final_json": state.final_json,
        "error": state.error,
        "event_count": len(managed.event_history) if managed else 0,
        "updated_at": state.updated_at,
    }


def _synthesize_disk_replay_events(state: RunState) -> list[StreamEvent]:
    events: list[StreamEvent] = [
        StreamEvent(
            seq=1,
            run_id=state.run_id,
            event="run_start",
            step=0,
            data={
                "task": state.task,
                "mode": state.config.mode.value,
                "model": state.config.model,
                "replayed_from_checkpoint": True,
            },
            timestamp=state.created_at,
        ),
        StreamEvent(
            seq=2,
            run_id=state.run_id,
            event="metrics_update",
            step=state.step,
            data=state.telemetry.model_dump(mode="json"),
            timestamp=state.updated_at,
        ),
    ]
    if state.status == RunStatus.WAIT_HITL and state.pending_approval is not None:
        events.append(
            StreamEvent(
                seq=3,
                run_id=state.run_id,
                event="hitl_required",
                step=state.step,
                data=state.pending_approval.model_dump(mode="json"),
                timestamp=state.updated_at,
            )
        )
    elif state.status == RunStatus.DONE:
        events.append(
            StreamEvent(
                seq=3,
                run_id=state.run_id,
                event="final",
                step=state.step,
                data={
                    "status": state.status.value,
                    "final_answer": state.final_answer,
                    "final_json": state.final_json,
                    "verification": (
                        state.verification.model_dump(mode="json") if state.verification else None
                    ),
                    "telemetry": state.telemetry.model_dump(mode="json"),
                },
                timestamp=state.updated_at,
            )
        )
    elif state.status == RunStatus.CANCELLED:
        events.append(
            StreamEvent(
                seq=3,
                run_id=state.run_id,
                event="cancelled",
                step=state.step,
                data={"reason": state.error or "Cancelled"},
                timestamp=state.updated_at,
            )
        )
    elif state.status == RunStatus.FAILED:
        events.append(
            StreamEvent(
                seq=3,
                run_id=state.run_id,
                event="error",
                step=state.step,
                data={"error": state.error or "Failed"},
                timestamp=state.updated_at,
            )
        )
    return events


def create_app(
    run_manager: RunManager | None = None,
    *,
    runtime: HarnessRuntime | None = None,
    runs_dir: str | Path = "runs",
) -> FastAPI:
    """Create the RepoHarness FastAPI app with decoupled Per-Run Task supervision."""
    runs_dir_str = str(runs_dir)
    if run_manager is not None:
        manager = run_manager
    elif runtime is not None:
        manager = RunManager(runtime=runtime, runs_dir=runs_dir_str)
    else:
        manager = RunManager(runs_dir=runs_dir_str)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await manager.shutdown()

    fastapi_app = FastAPI(
        title="RepoHarness API",
        version="0.1.0",
        lifespan=lifespan,
    )
    fastapi_app.state.run_manager = manager

    @fastapi_app.get("/health")
    async def health() -> dict[str, Any]:
        return {"ok": True}

    @fastapi_app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        if not UI_INDEX_PATH.is_file():
            raise HTTPException(status_code=404, detail="UI index.html not found.")
        return HTMLResponse(content=UI_INDEX_PATH.read_text(encoding="utf-8"))

    @fastapi_app.get("/runs")
    async def list_runs() -> dict[str, Any]:
        seen: set[str] = set()
        items: list[dict[str, Any]] = []
        for rid in list(manager._runs.keys()):
            summary = _build_run_summary(rid, manager)
            if summary is not None:
                seen.add(rid)
                items.append(summary)
        runs_root = Path(manager.runs_dir)
        if runs_root.is_dir():
            for ckpt in sorted(runs_root.glob("*/checkpoint.json"), reverse=True):
                rid = ckpt.parent.name
                if rid in seen:
                    continue
                summary = _build_run_summary(rid, manager)
                if summary is not None:
                    seen.add(rid)
                    items.append(summary)
        return {"runs": items}

    @fastapi_app.post("/runs")
    async def create_run(req: CreateRunRequest) -> dict[str, Any]:
        ws_path = Path(req.workspace).expanduser().resolve()
        if not ws_path.exists() or not ws_path.is_dir():
            raise HTTPException(
                status_code=400,
                detail=f"Workspace directory does not exist: {req.workspace}",
            )

        base_cfg = manager.runtime.default_config
        cfg = RunConfig(
            mode=req.mode,
            model=req.model,
            temperature=req.temperature,
            max_steps=req.max_steps,
            max_total_tokens=req.max_total_tokens,
            max_consecutive_errors=base_cfg.max_consecutive_errors,
            offload_char_threshold=base_cfg.offload_char_threshold,
            offload_line_threshold=base_cfg.offload_line_threshold,
            enable_verifier=req.enable_verifier,
            enable_hitl=req.enable_hitl,
            auto_approve_hitl=req.auto_approve_hitl,
            max_verifier_retries=req.max_verifier_retries,
            skills_dir=base_cfg.skills_dir,
            runs_dir=str(manager.runs_dir),
            mcp_server_cmd=base_cfg.mcp_server_cmd,
            tool_timeout_sec=req.tool_timeout_sec,
            max_read_lines=base_cfg.max_read_lines,
        )

        # Starts a dedicated Per-Run background asyncio.Task that owns the MCP stdio_client
        # and its anyio CancelScope exclusively; never touched by SSE generators.
        managed = manager.start_run(
            task=req.task,
            workspace=ws_path,
            config=cfg,
            run_id=req.run_id,
        )
        return {
            "run_id": managed.run_id,
            "status": RunStatus.RUNNING.value,
            "events_url": f"/runs/{managed.run_id}/events",
        }

    @fastapi_app.get("/runs/{run_id}")
    async def get_run(run_id: str) -> dict[str, Any]:
        summary = _build_run_summary(run_id, manager)
        if summary is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        return summary

    @fastapi_app.get("/runs/{run_id}/events")
    async def stream_run_events(
        run_id: str,
        request: Request,
        after: int = Query(default=0, ge=0),
        cancel_on_disconnect: bool = Query(default=True),
    ) -> StreamingResponse:
        last_event_header = request.headers.get("last-event-id")
        start_after = after
        if last_event_header:
            try:
                start_after = max(start_after, int(last_event_header))
            except ValueError:
                pass

        managed = manager.get_run(run_id)
        if managed is None:
            disk_state = manager.get_run_state(run_id)
            if disk_state is None:
                raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
            replay_events = _synthesize_disk_replay_events(disk_state)

            async def _disk_replay() -> AsyncIterator[str]:
                for idx, ev in enumerate(replay_events, start=1):
                    if idx > start_after:
                        yield _format_sse(idx, ev)

            return StreamingResponse(
                _disk_replay(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        async def _event_generator() -> AsyncIterator[str]:
            q: asyncio.Queue[StreamEvent | None] = asyncio.Queue()
            # Register subscriber queue BEFORE snapshotting history so zero events can slip between
            if not managed.finished:
                managed.subscribers.append(q)
            snapshot = list(managed.event_history)
            seen_ids: set[int] = {id(ev) for ev in snapshot}

            stream_idx = 0
            saw_hitl_required = False
            stream_completed = False
            idle_ticks = 0

            try:
                # 1. Replay already-emitted events on connect/reconnect
                for ev in snapshot:
                    stream_idx += 1
                    if ev.event == "hitl_required":
                        saw_hitl_required = True
                    elif ev.event == "hitl_resolved":
                        saw_hitl_required = False
                    if stream_idx > start_after:
                        if await request.is_disconnected():
                            if cancel_on_disconnect and _should_cancel_on_disconnect(
                                managed, saw_hitl_required
                            ):
                                _cancel_managed_run(manager, run_id)
                            return
                        yield _format_sse(stream_idx, ev)

                if managed.finished:
                    stream_completed = True
                    return

                # 2. Stream live events while monitoring client disconnect
                while True:
                    if await request.is_disconnected():
                        if cancel_on_disconnect and _should_cancel_on_disconnect(
                            managed, saw_hitl_required
                        ):
                            _cancel_managed_run(manager, run_id)
                        return

                    try:
                        item = await asyncio.wait_for(q.get(), timeout=0.1)
                    except asyncio.TimeoutError:
                        idle_ticks += 1
                        if idle_ticks >= 100:  # ~10s keepalive comment
                            idle_ticks = 0
                            yield ": ping\n\n"
                        continue

                    idle_ticks = 0
                    if item is None:
                        stream_completed = True
                        return

                    if id(item) in seen_ids:
                        continue
                    seen_ids.add(id(item))
                    stream_idx += 1
                    if item.event == "hitl_required":
                        saw_hitl_required = True
                    elif item.event == "hitl_resolved":
                        saw_hitl_required = False
                    if stream_idx > start_after:
                        yield _format_sse(stream_idx, item)
            except (asyncio.CancelledError, GeneratorExit):
                if (
                    not stream_completed
                    and cancel_on_disconnect
                    and _should_cancel_on_disconnect(managed, saw_hitl_required)
                ):
                    _cancel_managed_run(manager, run_id)
                raise
            finally:
                if q in managed.subscribers:
                    managed.subscribers.remove(q)
                if (
                    not stream_completed
                    and cancel_on_disconnect
                    and _should_cancel_on_disconnect(managed, saw_hitl_required)
                ):
                    _cancel_managed_run(manager, run_id)

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @fastapi_app.post("/runs/{run_id}/approve")
    async def approve_run(run_id: str, req: ApproveRunRequest) -> dict[str, Any]:
        managed = manager.get_run(run_id)
        if managed is not None and managed.worker is not None and not managed.worker.done():
            raise HTTPException(
                status_code=409,
                detail=f"Run '{run_id}' is still actively running.",
            )

        state = manager.get_run_state(run_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        if state.status != RunStatus.WAIT_HITL or state.pending_approval is None:
            raise HTTPException(
                status_code=409,
                detail=f"Run '{run_id}' is in status '{state.status.value}', not WAIT_HITL.",
            )

        try:
            manager.resume_run(run_id, approved=req.approved, reason=req.reason)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        return {
            "run_id": run_id,
            "status": RunStatus.RUNNING.value,
            "approved": req.approved,
            "reason": req.reason,
            "events_url": f"/runs/{run_id}/events",
        }

    @fastapi_app.post("/runs/{run_id}/cancel")
    async def cancel_run(run_id: str) -> dict[str, Any]:
        managed = manager.get_run(run_id)
        if managed is None:
            if manager.get_run_state(run_id) is None:
                raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
            return {"run_id": run_id, "cancelled": False, "detail": "Run is not active."}
        cancelled = _cancel_managed_run(manager, run_id)
        return {"run_id": run_id, "cancelled": cancelled}

    return fastapi_app


app = create_app()
