"""RepoHarness CLI: run, resume, serve, and replay agent harness executions."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from harness import (
    HarnessMode,
    HarnessRuntime,
    LLMResponse,
    MockLLMClient,
    RunConfig,
    RunState,
    RunStatus,
    StreamEvent,
    load_checkpoint,
    load_trace,
)

load_dotenv()


def _render_event(ev: StreamEvent) -> None:
    d = ev.data
    et = ev.event
    if et == "run_start":
        print(
            f"\n[RepoHarness] run_id={ev.run_id} mode={d.get('mode')} model={d.get('model')}",
            flush=True,
        )
    elif et == "step_start":
        print(f"\n── Step {ev.step} ──", flush=True)
    elif et == "thought_delta":
        print(d.get("delta", ""), end="", flush=True)
    elif et == "tool_call":
        args_preview = json.dumps(d.get("arguments", {}), ensure_ascii=False)
        print(f"\n  [tool_call] {d.get('tool')}({args_preview})", flush=True)
    elif et == "tool_result":
        tag = "OK" if d.get("ok") else "ERR"
        off = " [offloaded]" if d.get("offloaded") else ""
        preview = str(d.get("preview", "")).replace("\n", " ")[:180]
        print(f"  [tool_result:{tag}{off}] {d.get('tool')}: {preview}", flush=True)
    elif et == "guard_triggered":
        print(f"\n  [GUARD:{d.get('guard')}] {d.get('reason')}", flush=True)
    elif et == "hitl_required":
        print(
            f"\n[HITL APPROVAL REQUIRED] tool={d.get('tool_name')} "
            f"path={d.get('arguments', {}).get('path', '')}",
            flush=True,
        )
        diff = d.get("diff_preview", "")
        if diff:
            print("─── Diff Preview ───")
            print(diff)
            print("────────────────────", flush=True)
    elif et == "hitl_resolved":
        verdict = "APPROVED" if d.get("approved") else "REJECTED"
        print(f"\n[HITL {verdict}] tool={d.get('tool_name')} reason={d.get('reason', '')}", flush=True)
    elif et == "verifier_start":
        print(f"\n  [Verifier] Running isolated read-only verification...", flush=True)
    elif et == "verifier_result":
        verdict = "PASS" if d.get("passed") else "FAIL"
        print(f"  [Verifier:{verdict}] {d.get('summary', '')}", flush=True)
    elif et == "cancelled":
        print(f"\n[CANCELLED] {d.get('reason', '')}", flush=True)
    elif et == "error":
        print(f"\n[ERROR] {d.get('error', '')}", flush=True)


def _print_summary(state: RunState) -> None:
    t = state.telemetry
    print("\n================ Run Summary ================")
    print(f"Run ID        : {state.run_id}")
    print(f"Status        : {state.status.value}")
    print(f"Mode / Model  : {state.config.mode.value} / {state.config.model}")
    print(f"Steps         : {state.step}")
    print(
        f"Tokens        : prompt={t.prompt_tokens} (cache_hit={t.prompt_cache_hit_tokens}, "
        f"{t.cache_hit_rate * 100:.1f}%) | completion={t.completion_tokens}"
    )
    print(f"Est. Cost     : ¥{t.estimated_cost_rmb:.6f}")
    print(
        f"Tools         : calls={t.tool_calls} errors={t.tool_errors} "
        f"self_healed={t.tool_self_healed} offloaded={t.offloaded_count}"
    )
    print(
        f"Guards / HITL : doom_blocked={t.doom_loops_blocked} "
        f"security_blocked={t.security_blocks} hitl_pauses={t.hitl_pauses}"
    )
    if state.verification is not None:
        verdict = "PASS" if state.verification.passed else "FAIL"
        print(f"Verifier      : {verdict} — {state.verification.summary}")
    if state.final_answer:
        print("\n--- Final Answer ---")
        print(state.final_answer)
    if state.error:
        print(f"\nError         : {state.error}")
    print("=============================================", flush=True)


def _build_runtime(use_mock: bool, cfg: RunConfig) -> HarnessRuntime:
    if use_mock:
        mock_llm = MockLLMClient(
            responses=[
                LLMResponse(
                    content=(
                        '{"status": "mock_ok", "summary": "Completed offline mock run cleanly."}'
                    ),
                    finish_reason="stop",
                ),
                LLMResponse(
                    content='{"passed": true, "summary": "Mock verifier passed.", "checks": [], "evidence": [], "blockers": []}',
                    finish_reason="stop",
                ),
            ]
        )
        return HarnessRuntime(llm_client=mock_llm, config=cfg)
    return HarnessRuntime(config=cfg)


def _install_cancel_signal(cancel_event: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, cancel_event.set)
        except (NotImplementedError, RuntimeError):
            pass


async def _cmd_run_async(args: argparse.Namespace) -> int:
    cfg = RunConfig(
        mode=HarnessMode(args.mode),
        model=args.model,
        temperature=args.temperature,
        max_steps=args.max_steps,
        enable_verifier=not args.no_verifier,
        enable_hitl=not args.no_hitl,
        auto_approve_hitl=args.auto_approve,
        runs_dir=args.runs_dir,
    )
    runtime = _build_runtime(args.mock, cfg)
    cancel_event = asyncio.Event()
    _install_cancel_signal(cancel_event)

    try:
        state = await runtime.run(
            task=args.task,
            workspace=args.workspace,
            config=cfg,
            run_id=args.run_id,
            cancel_event=cancel_event,
            on_event=_render_event,
        )

        # Interactive HITL approval loop if stdin is a TTY
        while state.status == RunStatus.WAIT_HITL and state.pending_approval is not None:
            if args.no_interactive or not sys.stdin.isatty():
                print(
                    f"\nRun paused in WAIT_HITL. Resume with:\n"
                    f"  uv run python cli.py resume --run-id {state.run_id} --approve\n"
                    f"  uv run python cli.py resume --run-id {state.run_id} --reject --reason '...'",
                    flush=True,
                )
                break
            answer = input("\nApprove this edit and resume? [y/N]: ").strip().lower()
            approved = answer in {"y", "yes"}
            reason = ""
            if not approved:
                reason = input("Rejection reason (optional): ").strip()
            cancel_event = asyncio.Event()
            _install_cancel_signal(cancel_event)
            state = await runtime.resume(
                state.run_id,
                approved=approved,
                reason=reason,
                config=cfg,
                cancel_event=cancel_event,
                on_event=_render_event,
            )
    finally:
        await runtime.aclose()

    _print_summary(state)
    return 0 if state.status in {RunStatus.DONE, RunStatus.WAIT_HITL} else 1


async def _cmd_resume_async(args: argparse.Namespace) -> int:
    run_id = args.run_id or args.run_id_pos
    if not run_id:
        print("Error: --run-id is required.", file=sys.stderr)
        return 2

    if args.approve:
        approved = True
        reason = args.reason
    elif args.reject:
        approved = False
        reason = args.reason
    elif sys.stdin.isatty():
        ckpt_path = Path(args.runs_dir) / run_id / "checkpoint.json"
        if ckpt_path.exists():
            st = load_checkpoint(ckpt_path)
            if st.pending_approval is not None:
                print(f"Pending tool: {st.pending_approval.tool_name}")
                if st.pending_approval.diff_preview:
                    print(st.pending_approval.diff_preview)
        ans = input("Approve and resume? [y/N]: ").strip().lower()
        approved = ans in {"y", "yes"}
        reason = args.reason or ("" if approved else input("Rejection reason (optional): ").strip())
    else:
        print("Error: specify either --approve or --reject in non-interactive mode.", file=sys.stderr)
        return 2

    cfg = RunConfig(runs_dir=args.runs_dir)
    runtime = _build_runtime(args.mock, cfg)
    cancel_event = asyncio.Event()
    _install_cancel_signal(cancel_event)
    try:
        state = await runtime.resume(
            run_id,
            approved=approved,
            reason=reason,
            config=cfg,
            cancel_event=cancel_event,
            on_event=_render_event,
        )
    finally:
        await runtime.aclose()

    _print_summary(state)
    return 0 if state.status in {RunStatus.DONE, RunStatus.WAIT_HITL} else 1


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    if args.reload:
        uvicorn.run("server.app:app", host=args.host, port=args.port, reload=True)
        return 0
    from server.app import create_app

    fastapi_app = create_app(runs_dir=args.runs_dir)
    uvicorn.run(fastapi_app, host=args.host, port=args.port)
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    run_id = args.run_id or args.run_id_pos
    if not run_id:
        print("Error: --run-id is required.", file=sys.stderr)
        return 2

    run_dir = Path(args.runs_dir) / run_id
    ckpt_path = run_dir / "checkpoint.json"
    trace_path = run_dir / "trace.jsonl"
    if not ckpt_path.exists():
        print(f"Error: checkpoint not found at {ckpt_path}", file=sys.stderr)
        return 1

    state = load_checkpoint(ckpt_path)
    spans = load_trace(trace_path)

    if args.json:
        payload: dict[str, Any] = {
            "state": state.model_dump(mode="json"),
            "spans": [s.model_dump(mode="json") for s in spans],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    print(f"=== Trace Replay: {run_id} ({len(spans)} spans) ===")
    for s in spans:
        status_tag = ""
        if s.tool_ok is not None:
            status_tag = " ok=True" if s.tool_ok else f" ok=False({s.error_type})"
        tok_tag = (
            f" tok={s.prompt_tokens}/{s.completion_tokens} hit={s.prompt_cache_hit_tokens}"
            if s.prompt_tokens or s.completion_tokens
            else ""
        )
        print(
            f"  step={s.step:<2} [{s.role:<8}] {s.event_type:<15} {s.name:<18} "
            f"{s.latency_ms:>7.1f}ms{tok_tag}{status_tag}"
        )
    _print_summary(state)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="repoharness",
        description="RepoHarness CLI for running, resuming, serving, and replaying agent runs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # run
    p_run = sub.add_parser("run", help="Run a task against a workspace with terminal streaming.")
    p_run.add_argument("--workspace", default=".", help="Target workspace directory.")
    p_run.add_argument("--task", required=True, help="Task description for the harness.")
    p_run.add_argument("--mode", choices=["B0", "B1", "B2"], default="B2")
    p_run.add_argument("--model", default=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"))
    p_run.add_argument("--temperature", type=float, default=0.2)
    p_run.add_argument("--max-steps", type=int, default=12)
    p_run.add_argument("--runs-dir", default="runs")
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument("--no-verifier", action="store_true")
    p_run.add_argument("--no-hitl", action="store_true")
    p_run.add_argument("--auto-approve", action="store_true")
    p_run.add_argument("--no-interactive", action="store_true")
    p_run.add_argument("--mock", action="store_true", help="Use offline MockLLMClient.")

    # resume
    p_res = sub.add_parser("resume", help="Resume a checkpointed WAIT_HITL run.")
    p_res.add_argument("run_id_pos", nargs="?", default=None, help="Run ID (optional positional).")
    p_res.add_argument("--run-id", default=None, help="Run ID to resume.")
    grp = p_res.add_mutually_exclusive_group()
    grp.add_argument("--approve", action="store_true", help="Approve pending edit.")
    grp.add_argument("--reject", action="store_true", help="Reject pending edit.")
    p_res.add_argument("--reason", default="", help="Optional decision reason.")
    p_res.add_argument("--runs-dir", default="runs")
    p_res.add_argument("--mock", action="store_true", help="Use offline MockLLMClient.")

    # serve
    p_srv = sub.add_parser("serve", help="Start FastAPI SSE server and single-file HTML trace UI.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--runs-dir", default="runs")
    p_srv.add_argument("--reload", action="store_true")

    # replay
    p_rep = sub.add_parser("replay", help="Replay a recorded run's JSONL trace & summary.")
    p_rep.add_argument("run_id_pos", nargs="?", default=None, help="Run ID (optional positional).")
    p_rep.add_argument("--run-id", default=None, help="Run ID to replay.")
    p_rep.add_argument("--runs-dir", default="runs")
    p_rep.add_argument("--json", action="store_true", help="Print structured JSON output.")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return asyncio.run(_cmd_run_async(args))
    if args.command == "resume":
        return asyncio.run(_cmd_resume_async(args))
    if args.command == "serve":
        return _cmd_serve(args)
    if args.command == "replay":
        return _cmd_replay(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
