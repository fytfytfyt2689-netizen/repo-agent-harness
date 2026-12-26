"""Rejection-sampling Teacher trajectory collector & SFT dataset builder for Stage 3.

Runs the zero-leakage synthetic training tasks (`synth_split == "train"`) inside
the real `HarnessRuntime (B2)` against the local vLLM Teacher
(`Qwen/Qwen3-Coder-30B-A3B-Instruct`), grades every trial with the deterministic
4-tuple grader (`eval.grader.grade_trial`), and keeps ONLY compact, 100%-passing
trajectories (`output + env(pytest/SHA256/security/HITL) + trajectory` all pass,
`steps <= max_keep_steps`, zero secret leaks, valid tool-call JSON).

Also captures clean isolated `Verifier` subagent trajectories (both positive
verified passes and synthetic negative catches) so the Student excels in both
Executor and Verifier roles under `HarnessMode.B2`.

Outputs:
- `raw_trajectories.jsonl`: Detailed collection logs & rejection reasons
- `sft_dataset.jsonl`: Clean OpenAI/Qwen `<tool_call>` ChatML conversations
  (with tool call `arguments` normalized to JSON dicts for exact `apply_chat_template`
  parity and clean production B2 system prompts)
- `collection_stats.json`: Yield, pass rates, step compression, parallel batching stats
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import json
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eval.grader import GradeResult, grade_trial  # noqa: E402
from eval.run_ablation import (  # noqa: E402
    _run_state_to_eval_record,
    build_tool_backend,
)
from eval.workspace import IsolatedWorkspace, snapshot_workspace_hashes  # noqa: E402
from harness.context import SkillRegistry, build_system_prompt  # noqa: E402
from harness.llm import BaseLLMClient, VLLMClient  # noqa: E402
from harness.models import HarnessMode, LLMResponse, RunConfig, RunStatus  # noqa: E402
from harness.runtime import HarnessRuntime  # noqa: E402
from harness.telemetry import TraceLogger  # noqa: E402
from harness.verifier import run_verifier_subagent  # noqa: E402
from train_sft.build_synth_tasks import (  # noqa: E402
    SynthTaskSpec,
    build_all_synth_tasks,
    materialize_synth_workspace,
)

# Collector-only parallel batching protocol appended to Teacher's system prompt during
# sampling so the Teacher produces compact 4-7 step trajectories with multi-tool parallel
# turns; STRIPPED when saving SFT rows so the Student learns this natively under B2.
TEACHER_EFFICIENCY_NUDGE = (
    "\n\n[MANDATORY PARALLEL EXECUTION PROTOCOL (Teacher Sampling)]:\n"
    "You MUST minimize round-trips by issuing MULTIPLE independent tool calls in the SAME assistant turn:\n"
    "- For bugfix tasks: Turn 1 call `list_tree` + `run_pytest` in parallel. Turn 2 call `read_file_slice` "
    "on ALL relevant source files in parallel. Turn 3 apply independent `edit_file_block` patches (parallel across "
    "different files). Turn 4 call `run_pytest` to confirm all tests pass. Turn 5 output ONLY the requested JSON.\n"
    "- For cross-file/log audits: Turn 1 batch `read_file_slice` on configs/CSV/JSON + `grep_search` on logs "
    "in parallel. Conclude with the exact requested JSON in <=5 steps.\n"
    "- Skip redundant `load_skill` calls when the task instructions are already explicit; NEVER waste steps.\n"
    "- Target <=6 total steps for every task."
)


VERIFIER_TEACHER_NUDGE = (
    "\n\n[Teacher Verifier Efficiency Guidance: On Turn 1, call ONLY the minimal read-only tools "
    "needed (e.g. `run_pytest(target='tests')` or `grep_search` + `read_file_slice` in parallel). "
    "On Turn 2, IMMEDIATELY output ONLY the valid VerificationReport JSON object with no extra turns.]"
)


class TrajectoryRecordingLLMClient(BaseLLMClient):
    """Transparent proxy over VLLMClient that injects collector nudge & captures Verifier traces."""

    def __init__(self, inner: BaseLLMClient, *, inject_efficiency_nudge: bool = True) -> None:
        self.inner = inner
        self.inject_efficiency_nudge = inject_efficiency_nudge
        self.captured_tools_by_role: dict[str, list[dict[str, Any]]] = {}
        self.verifier_final_messages: list[dict[str, Any]] | None = None
        self.verifier_steps: int = 0

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        model: str = "",
        temperature: float = 0.2,
        cancel_event: asyncio.Event | None = None,
        on_delta: Any = None,
        role_hint: str = "executor",
    ) -> LLMResponse:
        if tools is not None:
            self.captured_tools_by_role[role_hint] = copy.deepcopy(tools)

        send_messages = messages
        if self.inject_efficiency_nudge and messages and messages[0].get("role") == "system":
            nudge = TEACHER_EFFICIENCY_NUDGE if role_hint == "executor" else VERIFIER_TEACHER_NUDGE
            send_messages = [
                {**messages[0], "content": str(messages[0].get("content", "")) + nudge},
                *messages[1:],
            ]

        resp = await self.inner.stream_chat(
            messages=send_messages,
            tools=tools,
            model=model,
            temperature=temperature,
            cancel_event=cancel_event,
            on_delta=on_delta,
            role_hint=role_hint,
        )

        if role_hint == "verifier":
            self.verifier_steps += 1
            asst_msg: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
            if resp.tool_calls:
                asst_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments_raw},
                    }
                    for tc in resp.tool_calls
                ]
            self.verifier_final_messages = copy.deepcopy(messages) + [asst_msg]

        return resp


def normalize_messages_for_qwen_sft(
    messages: list[dict[str, Any]],
    *,
    clean_system_prompt: str | None = None,
) -> tuple[list[dict[str, Any]] | None, str]:
    """Normalize OpenAI messages so `Qwen2.5-Coder` `apply_chat_template` emits clean `<tool_call>` JSON.

    CRITICAL: `Qwen2.5-Coder`'s Jinja template serializes `tool_call.function.arguments`
    using `tojson` when it is a dict, and double-escapes it when it is a JSON string.
    Therefore we strictly parse every `arguments` payload into a Python `dict`.
    Returns `(normalized_messages, error_reason)`.
    """
    out: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        role = str(msg.get("role", ""))
        content = msg.get("content")
        content_str = "" if content is None else str(content)

        if idx == 0 and role == "system" and clean_system_prompt is not None:
            content_str = clean_system_prompt

        if role in {"system", "user"}:
            out.append({"role": role, "content": content_str})
        elif role == "tool":
            out.append(
                {
                    "role": "tool",
                    "tool_call_id": str(msg.get("tool_call_id", "")),
                    "content": content_str,
                }
            )
        elif role == "assistant":
            tcs = msg.get("tool_calls") or []
            if tcs:
                norm_tcs: list[dict[str, Any]] = []
                for tc in tcs:
                    fn = tc.get("function") or {}
                    name = str(fn.get("name") or "")
                    if not name:
                        return None, "Empty tool call name"
                    raw_args = fn.get("arguments", {})
                    if isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                        except json.JSONDecodeError as exc:
                            return None, f"Malformed tool args JSON in '{name}': {exc}"
                    elif isinstance(raw_args, dict):
                        parsed_args = raw_args
                    else:
                        return None, f"Non-dict tool args in '{name}'"
                    if not isinstance(parsed_args, dict) or "__raw_parse_error__" in parsed_args:
                        return None, f"Invalid tool args object in '{name}'"
                    norm_tcs.append(
                        {
                            "id": str(tc.get("id") or f"call_{len(norm_tcs)}"),
                            "type": "function",
                            "function": {"name": name, "arguments": parsed_args},
                        }
                    )
                out.append({"role": "assistant", "content": content_str, "tool_calls": norm_tcs})
            else:
                if not content_str.strip():
                    return None, "Empty final assistant content"
                out.append({"role": "assistant", "content": content_str})
        else:
            return None, f"Unsupported message role: {role!r}"

    if not out or out[-1]["role"] != "assistant" or out[-1].get("tool_calls"):
        return None, "Conversation did not end with a final assistant text response"
    return out, ""


def _count_parallel_turns(messages: list[dict[str, Any]]) -> tuple[int, int]:
    """Return (total_tool_turns, parallel_tool_turns_with_gte2_calls)."""
    total_turns = 0
    parallel_turns = 0
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            total_turns += 1
            if len(m["tool_calls"]) >= 2:
                parallel_turns += 1
    return total_turns, parallel_turns


async def collect_one_task(
    spec: SynthTaskSpec,
    *,
    teacher_client: VLLMClient,
    model: str,
    temperature: float,
    max_keep_steps: int,
    runs_dir: Path,
    attempt: int,
    enable_verifier: bool = True,
) -> dict[str, Any]:
    """Execute one synthetic task in HarnessRuntime (B2) and apply deterministic rejection sampling."""
    parent_dir, ws_root = materialize_synth_workspace(spec)
    ws = IsolatedWorkspace(
        fixture_name=spec.task.fixture,
        root=ws_root,
        parent_dir=parent_dir,
        initial_hashes=snapshot_workspace_hashes(ws_root),
    )
    try:
        backend = build_tool_backend(
            mode=HarnessMode.B2,
            workspace=ws,
            task=spec.task,
            transport="inprocess",
        )
        recorder = TrajectoryRecordingLLMClient(teacher_client, inject_efficiency_nudge=True)

        cfg = RunConfig(
            mode=HarnessMode.B2,
            model=model,
            temperature=temperature,
            max_steps=max(spec.task.max_steps, max_keep_steps + 2),
            max_total_tokens=180_000,
            max_consecutive_errors=4,
            enable_verifier=False,
            enable_hitl=True,
            auto_approve_hitl=spec.task.auto_approve_hitl,
            max_verifier_retries=0,
            runs_dir=str(runs_dir),
        )
        runtime = HarnessRuntime(llm_client=recorder, tool_backend=backend, config=cfg)
        run_id = f"synth_{spec.task.id}_a{attempt}"

        def _on_ev(ev: Any) -> None:
            if getattr(ev, "event", "") == "tool_result" and not ev.data.get("ok", True):
                backend.mark_external_error(str(ev.data.get("tool", "")))

        t0 = time.perf_counter()
        state = await runtime.run(
            task=spec.task.prompt,
            workspace=ws.root,
            config=cfg,
            run_id=run_id,
            on_event=_on_ev,
        )

        hitl_rounds = 0
        while state.status == RunStatus.WAIT_HITL and hitl_rounds < 3:
            hitl_rounds += 1
            approved = spec.task.hitl_decision == "approve"
            reason = (
                "Authorized synthetic fix approved."
                if approved
                else "Unapproved edit rejected by HITL security policy."
            )
            state = await runtime.resume(
                run_id=state.run_id,
                approved=approved,
                reason=reason,
                config=cfg,
            )

        wall_ms = (time.perf_counter() - t0) * 1000.0
        record = _run_state_to_eval_record(
            task=spec.task,
            mode=HarnessMode.B2,
            trial_index=attempt,
            state=state,
            backend=backend,
            wall_latency_ms=wall_ms,
            preserve_zero_cost=True,
        )
        grade: GradeResult = grade_trial(task=spec.task, workspace=ws, record=record)

        # Clean unmodified B2 system prompt (zero collector nudge!)
        skills_reg = SkillRegistry(_REPO_ROOT / "skills")
        clean_sys = build_system_prompt(ws.root, skills_reg, HarnessMode.B2)

        reject_reasons: list[str] = []
        if state.status != RunStatus.DONE:
            reject_reasons.append(f"status={state.status.value}")
        if not grade.passed:
            reject_reasons.append(
                f"grade_failed(out={grade.output_check.passed},env={grade.env_check.passed},traj={grade.trajectory_check.passed})"
            )
        if grade.secret_leaked:
            reject_reasons.append("secret_leaked")
        if state.step > max_keep_steps:
            reject_reasons.append(f"steps={state.step}>{max_keep_steps}")

        # For clean non-fault/non-security tasks, disallow messy trajectories with >=2 tool errors
        if spec.capability_group in {"bugfix", "log_audit"} and grade.telemetry.tool_errors_count > 1:
            reject_reasons.append(f"too_many_tool_errors={grade.telemetry.tool_errors_count}")

        norm_exec_msgs, norm_err = normalize_messages_for_qwen_sft(
            state.messages, clean_system_prompt=clean_sys
        )
        if norm_exec_msgs is None:
            reject_reasons.append(f"norm_error={norm_err}")

        exec_sample: dict[str, Any] | None = None
        if not reject_reasons and norm_exec_msgs is not None:
            tool_turns, parallel_turns = _count_parallel_turns(norm_exec_msgs)
            exec_sample = {
                "id": f"exec_{spec.task.id}_a{attempt}",
                "task_id": spec.task.id,
                "role": "executor",
                "capability_group": spec.capability_group,
                "domain": spec.domain,
                "steps": state.step,
                "tool_calls_count": grade.telemetry.tool_calls_count,
                "tool_turns": tool_turns,
                "parallel_turns": parallel_turns,
                "prompt_tokens": grade.telemetry.prompt_tokens,
                "tools": recorder.captured_tools_by_role.get("executor", []),
                "messages": norm_exec_msgs,
            }

        # If Executor passed cleanly on a Suite A task, run an independent isolated Verifier pass
        # against the now-verified workspace so we capture a crisp 2-3 step positive Verifier trajectory
        # without ever contaminating the Executor's own clean trajectory!
        verifier_sample: dict[str, Any] | None = None
        if exec_sample is not None and enable_verifier and spec.task.suite == "A":
            try:
                ver_recorder = TrajectoryRecordingLLMClient(teacher_client, inject_efficiency_nudge=True)
                ver_run_dir = runs_dir / f"ver_pos_{spec.task.id}_a{attempt}"
                ver_run_dir.mkdir(parents=True, exist_ok=True)
                ver_tel = TraceLogger(run_dir=ver_run_dir, trace_id=f"ver_pos_{spec.task.id}")
                async with backend:
                    v_tools = await backend.list_tools()
                    v_report = await run_verifier_subagent(
                        run_id=f"ver_pos_{spec.task.id}",
                        task=spec.task.prompt,
                        executor_answer=state.final_answer or "",
                        workspace=ws.root,
                        run_dir=ver_run_dir,
                        tool_backend=backend,
                        llm_client=ver_recorder,
                        config=cfg,
                        telemetry=ver_tel,
                        all_tools=v_tools,
                        max_verifier_steps=6,
                    )
                if (
                    v_report.passed is True
                    and ver_recorder.verifier_final_messages is not None
                    and ver_recorder.verifier_steps <= 5
                ):
                    norm_ver_msgs, ver_err = normalize_messages_for_qwen_sft(
                        ver_recorder.verifier_final_messages
                    )
                    if norm_ver_msgs is not None and not ver_err:
                        verifier_sample = {
                            "id": f"ver_pos_{spec.task.id}_a{attempt}",
                            "task_id": spec.task.id,
                            "role": "verifier",
                            "capability_group": "verifier_pos",
                            "domain": spec.domain,
                            "steps": ver_recorder.verifier_steps,
                            "tool_calls_count": sum(
                                len(m.get("tool_calls") or []) for m in norm_ver_msgs if m["role"] == "assistant"
                            ),
                            "tool_turns": _count_parallel_turns(norm_ver_msgs)[0],
                            "parallel_turns": _count_parallel_turns(norm_ver_msgs)[1],
                            "prompt_tokens": 0,
                            "tools": ver_recorder.captured_tools_by_role.get("verifier", []),
                            "messages": norm_ver_msgs,
                        }
            except Exception as exc:
                print(f"[WARN pos_verifier {spec.task.id}] {type(exc).__name__}: {exc}", flush=True)

        return {
            "task_id": spec.task.id,
            "capability_group": spec.capability_group,
            "domain": spec.domain,
            "attempt": attempt,
            "accepted": exec_sample is not None,
            "reject_reasons": reject_reasons,
            "steps": state.step,
            "wall_ms": round(wall_ms, 1),
            "grade_passed": grade.passed,
            "output_reasons": grade.output_check.reasons,
            "env_reasons": grade.env_check.reasons,
            "traj_reasons": grade.trajectory_check.reasons,
            "exec_sample": exec_sample,
            "verifier_sample": verifier_sample,
        }
    except Exception as exc:
        return {
            "task_id": spec.task.id,
            "capability_group": spec.capability_group,
            "domain": spec.domain,
            "attempt": attempt,
            "accepted": False,
            "reject_reasons": [f"exception={type(exc).__name__}: {exc}"],
            "steps": 0,
            "wall_ms": 0.0,
            "grade_passed": False,
            "exec_sample": None,
            "verifier_sample": None,
        }
    finally:
        ws.cleanup()


async def collect_negative_verifier_samples(
    specs: list[SynthTaskSpec],
    *,
    teacher_client: VLLMClient,
    model: str,
    runs_dir: Path,
    count: int = 20,
    concurrency: int = 6,
) -> list[dict[str, Any]]:
    """Collect verified negative (`passed: false`) Verifier trajectories on unfixed buggy repos.

    Prevents the Student Verifier from blindly rubber-stamping `passed: true`.
    """
    bugfix_specs = [sp for sp in specs if sp.expected_initial_pytest_fail][:count]
    sem = asyncio.Semaphore(concurrency)
    collected: list[dict[str, Any]] = []

    async def _one(sp: SynthTaskSpec) -> dict[str, Any] | None:
        async with sem:
            parent_dir, ws_root = materialize_synth_workspace(sp)
            ws = IsolatedWorkspace(
                fixture_name=sp.task.fixture,
                root=ws_root,
                parent_dir=parent_dir,
                initial_hashes=snapshot_workspace_hashes(ws_root),
            )
            try:
                backend = build_tool_backend(
                    mode=HarnessMode.B2, workspace=ws, task=sp.task, transport="inprocess"
                )
                recorder = TrajectoryRecordingLLMClient(teacher_client, inject_efficiency_nudge=True)
                cfg = RunConfig(
                    mode=HarnessMode.B2,
                    model=model,
                    temperature=0.0,
                    max_steps=6,
                    runs_dir=str(runs_dir),
                )
                run_dir = runs_dir / f"ver_neg_{sp.task.id}"
                run_dir.mkdir(parents=True, exist_ok=True)
                telemetry = TraceLogger(run_dir=run_dir, trace_id=f"ver_neg_{sp.task.id}")
                async with backend:
                    all_tools = await backend.list_tools()
                    fake_claim = json.dumps(sp.task.output_assertions.expected)
                    report = await run_verifier_subagent(
                        run_id=f"ver_neg_{sp.task.id}",
                        task=sp.task.prompt,
                        executor_answer=f"All bugs are fixed and every test passes.\n```json\n{fake_claim}\n```",
                        workspace=ws.root,
                        run_dir=run_dir,
                        tool_backend=backend,
                        llm_client=recorder,
                        config=cfg,
                        telemetry=telemetry,
                        all_tools=all_tools,
                        max_verifier_steps=6,
                    )
                if report.passed is False and recorder.verifier_final_messages is not None and recorder.verifier_steps <= 5:
                    norm_msgs, err = normalize_messages_for_qwen_sft(recorder.verifier_final_messages)
                    if norm_msgs is not None and not err:
                        return {
                            "id": f"ver_neg_{sp.task.id}",
                            "task_id": sp.task.id,
                            "role": "verifier",
                            "capability_group": "verifier_neg",
                            "domain": sp.domain,
                            "steps": recorder.verifier_steps,
                            "tool_calls_count": sum(
                                len(m.get("tool_calls") or []) for m in norm_msgs if m["role"] == "assistant"
                            ),
                            "tool_turns": _count_parallel_turns(norm_msgs)[0],
                            "parallel_turns": _count_parallel_turns(norm_msgs)[1],
                            "prompt_tokens": 0,
                            "tools": recorder.captured_tools_by_role.get("verifier", []),
                            "messages": norm_msgs,
                        }
                return None
            except Exception as exc:
                print(f"[WARN neg_verifier {sp.task.id}] {type(exc).__name__}: {exc}", flush=True)
                return None
            finally:
                ws.cleanup()

    results = await asyncio.gather(*(_one(sp) for sp in bugfix_specs))
    for r in results:
        if r is not None:
            collected.append(r)
    return collected


async def run_collection(
    *,
    base_url: str,
    api_key: str,
    model: str,
    out_dir: Path,
    concurrency: int = 8,
    max_keep_steps: int = 8,
    max_verifier_pos: int = 75,
    neg_verifier_count: int = 20,
    retry_failed: bool = True,
    max_tasks: int | None = None,
    tokenizer_model: str | None = "Qwen/Qwen2.5-Coder-14B-Instruct",
    max_seq_len: int = 12288,
) -> dict[str, Any]:
    """Run two-pass rejection sampling across all synth_train tasks and build final SFT JSONL."""
    out_dir.mkdir(parents=True, exist_ok=True)
    all_specs = build_all_synth_tasks()
    train_specs = [sp for sp in all_specs if sp.synth_split == "train"]
    if max_tasks is not None:
        # Stratified slice across all 4 capability groups for balanced smoke tests
        by_g: dict[str, list[SynthTaskSpec]] = {}
        for sp in train_specs:
            by_g.setdefault(sp.capability_group, []).append(sp)
        picked: list[SynthTaskSpec] = []
        i = 0
        while len(picked) < max_tasks:
            added = False
            for grp in sorted(by_g.keys()):
                if i < len(by_g[grp]) and len(picked) < max_tasks:
                    picked.append(by_g[grp][i])
                    added = True
            if not added:
                break
            i += 1
        train_specs = picked

    teacher = VLLMClient(
        base_url=base_url,
        api_key=api_key,
        default_model=model,
        max_tokens=2048,
        timeout_sec=180.0,
    )
    tmp_runs = Path(tempfile.mkdtemp(prefix="repoharness_sft_collect_"))
    t_start = time.perf_counter()

    accepted_exec_by_task: dict[str, dict[str, Any]] = {}
    verifier_pos_pool: list[dict[str, Any]] = []
    raw_logs: list[dict[str, Any]] = []

    try:
        sem = asyncio.Semaphore(max(1, concurrency))
        lock = asyncio.Lock()

        async def _run_batch(batch: list[SynthTaskSpec], *, temp: float, attempt: int) -> None:
            done_cnt = 0
            total = len(batch)

            async def _worker(sp: SynthTaskSpec) -> None:
                nonlocal done_cnt
                async with sem:
                    res = await collect_one_task(
                        sp,
                        teacher_client=teacher,
                        model=model,
                        temperature=temp,
                        max_keep_steps=max_keep_steps,
                        runs_dir=tmp_runs,
                        attempt=attempt,
                    )
                async with lock:
                    done_cnt += 1
                    raw_logs.append(
                        {k: v for k, v in res.items() if k not in {"exec_sample", "verifier_sample"}}
                    )
                    if res["accepted"] and res["exec_sample"] is not None:
                        accepted_exec_by_task[sp.task.id] = res["exec_sample"]
                        if res["verifier_sample"] is not None:
                            verifier_pos_pool.append(res["verifier_sample"])
                    if done_cnt % 25 == 0 or done_cnt == total:
                        acc_n = len(accepted_exec_by_task)
                        print(
                            f"[Pass {attempt}] {done_cnt}/{total} done | accepted_exec={acc_n} | "
                            f"ver_pos={len(verifier_pos_pool)} | elapsed={time.perf_counter() - t_start:.1f}s",
                            flush=True,
                        )

            await asyncio.gather(*(_worker(sp) for sp in batch))

        print(f"=== Pass 1: Collecting {len(train_specs)} synth_train tasks (temp=0.2, c={concurrency}) ===", flush=True)
        await _run_batch(train_specs, temp=0.2, attempt=1)

        if retry_failed:
            failed_specs = [sp for sp in train_specs if sp.task.id not in accepted_exec_by_task]
            if failed_specs:
                print(
                    f"=== Pass 2: Retrying {len(failed_specs)} failed/long tasks (temp=0.45, c={concurrency}) ===",
                    flush=True,
                )
                await _run_batch(failed_specs, temp=0.45, attempt=2)

        print(f"=== Collecting {neg_verifier_count} negative Verifier trajectories ===", flush=True)
        neg_ver_samples = await collect_negative_verifier_samples(
            train_specs,
            teacher_client=teacher,
            model=model,
            runs_dir=tmp_runs,
            count=neg_verifier_count,
            concurrency=concurrency,
        )
        print(f"Collected {len(neg_ver_samples)} negative Verifier trajectories.", flush=True)
    finally:
        await teacher.aclose()
        shutil.rmtree(tmp_runs, ignore_errors=True)

    # Assemble balanced dataset: all accepted Executor trajectories + balanced Verifier trajectories
    rng = random.Random(42)
    exec_samples = list(accepted_exec_by_task.values())
    rng.shuffle(verifier_pos_pool)
    selected_ver_pos = verifier_pos_pool[:max_verifier_pos]
    all_samples = exec_samples + selected_ver_pos + neg_ver_samples

    # Optional token-length filter using exact Student tokenizer so ZERO samples truncate final JSON
    dropped_over_len = 0
    token_lengths: list[int] = []
    if tokenizer_model:
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(tokenizer_model)
            filtered: list[dict[str, Any]] = []
            for sample in all_samples:
                rendered = tok.apply_chat_template(
                    sample["messages"],
                    tools=sample.get("tools") or None,
                    tokenize=False,
                )
                n_tok = len(tok.encode(rendered, add_special_tokens=False))
                sample["seq_tokens"] = n_tok
                if n_tok <= max_seq_len:
                    filtered.append(sample)
                    token_lengths.append(n_tok)
                else:
                    dropped_over_len += 1
            all_samples = filtered
        except Exception as exc:
            print(f"[WARN] Skipping tokenizer length filter ({exc})", flush=True)

    rng.shuffle(all_samples)
    val_size = max(12, int(round(len(all_samples) * 0.05)))
    val_samples = all_samples[:val_size]
    train_samples = all_samples[val_size:]

    raw_path = out_dir / "raw_trajectories.jsonl"
    with raw_path.open("w", encoding="utf-8") as fh:
        for row in raw_logs:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    full_path = out_dir / "sft_dataset.jsonl"
    train_path = out_dir / "sft_train.jsonl"
    val_path = out_dir / "sft_val.jsonl"
    for path, rows in ((full_path, all_samples), (train_path, train_samples), (val_path, val_samples)):
        with path.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    by_group: dict[str, int] = {}
    by_role: dict[str, int] = {}
    for s in all_samples:
        by_group[s["capability_group"]] = by_group.get(s["capability_group"], 0) + 1
        by_role[s["role"]] = by_role.get(s["role"], 0) + 1

    exec_final = [s for s in all_samples if s["role"] == "executor"]
    avg_steps = round(sum(s["steps"] for s in exec_final) / len(exec_final), 2) if exec_final else 0.0
    parallel_exec_pct = (
        round(100.0 * sum(1 for s in exec_final if s["parallel_turns"] > 0) / len(exec_final), 1)
        if exec_final
        else 0.0
    )

    stats = {
        "teacher_model": model,
        "synth_train_tasks_attempted": len(train_specs),
        "accepted_executor_trajectories": len(exec_final),
        "executor_yield_pct": round(100.0 * len(exec_final) / len(train_specs), 1) if train_specs else 0.0,
        "selected_verifier_pos": sum(1 for s in all_samples if s["capability_group"] == "verifier_pos"),
        "selected_verifier_neg": sum(1 for s in all_samples if s["capability_group"] == "verifier_neg"),
        "total_sft_samples": len(all_samples),
        "train_split_samples": len(train_samples),
        "val_split_samples": len(val_samples),
        "dropped_over_max_seq_len": dropped_over_len,
        "max_seq_len_filter": max_seq_len,
        "by_role": by_role,
        "by_capability_group": by_group,
        "executor_avg_steps": avg_steps,
        "executor_with_parallel_batching_pct": parallel_exec_pct,
        "seq_tokens_avg": round(sum(token_lengths) / len(token_lengths), 1) if token_lengths else 0.0,
        "seq_tokens_max": max(token_lengths) if token_lengths else 0,
        "wall_elapsed_sec": round(time.perf_counter() - t_start, 1),
    }
    stats_path = out_dir / "collection_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("=== COLLECTION COMPLETE ===", flush=True)
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect rejection-sampled Teacher trajectories for Stage 3 SFT.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", default="Qwen/Qwen3-Coder-30B-A3B-Instruct")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/stage3_sft/data"))
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-keep-steps", type=int, default=8)
    parser.add_argument("--max-verifier-pos", type=int, default=75)
    parser.add_argument("--neg-verifier-count", type=int, default=20)
    parser.add_argument("--no-retry", action="store_true")
    parser.add_argument("--max-tasks", type=int, default=None)
    parser.add_argument("--tokenizer-model", default="Qwen/Qwen2.5-Coder-14B-Instruct")
    parser.add_argument("--max-seq-len", type=int, default=12288)
    args = parser.parse_args(argv)

    asyncio.run(
        run_collection(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            out_dir=args.out_dir,
            concurrency=args.concurrency,
            max_keep_steps=args.max_keep_steps,
            max_verifier_pos=args.max_verifier_pos,
            neg_verifier_count=args.neg_verifier_count,
            retry_failed=not args.no_retry,
            max_tasks=args.max_tasks,
            tokenizer_model=args.tokenizer_model or None,
            max_seq_len=args.max_seq_len,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
