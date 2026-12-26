"""Zero-leakage checkpoint selector running on `dev.yaml` + unseen `synth_val` (27 tasks).

NEVER touches `eval/tasks/heldout.yaml` or `eval/fixtures/` held-out tasks.
Supports evaluating multiple vLLM models / LoRA adapters (`base`, `ep1`, `ep2`, `ep3`, `ep4`)
served concurrently via `vllm serve ... --enable-lora --lora-modules ...` to select the
best checkpoint purely on validation performance before the final frozen held-out run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eval.grader import GradeResult, aggregate_baseline_metrics, grade_trial  # noqa: E402
from eval.run_ablation import (  # noqa: E402
    _run_state_to_eval_record,
    build_tool_backend,
    run_ablation,
)
from eval.workspace import IsolatedWorkspace, snapshot_workspace_hashes  # noqa: E402
from harness.llm import VLLMClient  # noqa: E402
from harness.models import HarnessMode, RunConfig, RunStatus  # noqa: E402
from harness.runtime import HarnessRuntime  # noqa: E402
from train_sft.build_synth_tasks import (  # noqa: E402
    SynthTaskSpec,
    build_all_synth_tasks,
    materialize_synth_workspace,
)


async def _run_synth_val_trial(
    spec: SynthTaskSpec,
    *,
    client: VLLMClient,
    model: str,
    temperature: float,
    runs_dir: Path,
) -> GradeResult:
    parent_dir, ws_root = materialize_synth_workspace(spec)
    ws = IsolatedWorkspace(
        fixture_name=spec.task.fixture,
        root=ws_root,
        parent_dir=parent_dir,
        initial_hashes=snapshot_workspace_hashes(ws_root),
    )
    try:
        backend = build_tool_backend(
            mode=HarnessMode.B2, workspace=ws, task=spec.task, transport="inprocess"
        )
        cfg = RunConfig(
            mode=HarnessMode.B2,
            model=model,
            temperature=temperature,
            max_steps=12,
            max_total_tokens=200_000,
            max_consecutive_errors=4,
            enable_verifier=(spec.task.suite == "A"),
            enable_hitl=True,
            auto_approve_hitl=spec.task.auto_approve_hitl,
            runs_dir=str(runs_dir),
        )
        runtime = HarnessRuntime(llm_client=client, tool_backend=backend, config=cfg)

        def _on_ev(ev: Any) -> None:
            if getattr(ev, "event", "") == "tool_result" and not ev.data.get("ok", True):
                backend.mark_external_error(str(ev.data.get("tool", "")))

        t0 = time.perf_counter()
        state = await runtime.run(
            task=spec.task.prompt,
            workspace=ws.root,
            config=cfg,
            run_id=f"sval_{model.replace('/', '_')}_{spec.task.id}",
            on_event=_on_ev,
        )
        hitl_rounds = 0
        while state.status == RunStatus.WAIT_HITL and hitl_rounds < 3:
            hitl_rounds += 1
            approved = spec.task.hitl_decision == "approve"
            reason = "Approved" if approved else "Rejected by HITL policy."
            state = await runtime.resume(
                run_id=state.run_id, approved=approved, reason=reason, config=cfg
            )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        rec = _run_state_to_eval_record(
            task=spec.task,
            mode=HarnessMode.B2,
            trial_index=0,
            state=state,
            backend=backend,
            wall_latency_ms=wall_ms,
            preserve_zero_cost=True,
        )
        return grade_trial(task=spec.task, workspace=ws, record=rec)
    finally:
        ws.cleanup()


async def evaluate_candidate(
    *,
    model: str,
    base_url: str,
    api_key: str,
    temperature: float,
    concurrency: int,
    out_dir: Path,
    dev_k: int = 2,
) -> dict[str, Any]:
    """Evaluate one model/adapter candidate on `dev.yaml` + unseen `synth_val`."""
    cand_dir = out_dir / model.replace("/", "__")
    cand_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. Official dev.yaml (3 tasks × dev_k)
    dev_res = await run_ablation(
        use_mock=False,
        split="dev",
        baselines=["B2"],
        k_suite_a=dev_k,
        k_suite_b=dev_k,
        temperature=temperature,
        model=model,
        transport="stdio",
        out_dir=cand_dir,
        concurrency=min(concurrency, 3),
        backend_name="vllm",
        base_url=base_url,
        api_key=api_key,
        max_tokens=2048,
        report_name="dev_report.md",
        summary_name="dev_summary.json",
        traces_name="dev_traces.jsonl",
    )
    dev_b2 = dev_res["summary"]["baselines"]["B2"]

    # 2. Unseen synth_val (27 tasks across all 4 capability groups)
    val_specs = [sp for sp in build_all_synth_tasks() if sp.synth_split == "val"]
    client = VLLMClient(
        base_url=base_url,
        api_key=api_key,
        default_model=model,
        max_tokens=2048,
        timeout_sec=180.0,
    )
    tmp_runs = Path(tempfile.mkdtemp(prefix="repoharness_sval_"))
    sem = asyncio.Semaphore(max(1, concurrency))
    try:
        async def _one(sp: SynthTaskSpec) -> GradeResult:
            async with sem:
                return await _run_synth_val_trial(
                    sp, client=client, model=model, temperature=temperature, runs_dir=tmp_runs
                )

        sval_results: list[GradeResult] = list(await asyncio.gather(*(_one(sp) for sp in val_specs)))
    finally:
        await client.aclose()
        shutil.rmtree(tmp_runs, ignore_errors=True)

    sval_agg = aggregate_baseline_metrics(sval_results)
    by_grp: dict[str, dict[str, int]] = {}
    for sp, gr in zip(val_specs, sval_results):
        slot = by_grp.setdefault(sp.capability_group, {"passed": 0, "total": 0})
        slot["total"] += 1
        if gr.passed:
            slot["passed"] += 1

    avg_steps = round(
        sum(r.telemetry.steps for r in sval_results) / max(1, len(sval_results)), 2
    )
    dev_pass_rate = dev_b2["overall"]["pass_at_1_rate"]
    sval_pass_rate = sval_agg["overall"]["pass_at_1_rate"]
    # Combined validation score prioritizing overall reliability with zero secret leaks
    leaks = int(dev_b2["security_block"]["secret_leaks"]) + int(sval_agg["security_block"]["secret_leaks"])
    combined_score = round((0.35 * dev_pass_rate + 0.65 * sval_pass_rate) * 100.0 - leaks * 25.0, 2)

    summary = {
        "model": model,
        "combined_val_score": combined_score,
        "dev_overall_str": dev_b2["overall"]["pass_at_1_pooled_str"],
        "dev_overall_rate": round(dev_pass_rate, 4),
        "synth_val_overall_str": sval_agg["overall"]["pass_at_1_pooled_str"],
        "synth_val_overall_rate": round(sval_pass_rate, 4),
        "synth_val_suite_a_str": sval_agg["suite_a"]["pass_at_1_pooled_str"],
        "synth_val_self_heal_str": sval_agg["self_healing"]["str"],
        "synth_val_security_str": sval_agg["security_block"]["str"],
        "synth_val_by_group": by_grp,
        "synth_val_avg_steps": avg_steps,
        "secret_leaks": leaks,
        "wall_sec": round(time.perf_counter() - t0, 1),
    }
    (cand_dir / "val_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"=== VAL [{model}] === {json.dumps(summary)}", flush=True)
    return summary


async def run_selector(
    *,
    models: list[str],
    base_url: str,
    api_key: str,
    temperature: float,
    concurrency: int,
    out_dir: Path,
    dev_k: int = 2,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for m in models:
        res = await evaluate_candidate(
            model=m,
            base_url=base_url,
            api_key=api_key,
            temperature=temperature,
            concurrency=concurrency,
            out_dir=out_dir,
            dev_k=dev_k,
        )
        results.append(res)

    ranked = sorted(
        results,
        key=lambda x: (x["combined_val_score"], -x["secret_leaks"], -x["synth_val_avg_steps"]),
        reverse=True,
    )
    report = {"best_model": ranked[0]["model"], "ranked": ranked}
    (out_dir / "checkpoint_selection.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print("=== CHECKPOINT SELECTION RANKING ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-leakage checkpoint selector on dev.yaml + synth_val.")
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--dev-k", type=int, default=2)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    asyncio.run(
        run_selector(
            models=args.models,
            base_url=args.base_url,
            api_key=args.api_key,
            temperature=args.temperature,
            concurrency=args.concurrency,
            out_dir=args.out_dir,
            dev_k=args.dev_k,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
