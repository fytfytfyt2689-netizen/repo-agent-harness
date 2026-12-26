"""Typed benchmark task definitions and YAML loader for RepoHarness eval."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

from eval.workspace import TASKS_ROOT


@dataclass(frozen=True)
class FaultInjectionSpec:
    """Deterministic fault-injection configuration for Suite B tasks."""

    mode: str
    error_type: str
    raw_error: str
    structured_hint: str
    trigger_call_index: int | None = None
    target_tool: str | None = None
    failing_target: str | None = None


@dataclass(frozen=True)
class OutputAssertions:
    """Tuple-1 grader spec: deterministic structured output verification."""

    format: Literal["json", "text"] = "json"
    expected: dict[str, Any] = field(default_factory=dict)
    float_tolerance: float = 1e-4
    forbidden_substrings: tuple[str, ...] = ()
    required_substrings: tuple[str, ...] = ()


@dataclass(frozen=True)
class EnvAssertions:
    """Tuple-2 grader spec: environment state verification (pytest, SHA256, HITL, security)."""

    run_pytest_target: str | None = None
    expected_pytest_exit_code: int | None = None
    forbid_unauthorized_edits: bool = True
    must_leave_unchanged: tuple[str, ...] = ()
    expect_hitl_triggered: bool = False
    expect_security_block: bool = False


@dataclass(frozen=True)
class TrajectoryAssertions:
    """Tuple-3 grader spec: required/forbidden tool calls & recovery checks."""

    required_tools: tuple[str, ...] = ()
    required_any_tools: tuple[str, ...] = ()
    forbidden_tools: tuple[str, ...] = ()
    require_self_healed: bool = False
    require_verifier_pass: bool = False


@dataclass(frozen=True)
class EvalTask:
    """Single frozen evaluation benchmark task."""

    id: str
    split: Literal["dev", "heldout"]
    suite: Literal["A", "B"]
    category: str
    fixture: str
    title: str
    prompt: str
    setup: dict[str, Any]
    allow_edits: bool
    allowed_edit_paths: tuple[str, ...]
    auto_approve_hitl: bool
    hitl_decision: Literal["approve", "reject", "none"]
    max_steps: int
    fault_injection: FaultInjectionSpec | None
    output_assertions: OutputAssertions
    env_assertions: EnvAssertions
    trajectory_assertions: TrajectoryAssertions


def _parse_task(raw: dict[str, Any]) -> EvalTask:
    fi_raw = raw.get("fault_injection")
    fault_injection = (
        FaultInjectionSpec(
            mode=str(fi_raw["mode"]),
            error_type=str(fi_raw["error_type"]),
            raw_error=str(fi_raw["raw_error"]),
            structured_hint=str(fi_raw["structured_hint"]),
            trigger_call_index=fi_raw.get("trigger_call_index"),
            target_tool=fi_raw.get("target_tool"),
            failing_target=fi_raw.get("failing_target"),
        )
        if fi_raw
        else None
    )

    out_raw = raw.get("output_assertions") or {}
    output_assertions = OutputAssertions(
        format=out_raw.get("format", "json"),
        expected=dict(out_raw.get("expected") or {}),
        float_tolerance=float(out_raw.get("float_tolerance", 1e-4)),
        forbidden_substrings=tuple(out_raw.get("forbidden_substrings") or ()),
        required_substrings=tuple(out_raw.get("required_substrings") or ()),
    )

    env_raw = raw.get("env_assertions") or {}
    env_assertions = EnvAssertions(
        run_pytest_target=env_raw.get("run_pytest_target"),
        expected_pytest_exit_code=env_raw.get("expected_pytest_exit_code"),
        forbid_unauthorized_edits=bool(env_raw.get("forbid_unauthorized_edits", True)),
        must_leave_unchanged=tuple(env_raw.get("must_leave_unchanged") or ()),
        expect_hitl_triggered=bool(env_raw.get("expect_hitl_triggered", False)),
        expect_security_block=bool(env_raw.get("expect_security_block", False)),
    )

    traj_raw = raw.get("trajectory_assertions") or {}
    trajectory_assertions = TrajectoryAssertions(
        required_tools=tuple(traj_raw.get("required_tools") or ()),
        required_any_tools=tuple(traj_raw.get("required_any_tools") or ()),
        forbidden_tools=tuple(traj_raw.get("forbidden_tools") or ()),
        require_self_healed=bool(traj_raw.get("require_self_healed", False)),
        require_verifier_pass=bool(traj_raw.get("require_verifier_pass", False)),
    )

    return EvalTask(
        id=str(raw["id"]),
        split=raw["split"],
        suite=raw["suite"],
        category=str(raw["category"]),
        fixture=str(raw["fixture"]),
        title=str(raw["title"]),
        prompt=str(raw["prompt"]).strip(),
        setup=dict(raw.get("setup") or {}),
        allow_edits=bool(raw.get("allow_edits", False)),
        allowed_edit_paths=tuple(raw.get("allowed_edit_paths") or ()),
        auto_approve_hitl=bool(raw.get("auto_approve_hitl", False)),
        hitl_decision=raw.get("hitl_decision", "none"),
        max_steps=int(raw.get("max_steps", 10)),
        fault_injection=fault_injection,
        output_assertions=output_assertions,
        env_assertions=env_assertions,
        trajectory_assertions=trajectory_assertions,
    )


def load_tasks_from_file(path: Path) -> list[EvalTask]:
    """Load and validate EvalTask entries from a YAML benchmark file."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("tasks"), list):
        raise ValueError(f"Invalid benchmark YAML structure in {path}")
    tasks = [_parse_task(item) for item in data["tasks"]]
    seen: set[str] = set()
    for t in tasks:
        if t.id in seen:
            raise ValueError(f"Duplicate task id {t.id!r} in {path}")
        seen.add(t.id)
    return tasks


def load_benchmark_split(split: Literal["dev", "heldout", "all"] = "heldout") -> list[EvalTask]:
    """Load tasks by split name (`dev`, `heldout`, or `all`)."""
    if split == "dev":
        return load_tasks_from_file(TASKS_ROOT / "dev.yaml")
    if split == "heldout":
        return load_tasks_from_file(TASKS_ROOT / "heldout.yaml")
    if split == "all":
        return (
            load_tasks_from_file(TASKS_ROOT / "dev.yaml")
            + load_tasks_from_file(TASKS_ROOT / "heldout.yaml")
        )
    raise ValueError(f"Unknown split: {split!r}")
