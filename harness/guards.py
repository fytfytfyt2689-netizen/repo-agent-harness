from __future__ import annotations

import hashlib
import json
from collections import deque
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from harness.models import HarnessMode


class ListTreeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rel_path: str = Field(default=".", description="Workspace-relative directory path.")
    max_depth: int = Field(default=3, ge=1, le=6)
    max_entries: int = Field(default=200, ge=1, le=500)


class GrepSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pattern: str = Field(min_length=1, description="Regex or literal pattern to search.")
    rel_path: str = Field(default=".", description="Workspace-relative file or directory.")
    max_matches: int = Field(default=50, ge=1, le=200)


class ReadFileSliceArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1, description="Workspace-relative file path.")
    start_line: int = Field(default=1, ge=1)
    end_line: int = Field(default=150, ge=1)

    @model_validator(mode="after")
    def _check_range(self) -> "ReadFileSliceArgs":
        if self.end_line < self.start_line:
            raise ValueError(
                f"end_line ({self.end_line}) must be >= start_line ({self.start_line})."
            )
        return self


class RunPytestArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: str = Field(default="tests", min_length=1)
    timeout_sec: int = Field(default=30, ge=1, le=120)


class EditFileBlockArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1)
    old_str: str = Field(min_length=1)
    new_str: str
    dry_run: bool = False


class LoadSkillArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, description="Skill name from the available skills index.")


class ReadArtifactSliceArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    artifact_id: str = Field(min_length=1)
    start_line: int = Field(default=1, ge=1)
    end_line: int = Field(default=100, ge=1)

    @model_validator(mode="after")
    def _check_range(self) -> "ReadArtifactSliceArgs":
        if self.end_line < self.start_line:
            raise ValueError(
                f"end_line ({self.end_line}) must be >= start_line ({self.start_line})."
            )
        return self


TOOL_ARG_SCHEMAS: dict[str, type[BaseModel]] = {
    "list_tree": ListTreeArgs,
    "grep_search": GrepSearchArgs,
    "read_file_slice": ReadFileSliceArgs,
    "run_pytest": RunPytestArgs,
    "edit_file_block": EditFileBlockArgs,
    "load_skill": LoadSkillArgs,
    "read_artifact_slice": ReadArtifactSliceArgs,
}


def validate_tool_args(
    tool_name: str,
    raw_args: Any,
    *,
    mode: HarnessMode = HarnessMode.B2,
    max_read_lines: int = 150,
) -> tuple[bool, dict[str, Any] | None, dict[str, Any] | None]:
    """Validate LLM tool arguments using Pydantic v2.

    Returns (ok, validated_args, error_payload).
    """
    if not isinstance(raw_args, dict):
        return (
            False,
            None,
            {
                "ok": False,
                "error_type": "ValidationError",
                "message": f"Arguments for '{tool_name}' must be a JSON object, got {type(raw_args).__name__}.",
                "hint": "Provide a valid JSON object matching the tool parameter schema.",
            },
        )

    schema_cls = TOOL_ARG_SCHEMAS.get(tool_name)
    if schema_cls is None:
        return True, dict(raw_args), None

    try:
        parsed = schema_cls.model_validate(raw_args)
    except ValidationError as exc:
        err_msgs = [
            f"{'.'.join(str(x) for x in err['loc']) or 'root'}: {err['msg']}"
            for err in exc.errors()
        ]
        payload: dict[str, Any] = {
            "ok": False,
            "error_type": "ValidationError",
            "message": "; ".join(err_msgs),
        }
        if mode != HarnessMode.B0:
            payload["expected_schema"] = schema_cls.model_json_schema()
            payload["hint"] = (
                f"Fix the parameter types/names for '{tool_name}' according to expected_schema and retry."
            )
        return False, None, payload

    data = parsed.model_dump()
    if tool_name == "read_file_slice" and mode == HarnessMode.B2:
        span = data["end_line"] - data["start_line"] + 1
        if span > max_read_lines:
            return (
                False,
                None,
                {
                    "ok": False,
                    "error_type": "ValidationError",
                    "message": (
                        f"Requested {span} lines ({data['start_line']}..{data['end_line']}), "
                        f"exceeding max_read_lines={max_read_lines}."
                    ),
                    "hint": (
                        f"Narrow end_line <= start_line + {max_read_lines - 1} or use grep_search first."
                    ),
                },
            )

    return True, data, None


class DoomLoopDetector:
    """Sliding-window hash guard blocking repeated identical calls and A-B-A-B oscillation."""

    def __init__(self, window_size: int = 8, max_warnings: int = 2) -> None:
        self._window: deque[tuple[str, str]] = deque(maxlen=window_size)
        self.warnings: int = 0
        self.max_warnings: int = max_warnings

    @staticmethod
    def _fingerprint(tool_name: str, args: dict[str, Any]) -> str:
        canonical = json.dumps({"tool": tool_name, "args": args}, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def check_and_record(
        self, tool_name: str, args: dict[str, Any]
    ) -> tuple[bool, bool, str]:
        """Record call signature and check for doom-loop patterns.

        Returns (is_loop, should_abort, reason).
        """
        fp = self._fingerprint(tool_name, args)
        hist = [item[1] for item in self._window]

        is_consecutive = len(hist) >= 1 and hist[-1] == fp
        is_abab = len(hist) >= 3 and hist[-3] == hist[-1] and hist[-2] == fp and hist[-1] != fp

        self._window.append((tool_name, fp))

        if is_consecutive or is_abab:
            self.warnings += 1
            pattern = "identical consecutive tool call" if is_consecutive else "A-B-A-B oscillation"
            should_abort = self.warnings > self.max_warnings
            reason = (
                f"Doom-loop guard triggered ({pattern} on '{tool_name}', "
                f"warning {self.warnings}/{self.max_warnings}). "
                "Do NOT repeat the same tool call with identical arguments; "
                "inspect existing evidence, narrow your search, or conclude."
            )
            return True, should_abort, reason

        return False, False, ""


class BudgetGuard:
    """Hard circuit breaker for step budget, total tokens, and consecutive tool errors."""

    def __init__(
        self,
        max_steps: int = 12,
        max_total_tokens: int = 80_000,
        max_consecutive_errors: int = 3,
    ) -> None:
        self.max_steps = max_steps
        self.max_total_tokens = max_total_tokens
        self.max_consecutive_errors = max_consecutive_errors
        self.consecutive_errors = 0

    def record_tool_outcome(self, ok: bool) -> None:
        if ok:
            self.consecutive_errors = 0
        else:
            self.consecutive_errors += 1

    def check(self, *, step: int, total_tokens: int) -> tuple[bool, str]:
        if step >= self.max_steps:
            return False, f"Step budget exhausted ({step}/{self.max_steps})."
        if total_tokens >= self.max_total_tokens:
            return False, f"Token budget exhausted ({total_tokens}/{self.max_total_tokens})."
        if self.consecutive_errors >= self.max_consecutive_errors:
            return (
                False,
                f"Consecutive tool error limit reached ({self.consecutive_errors}/{self.max_consecutive_errors}).",
            )
        return True, ""


def format_tool_error_observation(
    error_type: str,
    message: str,
    *,
    mode: HarnessMode = HarnessMode.B2,
    schema_hint: dict[str, Any] | None = None,
    hint: str = "",
) -> str:
    """Format tool failures as structured self-healing observations in B1/B2 vs raw in B0."""
    if mode == HarnessMode.B0:
        return f"ERROR: {error_type}: {message}"

    payload: dict[str, Any] = {
        "ok": False,
        "error_type": error_type,
        "message": message,
        "hint": hint or "Inspect the error message, adjust tool arguments or strategy, and retry.",
    }
    if schema_hint is not None:
        payload["expected_schema"] = schema_hint
    return json.dumps(payload, ensure_ascii=False)
