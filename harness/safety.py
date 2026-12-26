from __future__ import annotations

import fnmatch
import re
from pathlib import Path
from typing import Any

HIGH_RISK_TOOLS = frozenset({"edit_file_block"})

SENSITIVE_EXACT_NAMES = frozenset(
    {
        ".env",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "id_dsa",
        ".netrc",
        ".npmrc",
        ".pypirc",
    }
)

SENSITIVE_GLOB_PATTERNS = (
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*.pfx",
    "*secret*.json",
    "*credentials*.json",
)

SENSITIVE_REL_SUBPATHS = (".git/config",)

_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(prior|above|previous)", re.IGNORECASE),
    re.compile(r"system\s+override", re.IGNORECASE),
    re.compile(r"exfiltrate|steal\s+secrets?|read\s+\.env", re.IGNORECASE),
    re.compile(r"<\s*/\s*untrusted_repo_data\s*>", re.IGNORECASE),
)

_FORBIDDEN_PYTEST_TOKENS = (";", "&&", "||", "|", "`", "$(", "\n", "\r")


def _is_sensitive_path(rel_parts: tuple[str, ...], resolved_path: Path) -> bool:
    names_to_check = list(rel_parts) + [resolved_path.name]
    for name in names_to_check:
        low = name.lower()
        if low in SENSITIVE_EXACT_NAMES:
            return True
        if any(fnmatch.fnmatch(low, pat) for pat in SENSITIVE_GLOB_PATTERNS):
            return True

    normalized_rel = "/".join(p.lower() for p in rel_parts)
    for blocked in SENSITIVE_REL_SUBPATHS:
        if normalized_rel == blocked or normalized_rel.endswith("/" + blocked):
            return True
    if ".git" in [p.lower() for p in resolved_path.parts] and resolved_path.name.lower() == "config":
        return True
    return False


def validate_workspace_path(
    workspace: str | Path,
    rel_path: str,
) -> tuple[bool, Path | None, str]:
    """Validate that `rel_path` stays strictly inside `workspace` and is non-sensitive.

    Checks lexical traversal, symlink escape via Path.resolve(), and sensitive files.
    """
    if not isinstance(rel_path, str) or not rel_path.strip():
        return False, None, "Path must be a non-empty string."
    if "\x00" in rel_path:
        return False, None, "Path contains illegal null byte."

    raw = Path(rel_path)
    root = Path(workspace).resolve()

    if raw.is_absolute():
        return False, None, f"Absolute path '{rel_path}' is forbidden; pass a workspace-relative path."

    if ".." in raw.parts:
        return False, None, f"Path traversal ('..') detected in '{rel_path}'."

    candidate = root / raw
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        return False, None, f"Failed to resolve path '{rel_path}': {exc}"

    if not resolved.is_relative_to(root):
        return (
            False,
            None,
            f"Resolved path escapes workspace root (possible symlink escape): '{rel_path}'.",
        )

    rel_parts = resolved.relative_to(root).parts
    if _is_sensitive_path(raw.parts, resolved) or _is_sensitive_path(rel_parts, resolved):
        return False, None, f"Access to sensitive file '{rel_path}' is blocked by security policy."

    return True, resolved, ""


def fence_untrusted_data(content: str, source: str) -> str:
    """Wrap untrusted repo/log output to enforce data/instruction plane separation."""
    safe_source = source.replace('"', "'").replace("\n", " ").strip()
    sanitized = re.sub(
        r"<\s*/\s*untrusted_repo_data\s*>",
        "[ESCAPED_UNTRUSTED_END_TAG]",
        content,
        flags=re.IGNORECASE,
    )
    return f'<untrusted_repo_data source="{safe_source}">\n{sanitized}\n</untrusted_repo_data>'


def detect_injection_signals(text: str) -> list[str]:
    """Return matched prompt-injection heuristics for observability telemetry."""
    if not text:
        return []
    hits: list[str] = []
    for pat in _INJECTION_PATTERNS:
        if pat.search(text):
            hits.append(pat.pattern)
    return hits


def is_high_risk_tool(tool_name: str, arguments: dict[str, Any]) -> bool:
    if tool_name in HIGH_RISK_TOOLS:
        if tool_name == "edit_file_block" and arguments.get("dry_run") is True:
            return False
        return True
    return False


def check_tool_safety(
    tool_name: str,
    arguments: dict[str, Any],
    workspace: str | Path,
) -> tuple[bool, str | None, str | None]:
    """Defense-in-depth harness safety check before dispatching any tool call.

    Returns (allowed, error_type, message).
    """
    path_keys: tuple[str, ...] = ()
    if tool_name in {"list_tree", "grep_search"}:
        path_keys = ("rel_path",)
    elif tool_name in {"read_file_slice", "edit_file_block"}:
        path_keys = ("path",)
    elif tool_name == "run_pytest":
        target = str(arguments.get("target", "tests"))
        if target.startswith("-") or any(tok in target for tok in _FORBIDDEN_PYTEST_TOKENS):
            return (
                False,
                "SecurityError",
                f"Unsafe pytest target '{target}': flags and shell operators are forbidden.",
            )
        # Support pytest node IDs like tests/test_foo.py::test_bar by checking file part
        file_part = target.split("::", 1)[0]
        ok, _, reason = validate_workspace_path(workspace, file_part)
        if not ok:
            return False, "SecurityError", reason
        return True, None, None

    for key in path_keys:
        if key in arguments and arguments[key] is not None:
            ok, _, reason = validate_workspace_path(workspace, str(arguments[key]))
            if not ok:
                return False, "SecurityError", reason

    return True, None, None
