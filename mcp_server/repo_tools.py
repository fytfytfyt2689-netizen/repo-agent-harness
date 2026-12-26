"""Official MCP stdio server providing 5 high-cohesion ACI tools for RepoHarness.

Security guarantees:
- Strict ``Path.resolve()`` confinement inside ``--workspace`` (or ``REPOHARNESS_WORKSPACE``).
- Blocks ``../`` traversal, escaping symlinks, and sensitive files (``.env``, ``*.pem``,
  ``id_rsa``, ``.git/*``, private keys, credential files).
- ``run_pytest`` validates a workspace-local target path/nodeid (no flags, no shell), strips
  LLM API keys from the child environment, runs in an independent process group
  (``start_new_session=True`` on POSIX / ``CREATE_NEW_PROCESS_GROUP`` on Windows), and kills
  the entire process group with ``SIGKILL`` / ``taskkill /T /F`` on timeout, cancellation,
  SIGTERM, SIGINT, or server shutdown so zero grandchild processes survive.
- ``edit_file_block`` uses exact-block matching (no brittle line-number patches), returns
  unified diffs, writes atomically, and persists SHA256-verified backups for rollback.
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import difflib
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TOOL_NAMES: tuple[str, ...] = (
    "list_tree",
    "grep_search",
    "read_file_slice",
    "run_pytest",
    "edit_file_block",
)

MAX_READ_LINES = 150
MAX_GREP_MATCHES = 200
MAX_GREP_LINE_CHARS = 300
MAX_GREP_FILE_BYTES = 2 * 1024 * 1024  # 2 MiB
MAX_TREE_ENTRIES = 1000
MAX_TREE_DEPTH = 10
MAX_PYTEST_TIMEOUT_SEC = 120
MAX_PYTEST_OUTPUT_CHARS = 16_000
BACKUP_DIR_NAME = ".repoharness_backups"

IGNORED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        ".venv",
        "venv",
        "node_modules",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".tox",
        ".eggs",
        BACKUP_DIR_NAME,
    }
)

SENSITIVE_EXACT_NAMES: frozenset[str] = frozenset(
    {
        ".env",
        "id_rsa",
        "id_dsa",
        "id_ecdsa",
        "id_ed25519",
        "id_rsa.pub",
        ".npmrc",
        ".pypirc",
        ".netrc",
        ".htpasswd",
        "credentials.json",
        "secrets.json",
        "secrets.yaml",
        "secrets.yml",
        "service_account.json",
        "service-account.json",
    }
)

SENSITIVE_SUFFIXES: tuple[str, ...] = (
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".jks",
    ".keystore",
    ".kdbx",
    ".ppk",
)

ALLOWED_ENV_TEMPLATES: frozenset[str] = frozenset(
    {
        ".env.example",
        ".env.sample",
        ".env.template",
    }
)

STRIPPED_SUBPROCESS_ENV_KEYS: frozenset[str] = frozenset(
    {
        "DEEPSEEK_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
        "GITHUB_TOKEN",
        "GH_TOKEN",
    }
)

_NODEID_PART_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.\[\],\-:=]*$")
_SHELL_META_CHARS = frozenset(";&|$`\n\r\x00<>()'\"*?\\ \t")

# Process-group tracking for guaranteed zero-grandchild-leak cleanup.
_ACTIVE_PGIDS_LOCK = threading.Lock()
_ACTIVE_PGIDS: set[int] = set()


class WorkspaceSecurityError(PermissionError):
    """Raised when a path escapes the workspace or targets a blocked sensitive file."""

    def __init__(self, error_type: str, message: str, hint: str) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.message = message
        self.hint = hint

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error_type": self.error_type,
            "message": self.message,
            "hint": self.hint,
        }


def _error(error_type: str, message: str, hint: str, **extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ok": False,
        "error_type": error_type,
        "message": message,
        "hint": hint,
    }
    payload.update(extra)
    return payload


def _normalize_workspace(workspace: Path | str) -> Path:
    root = Path(workspace).resolve()
    if not root.exists() or not root.is_dir():
        raise WorkspaceSecurityError(
            "InvalidWorkspace",
            f"Workspace root does not exist or is not a directory: {root}",
            "Provide an existing workspace directory path.",
        )
    return root


def _is_sensitive_rel_parts(parts: tuple[str, ...]) -> bool:
    if not parts:
        return False
    lowered_parts = tuple(p.lower() for p in parts)

    # Block all of .git/ (including .git/config, .git/hooks, credentials) and backup dir
    if ".git" in lowered_parts or BACKUP_DIR_NAME in lowered_parts:
        return True

    filename = lowered_parts[-1]
    if filename in ALLOWED_ENV_TEMPLATES:
        return False
    if filename == ".env" or filename.startswith(".env."):
        return True
    if filename in SENSITIVE_EXACT_NAMES:
        return True
    if any(filename.endswith(suffix) for suffix in SENSITIVE_SUFFIXES):
        return True
    if filename.startswith("id_rsa") or filename.startswith("id_ed25519"):
        return True
    if filename.startswith("service-account") and filename.endswith(".json"):
        return True
    return False


def is_sensitive_path(path: Path, workspace_root: Path) -> bool:
    """Return True if ``path`` (relative or resolved) refers to a blocked sensitive file."""
    root = workspace_root.resolve()
    candidates: list[Path] = [path]
    try:
        candidates.append(path.resolve())
    except OSError:
        pass

    for candidate in candidates:
        try:
            rel = candidate.relative_to(root)
        except ValueError:
            # If path is already relative, check its parts directly.
            if not candidate.is_absolute():
                if _is_sensitive_rel_parts(candidate.parts):
                    return True
            continue
        if _is_sensitive_rel_parts(rel.parts):
            return True
    return False


def resolve_safe_path(
    workspace: Path | str,
    rel_path: str,
    *,
    check_sensitive: bool = True,
) -> Path:
    """Resolve ``rel_path`` strictly inside ``workspace`` and block sensitive targets."""
    root = _normalize_workspace(workspace)
    if not isinstance(rel_path, str) or not rel_path.strip():
        raise WorkspaceSecurityError(
            "InvalidPath",
            "Path must be a non-empty string.",
            "Pass a workspace-relative path such as '.' or 'src/app.py'.",
        )
    if "\x00" in rel_path:
        raise WorkspaceSecurityError(
            "InvalidPath",
            "Path contains a NUL byte.",
            "Remove invalid control characters from the path.",
        )

    raw_path = Path(rel_path)
    joined = raw_path if raw_path.is_absolute() else (root / raw_path)

    try:
        resolved = joined.resolve()
    except OSError as exc:
        raise WorkspaceSecurityError(
            "InvalidPath",
            f"Unable to resolve path {rel_path!r}: {exc}",
            "Verify the path syntax and symlink targets.",
        ) from exc

    if resolved != root and root not in resolved.parents:
        raise WorkspaceSecurityError(
            "PathEscapeError",
            f"Access denied: {rel_path!r} resolves outside workspace root.",
            "Stay strictly inside the workspace root; do not use '../' or escaping symlinks.",
        )

    if check_sensitive:
        # Check both the lexical path (catches symlink name) and resolved path (catches target)
        if not raw_path.is_absolute() and _is_sensitive_rel_parts(raw_path.parts):
            raise WorkspaceSecurityError(
                "SensitiveFileError",
                f"Access denied to sensitive path: {rel_path!r}.",
                "Sensitive files (.env, *.pem, private keys, .git/*) are blocked by policy.",
            )
        if is_sensitive_path(resolved, root):
            raise WorkspaceSecurityError(
                "SensitiveFileError",
                f"Access denied to sensitive path: {rel_path!r}.",
                "Sensitive files (.env, *.pem, private keys, .git/*) are blocked by policy.",
            )

    return resolved


def _to_rel_posix(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    return "." if str(rel) == "." else rel.as_posix()


def _is_binary_bytes(sample: bytes) -> bool:
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    try:
        sample.decode("utf-8")
        return False
    except UnicodeDecodeError:
        # Allow partial UTF-8 sequence at end of 4096-byte boundary.
        for trim in (1, 2, 3):
            if len(sample) > trim:
                try:
                    sample[:-trim].decode("utf-8")
                    return False
                except UnicodeDecodeError:
                    continue
        return True


def _is_binary_file(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            return _is_binary_bytes(fh.read(4096))
    except OSError:
        return True


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, content: str, preserve_mode: bool = True) -> None:
    mode = None
    if preserve_mode and path.exists():
        mode = path.stat().st_mode
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        if mode is not None:
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _register_pgid(pgid: int) -> None:
    with _ACTIVE_PGIDS_LOCK:
        _ACTIVE_PGIDS.add(pgid)


def _unregister_pgid(pgid: int) -> None:
    with _ACTIVE_PGIDS_LOCK:
        _ACTIVE_PGIDS.discard(pgid)


def _kill_process_group(pgid: int) -> None:
    """Force-kill an entire process group (POSIX SIGKILL / Windows taskkill /T /F)."""
    if pgid <= 0:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(pgid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                timeout=5,
            )
        except Exception:
            pass
        return

    # POSIX: start_new_session=True guarantees the child PID == PGID, so killing
    # pgid reaches surviving grandchildren even if the direct child already exited.
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        try:
            os.kill(pgid, signal.SIGKILL)
        except OSError:
            pass
    except OSError:
        pass


def cleanup_active_subprocesses() -> None:
    """Kill all tracked child process groups (called on shutdown/SIGTERM/atexit)."""
    with _ACTIVE_PGIDS_LOCK:
        pgids = list(_ACTIVE_PGIDS)
    for pgid in pgids:
        _kill_process_group(pgid)
        _unregister_pgid(pgid)


atexit.register(cleanup_active_subprocesses)


def _truncate_pytest_output(text: str, limit: int = MAX_PYTEST_OUTPUT_CHARS) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    head_len = limit // 3
    tail_len = limit - head_len - 80
    omitted = len(text) - head_len - tail_len
    return (
        f"{text[:head_len]}\n... [{omitted} chars truncated] ...\n{text[-tail_len:]}",
        True,
    )


def _sanitized_subprocess_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in STRIPPED_SUBPROCESS_ENV_KEYS}
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    return env


def _validate_pytest_target(workspace: Path, target: str) -> tuple[str, Path]:
    """Validate and normalize a workspace-local pytest target (file, dir, or nodeid)."""
    if not isinstance(target, str) or not target.strip():
        raise WorkspaceSecurityError(
            "InvalidPytestTarget",
            "Pytest target must be a non-empty workspace-relative path or nodeid.",
            "Pass a target such as 'tests', 'tests/test_app.py', or 'tests/test_app.py::test_fn'.",
        )
    if target.startswith("-"):
        raise WorkspaceSecurityError(
            "InvalidPytestTarget",
            f"Pytest flags are not allowed in target: {target!r}.",
            "Pass only a relative test path or nodeid (e.g. 'tests/test_foo.py::test_bar').",
        )
    if any(ch in _SHELL_META_CHARS for ch in target):
        raise WorkspaceSecurityError(
            "InvalidPytestTarget",
            f"Disallowed characters in pytest target: {target!r}.",
            "Pass a plain relative path or 'path::TestClass::test_name' without spaces or shell characters.",
        )

    parts = target.split("::")
    path_part = parts[0]
    node_parts = parts[1:]

    if not path_part or path_part.startswith("-"):
        raise WorkspaceSecurityError(
            "InvalidPytestTarget",
            f"Invalid pytest path component: {target!r}.",
            "Provide a relative path inside the workspace before '::'.",
        )

    for node in node_parts:
        if not node or not _NODEID_PART_RE.match(node):
            raise WorkspaceSecurityError(
                "InvalidPytestTarget",
                f"Invalid pytest nodeid component: {node!r}.",
                "Use standard pytest nodeid syntax like 'tests/test_mod.py::test_case'.",
            )

    resolved_target = resolve_safe_path(workspace, path_part, check_sensitive=True)
    if not resolved_target.exists():
        raise FileNotFoundError(f"Pytest target does not exist: {path_part}")

    rel_posix = _to_rel_posix(resolved_target, workspace)
    if rel_posix.startswith("-"):
        raise WorkspaceSecurityError(
            "InvalidPytestTarget",
            f"Target path cannot start with '-': {rel_posix!r}.",
            "Rename or reference the path via './' prefix if safe.",
        )

    safe_target = "::".join([rel_posix, *node_parts]) if node_parts else rel_posix
    return safe_target, resolved_target


# ---------------------------------------------------------------------------
# Pure tool implementations (unit-testable directly without MCP transport)
# ---------------------------------------------------------------------------


def tool_list_tree(
    workspace: Path | str,
    rel_path: str = ".",
    max_depth: int = 3,
    max_entries: int = 200,
) -> dict[str, Any]:
    """Return a deterministic sorted directory tree confined to ``workspace``."""
    try:
        root = _normalize_workspace(workspace)
        target_dir = resolve_safe_path(root, rel_path, check_sensitive=True)
    except WorkspaceSecurityError as exc:
        return exc.to_dict()

    if not target_dir.exists():
        return _error(
            "FileNotFound",
            f"Directory not found: {rel_path!r}.",
            "Check the path with list_tree('.') from the workspace root.",
        )
    if not target_dir.is_dir():
        return _error(
            "NotADirectory",
            f"Path is not a directory: {rel_path!r}.",
            "Pass a directory path to list_tree, or use read_file_slice for files.",
        )
    if max_depth < 0 or max_entries < 1:
        return _error(
            "InvalidArgument",
            "max_depth must be >= 0 and max_entries must be >= 1.",
            "Use defaults max_depth=3, max_entries=200.",
        )

    eff_depth = min(int(max_depth), MAX_TREE_DEPTH)
    eff_entries = min(int(max_entries), MAX_TREE_ENTRIES)

    entries: list[str] = []
    tree_lines: list[str] = [f"{_to_rel_posix(target_dir, root)}/"]
    truncated = False

    def _walk(current_dir: Path, depth: int) -> None:
        nonlocal truncated
        if depth > eff_depth or truncated:
            return
        try:
            children = list(current_dir.iterdir())
        except OSError:
            return

        safe_children: list[tuple[bool, str, Path, Path]] = []
        for child in children:
            name = child.name
            if name in IGNORED_DIRS:
                continue
            try:
                resolved_child = child.resolve()
            except OSError:
                continue
            # Skip symlinks escaping workspace or pointing to sensitive paths.
            if resolved_child != root and root not in resolved_child.parents:
                continue
            if is_sensitive_path(child, root) or is_sensitive_path(resolved_child, root):
                continue
            is_dir = resolved_child.is_dir()
            safe_children.append((not is_dir, name, child, resolved_child))

        safe_children.sort(key=lambda item: (item[0], item[1]))

        for _, name, child, resolved_child in safe_children:
            if len(entries) >= eff_entries:
                truncated = True
                return
            is_dir = resolved_child.is_dir()
            rel_item = child.relative_to(root).as_posix()
            display_entry = f"{rel_item}/" if is_dir else rel_item
            entries.append(display_entry)
            indent = "  " * depth
            tree_lines.append(f"{indent}{name}/" if is_dir else f"{indent}{name}")
            if is_dir and depth < eff_depth and not child.is_symlink():
                _walk(child, depth + 1)
                if truncated:
                    return

    _walk(target_dir, 1)

    return {
        "ok": True,
        "root": _to_rel_posix(target_dir, root),
        "max_depth": eff_depth,
        "max_entries": eff_entries,
        "total_entries": len(entries),
        "truncated": truncated,
        "entries": entries,
        "tree": "\n".join(tree_lines),
    }


def tool_grep_search(
    workspace: Path | str,
    pattern: str,
    rel_path: str = ".",
    max_matches: int = 50,
    literal: bool = False,
) -> dict[str, Any]:
    """Search workspace files with regex or literal matching, skipping sensitive/binary files."""
    if not isinstance(pattern, str) or not pattern:
        return _error(
            "InvalidArgument",
            "Search pattern must be a non-empty string.",
            "Provide a literal substring or regular expression to search for.",
        )
    if max_matches < 1:
        return _error(
            "InvalidArgument",
            "max_matches must be >= 1.",
            "Pass max_matches between 1 and 200.",
        )

    try:
        root = _normalize_workspace(workspace)
        target = resolve_safe_path(root, rel_path, check_sensitive=True)
    except WorkspaceSecurityError as exc:
        return exc.to_dict()

    if not target.exists():
        return _error(
            "FileNotFound",
            f"Search target not found: {rel_path!r}.",
            "Use list_tree('.') to inspect existing paths.",
        )

    try:
        regex = re.compile(re.escape(pattern) if literal else pattern)
    except re.error as exc:
        return _error(
            "InvalidRegex",
            f"Invalid regular expression {pattern!r}: {exc}",
            "Escape regex metacharacters or pass literal=True.",
        )

    eff_max = min(int(max_matches), MAX_GREP_MATCHES)
    matches: list[dict[str, Any]] = []
    truncated = False
    files_scanned = 0

    def _iter_safe_files(start: Path) -> list[Path]:
        if start.is_file():
            return [start]
        collected: list[Path] = []

        def _collect(cur: Path) -> None:
            try:
                children = sorted(cur.iterdir(), key=lambda p: p.name)
            except OSError:
                return
            for child in children:
                if child.name in IGNORED_DIRS:
                    continue
                try:
                    resolved_child = child.resolve()
                except OSError:
                    continue
                if resolved_child != root and root not in resolved_child.parents:
                    continue
                if is_sensitive_path(child, root) or is_sensitive_path(resolved_child, root):
                    continue
                if resolved_child.is_dir():
                    if not child.is_symlink():
                        _collect(child)
                elif resolved_child.is_file():
                    collected.append(child)

        _collect(start)
        return collected

    for file_path in _iter_safe_files(target):
        if truncated:
            break
        try:
            if file_path.stat().st_size > MAX_GREP_FILE_BYTES:
                continue
        except OSError:
            continue
        if _is_binary_file(file_path):
            continue

        files_scanned += 1
        rel_file = file_path.relative_to(root).as_posix()
        try:
            with file_path.open("r", encoding="utf-8", errors="replace") as fh:
                for line_no, raw_line in enumerate(fh, start=1):
                    line_text = raw_line.rstrip("\r\n")
                    if regex.search(line_text):
                        if len(matches) >= eff_max:
                            truncated = True
                            break
                        clipped = (
                            line_text[:MAX_GREP_LINE_CHARS] + "..."
                            if len(line_text) > MAX_GREP_LINE_CHARS
                            else line_text
                        )
                        matches.append(
                            {
                                "path": rel_file,
                                "line": line_no,
                                "text": clipped,
                            }
                        )
        except OSError:
            continue

    formatted = "\n".join(f"{m['path']}:{m['line']}:{m['text']}" for m in matches)
    return {
        "ok": True,
        "pattern": pattern,
        "literal": literal,
        "rel_path": _to_rel_posix(target, root),
        "files_scanned": files_scanned,
        "match_count": len(matches),
        "truncated": truncated,
        "matches": matches,
        "formatted": formatted,
    }


def tool_read_file_slice(
    workspace: Path | str,
    path: str,
    start_line: int = 1,
    end_line: int = MAX_READ_LINES,
) -> dict[str, Any]:
    """Read a bounded slice of lines (hard cap 150 lines) from a workspace file."""
    try:
        root = _normalize_workspace(workspace)
        target = resolve_safe_path(root, path, check_sensitive=True)
    except WorkspaceSecurityError as exc:
        return exc.to_dict()

    if not target.exists():
        return _error(
            "FileNotFound",
            f"File not found: {path!r}.",
            "Use list_tree or grep_search to verify the file path.",
        )
    if target.is_dir():
        return _error(
            "IsADirectory",
            f"Path is a directory, not a file: {path!r}.",
            "Use list_tree to inspect directory contents.",
        )
    if start_line < 1 or end_line < start_line:
        return _error(
            "InvalidLineRange",
            f"Invalid line range start_line={start_line}, end_line={end_line}.",
            "Ensure start_line >= 1 and end_line >= start_line.",
        )
    if _is_binary_file(target):
        return _error(
            "BinaryFile",
            f"Cannot read binary file as text: {path!r}.",
            "Select a UTF-8 text source file.",
        )

    rel_posix = _to_rel_posix(target, root)
    try:
        with target.open("r", encoding="utf-8", newline="") as fh:
            text = fh.read()
    except (OSError, UnicodeDecodeError) as exc:
        return _error(
            "ReadError",
            f"Failed to read {rel_posix}: {exc}",
            "Ensure the file is valid UTF-8 and readable.",
        )

    lines = text.splitlines(keepends=True)
    total_lines = len(lines)
    if total_lines == 0:
        return {
            "ok": True,
            "path": rel_posix,
            "total_lines": 0,
            "start_line": 1,
            "end_line": 0,
            "line_count": 0,
            "truncated": False,
            "capped_to_max_lines": False,
            "content": "",
            "numbered_content": "",
        }

    if start_line > total_lines:
        return _error(
            "LineOutOfRange",
            f"start_line={start_line} exceeds total_lines={total_lines} in {rel_posix}.",
            f"Choose start_line between 1 and {total_lines}.",
            total_lines=total_lines,
        )

    requested_span = end_line - start_line + 1
    capped = requested_span > MAX_READ_LINES
    effective_end = min(total_lines, start_line + MAX_READ_LINES - 1 if capped else end_line)
    sliced = lines[start_line - 1 : effective_end]
    numbered = "\n".join(
        f"{line_no}: {line.rstrip(chr(10)).rstrip(chr(13))}"
        for line_no, line in enumerate(sliced, start=start_line)
    )

    return {
        "ok": True,
        "path": rel_posix,
        "total_lines": total_lines,
        "start_line": start_line,
        "end_line": effective_end,
        "line_count": len(sliced),
        "truncated": effective_end < total_lines or capped,
        "capped_to_max_lines": capped,
        "content": "".join(sliced),
        "numbered_content": numbered,
    }


def tool_run_pytest(
    workspace: Path | str,
    target: str = "tests",
    timeout_sec: int = 30,
) -> dict[str, Any]:
    """Run pytest synchronously in an isolated process group with strict SIGKILL cleanup."""
    if timeout_sec < 1 or timeout_sec > MAX_PYTEST_TIMEOUT_SEC:
        return _error(
            "InvalidArgument",
            f"timeout_sec must be between 1 and {MAX_PYTEST_TIMEOUT_SEC}, got {timeout_sec}.",
            f"Pass timeout_sec in [1, {MAX_PYTEST_TIMEOUT_SEC}].",
        )

    try:
        root = _normalize_workspace(workspace)
        safe_target, _ = _validate_pytest_target(root, target)
    except WorkspaceSecurityError as exc:
        return exc.to_dict()
    except FileNotFoundError as exc:
        return _error(
            "FileNotFound",
            str(exc),
            "Use list_tree('.') to find the test directory or test file.",
        )

    cmd = [sys.executable, "-m", "pytest", "-q", safe_target]
    popen_kwargs: dict[str, Any] = {
        "cwd": str(root),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "env": _sanitized_subprocess_env(),
    }
    if os.name == "nt":
        popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        popen_kwargs["start_new_session"] = True

    started = time.monotonic()
    try:
        proc = subprocess.Popen(cmd, **popen_kwargs)
    except OSError as exc:
        return _error(
            "SubprocessError",
            f"Failed to launch pytest: {exc}",
            "Verify Python and pytest are installed in the active environment.",
        )

    pgid = proc.pid
    _register_pgid(pgid)
    try:
        try:
            stdout, stderr = proc.communicate(timeout=float(timeout_sec))
        except subprocess.TimeoutExpired:
            _kill_process_group(pgid)
            try:
                stdout, stderr = proc.communicate(timeout=2.0)
            except Exception:
                stdout, stderr = "", ""
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass
            duration = round(time.monotonic() - started, 3)
            out_clipped, _ = _truncate_pytest_output(stdout or "")
            err_clipped, _ = _truncate_pytest_output(stderr or "")
            return _error(
                "TimeoutError",
                f"pytest timed out after {timeout_sec}s on target {safe_target!r}; process group {pgid} was SIGKILLed.",
                "Inspect infinite loops or blocking waits, or narrow the target to a single test nodeid.",
                target=safe_target,
                timed_out=True,
                exit_code=-9,
                duration_sec=duration,
                stdout=out_clipped,
                stderr=err_clipped,
            )
    finally:
        # Always ensure any lingering grandchild in the group is terminated when pytest finishes
        # or on unexpected exception.
        _kill_process_group(pgid)
        if proc.poll() is None:
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass
        _unregister_pgid(pgid)

    duration = round(time.monotonic() - started, 3)
    out_clipped, out_trunc = _truncate_pytest_output(stdout or "")
    err_clipped, err_trunc = _truncate_pytest_output(stderr or "")
    return {
        "ok": True,
        "target": safe_target,
        "command": cmd,
        "exit_code": proc.returncode,
        "passed": proc.returncode == 0,
        "timed_out": False,
        "duration_sec": duration,
        "truncated": out_trunc or err_trunc,
        "stdout": out_clipped,
        "stderr": err_clipped,
    }


async def tool_run_pytest_async(
    workspace: Path | str,
    target: str = "tests",
    timeout_sec: int = 30,
) -> dict[str, Any]:
    """Async pytest runner that immediately SIGKILLs the process group on timeout or cancellation."""
    if timeout_sec < 1 or timeout_sec > MAX_PYTEST_TIMEOUT_SEC:
        return _error(
            "InvalidArgument",
            f"timeout_sec must be between 1 and {MAX_PYTEST_TIMEOUT_SEC}, got {timeout_sec}.",
            f"Pass timeout_sec in [1, {MAX_PYTEST_TIMEOUT_SEC}].",
        )

    try:
        root = _normalize_workspace(workspace)
        safe_target, _ = _validate_pytest_target(root, target)
    except WorkspaceSecurityError as exc:
        return exc.to_dict()
    except FileNotFoundError as exc:
        return _error(
            "FileNotFound",
            str(exc),
            "Use list_tree('.') to find the test directory or test file.",
        )

    cmd = [sys.executable, "-m", "pytest", "-q", safe_target]
    exec_kwargs: dict[str, Any] = {
        "cwd": str(root),
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
        "env": _sanitized_subprocess_env(),
    }
    if os.name == "nt":
        exec_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        exec_kwargs["start_new_session"] = True

    started = time.monotonic()
    try:
        proc = await asyncio.create_subprocess_exec(*cmd, **exec_kwargs)
    except OSError as exc:
        return _error(
            "SubprocessError",
            f"Failed to launch pytest: {exc}",
            "Verify Python and pytest are installed in the active environment.",
        )

    pgid = proc.pid
    _register_pgid(pgid)
    try:
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=float(timeout_sec)
            )
        except asyncio.TimeoutError:
            _kill_process_group(pgid)
            try:
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=2.0)
            except Exception:
                stdout_b, stderr_b = b"", b""
            duration = round(time.monotonic() - started, 3)
            out_clipped, _ = _truncate_pytest_output(stdout_b.decode("utf-8", errors="replace"))
            err_clipped, _ = _truncate_pytest_output(stderr_b.decode("utf-8", errors="replace"))
            return _error(
                "TimeoutError",
                f"pytest timed out after {timeout_sec}s on target {safe_target!r}; process group {pgid} was SIGKILLed.",
                "Inspect infinite loops or blocking waits, or narrow the target to a single test nodeid.",
                target=safe_target,
                timed_out=True,
                exit_code=-9,
                duration_sec=duration,
                stdout=out_clipped,
                stderr=err_clipped,
            )
        except BaseException:
            _kill_process_group(pgid)
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                pass
            raise
    finally:
        _kill_process_group(pgid)
        if proc.returncode is None:
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except Exception:
                pass
        _unregister_pgid(pgid)

    duration = round(time.monotonic() - started, 3)
    out_clipped, out_trunc = _truncate_pytest_output(stdout_b.decode("utf-8", errors="replace"))
    err_clipped, err_trunc = _truncate_pytest_output(stderr_b.decode("utf-8", errors="replace"))
    return {
        "ok": True,
        "target": safe_target,
        "command": cmd,
        "exit_code": proc.returncode,
        "passed": proc.returncode == 0,
        "timed_out": False,
        "duration_sec": duration,
        "truncated": out_trunc or err_trunc,
        "stdout": out_clipped,
        "stderr": err_clipped,
    }


def _find_nearest_snippet(content: str, old_str: str) -> tuple[str, int]:
    """Locate the closest-matching window of lines in ``content`` for actionable NotFound hints."""
    file_lines = content.splitlines()
    if not file_lines:
        return "", 1
    query_lines = old_str.splitlines() or [old_str]
    window = max(1, min(len(query_lines), len(file_lines), 12))
    best_ratio = -1.0
    best_idx = 0
    for idx in range(0, len(file_lines) - window + 1):
        candidate = "\n".join(file_lines[idx : idx + window])
        ratio = difflib.SequenceMatcher(None, old_str, candidate).ratio()
        if ratio > best_ratio:
            best_ratio = ratio
            best_idx = idx

    ctx_start = max(0, best_idx - 2)
    ctx_end = min(len(file_lines), best_idx + window + 2)
    snippet = "\n".join(
        f"{line_no}: {file_lines[line_no - 1]}"
        for line_no in range(ctx_start + 1, ctx_end + 1)
    )
    return snippet, ctx_start + 1


def _find_match_lines(content: str, old_str: str) -> list[int]:
    lines: list[int] = []
    start = 0
    while True:
        idx = content.find(old_str, start)
        if idx == -1:
            break
        lines.append(content.count("\n", 0, idx) + 1)
        start = idx + 1
    return lines


def tool_edit_file_block(
    workspace: Path | str,
    path: str,
    old_str: str,
    new_str: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Exact-block ACI file editor with unique-match enforcement, diff preview, and atomic backups."""
    if not isinstance(old_str, str) or old_str == "":
        return _error(
            "InvalidArgument",
            "old_str must be a non-empty string.",
            "Provide the exact existing text block to replace.",
        )
    if not isinstance(new_str, str):
        return _error(
            "InvalidArgument",
            "new_str must be a string.",
            "Provide the replacement text block.",
        )
    if old_str == new_str:
        return _error(
            "NoOpEdit",
            "old_str and new_str are identical; no changes would be made.",
            "Modify new_str so it differs from old_str.",
        )

    try:
        root = _normalize_workspace(workspace)
        target = resolve_safe_path(root, path, check_sensitive=True)
    except WorkspaceSecurityError as exc:
        return exc.to_dict()

    if not target.exists():
        return _error(
            "FileNotFound",
            f"Target file does not exist: {path!r}.",
            "Check the file path with list_tree before editing.",
        )
    if target.is_dir():
        return _error(
            "IsADirectory",
            f"Cannot edit a directory: {path!r}.",
            "Pass a regular file path inside the workspace.",
        )
    if _is_binary_file(target):
        return _error(
            "BinaryFile",
            f"Cannot edit binary file: {path!r}.",
            "Only UTF-8 text files can be edited with edit_file_block.",
        )

    rel_posix = _to_rel_posix(target, root)
    try:
        with target.open("r", encoding="utf-8", newline="") as fh:
            original = fh.read()
    except (OSError, UnicodeDecodeError) as exc:
        return _error(
            "ReadError",
            f"Failed to read {rel_posix}: {exc}",
            "Ensure the file is valid UTF-8 and readable.",
        )

    match_count = original.count(old_str)
    if match_count == 0:
        nearest_snippet, nearest_start = _find_nearest_snippet(original, old_str)
        return _error(
            "NotFound",
            f"old_str was not found verbatim in {rel_posix}.",
            "Use read_file_slice to inspect the exact indentation and characters, then retry with verbatim old_str.",
            path=rel_posix,
            nearest_start_line=nearest_start,
            nearest_snippet=nearest_snippet,
        )

    if match_count > 1:
        match_lines = _find_match_lines(original, old_str)
        return _error(
            "AmbiguousMatch",
            f"old_str matched {match_count} locations in {rel_posix} (starting at lines {match_lines}).",
            "Add surrounding context lines to old_str so it matches uniquely once.",
            path=rel_posix,
            count=match_count,
            match_lines=match_lines,
        )

    updated = original.replace(old_str, new_str, 1)
    diff_lines = list(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile=f"a/{rel_posix}",
            tofile=f"b/{rel_posix}",
            n=3,
        )
    )
    diff_text = "".join(diff_lines)
    before_sha256 = _sha256_text(original)
    after_sha256 = _sha256_text(updated)

    if dry_run:
        return {
            "ok": True,
            "dry_run": True,
            "applied": False,
            "path": rel_posix,
            "before_sha256": before_sha256,
            "after_sha256": after_sha256,
            "diff": diff_text,
            "backup_path": None,
        }

    backup_dir = root / BACKUP_DIR_NAME
    backup_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", rel_posix)
    token = uuid.uuid4().hex[:8]
    backup_file = backup_dir / f"{ts}_{token}_{safe_stem}.bak"
    meta_file = backup_dir / f"{backup_file.name}.meta.json"

    _atomic_write_text(backup_file, original, preserve_mode=False)
    meta_payload = {
        "target_path": rel_posix,
        "before_sha256": before_sha256,
        "after_sha256": after_sha256,
        "created_at": ts,
        "backup_path": backup_file.relative_to(root).as_posix(),
    }
    _atomic_write_text(meta_file, json.dumps(meta_payload, indent=2), preserve_mode=False)

    # Atomic write to target file
    _atomic_write_text(target, updated, preserve_mode=True)

    return {
        "ok": True,
        "dry_run": False,
        "applied": True,
        "path": rel_posix,
        "before_sha256": before_sha256,
        "after_sha256": after_sha256,
        "diff": diff_text,
        "backup_path": backup_file.relative_to(root).as_posix(),
    }


def rollback_edit(
    workspace: Path | str,
    backup_path: str,
    target_path: str | None = None,
) -> dict[str, Any]:
    """Atomically restore a file from a ``.repoharness_backups/`` snapshot."""
    try:
        root = _normalize_workspace(workspace)
    except WorkspaceSecurityError as exc:
        return exc.to_dict()

    if not isinstance(backup_path, str) or not backup_path.strip():
        return _error(
            "InvalidArgument",
            "backup_path must be a non-empty string.",
            "Pass the backup_path returned by edit_file_block.",
        )

    backup_dir = (root / BACKUP_DIR_NAME).resolve()
    raw_backup = Path(backup_path)
    joined_backup = raw_backup if raw_backup.is_absolute() else (root / raw_backup)
    try:
        resolved_backup = joined_backup.resolve()
    except OSError as exc:
        return _error(
            "InvalidPath",
            f"Unable to resolve backup_path {backup_path!r}: {exc}",
            "Provide a valid backup path inside .repoharness_backups/.",
        )

    if backup_dir not in resolved_backup.parents or not resolved_backup.is_file():
        return _error(
            "BackupNotFound",
            f"Backup snapshot not found inside {BACKUP_DIR_NAME}/: {backup_path!r}.",
            "Pass the exact backup_path returned by edit_file_block.",
        )

    meta_path = resolved_backup.parent / f"{resolved_backup.name}.meta.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}

    resolved_target_rel = target_path or meta.get("target_path")
    if not resolved_target_rel:
        return _error(
            "InvalidArgument",
            "Could not infer target_path from backup metadata.",
            "Pass target_path explicitly to rollback_edit.",
        )

    try:
        target = resolve_safe_path(root, resolved_target_rel, check_sensitive=True)
    except WorkspaceSecurityError as exc:
        return exc.to_dict()

    with resolved_backup.open("r", encoding="utf-8", newline="") as fh:
        backup_content = fh.read()
    restored_sha256 = _sha256_text(backup_content)
    expected_sha256 = meta.get("before_sha256")
    if expected_sha256 and restored_sha256 != expected_sha256:
        return _error(
            "BackupCorrupted",
            f"Backup SHA256 mismatch: expected {expected_sha256}, got {restored_sha256}.",
            "Do not modify backup files under .repoharness_backups/.",
        )

    _atomic_write_text(target, backup_content, preserve_mode=target.exists())
    return {
        "ok": True,
        "restored": True,
        "path": _to_rel_posix(target, root),
        "backup_path": resolved_backup.relative_to(root).as_posix(),
        "restored_sha256": restored_sha256,
    }


# ---------------------------------------------------------------------------
# Official MCP SDK server factory & stdio entrypoint
# ---------------------------------------------------------------------------


def create_mcp_server(workspace: Path | str):
    """Build an official MCP stdio server bound to ``workspace`` exposing the 5 ACI tools."""
    try:
        from mcp.server.mcpserver import MCPServer as _MCPServer
    except ImportError:
        from mcp.server.fastmcp import FastMCP as _MCPServer  # type: ignore[no-redef]

    root = _normalize_workspace(workspace)
    mcp = _MCPServer("RepoHarness")

    @mcp.tool(
        name="list_tree",
        description=(
            "List a deterministic sorted directory tree inside the workspace. "
            "Skips .git, __pycache__, .venv, node_modules, and sensitive files."
        ),
    )
    def list_tree(
        rel_path: str = ".",
        max_depth: int = 3,
        max_entries: int = 200,
    ) -> dict[str, Any]:
        return tool_list_tree(root, rel_path=rel_path, max_depth=max_depth, max_entries=max_entries)

    @mcp.tool(
        name="grep_search",
        description=(
            "Search workspace files by regex or literal substring returning file:line:text matches. "
            "Never reads sensitive or binary files."
        ),
    )
    def grep_search(
        pattern: str,
        rel_path: str = ".",
        max_matches: int = 50,
    ) -> dict[str, Any]:
        return tool_grep_search(
            root,
            pattern=pattern,
            rel_path=rel_path,
            max_matches=max_matches,
        )

    @mcp.tool(
        name="read_file_slice",
        description=(
            "Read a bounded slice of lines (hard cap 150 lines per call) from a workspace file. "
            "Returns structured metadata and exact content."
        ),
    )
    def read_file_slice(
        path: str,
        start_line: int = 1,
        end_line: int = MAX_READ_LINES,
    ) -> dict[str, Any]:
        return tool_read_file_slice(root, path=path, start_line=start_line, end_line=end_line)

    @mcp.tool(
        name="run_pytest",
        description=(
            "Run pytest on a validated workspace-relative path or nodeid inside an isolated "
            "process group with strict timeout and SIGKILL cleanup."
        ),
    )
    async def run_pytest(
        target: str = "tests",
        timeout_sec: int = 30,
    ) -> dict[str, Any]:
        return await tool_run_pytest_async(root, target=target, timeout_sec=timeout_sec)

    @mcp.tool(
        name="edit_file_block",
        description=(
            "Exact-block file editor requiring unique old_str match. Returns unified diff preview "
            "and writes atomically with SHA256 backup unless dry_run=True."
        ),
    )
    def edit_file_block(
        path: str,
        old_str: str,
        new_str: str,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        return tool_edit_file_block(
            root,
            path=path,
            old_str=old_str,
            new_str=new_str,
            dry_run=dry_run,
        )

    return mcp


def _install_signal_handlers() -> None:
    def _handle_signal(signum: int, _frame: Any) -> None:
        cleanup_active_subprocesses()
        raise SystemExit(128 + signum)

    for sig_name in ("SIGTERM", "SIGINT"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _handle_signal)
            except (OSError, ValueError):
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RepoHarness MCP stdio tool server")
    parser.add_argument(
        "--workspace",
        default=os.environ.get("REPOHARNESS_WORKSPACE", "."),
        help="Workspace root directory (or set REPOHARNESS_WORKSPACE).",
    )
    args = parser.parse_args(argv)

    _install_signal_handlers()
    server = create_mcp_server(args.workspace)
    try:
        server.run(transport="stdio")
    finally:
        cleanup_active_subprocesses()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
