"""RepoHarness MCP Server package exporting the 5 high-cohesion ACI repo tools."""

from __future__ import annotations

from typing import Any

__all__ = [
    "MAX_READ_LINES",
    "TOOL_NAMES",
    "WorkspaceSecurityError",
    "cleanup_active_subprocesses",
    "create_mcp_server",
    "is_sensitive_path",
    "resolve_safe_path",
    "rollback_edit",
    "tool_edit_file_block",
    "tool_grep_search",
    "tool_list_tree",
    "tool_read_file_slice",
    "tool_run_pytest",
    "tool_run_pytest_async",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        from . import repo_tools

        return getattr(repo_tools, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
