from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class ToolBackend(ABC):
    """Unified async tool backend interface shared by MCPStdioBackend and InProcessToolBackend."""

    async def __aenter__(self) -> "ToolBackend":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    @abstractmethod
    async def list_tools(self) -> list[dict[str, Any]]:
        """Return OpenAI-compatible function tool definitions."""
        ...

    @abstractmethod
    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout_sec: float = 35.0,
    ) -> dict[str, Any]:
        """Execute a tool and return a normalized JSON-serializable dict."""
        ...


class MCPStdioBackend(ToolBackend):
    """Official MCP Python SDK stdio client.

    IMPORTANT CONCURRENCY INVARIANT:
    Must be entered (`__aenter__`) and exited (`__aexit__`) strictly within the
    SAME asyncio.Task (Per-Run Worker) so anyio's CancelScope is never exited
    across tasks. Closing the context sends stdin EOF to the MCP server, allowing
    it to kill any active pytest grandchild process groups cleanly.
    """

    def __init__(
        self,
        workspace: str | Path,
        server_cmd: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self.workspace = Path(workspace).resolve()
        self.server_cmd = server_cmd or [
            sys.executable,
            "-m",
            "mcp_server.repo_tools",
            "--workspace",
            str(self.workspace),
        ]
        self.extra_env = dict(extra_env or {})
        self._stack: contextlib.AsyncExitStack | None = None
        self._session: ClientSession | None = None
        self._owner_task: asyncio.Task[Any] | None = None

    async def __aenter__(self) -> "MCPStdioBackend":
        self._owner_task = asyncio.current_task()
        env = dict(os.environ)
        env["REPOHARNESS_WORKSPACE"] = str(self.workspace)
        env.update(self.extra_env)

        params = StdioServerParameters(
            command=self.server_cmd[0],
            args=self.server_cmd[1:],
            env=env,
        )
        stack = contextlib.AsyncExitStack()
        try:
            read_stream, write_stream = await stack.enter_async_context(stdio_client(params))
            session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
            await session.initialize()
        except Exception:
            await stack.aclose()
            raise

        self._stack = stack
        self._session = session
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        stack = self._stack
        self._stack = None
        self._session = None
        if stack is not None:
            # Close strictly inside the owning task so anyio cancel scopes unwind cleanly
            await stack.aclose()

    async def list_tools(self) -> list[dict[str, Any]]:
        if self._session is None:
            raise RuntimeError("MCPStdioBackend is not connected. Use `async with backend:`.")
        result = await self._session.list_tools()
        schemas: list[dict[str, Any]] = []
        for tool in result.tools:
            raw_schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None)
            input_schema = (
                raw_schema
                if isinstance(raw_schema, dict)
                else {"type": "object", "properties": {}}
            )
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": input_schema,
                    },
                }
            )
        return schemas

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout_sec: float = 35.0,
    ) -> dict[str, Any]:
        if self._session is None:
            raise RuntimeError("MCPStdioBackend is not connected. Use `async with backend:`.")
        try:
            result = await asyncio.wait_for(
                self._session.call_tool(name, arguments),
                timeout=timeout_sec,
            )
        except asyncio.TimeoutError:
            return {
                "ok": False,
                "error_type": "TimeoutError",
                "message": f"MCP tool '{name}' timed out after {timeout_sec}s.",
                "hint": "Narrow the target path or test scope and retry.",
            }
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return {
                "ok": False,
                "error_type": type(exc).__name__,
                "message": str(exc),
                "hint": "Inspect tool arguments or workspace state and retry.",
            }

        is_err = bool(getattr(result, "is_error", None) or getattr(result, "isError", False))

        structured = getattr(result, "structured_content", None)
        if isinstance(structured, dict) and structured:
            out = dict(structured)
            if "ok" not in out:
                out["ok"] = not is_err
            return out

        text_chunks: list[str] = []
        for item in getattr(result, "content", []) or []:
            txt = getattr(item, "text", None)
            if txt is not None:
                text_chunks.append(str(txt))
            else:
                text_chunks.append(str(item))
        combined = "\n".join(text_chunks).strip()

        if combined:
            try:
                parsed = json.loads(combined)
                if isinstance(parsed, dict):
                    if "ok" not in parsed:
                        parsed["ok"] = not is_err
                    return parsed
            except json.JSONDecodeError:
                pass

        return {
            "ok": not is_err,
            "content": combined,
            **({"error_type": "MCPToolError", "message": combined} if is_err else {}),
        }


DEFAULT_REPO_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_tree",
            "description": "List deterministic sorted workspace files up to max_depth.",
            "parameters": {
                "type": "object",
                "properties": {
                    "rel_path": {"type": "string", "default": "."},
                    "max_depth": {"type": "integer", "default": 3},
                    "max_entries": {"type": "integer", "default": 200},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search regex/literal pattern across workspace files returning file:line matches.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "rel_path": {"type": "string", "default": "."},
                    "max_matches": {"type": "integer", "default": 50},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file_slice",
            "description": "Read a line slice from a workspace file (capped at 150 lines per call).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 150},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_pytest",
            "description": "Run pytest on a whitelisted workspace relative target inside an isolated process group.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "default": "tests"},
                    "timeout_sec": {"type": "integer", "default": 30},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file_block",
            "description": "ACI exact-block file editor requiring unique old_str match; supports dry_run diff preview.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_str": {"type": "string"},
                    "new_str": {"type": "string"},
                    "dry_run": {"type": "boolean", "default": False},
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
]


class InProcessToolBackend(ToolBackend):
    """Fast in-process tool backend for unit tests and mock ablation harnesses."""

    def __init__(
        self,
        handlers: dict[str, Callable[..., Any]],
        schemas: list[dict[str, Any]] | None = None,
    ) -> None:
        self.handlers = dict(handlers)
        if schemas is not None:
            self._schemas = list(schemas)
        else:
            known = {s["function"]["name"]: s for s in DEFAULT_REPO_TOOL_SCHEMAS}
            self._schemas = [
                known[name]
                if name in known
                else {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": f"In-process tool {name}",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
                for name in sorted(self.handlers.keys())
            ]

    async def list_tools(self) -> list[dict[str, Any]]:
        return list(self._schemas)

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        timeout_sec: float = 35.0,
    ) -> dict[str, Any]:
        fn = self.handlers.get(name)
        if fn is None:
            return {
                "ok": False,
                "error_type": "UnknownTool",
                "message": f"Tool '{name}' is not registered.",
            }
        try:
            res = fn(**arguments)
            if inspect.isawaitable(res):
                out = await asyncio.wait_for(res, timeout=timeout_sec)
            else:
                out = res
        except asyncio.TimeoutError:
            return {
                "ok": False,
                "error_type": "TimeoutError",
                "message": f"Tool '{name}' timed out after {timeout_sec}s.",
            }
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return {
                "ok": False,
                "error_type": type(exc).__name__,
                "message": str(exc),
            }

        if isinstance(out, dict):
            return out
        return {"ok": True, "content": str(out)}
