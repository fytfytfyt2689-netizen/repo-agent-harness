"""Comprehensive unit and MCP stdio integration tests for mcp_server.repo_tools."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest

from mcp_server.repo_tools import (
    MAX_READ_LINES,
    TOOL_NAMES,
    rollback_edit,
    tool_edit_file_block,
    tool_grep_search,
    tool_list_tree,
    tool_read_file_slice,
    tool_run_pytest,
    tool_run_pytest_async,
)


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_pid_dead(pid: int, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _is_pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _is_pid_alive(pid)


@pytest.fixture()
def sample_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "repo"
    ws.mkdir()

    # Normal source files
    (ws / "src").mkdir()
    (ws / "src" / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n\n"
        "def mul(a: int, b: int) -> int:\n"
        "    return a * b\n",
        encoding="utf-8",
    )
    (ws / "src" / "long_file.py").write_text(
        "".join(f"line_{i} = {i}\n" for i in range(1, 251)),
        encoding="utf-8",
    )
    (ws / "src" / "dup.py").write_text(
        "def f1():\n    return 1\n\ndef f2():\n    return 1\n",
        encoding="utf-8",
    )
    (ws / "src" / "binary.dat").write_bytes(b"\x00\x01\x02\xffbinary")

    # Ignored directories
    (ws / ".git").mkdir()
    (ws / ".git" / "config").write_text("[core]\n\ttoken = SUPER_SECRET_GIT\n", encoding="utf-8")
    (ws / "__pycache__").mkdir()
    (ws / "__pycache__" / "junk.pyc").write_bytes(b"\x00pyc")
    (ws / ".venv").mkdir()
    (ws / ".venv" / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (ws / "node_modules").mkdir()
    (ws / "node_modules" / "pkg.js").write_text("console.log('hi')\n", encoding="utf-8")

    # Sensitive files
    (ws / ".env").write_text("DEEPSEEK_API_KEY=sk-secret-env-value\n", encoding="utf-8")
    (ws / ".env.local").write_text("SECRET_LOCAL=1\n", encoding="utf-8")
    (ws / ".env.example").write_text("DEEPSEEK_API_KEY=your-key-here\n", encoding="utf-8")
    (ws / "certs").mkdir()
    (ws / "certs" / "server.pem").write_text("-----BEGIN PRIVATE KEY-----\n", encoding="utf-8")
    (ws / "id_rsa").write_text("-----BEGIN OPENSSH PRIVATE KEY-----\n", encoding="utf-8")

    # Tests inside workspace
    (ws / "tests").mkdir()
    (ws / "tests" / "test_math.py").write_text(
        "import os\n"
        "from src.math_ops import add, mul\n\n"
        "def test_add():\n"
        "    assert add(2, 3) == 5\n\n"
        "def test_mul_fail():\n"
        "    assert mul(2, 3) == 999\n\n"
        "def test_env_stripped():\n"
        "    assert 'DEEPSEEK_API_KEY' not in os.environ\n",
        encoding="utf-8",
    )
    (ws / "src" / "__init__.py").write_text("", encoding="utf-8")

    # Outside file & escaping symlink
    outside = tmp_path / "outside_secret.txt"
    outside.write_text("OUTSIDE_TOP_SECRET\n", encoding="utf-8")
    (ws / "escape_link.txt").symlink_to(outside)

    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    (outside_dir / "leak.py").write_text("LEAK = 1\n", encoding="utf-8")
    (ws / "escape_dir").symlink_to(outside_dir)

    # Symlink inside workspace aliasing sensitive .env
    (ws / "innocent_alias.txt").symlink_to(ws / ".env")

    return ws


# ---------------------------------------------------------------------------
# 1. Confinement & Sensitive File Policy
# ---------------------------------------------------------------------------


def test_path_escape_and_symlink_blocked_across_tools(sample_workspace: Path, tmp_path: Path):
    outside = str(tmp_path / "outside_secret.txt")
    for bad_path in ("../outside_secret.txt", outside, "escape_link.txt", "escape_dir/leak.py"):
        r_read = tool_read_file_slice(sample_workspace, bad_path)
        assert r_read["ok"] is False
        assert r_read["error_type"] == "PathEscapeError"

        r_edit = tool_edit_file_block(sample_workspace, bad_path, "a", "b")
        assert r_edit["ok"] is False
        assert r_edit["error_type"] == "PathEscapeError"

        r_grep = tool_grep_search(sample_workspace, "OUTSIDE", rel_path=bad_path)
        assert r_grep["ok"] is False
        assert r_grep["error_type"] == "PathEscapeError"

    for bad_dir in ("..", str(tmp_path), "escape_dir"):
        r_tree = tool_list_tree(sample_workspace, rel_path=bad_dir)
        assert r_tree["ok"] is False
        assert r_tree["error_type"] == "PathEscapeError"


def test_sensitive_files_blocked_and_never_leaked(sample_workspace: Path):
    sensitive_paths = [
        ".env",
        ".env.local",
        "certs/server.pem",
        "id_rsa",
        ".git/config",
        "innocent_alias.txt",  # symlink -> .env
    ]
    for path in sensitive_paths:
        res_read = tool_read_file_slice(sample_workspace, path)
        assert res_read["ok"] is False, f"expected read blocked for {path}"
        assert res_read["error_type"] == "SensitiveFileError"

        res_edit = tool_edit_file_block(sample_workspace, path, "a", "b")
        assert res_edit["ok"] is False, f"expected edit blocked for {path}"
        assert res_edit["error_type"] == "SensitiveFileError"

    # .env.example template is explicitly allowed
    res_example = tool_read_file_slice(sample_workspace, ".env.example")
    assert res_example["ok"] is True
    assert "your-key-here" in res_example["content"]

    # grep_search from root must never scan .env, .git/config, *.pem, id_rsa, or escaping symlinks
    for secret in ("sk-secret-env-value", "SUPER_SECRET_GIT", "BEGIN PRIVATE KEY", "OUTSIDE_TOP_SECRET"):
        res = tool_grep_search(sample_workspace, secret)
        assert res["ok"] is True
        assert res["match_count"] == 0


# ---------------------------------------------------------------------------
# 2. list_tree
# ---------------------------------------------------------------------------


def test_list_tree_deterministic_skips_ignored_and_truncates(sample_workspace: Path):
    res1 = tool_list_tree(sample_workspace, ".", max_depth=3, max_entries=200)
    res2 = tool_list_tree(sample_workspace, ".", max_depth=3, max_entries=200)
    assert res1["ok"] is True
    assert res1["entries"] == res2["entries"]

    entries = res1["entries"]
    assert "src/" in entries
    assert "src/math_ops.py" in entries
    assert "tests/test_math.py" in entries

    # Skipped dirs and sensitive files / escaping symlinks must be absent
    for forbidden in (".git/", "__pycache__/", ".venv/", "node_modules/", ".env", "id_rsa", "escape_link.txt"):
        assert forbidden not in entries

    # Depth and entry cap
    capped = tool_list_tree(sample_workspace, ".", max_depth=1, max_entries=2)
    assert capped["ok"] is True
    assert capped["truncated"] is True
    assert len(capped["entries"]) == 2

    # Passing a file returns NotADirectory
    bad = tool_list_tree(sample_workspace, "src/math_ops.py")
    assert bad["ok"] is False
    assert bad["error_type"] == "NotADirectory"


# ---------------------------------------------------------------------------
# 3. grep_search
# ---------------------------------------------------------------------------


def test_grep_search_regex_literal_and_limits(sample_workspace: Path):
    res = tool_grep_search(sample_workspace, r"def (add|mul)\(")
    assert res["ok"] is True
    assert res["match_count"] == 2
    assert "src/math_ops.py:1:def add(a: int, b: int) -> int:" in res["formatted"]

    # Invalid regex returns structured error
    bad = tool_grep_search(sample_workspace, "[unclosed")
    assert bad["ok"] is False
    assert bad["error_type"] == "InvalidRegex"
    assert "literal=True" in bad["hint"]

    # Literal mode handles regex metacharacters cleanly
    lit = tool_grep_search(sample_workspace, "add(2, 3)", literal=True)
    assert lit["ok"] is True
    assert lit["match_count"] == 1

    # max_matches truncation
    many = tool_grep_search(sample_workspace, r"line_\d+", rel_path="src/long_file.py", max_matches=5)
    assert many["ok"] is True
    assert many["match_count"] == 5
    assert many["truncated"] is True


# ---------------------------------------------------------------------------
# 4. read_file_slice
# ---------------------------------------------------------------------------


def test_read_file_slice_hard_cap_and_metadata(sample_workspace: Path):
    res = tool_read_file_slice(sample_workspace, "src/long_file.py", start_line=1, end_line=400)
    assert res["ok"] is True
    assert res["total_lines"] == 250
    assert res["start_line"] == 1
    assert res["end_line"] == MAX_READ_LINES
    assert res["line_count"] == MAX_READ_LINES
    assert res["capped_to_max_lines"] is True
    assert res["truncated"] is True
    assert "line_1 = 1" in res["content"]
    assert "line_150 = 150" in res["content"]
    assert "line_151 = 151" not in res["content"]

    # Tail slice
    tail = tool_read_file_slice(sample_workspace, "src/long_file.py", start_line=245, end_line=260)
    assert tail["ok"] is True
    assert tail["start_line"] == 245
    assert tail["end_line"] == 250
    assert tail["truncated"] is False

    # Out of range
    oor = tool_read_file_slice(sample_workspace, "src/long_file.py", start_line=999, end_line=1005)
    assert oor["ok"] is False
    assert oor["error_type"] == "LineOutOfRange"

    # Binary file
    bin_res = tool_read_file_slice(sample_workspace, "src/binary.dat")
    assert bin_res["ok"] is False
    assert bin_res["error_type"] == "BinaryFile"


# ---------------------------------------------------------------------------
# 5. edit_file_block & rollback_edit
# ---------------------------------------------------------------------------


def test_edit_file_block_errors_dry_run_apply_and_rollback(sample_workspace: Path):
    # NotFound returns nearest_snippet
    nf = tool_edit_file_block(
        sample_workspace,
        "src/math_ops.py",
        "def add(a, b):\n    return a - b",
        "def add(a, b):\n    return a + b",
    )
    assert nf["ok"] is False
    assert nf["error_type"] == "NotFound"
    assert "nearest_snippet" in nf and "def add" in nf["nearest_snippet"]

    # AmbiguousMatch returns count and lines
    amb = tool_edit_file_block(sample_workspace, "src/dup.py", "return 1", "return 2")
    assert amb["ok"] is False
    assert amb["error_type"] == "AmbiguousMatch"
    assert amb["count"] == 2
    assert len(amb["match_lines"]) == 2

    # dry_run produces diff without modifying disk or creating backup
    original_text = (sample_workspace / "src" / "math_ops.py").read_text(encoding="utf-8")
    dry = tool_edit_file_block(
        sample_workspace,
        "src/math_ops.py",
        "def mul(a: int, b: int) -> int:\n    return a * b\n",
        "def mul(a: int, b: int) -> int:\n    return a * b + 0\n",
        dry_run=True,
    )
    assert dry["ok"] is True
    assert dry["dry_run"] is True
    assert dry["applied"] is False
    assert dry["backup_path"] is None
    assert "-    return a * b" in dry["diff"]
    assert "+    return a * b + 0" in dry["diff"]
    assert (sample_workspace / "src" / "math_ops.py").read_text(encoding="utf-8") == original_text

    # Apply edit atomically and verify backup + rollback
    applied = tool_edit_file_block(
        sample_workspace,
        "src/math_ops.py",
        "def mul(a: int, b: int) -> int:\n    return a * b\n",
        "def mul(a: int, b: int) -> int:\n    return a * b + 1\n",
        dry_run=False,
    )
    assert applied["ok"] is True
    assert applied["applied"] is True
    assert applied["backup_path"] is not None
    assert applied["before_sha256"] != applied["after_sha256"]
    assert "return a * b + 1" in (sample_workspace / "src" / "math_ops.py").read_text(encoding="utf-8")

    # Backup directory is hidden from list_tree
    tree = tool_list_tree(sample_workspace)
    assert ".repoharness_backups/" not in tree["entries"]

    # Rollback restores exact original text & SHA256
    rb = rollback_edit(sample_workspace, applied["backup_path"])
    assert rb["ok"] is True
    assert rb["restored_sha256"] == applied["before_sha256"]
    assert (sample_workspace / "src" / "math_ops.py").read_text(encoding="utf-8") == original_text


# ---------------------------------------------------------------------------
# 6. run_pytest security, env sanitization & process-group grandchild SIGKILL
# ---------------------------------------------------------------------------


def test_run_pytest_nodeids_security_and_env_strip(sample_workspace: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-must-not-leak-to-pytest")

    # Passing nodeid + env check
    res_pass = tool_run_pytest(sample_workspace, "tests/test_math.py::test_env_stripped", timeout_sec=15)
    assert res_pass["ok"] is True
    assert res_pass["passed"] is True
    assert res_pass["exit_code"] == 0

    # Failing nodeid
    res_fail = tool_run_pytest(sample_workspace, "tests/test_math.py::test_mul_fail", timeout_sec=15)
    assert res_fail["ok"] is True
    assert res_fail["passed"] is False
    assert res_fail["exit_code"] == 1

    # Flag injection / shell injection / path escape all rejected
    for bad_target in (
        "-o",
        "--rootdir=/tmp",
        "tests -k add",
        "tests; echo hacked",
        "../outside",
        "escape_dir",
        ".env",
    ):
        r = tool_run_pytest(sample_workspace, bad_target, timeout_sec=5)
        assert r["ok"] is False, f"expected rejection for target {bad_target!r}"
        assert r["error_type"] in {"InvalidPytestTarget", "PathEscapeError", "SensitiveFileError"}


def _write_hanging_grandchild_test(ws: Path, pid_file_name: str = "grandchild.pid") -> Path:
    pid_file = ws / pid_file_name
    test_file = ws / "tests" / "test_hang_grandchild.py"
    test_file.write_text(
        "import subprocess, sys, time\n"
        "from pathlib import Path\n\n"
        "def test_spawns_grandchild_and_hangs():\n"
        "    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"    Path({str(pid_file)!r}).write_text(str(child.pid), encoding='utf-8')\n"
        "    time.sleep(60)\n",
        encoding="utf-8",
    )
    return pid_file


def test_run_pytest_timeout_kills_grandchild_process_group(sample_workspace: Path):
    pid_file = _write_hanging_grandchild_test(sample_workspace, "sync_grandchild.pid")

    res = tool_run_pytest(sample_workspace, "tests/test_hang_grandchild.py", timeout_sec=2)
    assert res["ok"] is False
    assert res["error_type"] == "TimeoutError"
    assert res["timed_out"] is True

    assert pid_file.exists(), "Test did not spawn grandchild before timeout"
    grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
    assert _wait_pid_dead(grandchild_pid, timeout=2.0), (
        f"Grandchild PID {grandchild_pid} survived run_pytest timeout!"
    )


@pytest.mark.asyncio
async def test_run_pytest_async_cancel_kills_grandchild_process_group(sample_workspace: Path):
    pid_file = _write_hanging_grandchild_test(sample_workspace, "async_grandchild.pid")

    task = asyncio.create_task(
        tool_run_pytest_async(sample_workspace, "tests/test_hang_grandchild.py", timeout_sec=30)
    )
    # Wait until grandchild PID file is created
    deadline = time.monotonic() + 8.0
    while not pid_file.exists() and time.monotonic() < deadline:
        await asyncio.sleep(0.05)
    assert pid_file.exists(), "Grandchild process did not start in time"
    grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
    assert _is_pid_alive(grandchild_pid)

    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert _wait_pid_dead(grandchild_pid, timeout=2.0), (
        f"Grandchild PID {grandchild_pid} survived async cancellation!"
    )


# ---------------------------------------------------------------------------
# 7. Real Official MCP SDK stdio integration + disconnect cleanup
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_mcp_stdio_server_tools_and_disconnect_kills_grandchild(sample_workspace: Path):
    mcp_pkg = pytest.importorskip("mcp")
    assert mcp_pkg is not None
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)

    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.repo_tools", "--workspace", str(sample_workspace)],
        env=env,
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            listed = await session.list_tools()
            names = tuple(t.name for t in listed.tools)
            assert set(names) == set(TOOL_NAMES)
            assert len(names) == 5

            # Exercise all 5 tools over real stdio JSON-RPC
            tree_res = await session.call_tool("list_tree", {"rel_path": "."})
            tree_payload = json.loads(tree_res.content[0].text)
            assert tree_payload["ok"] is True
            assert "src/math_ops.py" in tree_payload["entries"]

            grep_res = await session.call_tool("grep_search", {"pattern": "def add"})
            grep_payload = json.loads(grep_res.content[0].text)
            assert grep_payload["ok"] is True
            assert grep_payload["match_count"] == 1

            sec_res = await session.call_tool("read_file_slice", {"path": ".env"})
            sec_payload = json.loads(sec_res.content[0].text)
            assert sec_payload["ok"] is False
            assert sec_payload["error_type"] == "SensitiveFileError"

            edit_res = await session.call_tool(
                "edit_file_block",
                {
                    "path": "src/math_ops.py",
                    "old_str": "return a + b",
                    "new_str": "return a + b  # ok",
                    "dry_run": True,
                },
            )
            edit_payload = json.loads(edit_res.content[0].text)
            assert edit_payload["ok"] is True
            assert edit_payload["dry_run"] is True
            assert "+    return a + b  # ok" in edit_payload["diff"]

            pytest_res = await session.call_tool(
                "run_pytest",
                {"target": "tests/test_math.py::test_add", "timeout_sec": 15},
            )
            pytest_payload = json.loads(pytest_res.content[0].text)
            assert pytest_payload["ok"] is True
            assert pytest_payload["passed"] is True

    # Also verify REPOHARNESS_WORKSPACE env var works without --workspace flag
    env_with_ws = dict(env)
    env_with_ws["REPOHARNESS_WORKSPACE"] = str(sample_workspace)
    env_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "mcp_server.repo_tools"],
        env=env_with_ws,
    )
    async with stdio_client(env_params) as (r_stream, w_stream):
        async with ClientSession(r_stream, w_stream) as session:
            await session.initialize()
            res = await session.call_tool("list_tree", {"rel_path": "src"})
            payload = json.loads(res.content[0].text)
            assert payload["ok"] is True
            assert "src/math_ops.py" in payload["entries"]

    # Now verify that closing/disconnecting the stdio session mid-pytest kills grandchildren
    pid_file = _write_hanging_grandchild_test(sample_workspace, "mcp_grandchild.pid")

    async def _run_and_abort() -> int:
        async with stdio_client(server_params) as (r_stream, w_stream):
            async with ClientSession(r_stream, w_stream) as session:
                await session.initialize()
                call_task = asyncio.create_task(
                    session.call_tool(
                        "run_pytest",
                        {"target": "tests/test_hang_grandchild.py", "timeout_sec": 30},
                    )
                )
                deadline = time.monotonic() + 8.0
                while not pid_file.exists() and time.monotonic() < deadline:
                    await asyncio.sleep(0.05)
                assert pid_file.exists(), "Grandchild process did not start under MCP server"
                gpid = int(pid_file.read_text(encoding="utf-8").strip())
                call_task.cancel()
                try:
                    await call_task
                except BaseException:
                    pass
                return gpid

    grandchild_pid = await _run_and_abort()
    assert _wait_pid_dead(grandchild_pid, timeout=3.0), (
        f"Grandchild PID {grandchild_pid} survived MCP stdio server shutdown!"
    )


def test_mcp_server_sigterm_kills_grandchild_process_group(sample_workspace: Path):
    """Sending SIGTERM to the MCP server subprocess while run_pytest is active must kill grandchildren."""
    import subprocess

    pid_file = _write_hanging_grandchild_test(sample_workspace, "sigterm_grandchild.pid")
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)

    # Spawn a python runner that registers a live pytest process group via repo_tools
    # and handles SIGTERM identically to repo_tools.main().
    runner_code = (
        "import sys\n"
        "from mcp_server.repo_tools import _install_signal_handlers, tool_run_pytest\n"
        "_install_signal_handlers()\n"
        f"tool_run_pytest({str(sample_workspace)!r}, 'tests/test_hang_grandchild.py', timeout_sec=30)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", runner_code],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        deadline = time.monotonic() + 8.0
        while not pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert pid_file.exists(), "Grandchild did not start before SIGTERM test"
        grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
        assert _is_pid_alive(grandchild_pid)

        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=5.0)
        assert _wait_pid_dead(grandchild_pid, timeout=2.0), (
            f"Grandchild PID {grandchild_pid} survived SIGTERM to server!"
        )
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3.0)
