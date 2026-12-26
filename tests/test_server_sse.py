"""FastAPI SSE server, HITL resume, disconnect cancellation, and CLI integration tests."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest
import uvicorn

import cli
from harness import (
    HarnessRuntime,
    LLMResponse,
    MockLLMClient,
    RunConfig,
    RunStatus,
    ToolCallRequest,
)
from server.app import create_app


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _is_pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_pid_dead(pid: int, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _is_pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _is_pid_alive(pid)


def _parse_sse_text(raw: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    cur_id: int | None = None
    cur_event: str | None = None
    data_lines: list[str] = []
    for line in raw.splitlines():
        if not line:
            if data_lines:
                payload = json.loads("\n".join(data_lines))
                events.append({"id": cur_id, "event": cur_event, "payload": payload})
            cur_id = None
            cur_event = None
            data_lines = []
            continue
        if line.startswith(":"):
            continue
        if line.startswith("id:"):
            cur_id = int(line[3:].strip())
        elif line.startswith("event:"):
            cur_event = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].strip())
    if data_lines:
        events.append({"id": cur_id, "event": cur_event, "payload": json.loads("\n".join(data_lines))})
    return events


@asynccontextmanager
async def _live_uvicorn(app: Any) -> AsyncIterator[str]:
    port = _find_free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    base_url = f"http://127.0.0.1:{port}"

    deadline = time.monotonic() + 5.0
    async with httpx.AsyncClient() as probe:
        while time.monotonic() < deadline:
            try:
                r = await probe.get(f"{base_url}/health")
                if r.status_code == 200:
                    break
            except Exception:
                pass
            await asyncio.sleep(0.05)
    try:
        yield base_url
    finally:
        server.should_exit = True
        await asyncio.wait_for(task, timeout=5.0)


@pytest.fixture()
def demo_workspace(tmp_path: Path) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "app.py").write_text(
        "def compute(x: int) -> int:\n    return x + 1\n",
        encoding="utf-8",
    )
    (ws / "tests").mkdir()
    (ws / "tests" / "test_app.py").write_text(
        "from app import compute\n\ndef test_compute():\n    assert compute(2) == 3\n",
        encoding="utf-8",
    )
    return ws


# ---------------------------------------------------------------------------
# 1. HTML Viewer & Health Endpoints
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_index_serves_ui_html_and_health(tmp_path: Path):
    runtime = HarnessRuntime(
        llm_client=MockLLMClient(),
        config=RunConfig(runs_dir=str(tmp_path / "runs")),
    )
    app = create_app(runtime=runtime, runs_dir=tmp_path / "runs")

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        h = await client.get("/health")
        assert h.status_code == 200
        assert h.json() == {"ok": True}

        idx = await client.get("/")
        assert idx.status_code == 200
        assert "text/html" in idx.headers["content-type"]
        body = idx.text
        assert "RepoHarness" in body
        assert "EventSource" in body
        assert "hitlModal" in body
        assert "Prefix Cache" in body
        assert "Verifier" in body


# ---------------------------------------------------------------------------
# 2. End-to-End SSE Stream (Real MCP stdio) + Reconnect Replay
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sse_stream_end_to_end_and_replay_on_reconnect(demo_workspace: Path, tmp_path: Path):
    def _mock_handler(messages: list[dict[str, Any]], _tools: list[dict[str, Any]], role: str) -> LLMResponse:
        if role == "verifier":
            return LLMResponse(
                content='{"passed": true, "summary": "Verified app.py cleanly.", "checks": [{"name": "read", "passed": true, "evidence": "app.py checked"}], "evidence": ["app.py"], "blockers": []}',
                finish_reason="stop",
            )
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        if not tool_msgs:
            return LLMResponse(
                content="Let me inspect app.py.",
                tool_calls=[
                    ToolCallRequest(
                        id="call_read_1",
                        name="read_file_slice",
                        arguments_raw=json.dumps({"path": "app.py", "start_line": 1, "end_line": 50}),
                        arguments={"path": "app.py", "start_line": 1, "end_line": 50},
                    )
                ],
                finish_reason="tool_calls",
            )
        return LLMResponse(
            content='{"summary": "compute(x) returns x + 1."}',
            finish_reason="stop",
        )

    runs_dir = tmp_path / "runs"
    runtime = HarnessRuntime(
        llm_client=MockLLMClient(handler=_mock_handler),
        config=RunConfig(runs_dir=str(runs_dir)),
    )
    app = create_app(runtime=runtime, runs_dir=runs_dir)

    async with _live_uvicorn(app) as base_url:
        async with httpx.AsyncClient(timeout=20.0) as client:
            resp = await client.post(
                f"{base_url}/runs",
                json={
                    "task": "Inspect app.py and explain compute()",
                    "workspace": str(demo_workspace),
                    "mode": "B2",
                },
            )
            assert resp.status_code == 200
            run_id = resp.json()["run_id"]

            # Consume full SSE stream
            stream_resp = await client.get(f"{base_url}/runs/{run_id}/events")
            assert stream_resp.status_code == 200
            events = _parse_sse_text(stream_resp.text)
            event_names = [e["event"] for e in events]
            assert "run_start" in event_names
            assert "tool_call" in event_names
            assert "tool_result" in event_names
            assert "verifier_result" in event_names
            assert "final" in event_names
            assert [e["id"] for e in events] == list(range(1, len(events) + 1))

            # Full replay on reconnect
            replay_all = await client.get(f"{base_url}/runs/{run_id}/events")
            assert len(_parse_sse_text(replay_all.text)) == len(events)

            # Incremental replay via Last-Event-ID header
            replay_tail = await client.get(
                f"{base_url}/runs/{run_id}/events",
                headers={"Last-Event-ID": "2"},
            )
            tail_events = _parse_sse_text(replay_tail.text)
            assert len(tail_events) == len(events) - 2
            assert tail_events[0]["id"] == 3

            # Status + telemetry endpoint
            st = await client.get(f"{base_url}/runs/{run_id}")
            assert st.status_code == 200
            summary = st.json()
            assert summary["status"] == RunStatus.DONE.value
            assert summary["telemetry"]["tool_calls"] >= 1
            assert summary["verification"]["passed"] is True


# ---------------------------------------------------------------------------
# 3. HITL Pause (Survives Disconnect!) + Approve / Reject Resume
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hitl_pause_survives_disconnect_and_approve_resumes(
    demo_workspace: Path, tmp_path: Path
):
    def _edit_handler(messages: list[dict[str, Any]], _tools: list[dict[str, Any]], role: str) -> LLMResponse:
        if role == "verifier":
            return LLMResponse(
                content='{"passed": true, "summary": "Edit verified.", "checks": [], "evidence": [], "blockers": []}',
                finish_reason="stop",
            )
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        if not tool_msgs:
            return LLMResponse(
                content="Proposing edit to app.py.",
                tool_calls=[
                    ToolCallRequest(
                        id="call_edit_1",
                        name="edit_file_block",
                        arguments_raw=json.dumps(
                            {
                                "path": "app.py",
                                "old_str": "return x + 1",
                                "new_str": "return x + 2",
                            }
                        ),
                        arguments={
                            "path": "app.py",
                            "old_str": "return x + 1",
                            "new_str": "return x + 2",
                        },
                    )
                ],
                finish_reason="tool_calls",
            )
        return LLMResponse(content="Finished applying edit.", finish_reason="stop")

    runs_dir = tmp_path / "runs"
    runtime = HarnessRuntime(
        llm_client=MockLLMClient(handler=_edit_handler),
        config=RunConfig(runs_dir=str(runs_dir)),
    )
    app = create_app(runtime=runtime, runs_dir=runs_dir)

    async with _live_uvicorn(app) as base_url:
        async with httpx.AsyncClient(timeout=20.0) as client:
            r = await client.post(
                f"{base_url}/runs",
                json={
                    "task": "Change compute to return x + 2",
                    "workspace": str(demo_workspace),
                    "mode": "B2",
                    "enable_hitl": True,
                },
            )
            assert r.status_code == 200
            run_id = r.json()["run_id"]

            # Stream until HITL pause (server closes stream cleanly at WAIT_HITL)
            s1 = await client.get(f"{base_url}/runs/{run_id}/events")
            ev1 = _parse_sse_text(s1.text)
            assert any(e["event"] == "hitl_required" for e in ev1)
            hitl_ev = [e for e in ev1 if e["event"] == "hitl_required"][-1]
            assert "-    return x + 1" in hitl_ev["payload"]["data"]["diff_preview"]
            assert "+    return x + 2" in hitl_ev["payload"]["data"]["diff_preview"]
            last_id = ev1[-1]["id"]

            # File must NOT have been modified yet, and run must remain WAIT_HITL (not CANCELLED!)
            assert "return x + 1" in (demo_workspace / "app.py").read_text(encoding="utf-8")
            st1 = (await client.get(f"{base_url}/runs/{run_id}")).json()
            assert st1["status"] == RunStatus.WAIT_HITL.value
            assert st1["pending_approval"] is not None

            # Approve and resume!
            ap = await client.post(
                f"{base_url}/runs/{run_id}/approve",
                json={"approved": True, "reason": "Looks good"},
            )
            assert ap.status_code == 200
            assert ap.json()["status"] == RunStatus.RUNNING.value

            # Reconnect with ?after=last_id — verify ZERO dropped events across resume!
            s2 = await client.get(f"{base_url}/runs/{run_id}/events", params={"after": last_id})
            ev2 = _parse_sse_text(s2.text)
            names2 = [e["event"] for e in ev2]
            assert "hitl_resolved" in names2
            assert "tool_result" in names2
            assert "final" in names2

            # Verify edit was applied on disk and run finished DONE
            assert "return x + 2" in (demo_workspace / "app.py").read_text(encoding="utf-8")
            st2 = (await client.get(f"{base_url}/runs/{run_id}")).json()
            assert st2["status"] == RunStatus.DONE.value

            # Approving a finished run returns 409 Conflict
            ap_again = await client.post(
                f"{base_url}/runs/{run_id}/approve",
                json={"approved": True},
            )
            assert ap_again.status_code == 409

            # Also verify HITL Rejection leaves file untouched and finishes cleanly
            (demo_workspace / "app.py").write_text(
                "def compute(x: int) -> int:\n    return x + 1\n", encoding="utf-8"
            )
            r_rej = await client.post(
                f"{base_url}/runs",
                json={
                    "task": "Propose edit to reject",
                    "workspace": str(demo_workspace),
                    "mode": "B2",
                    "enable_hitl": True,
                },
            )
            rej_id = r_rej.json()["run_id"]
            s_rej1 = await client.get(f"{base_url}/runs/{rej_id}/events")
            ev_rej1 = _parse_sse_text(s_rej1.text)
            assert any(e["event"] == "hitl_required" for e in ev_rej1)

            rej_resp = await client.post(
                f"{base_url}/runs/{rej_id}/approve",
                json={"approved": False, "reason": "Do not modify app.py"},
            )
            assert rej_resp.status_code == 200
            s_rej2 = await client.get(
                f"{base_url}/runs/{rej_id}/events", params={"after": ev_rej1[-1]["id"]}
            )
            ev_rej2 = _parse_sse_text(s_rej2.text)
            assert any(
                e["event"] == "hitl_resolved" and e["payload"]["data"]["approved"] is False
                for e in ev_rej2
            )
            assert any(e["event"] == "final" for e in ev_rej2)
            assert "return x + 1" in (demo_workspace / "app.py").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 4a. SSE Disconnect Immediately Aborts Upstream LLM Stream (Real TCP uvicorn)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sse_client_disconnect_aborts_llm_stream_immediately(
    demo_workspace: Path, tmp_path: Path
):
    mock_llm = MockLLMClient(
        responses=[
            LLMResponse(
                content="A" * 400,
                finish_reason="stop",
            )
        ],
        chunk_delay_sec=0.35,
    )
    runs_dir = tmp_path / "runs"
    runtime = HarnessRuntime(
        llm_client=mock_llm,
        config=RunConfig(runs_dir=str(runs_dir)),
    )
    app = create_app(runtime=runtime, runs_dir=runs_dir)

    async with _live_uvicorn(app) as base_url:
        async with httpx.AsyncClient(timeout=15.0) as client:
            r = await client.post(
                f"{base_url}/runs",
                json={
                    "task": "Stream slow response",
                    "workspace": str(demo_workspace),
                    "mode": "B2",
                },
            )
            run_id = r.json()["run_id"]

            # Connect to SSE and abruptly close the TCP stream mid-response
            async with client.stream("GET", f"{base_url}/runs/{run_id}/events") as sse:
                async for line in sse.aiter_lines():
                    if line.startswith("event: thought_delta") or line.startswith("event: step_start"):
                        break

            # Wait briefly for Per-Run worker to observe cancel_event and unwind cleanly
            managed = app.state.run_manager.get_run(run_id)
            assert managed is not None and managed.worker is not None
            await asyncio.wait_for(managed.worker, timeout=3.0)

            assert managed.cancel_event.is_set() is True
            assert mock_llm.aborted_count >= 1
            st = (await client.get(f"{base_url}/runs/{run_id}")).json()
            assert st["status"] == RunStatus.CANCELLED.value


# ---------------------------------------------------------------------------
# 4b. SSE Disconnect Mid-run_pytest Kills Grandchild Process Group (Real MCP stdio!)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sse_client_disconnect_kills_mcp_pytest_grandchild(
    demo_workspace: Path, tmp_path: Path
):
    pid_file = demo_workspace / "sse_grandchild.pid"
    (demo_workspace / "tests" / "test_hang.py").write_text(
        "import subprocess, sys, time\n"
        "from pathlib import Path\n\n"
        "def test_hang_grandchild():\n"
        "    p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"    Path({str(pid_file)!r}).write_text(str(p.pid), encoding='utf-8')\n"
        "    time.sleep(60)\n",
        encoding="utf-8",
    )

    mock_llm = MockLLMClient(
        responses=[
            LLMResponse(
                content="Running hanging test suite.",
                tool_calls=[
                    ToolCallRequest(
                        id="call_pytest_hang",
                        name="run_pytest",
                        arguments_raw=json.dumps({"target": "tests/test_hang.py", "timeout_sec": 30}),
                        arguments={"target": "tests/test_hang.py", "timeout_sec": 30},
                    )
                ],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="Done.", finish_reason="stop"),
        ]
    )
    runs_dir = tmp_path / "runs"
    runtime = HarnessRuntime(
        llm_client=mock_llm,
        config=RunConfig(runs_dir=str(runs_dir)),
    )
    app = create_app(runtime=runtime, runs_dir=runs_dir)

    async with _live_uvicorn(app) as base_url:
        async with httpx.AsyncClient(timeout=20.0) as client:
            r = await client.post(
                f"{base_url}/runs",
                json={
                    "task": "Run hanging test",
                    "workspace": str(demo_workspace),
                    "mode": "B2",
                },
            )
            run_id = r.json()["run_id"]

            # Keep SSE open while pytest spawns its grandchild, then abruptly disconnect!
            async with client.stream("GET", f"{base_url}/runs/{run_id}/events") as sse:
                async def _consume() -> None:
                    async for _line in sse.aiter_lines():
                        pass

                consumer = asyncio.create_task(_consume())
                try:
                    deadline = time.monotonic() + 10.0
                    while not pid_file.exists() and time.monotonic() < deadline:
                        await asyncio.sleep(0.05)
                    assert pid_file.exists(), "Pytest grandchild did not start before disconnect"
                finally:
                    consumer.cancel()
                    try:
                        await consumer
                    except asyncio.CancelledError:
                        pass
                # Exiting `async with client.stream(...)` closes the SSE connection!

            grandchild_pid = int(pid_file.read_text(encoding="utf-8").strip())
            managed = app.state.run_manager.get_run(run_id)
            assert managed is not None and managed.worker is not None
            await asyncio.wait_for(managed.worker, timeout=4.0)

            assert managed.cancel_event.is_set() is True
            assert _wait_pid_dead(grandchild_pid, timeout=3.0), (
                f"Grandchild PID {grandchild_pid} survived SSE disconnect!"
            )
            st = (await client.get(f"{base_url}/runs/{run_id}")).json()
            assert st["status"] == RunStatus.CANCELLED.value


# ---------------------------------------------------------------------------
# 5. Explicit Cancel Endpoint & Error Status Codes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancel_endpoint_and_error_handling(demo_workspace: Path, tmp_path: Path):
    mock_llm = MockLLMClient(
        responses=[LLMResponse(content="B" * 300, finish_reason="stop")],
        chunk_delay_sec=0.3,
    )
    runs_dir = tmp_path / "runs"
    runtime = HarnessRuntime(
        llm_client=mock_llm,
        config=RunConfig(runs_dir=str(runs_dir)),
    )
    app = create_app(runtime=runtime, runs_dir=runs_dir)

    async with _live_uvicorn(app) as base_url:
        async with httpx.AsyncClient(timeout=15.0) as client:
            # 400 on nonexistent workspace
            bad_ws = await client.post(
                f"{base_url}/runs",
                json={"task": "hi", "workspace": str(tmp_path / "does_not_exist")},
            )
            assert bad_ws.status_code == 400

            # 404 on unknown run
            assert (await client.get(f"{base_url}/runs/no_such_run")).status_code == 404
            assert (await client.post(f"{base_url}/runs/no_such_run/cancel")).status_code == 404
            assert (
                await client.post(f"{base_url}/runs/no_such_run/approve", json={"approved": True})
            ).status_code == 404

            # Explicit POST /cancel stops active run
            r = await client.post(
                f"{base_url}/runs",
                json={"task": "Slow run", "workspace": str(demo_workspace), "mode": "B2"},
            )
            run_id = r.json()["run_id"]
            await asyncio.sleep(0.1)
            c = await client.post(f"{base_url}/runs/{run_id}/cancel")
            assert c.status_code == 200
            assert c.json()["cancelled"] is True

            managed = app.state.run_manager.get_run(run_id)
            assert managed is not None and managed.worker is not None
            await asyncio.wait_for(managed.worker, timeout=3.0)
            st = (await client.get(f"{base_url}/runs/{run_id}")).json()
            assert st["status"] == RunStatus.CANCELLED.value


# ---------------------------------------------------------------------------
# 6. CLI run (--mock) & replay Smoke Test
# ---------------------------------------------------------------------------


def test_cli_run_mock_and_replay(demo_workspace: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    runs_dir = tmp_path / "cli_runs"
    rc_run = cli.main(
        [
            "run",
            "--workspace",
            str(demo_workspace),
            "--task",
            "Mock audit",
            "--runs-dir",
            str(runs_dir),
            "--run-id",
            "cli_smoke_1",
            "--mock",
            "--no-interactive",
        ]
    )
    assert rc_run == 0
    out_run = capsys.readouterr().out
    assert "cli_smoke_1" in out_run
    assert "DONE" in out_run

    rc_replay = cli.main(
        [
            "replay",
            "--run-id",
            "cli_smoke_1",
            "--runs-dir",
            str(runs_dir),
        ]
    )
    assert rc_replay == 0
    out_rep = capsys.readouterr().out
    assert "Trace Replay: cli_smoke_1" in out_rep

    rc_json = cli.main(
        [
            "replay",
            "--run-id",
            "cli_smoke_1",
            "--runs-dir",
            str(runs_dir),
            "--json",
        ]
    )
    assert rc_json == 0
    rep_json = json.loads(capsys.readouterr().out)
    assert rep_json["state"]["run_id"] == "cli_smoke_1"
    assert len(rep_json["spans"]) >= 1
