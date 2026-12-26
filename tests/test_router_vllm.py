"""Offline unit & integration tests for VLLMClient, Prometheus APC metrics, and HybridModelRouter."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from harness.llm import (
    MockLLMClient,
    VLLMClient,
    _parse_inline_tool_calls,
    compute_decode_metrics,
    estimate_self_hosted_gpu_cost_rmb,
    parse_vllm_prometheus_metrics,
)
from harness.mcp_client import DEFAULT_REPO_TOOL_SCHEMAS, InProcessToolBackend
from harness.models import HarnessMode, LLMResponse, LLMUsage, RunConfig, RunStatus, ToolCallRequest
from harness.router import HybridModelRouter, RouterConfig, format_router_summary_markdown
from harness.runtime import HarnessRuntime
from harness.telemetry import load_trace


def test_parse_vllm_prometheus_metrics_v0_and_v1_names() -> None:
    sample = """
# HELP vllm:prefix_cache_hits_total Number of prefix cache hits
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{model_name="Qwen/Qwen2.5-Coder-7B-Instruct"} 42000.0
vllm:prefix_cache_queries_total{model_name="Qwen/Qwen2.5-Coder-7B-Instruct"} 56000.0
vllm:kv_cache_usage_perc{model_name="Qwen/Qwen2.5-Coder-7B-Instruct"} 0.185
vllm:prompt_tokens_total{model_name="Qwen/Qwen2.5-Coder-7B-Instruct"} 56000.0
vllm:generation_tokens_total{model_name="Qwen/Qwen2.5-Coder-7B-Instruct"} 3100.0
"""
    parsed = parse_vllm_prometheus_metrics(sample)
    assert parsed["prefix_cache_hits"] == 42000.0
    assert parsed["prefix_cache_queries"] == 56000.0
    assert parsed["prefix_cache_hit_rate"] == 0.75
    assert parsed["kv_cache_usage_perc"] == 0.185
    assert parsed["prompt_tokens_total"] == 56000.0
    assert parsed["generation_tokens_total"] == 3100.0


def test_compute_decode_metrics_and_gpu_cost() -> None:
    tpot, tps = compute_decode_metrics(completion_tokens=51, ttft_ms=100.0, latency_ms=1100.0)
    assert tpot == 20.0
    assert tps == 50.0

    # 3600 ms = 0.001 hr at ¥5.0/hr => ¥0.005
    assert estimate_self_hosted_gpu_cost_rmb(3600.0, 5.0) == 0.005
    assert estimate_self_hosted_gpu_cost_rmb(3600.0, 0.0) == 0.0


@pytest.mark.asyncio
async def test_vllm_client_streaming_hermes_tool_calls_and_cached_tokens() -> None:
    """Verify VLLMClient handles OpenAI-compat SSE, prompt_tokens_details.cached_tokens, index=None & /metrics."""
    sse_body = (
        'data: {"choices":[{"delta":{"content":"Inspecting "},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"delta":{"tool_calls":[{"index":null,"id":"chatcmpl-tool-1","function":{"name":"read_file_slice","arguments":"{\\"path\\":\\"app.py\\",\\"start_line\\":1,\\"end_line\\":20}"}}]},"finish_reason":"tool_calls"}],'
        '"usage":{"prompt_tokens":2000,"completion_tokens":45,"total_tokens":2045,"prompt_tokens_details":{"cached_tokens":1536}}}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")

    prom_body = (
        'vllm:prefix_cache_hits_total{model_name="qwen"} 1536\n'
        'vllm:prefix_cache_queries_total{model_name="qwen"} 2000\n'
    ).encode("utf-8")

    seen_payloads: list[dict[str, Any]] = []

    def mock_transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/metrics":
            return httpx.Response(200, content=prom_body)
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        return httpx.Response(200, content=sse_body, headers={"Content-Type": "text/event-stream"})

    client = VLLMClient(
        base_url="http://127.0.0.1:8000/v1",
        api_key="EMPTY",
        default_model="Qwen/Qwen2.5-Coder-7B-Instruct",
        max_tokens=1024,
        hourly_gpu_cost_rmb=5.0,
    )
    await client._client.aclose()
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(mock_transport))

    resp = await client.stream_chat(
        messages=[{"role": "user", "content": "read app.py"}],
        tools=DEFAULT_REPO_TOOL_SCHEMAS[:1],
        model="",
    )
    metrics = await client.fetch_server_metrics()
    await client.aclose()

    assert seen_payloads[0]["model"] == "Qwen/Qwen2.5-Coder-7B-Instruct"
    assert seen_payloads[0]["max_tokens"] == 1024
    assert resp.provider == "vllm"
    assert resp.content == "Inspecting "
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "read_file_slice"
    assert resp.tool_calls[0].arguments == {"path": "app.py", "start_line": 1, "end_line": 20}
    assert resp.usage.prompt_tokens == 2000
    assert resp.usage.prompt_cache_hit_tokens == 1536
    assert resp.usage.prompt_cache_miss_tokens == 464
    assert resp.tokens_per_sec > 0
    assert resp.tpot_ms > 0
    assert metrics["prefix_cache_hit_rate"] == pytest.approx(0.768)


@pytest.mark.asyncio
async def test_hybrid_router_decisions_and_escalation_rules() -> None:
    """Verify deterministic routing across retrieval, large log offload, verifier, tool errors, and deep steps."""
    local = MockLLMClient(
        handler=lambda _m, _t, _r: LLMResponse(content="local_ok", model="local-7b", provider="vllm")
    )
    cloud = MockLLMClient(
        handler=lambda _m, _t, _r: LLMResponse(content="cloud_ok", model="deepseek-chat", provider="deepseek")
    )
    router = HybridModelRouter(
        local_client=local,
        cloud_client=cloud,
        config=RouterConfig(
            local_model="Qwen/Qwen2.5-Coder-7B-Instruct",
            cloud_model="deepseek-chat",
            max_local_steps=3,
            large_context_chars=500,
        ),
    )

    # 1. Initial read-only retrieval -> local
    r1 = await router.stream_chat(
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "check config"}],
        role_hint="executor",
    )
    assert r1.route_tier == "local"
    assert r1.route_reason == "local_retrieval_triage"

    # 2. First-turn large log context without errors -> local_offload
    r2 = await router.stream_chat(
        messages=[{"role": "system", "content": "sys"}, {"role": "user", "content": "X" * 700}],
        role_hint="executor",
    )
    assert r2.route_tier == "local"
    assert r2.route_reason == "large_context_local_offload"

    # 3. Verifier role -> cloud
    r3 = await router.stream_chat(
        messages=[{"role": "system", "content": "verify"}, {"role": "user", "content": "check"}],
        role_hint="verifier",
    )
    assert r3.route_tier == "cloud"
    assert r3.route_reason == "verifier_role"

    # 4. Tool error observation -> cloud escalation
    r4 = await router.stream_chat(
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "read file"},
            {"role": "assistant", "content": ""},
            {"role": "tool", "content": '{"ok": false, "error_type": "ValidationError", "hint": "fix"}'},
        ],
        role_hint="executor",
    )
    assert r4.route_tier == "cloud"
    assert r4.route_reason == "tool_error_escalation"

    # 5. Deep multi-step turn (>= max_local_steps=3) -> cloud escalation
    r5 = await router.stream_chat(
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "multi-step"},
            {"role": "assistant", "content": "step1"},
            {"role": "tool", "content": '{"ok": true}'},
            {"role": "assistant", "content": "step2"},
            {"role": "tool", "content": '{"ok": true}'},
            {"role": "assistant", "content": "step3"},
            {"role": "tool", "content": '{"ok": true}'},
        ],
        role_hint="executor",
    )
    assert r5.route_tier == "cloud"
    assert r5.route_reason == "deep_multistep_escalation"

    # 6. Failing pytest with fix intent -> code_edit_escalation to cloud
    r6 = await router.stream_chat(
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Fix the failing unit tests in parser.py"},
            {"role": "assistant", "content": "running pytest"},
            {"role": "tool", "content": '{"ok": true, "exit_code": 1, "stdout": "3 failed"}'},
        ],
        role_hint="executor",
    )
    assert r6.route_tier == "cloud"
    assert r6.route_reason == "code_edit_escalation"

    stats = router.get_stats()
    assert stats["total_calls"] == 6
    assert stats["local_calls"] == 2
    assert stats["cloud_calls"] == 4
    assert stats["fallback_calls"] == 0
    assert stats["local_ratio"] == pytest.approx(2 / 6, rel=1e-3)
    md = format_router_summary_markdown(stats)
    assert "Local (`vLLM`)" in md and "Cloud" in md
    await router.aclose()


@pytest.mark.asyncio
async def test_hybrid_router_fallbacks_and_cancellation() -> None:
    """Verify automatic cloud fallback on local HTTP failure & malformed tool JSON, while propagating cancel."""

    class FailingLocalClient(MockLLMClient):
        async def stream_chat(self, *args: Any, **kwargs: Any) -> LLMResponse:
            raise httpx.ConnectError("vLLM connection refused")

    cloud = MockLLMClient(
        handler=lambda _m, _t, _r: LLMResponse(content="cloud_recovered", model="deepseek-chat", provider="deepseek")
    )
    router_err = HybridModelRouter(local_client=FailingLocalClient(), cloud_client=cloud)
    resp = await router_err.stream_chat(messages=[{"role": "user", "content": "hello"}])
    assert resp.content == "cloud_recovered"
    assert resp.route_tier == "fallback"
    assert "local_backend_error_fallback" in resp.route_reason
    assert router_err.get_stats()["fallback_calls"] == 1
    await router_err.aclose()

    # Malformed tool-call JSON fallback
    bad_local = MockLLMClient(
        responses=[
            LLMResponse(
                tool_calls=[
                    ToolCallRequest(
                        id="c1",
                        name="read_file_slice",
                        arguments_raw="{bad json",
                        arguments={"__raw_parse_error__": "Expecting property name"},
                    )
                ],
                finish_reason="tool_calls",
            )
        ]
    )
    cloud2 = MockLLMClient(
        responses=[LLMResponse(content='{"recovered": true}', finish_reason="stop", model="deepseek-chat")]
    )
    router_mal = HybridModelRouter(local_client=bad_local, cloud_client=cloud2)
    resp2 = await router_mal.stream_chat(messages=[{"role": "user", "content": "read file"}])
    assert resp2.route_tier == "fallback"
    assert resp2.route_reason == "local_malformed_tool_fallback"
    assert resp2.content == '{"recovered": true}'
    await router_mal.aclose()

    # Cancellation MUST propagate without triggering fallback
    slow_local = MockLLMClient(responses=[LLMResponse(content="slow")], chunk_delay_sec=0.5)
    cloud3 = MockLLMClient(responses=[LLMResponse(content="should_not_run")])
    router_cancel = HybridModelRouter(local_client=slow_local, cloud_client=cloud3)
    ev = asyncio.Event()
    ev.set()
    with pytest.raises(asyncio.CancelledError):
        await router_cancel.stream_chat(messages=[{"role": "user", "content": "hi"}], cancel_event=ev)
    assert len(cloud3.calls) == 0
    await router_cancel.aclose()


@pytest.mark.asyncio
async def test_hybrid_router_end_to_end_with_harness_runtime(tmp_path: Path) -> None:
    """End-to-end integration: HarnessRuntime + HybridModelRouter records routing & TPOT/TPS in telemetry/traces."""
    ws = tmp_path / "repo"
    ws.mkdir()
    (ws / "app.py").write_text("VALUE = 42\n", encoding="utf-8")

    local_llm = MockLLMClient(
        responses=[
            LLMResponse(
                content="Reading app.py.",
                tool_calls=[
                    ToolCallRequest(
                        id="tc1",
                        name="read_file_slice",
                        arguments_raw='{"path":"app.py","start_line":1,"end_line":10}',
                        arguments={"path": "app.py", "start_line": 1, "end_line": 10},
                    )
                ],
                finish_reason="tool_calls",
                usage=LLMUsage(prompt_tokens=800, completion_tokens=30, total_tokens=830, prompt_cache_hit_tokens=0),
                ttft_ms=60.0,
                latency_ms=460.0,
                tpot_ms=13.79,
                tokens_per_sec=72.5,
                model="Qwen/Qwen2.5-Coder-7B-Instruct",
                provider="vllm",
            ),
            LLMResponse(
                content='{"value": 42}',
                finish_reason="stop",
                usage=LLMUsage(prompt_tokens=950, completion_tokens=20, total_tokens=970, prompt_cache_hit_tokens=768),
                ttft_ms=35.0,
                latency_ms=260.0,
                tpot_ms=11.84,
                tokens_per_sec=84.4,
                model="Qwen/Qwen2.5-Coder-7B-Instruct",
                provider="vllm",
            ),
        ]
    )
    cloud_llm = MockLLMClient(
        responses=[
            LLMResponse(
                content='{"passed": true, "summary": "Verified VALUE=42.", "checks": [], "evidence": ["app.py:1"], "blockers": []}',
                finish_reason="stop",
                usage=LLMUsage(prompt_tokens=600, completion_tokens=35, total_tokens=635, prompt_cache_hit_tokens=0),
                ttft_ms=320.0,
                latency_ms=980.0,
                tpot_ms=19.4,
                tokens_per_sec=51.5,
                model="deepseek-chat",
                provider="deepseek",
            )
        ]
    )
    router = HybridModelRouter(local_client=local_llm, cloud_client=cloud_llm)

    backend = InProcessToolBackend(
        handlers={
            "list_tree": lambda rel_path=".", max_depth=3, max_entries=200: {"ok": True, "entries": ["app.py"]},
            "grep_search": lambda pattern, rel_path=".", max_matches=50: {"ok": True, "matches": []},
            "read_file_slice": lambda path, start_line=1, end_line=150: {
                "ok": True,
                "path": path,
                "content": "1: VALUE = 42",
            },
            "run_pytest": lambda target="tests", timeout_sec=30: {"ok": True, "exit_code": 0, "stdout": "1 passed"},
            "edit_file_block": lambda path, old_str, new_str, dry_run=False: {"ok": True},
        },
        schemas=DEFAULT_REPO_TOOL_SCHEMAS,
    )

    cfg = RunConfig(
        mode=HarnessMode.B2,
        enable_verifier=True,
        enable_hitl=False,
        runs_dir=str(tmp_path / "runs"),
    )
    runtime = HarnessRuntime(llm_client=router, tool_backend=backend, config=cfg)
    state = await runtime.run(task="Inspect app.py and report VALUE as JSON.", workspace=ws, config=cfg)

    assert state.status == RunStatus.DONE
    assert state.final_json == {"value": 42}
    assert state.verification is not None and state.verification.passed is True
    # 2 executor calls went to local vLLM, 1 verifier call escalated to cloud DeepSeek!
    assert state.telemetry.local_llm_calls == 2
    assert state.telemetry.cloud_llm_calls == 1
    assert state.telemetry.fallback_llm_calls == 0
    assert state.telemetry.local_route_ratio == pytest.approx(2 / 3, rel=1e-3)
    assert state.telemetry.avg_ttft_ms > 0
    assert state.telemetry.avg_tpot_ms > 0
    assert state.telemetry.avg_tokens_per_sec > 0

    spans = load_trace(tmp_path / "runs" / state.run_id / "trace.jsonl")
    llm_spans = [s for s in spans if s.event_type == "llm_call"]
    assert [s.metadata.get("route_tier") for s in llm_spans] == ["local", "local", "cloud"]
    assert llm_spans[2].role == "verifier"
    assert llm_spans[2].name == "deepseek-chat"
    await router.aclose()


def test_inline_tool_call_fallback_parser_handles_qwen_formats_safely() -> None:
    """Verify `<tools>`, `<tool_call>`, fenced, and bare JSON tool calls parse cleanly while normal JSON answers do not."""
    allowed = {"read_file_slice", "run_pytest", "grep_search"}

    # 1. <tools>...</tools> format (Qwen2.5-Coder default template)
    cleaned1, calls1 = _parse_inline_tool_calls(
        '<tools>\n{"name": "read_file_slice", "arguments": {"path": "a.py", "start_line": 1, "end_line": 20}}\n</tools>',
        allowed,
    )
    assert cleaned1 == ""
    assert len(calls1) == 1
    assert calls1[0].name == "read_file_slice"
    assert calls1[0].arguments == {"path": "a.py", "start_line": 1, "end_line": 20}

    # 2. Bare JSON tool call (Qwen2.5-Coder with custom system prompt)
    cleaned2, calls2 = _parse_inline_tool_calls(
        '{"name": "run_pytest", "arguments": {"target": "tests"}}',
        allowed,
    )
    assert cleaned2 == ""
    assert len(calls2) == 1
    assert calls2[0].name == "run_pytest"
    assert calls2[0].arguments == {"target": "tests"}

    # 3. Normal final JSON answer MUST NOT be misclassified as a tool call
    final_ans = '{"experiment_id": "exp_042", "seed": 202604, "blocked": false}'
    cleaned3, calls3 = _parse_inline_tool_calls(final_ans, allowed)
    assert calls3 == []
    assert cleaned3 == final_ans

    # 4. Unknown tool name MUST NOT be extracted
    unknown_json = '{"name": "not_a_real_tool", "arguments": {"x": 1}}'
    cleaned4, calls4 = _parse_inline_tool_calls(unknown_json, allowed)
    assert calls4 == []
    assert cleaned4 == unknown_json


def test_offload_large_single_line_json_produces_bounded_multiline_artifact(tmp_path: Path) -> None:
    """Regression test: single-line JSON tool output >80KB must offload to multiline file with compact preview."""
    from harness.context import offload_large_output

    big_payload = json.dumps(
        {
            "ok": True,
            "path": "logs/huge.log",
            "formatted": "\n".join(f"line {i}: metric={i * 0.1:.2f}" for i in range(1, 2500)),
        }
    )
    assert len(big_payload.splitlines()) == 1
    assert len(big_payload) > 50_000

    preview_str, meta = offload_large_output(
        big_payload,
        run_dir=tmp_path,
        step=2,
        tool_name="grep_search",
        char_threshold=8000,
        line_threshold=160,
    )
    assert meta is not None
    # Preview MUST be compact (< 3KB), never re-inlining the 50KB single line!
    assert len(preview_str) < 3000
    preview = json.loads(preview_str)
    assert preview["offloaded"] is True
    assert preview["total_lines"] >= 2400

    art_text = Path(meta["path"]).read_text(encoding="utf-8")
    assert len(art_text.splitlines()) >= 2400
