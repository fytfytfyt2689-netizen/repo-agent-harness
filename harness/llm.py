from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
import re
import time
from abc import ABC, abstractmethod
from typing import Any, Awaitable, Callable
from urllib.parse import urlparse

import httpx
from dotenv import load_dotenv

from harness.models import LLMResponse, LLMUsage, ToolCallRequest

DeltaCallback = Callable[[str], Awaitable[None] | None]
CostEstimator = Callable[[int, int, int, float], float]


def estimate_deepseek_cost_rmb(
    prompt_tokens: int,
    cache_hit_tokens: int,
    completion_tokens: int,
    *,
    input_miss_price_rmb: float | None = None,
    cache_hit_price_rmb: float | None = None,
    output_price_rmb: float | None = None,
) -> float:
    miss_rate = (
        input_miss_price_rmb
        if input_miss_price_rmb is not None
        else float(os.getenv("DEEPSEEK_INPUT_PRICE_RMB", "2.0"))
    )
    hit_rate = (
        cache_hit_price_rmb
        if cache_hit_price_rmb is not None
        else float(os.getenv("DEEPSEEK_CACHE_HIT_PRICE_RMB", "0.2"))
    )
    out_rate = (
        output_price_rmb
        if output_price_rmb is not None
        else float(os.getenv("DEEPSEEK_OUTPUT_PRICE_RMB", "8.0"))
    )
    hit = max(0, min(cache_hit_tokens, prompt_tokens))
    miss = max(0, prompt_tokens - hit)
    cost = (miss * miss_rate + hit * hit_rate + max(0, completion_tokens) * out_rate) / 1_000_000.0
    return round(cost, 6)


def estimate_self_hosted_gpu_cost_rmb(
    latency_ms: float,
    hourly_gpu_cost_rmb: float,
) -> float:
    """Estimate amortized self-hosted GPU cost for a single inference call from wall latency."""
    if hourly_gpu_cost_rmb <= 0.0 or latency_ms <= 0.0:
        return 0.0
    return round((latency_ms / 3_600_000.0) * hourly_gpu_cost_rmb, 6)


def compute_decode_metrics(
    *,
    completion_tokens: int,
    ttft_ms: float,
    latency_ms: float,
) -> tuple[float, float]:
    """Compute (tpot_ms, tokens_per_sec) from streaming latency and completion token count."""
    if completion_tokens <= 0 or latency_ms <= 0.0:
        return 0.0, 0.0
    decode_ms = max(0.0, latency_ms - ttft_ms)
    if completion_tokens > 1 and decode_ms > 0.5:
        tpot_ms = decode_ms / (completion_tokens - 1)
        tps = (completion_tokens - 1) / (decode_ms / 1000.0)
    else:
        tpot_ms = latency_ms / completion_tokens
        tps = completion_tokens / (latency_ms / 1000.0)
    return round(tpot_ms, 2), round(tps, 2)


def parse_vllm_prometheus_metrics(text: str) -> dict[str, float]:
    """Extract key KV / Automatic Prefix Caching counters from vLLM Prometheus `/metrics`."""
    patterns: dict[str, list[str]] = {
        "prefix_cache_hits": [
            r"^vllm:prefix_cache_hits_total(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
            r"^vllm:gpu_prefix_cache_hits_total(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
            r"^vllm:prefix_cache_hits(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
        ],
        "prefix_cache_queries": [
            r"^vllm:prefix_cache_queries_total(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
            r"^vllm:gpu_prefix_cache_queries_total(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
            r"^vllm:prefix_cache_queries(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
        ],
        "prefix_cache_hit_rate_gauge": [
            r"^vllm:gpu_prefix_cache_hit_rate(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
            r"^vllm:prefix_cache_hit_rate(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
        ],
        "kv_cache_usage_perc": [
            r"^vllm:kv_cache_usage_perc(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
            r"^vllm:gpu_cache_usage_perc(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
        ],
        "prompt_tokens_total": [
            r"^vllm:prompt_tokens_total(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
        ],
        "generation_tokens_total": [
            r"^vllm:generation_tokens_total(?:\{[^}]*\})?\s+([0-9eE.+\-]+)",
        ],
    }

    totals: dict[str, float] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        for key, regex_list in patterns.items():
            matched = False
            for rx in regex_list:
                m = re.match(rx, stripped)
                if m:
                    val = float(m.group(1))
                    if key.endswith("_gauge") or key == "kv_cache_usage_perc":
                        totals[key] = val
                    else:
                        totals[key] = totals.get(key, 0.0) + val
                    matched = True
                    break
            if matched:
                break

    if "prefix_cache_hits" in totals and totals.get("prefix_cache_queries", 0.0) > 0:
        totals["prefix_cache_hit_rate"] = round(
            totals["prefix_cache_hits"] / totals["prefix_cache_queries"], 6
        )
    elif "prefix_cache_hit_rate_gauge" in totals:
        totals["prefix_cache_hit_rate"] = round(totals["prefix_cache_hit_rate_gauge"], 6)
    return totals


def _extract_tool_call_items_from_text(
    text: str,
    allowed_tool_names: set[str],
    start_index: int = 0,
) -> tuple[list[ToolCallRequest], list[tuple[int, int]]]:
    """Scan text for JSON objects strictly matching `{"name": <declared_tool>, "arguments": ...}`."""
    extracted: list[ToolCallRequest] = []
    spans: list[tuple[int, int]] = []
    decoder = json.JSONDecoder()
    pos = 0
    n = len(text)

    while pos < n:
        brace = text.find("{", pos)
        bracket = text.find("[", pos)
        candidates = [idx for idx in (brace, bracket) if idx != -1]
        if not candidates:
            break
        start = min(candidates)
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue

        items = obj if isinstance(obj, list) else [obj]
        matched_any = False
        for item in items:
            if not isinstance(item, dict):
                continue
            keys = set(item.keys())
            if not ({"name", "arguments"} <= keys and keys <= {"name", "arguments", "id"}):
                continue
            name = str(item.get("name") or "")
            if name not in allowed_tool_names:
                continue
            raw_args_val = item.get("arguments", {})
            if isinstance(raw_args_val, str):
                raw_args = raw_args_val.strip() or "{}"
                try:
                    parsed = json.loads(raw_args)
                    if not isinstance(parsed, dict):
                        parsed = {
                            "__raw_parse_error__": "Tool arguments JSON must be an object",
                            "__raw__": raw_args,
                        }
                except json.JSONDecodeError as exc:
                    parsed = {"__raw_parse_error__": str(exc), "__raw__": raw_args}
            elif isinstance(raw_args_val, dict):
                parsed = raw_args_val
                raw_args = json.dumps(raw_args_val, ensure_ascii=False)
            else:
                raw_args = json.dumps(raw_args_val, ensure_ascii=False)
                parsed = {
                    "__raw_parse_error__": "Tool arguments must be a JSON object",
                    "__raw__": raw_args,
                }
            call_id = str(item.get("id") or f"call_inline_{start_index + len(extracted)}")
            extracted.append(
                ToolCallRequest(
                    id=call_id,
                    name=name,
                    arguments_raw=raw_args,
                    arguments=parsed,
                )
            )
            matched_any = True

        if matched_any:
            spans.append((start, end))
            pos = end
        else:
            pos = start + 1

    return extracted, spans


def _parse_inline_tool_calls(
    content: str,
    allowed_tool_names: set[str],
) -> tuple[str, list[ToolCallRequest]]:
    """Fallback parser for open-source models (e.g. Qwen2.5-Coder) emitting inline JSON tool calls.

    Supports `<tool_call>...</tool_call>`, `<tools>...</tools>`, fenced ```json blocks,
    and bare JSON objects strictly matching `{"name": <declared_tool>, "arguments": {...}}`.
    Triggered ONLY when tools were provided in the request and the upstream server returned
    zero structured `delta.tool_calls`.
    """
    if not content or not allowed_tool_names:
        return content, []

    # 1. Tagged blocks first: <tool_call>...</tool_call> or <tools>...</tools>
    tag_pattern = re.compile(r"<(tool_call|tools)>\s*(.*?)\s*</\1>", flags=re.DOTALL)
    matches = list(tag_pattern.finditer(content))
    if matches:
        extracted: list[ToolCallRequest] = []
        for m in matches:
            found, _ = _extract_tool_call_items_from_text(
                m.group(2), allowed_tool_names, start_index=len(extracted)
            )
            extracted.extend(found)
        if extracted:
            cleaned = tag_pattern.sub("", content).strip()
            return cleaned, extracted

    # 2. Bare or fenced JSON objects matching declared tool names
    extracted, spans = _extract_tool_call_items_from_text(content, allowed_tool_names)
    if not extracted:
        return content, []

    parts: list[str] = []
    last = 0
    for s, e in spans:
        parts.append(content[last:s])
        last = e
    parts.append(content[last:])
    cleaned = "".join(parts)
    # Remove any now-empty markdown json fences left behind
    cleaned = re.sub(r"```(?:json)?\s*```", "", cleaned).strip()
    return cleaned, extracted


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _serialize_prefix(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
    """Serialize in chat-template order: system prompt first, then tools, then append-only history.

    Mutating messages[0] (system prompt) invalidates downstream tool & history KV blocks,
    matching real DeepSeek / OpenAI / vLLM prefix-caching behavior.
    """
    system_msgs = [m for m in messages if m.get("role") == "system"]
    rest_msgs = [m for m in messages if m.get("role") != "system"]
    return json.dumps(
        {"system": system_msgs, "tools": tools, "history": rest_msgs},
        ensure_ascii=False,
        sort_keys=False,
    )


class BaseLLMClient(ABC):
    @abstractmethod
    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        model: str = "deepseek-chat",
        temperature: float = 0.2,
        cancel_event: asyncio.Event | None = None,
        on_delta: DeltaCallback | None = None,
        role_hint: str = "executor",
    ) -> LLMResponse:
        ...

    async def aclose(self) -> None:
        return None


class OpenAICompatibleLLMClient(BaseLLMClient):
    """Generic OpenAI-compatible streaming async client (DeepSeek API, self-hosted vLLM, etc.)."""

    def __init__(
        self,
        *,
        api_key: str = "",
        base_url: str = "http://127.0.0.1:8000/v1",
        default_model: str | None = None,
        provider: str = "openai_compatible",
        require_api_key: bool = False,
        timeout_sec: float = 90.0,
        max_retries: int = 2,
        max_tokens: int | None = None,
        cost_estimator: CostEstimator | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.provider = provider
        self.require_api_key = require_api_key
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.max_tokens = max_tokens
        self._cost_estimator = cost_estimator
        self.extra_body = dict(extra_body or {})
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(connect=15.0, read=timeout_sec, write=30.0, pool=15.0)
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def _estimate_cost(
        self,
        prompt_tokens: int,
        cache_hit_tokens: int,
        completion_tokens: int,
        latency_ms: float,
    ) -> float:
        if self._cost_estimator is not None:
            return self._cost_estimator(prompt_tokens, cache_hit_tokens, completion_tokens, latency_ms)
        return 0.0

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        model: str = "deepseek-chat",
        temperature: float = 0.2,
        cancel_event: asyncio.Event | None = None,
        on_delta: DeltaCallback | None = None,
        role_hint: str = "executor",
    ) -> LLMResponse:
        if self.require_api_key and not self.api_key:
            raise RuntimeError(
                "API key is not set. Configure DEEPSEEK_API_KEY in environment or .env."
            )

        effective_model = model or self.default_model or "deepseek-chat"
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": effective_model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if self.extra_body:
            payload.update(self.extra_body)

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if cancel_event and cancel_event.is_set():
                raise asyncio.CancelledError("Cancelled before upstream LLM request.")
            try:
                return await self._stream_once(
                    url=url,
                    headers=headers,
                    payload=payload,
                    model=effective_model,
                    cancel_event=cancel_event,
                    on_delta=on_delta,
                )
            except asyncio.CancelledError:
                raise
            except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
                retryable = status is None or status in {429, 500, 502, 503, 504}
                if not retryable or attempt >= self.max_retries:
                    raise
                backoff = min(8.0, 1.0 * (2**attempt))
                if cancel_event is not None:
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(cancel_event.wait(), timeout=backoff)
                    if cancel_event.is_set():
                        raise asyncio.CancelledError("Cancelled during retry backoff.")
                else:
                    await asyncio.sleep(backoff)

        assert last_exc is not None
        raise last_exc

    async def _stream_once(
        self,
        *,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        model: str,
        cancel_event: asyncio.Event | None,
        on_delta: DeltaCallback | None,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        first_token_at: float | None = None
        content_parts: list[str] = []
        finish_reason = "stop"
        tool_accum: dict[int, dict[str, str]] = {}
        raw_usage: dict[str, Any] = {}

        async with self._client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="replace")[:500]
                raise httpx.HTTPStatusError(
                    f"LLM API error {resp.status_code}: {body}",
                    request=resp.request,
                    response=resp,
                )

            lines_iter = resp.aiter_lines()
            while True:
                if cancel_event and cancel_event.is_set():
                    await resp.aclose()
                    raise asyncio.CancelledError("Upstream LLM stream aborted on client disconnect.")

                next_task = asyncio.create_task(lines_iter.__anext__())
                if cancel_event is not None:
                    cancel_task = asyncio.create_task(cancel_event.wait())
                    done, pending = await asyncio.wait(
                        {next_task, cancel_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for p in pending:
                        p.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await p
                    if cancel_task in done and cancel_event.is_set():
                        await resp.aclose()
                        raise asyncio.CancelledError(
                            "Upstream LLM stream aborted immediately on cancel signal."
                        )
                    try:
                        line = next_task.result()
                    except StopAsyncIteration:
                        break
                else:
                    try:
                        line = await next_task
                    except StopAsyncIteration:
                        break

                line = line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if isinstance(chunk.get("usage"), dict):
                    raw_usage = chunk["usage"]

                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])
                delta = choice.get("delta") or {}

                text_piece = delta.get("content")
                if text_piece:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    content_parts.append(text_piece)
                    if on_delta is not None:
                        maybe = on_delta(text_piece)
                        if inspect.isawaitable(maybe):
                            await maybe

                for pos, tc_delta in enumerate(delta.get("tool_calls") or []):
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    raw_idx = tc_delta.get("index")
                    idx = int(raw_idx) if raw_idx is not None else pos
                    slot = tool_accum.setdefault(
                        idx, {"id": f"call_{idx}", "name": "", "arguments": ""}
                    )
                    if tc_delta.get("id"):
                        slot["id"] = str(tc_delta["id"])
                    fn = tc_delta.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += str(fn["name"])
                    fn_args = fn.get("arguments")
                    if fn_args is not None:
                        if isinstance(fn_args, dict):
                            slot["arguments"] += json.dumps(fn_args, ensure_ascii=False)
                        else:
                            slot["arguments"] += str(fn_args)

        t1 = time.perf_counter()
        latency_ms = (t1 - t0) * 1000.0
        ttft_ms = ((first_token_at - t0) * 1000.0) if first_token_at is not None else latency_ms

        tool_calls: list[ToolCallRequest] = []
        for idx in sorted(tool_accum.keys()):
            slot = tool_accum[idx]
            raw_args = slot["arguments"].strip() or "{}"
            try:
                parsed = json.loads(raw_args)
                if not isinstance(parsed, dict):
                    parsed = {
                        "__raw_parse_error__": "Tool arguments JSON must be an object",
                        "__raw__": raw_args,
                    }
            except json.JSONDecodeError as exc:
                parsed = {"__raw_parse_error__": str(exc), "__raw__": raw_args}
            tool_calls.append(
                ToolCallRequest(
                    id=slot["id"],
                    name=slot["name"],
                    arguments_raw=raw_args,
                    arguments=parsed,
                )
            )

        content = "".join(content_parts)
        if not tool_calls and payload.get("tools"):
            allowed_names = {
                str((t.get("function") or {}).get("name") or "")
                for t in payload["tools"]
                if isinstance(t, dict)
            }
            allowed_names.discard("")
            cleaned_content, inline_calls = _parse_inline_tool_calls(content, allowed_names)
            if inline_calls:
                content = cleaned_content
                tool_calls = inline_calls
                finish_reason = "tool_calls"

        prompt_tokens = int(raw_usage.get("prompt_tokens") or 0)
        completion_tokens = int(raw_usage.get("completion_tokens") or 0)
        total_tokens = int(raw_usage.get("total_tokens") or (prompt_tokens + completion_tokens))

        cache_hit = raw_usage.get("prompt_cache_hit_tokens")
        if cache_hit is None:
            details = raw_usage.get("prompt_tokens_details") or {}
            cache_hit = details.get("cached_tokens")
        if cache_hit is None:
            cache_hit = raw_usage.get("cached_tokens", 0)
        cache_hit_tokens = int(cache_hit or 0)
        cache_miss_tokens = int(
            raw_usage.get("prompt_cache_miss_tokens")
            if raw_usage.get("prompt_cache_miss_tokens") is not None
            else max(0, prompt_tokens - cache_hit_tokens)
        )

        tpot_ms, tokens_per_sec = compute_decode_metrics(
            completion_tokens=completion_tokens,
            ttft_ms=ttft_ms,
            latency_ms=latency_ms,
        )
        usage = LLMUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            prompt_cache_hit_tokens=cache_hit_tokens,
            prompt_cache_miss_tokens=cache_miss_tokens,
            estimated_cost_rmb=self._estimate_cost(
                prompt_tokens, cache_hit_tokens, completion_tokens, latency_ms
            ),
        )
        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            ttft_ms=round(ttft_ms, 2),
            latency_ms=round(latency_ms, 2),
            tpot_ms=tpot_ms,
            tokens_per_sec=tokens_per_sec,
            model=model,
            provider=self.provider,
        )


class DeepSeekLLMClient(OpenAICompatibleLLMClient):
    """OpenAI-compatible streaming async client tuned for DeepSeek API + Prefix Cache telemetry."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        *,
        timeout_sec: float = 90.0,
        max_retries: int = 2,
    ) -> None:
        if api_key is None and not os.getenv("DEEPSEEK_API_KEY"):
            load_dotenv(override=False)
        resolved_key = api_key if api_key is not None else os.getenv("DEEPSEEK_API_KEY", "")
        resolved_base = (
            base_url
            if base_url is not None
            else os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
        )
        super().__init__(
            api_key=resolved_key,
            base_url=resolved_base,
            default_model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            provider="deepseek",
            require_api_key=True,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            cost_estimator=lambda pt, hit, ct, _lat: estimate_deepseek_cost_rmb(pt, hit, ct),
        )

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        model: str = "deepseek-chat",
        temperature: float = 0.2,
        cancel_event: asyncio.Event | None = None,
        on_delta: DeltaCallback | None = None,
        role_hint: str = "executor",
    ) -> LLMResponse:
        if not self.api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY is not set. Configure DEEPSEEK_API_KEY in environment or .env."
            )
        return await super().stream_chat(
            messages=messages,
            tools=tools,
            model=model,
            temperature=temperature,
            cancel_event=cancel_event,
            on_delta=on_delta,
            role_hint=role_hint,
        )


class VLLMClient(OpenAICompatibleLLMClient):
    """Self-hosted vLLM OpenAI-compatible client with APC `/metrics` telemetry and GPU cost model."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_key: str | None = None,
        default_model: str | None = None,
        timeout_sec: float = 180.0,
        max_retries: int = 2,
        max_tokens: int | None = 2048,
        hourly_gpu_cost_rmb: float = 0.0,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        resolved_base = (
            base_url
            if base_url is not None
            else os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
        )
        resolved_key = api_key if api_key is not None else os.getenv("VLLM_API_KEY", "EMPTY")
        resolved_model = (
            default_model
            if default_model is not None
            else os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-Coder-7B-Instruct")
        )
        self.hourly_gpu_cost_rmb = float(hourly_gpu_cost_rmb)
        super().__init__(
            api_key=resolved_key,
            base_url=resolved_base,
            default_model=resolved_model,
            provider="vllm",
            require_api_key=False,
            timeout_sec=timeout_sec,
            max_retries=max_retries,
            max_tokens=max_tokens,
            cost_estimator=lambda _pt, _hit, _ct, lat: estimate_self_hosted_gpu_cost_rmb(
                lat, self.hourly_gpu_cost_rmb
            ),
            extra_body=extra_body,
        )

    def _metrics_url(self) -> str:
        parsed = urlparse(self.base_url)
        return f"{parsed.scheme}://{parsed.netloc}/metrics"

    async def fetch_server_metrics(self) -> dict[str, float]:
        """Scrape vLLM Prometheus `/metrics` endpoint for engine-level APC hit stats."""
        try:
            resp = await self._client.get(self._metrics_url(), timeout=10.0)
            if resp.status_code != 200:
                return {}
            return parse_vllm_prometheus_metrics(resp.text)
        except Exception:
            return {}

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        model: str = "",
        temperature: float = 0.2,
        cancel_event: asyncio.Event | None = None,
        on_delta: DeltaCallback | None = None,
        role_hint: str = "executor",
    ) -> LLMResponse:
        effective = model or self.default_model or "Qwen/Qwen2.5-Coder-7B-Instruct"
        return await super().stream_chat(
            messages=messages,
            tools=tools,
            model=effective,
            temperature=temperature,
            cancel_event=cancel_event,
            on_delta=on_delta,
            role_hint=role_hint,
        )


MockHandler = Callable[
    [list[dict[str, Any]], list[dict[str, Any]], str],
    LLMResponse | Awaitable[LLMResponse],
]


class MockLLMClient(BaseLLMClient):
    """Deterministic offline LLM client with real block-level Prefix Cache & cancellation simulation."""

    def __init__(
        self,
        responses: list[LLMResponse] | None = None,
        *,
        handler: MockHandler | None = None,
        chunk_delay_sec: float = 0.0,
        cache_block_tokens: int = 64,
        provider: str = "mock",
    ) -> None:
        self._responses = list(responses or [])
        self._handler = handler
        self.chunk_delay_sec = chunk_delay_sec
        self.cache_block_tokens = cache_block_tokens
        self.provider = provider
        self.calls: list[dict[str, Any]] = []
        self.aborted_count: int = 0
        self.closed: bool = False
        self._prev_serialized_by_role: dict[str, str] = {}

    async def aclose(self) -> None:
        self.closed = True

    def _compute_prefix_cache_tokens(self, serialized: str, role_hint: str) -> tuple[int, int]:
        prompt_tokens = _approx_tokens(serialized)
        prev = self._prev_serialized_by_role.get(role_hint, "")
        self._prev_serialized_by_role[role_hint] = serialized
        if not prev:
            return prompt_tokens, 0
        common_chars = 0
        for a, b in zip(prev, serialized):
            if a != b:
                break
            common_chars += 1
        common_tokens = common_chars // 4
        # Match DeepSeek 64-token block granularity
        block = max(1, self.cache_block_tokens)
        hit_tokens = (common_tokens // block) * block
        hit_tokens = min(hit_tokens, prompt_tokens)
        return prompt_tokens, hit_tokens

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        model: str = "mock-deepseek-chat",
        temperature: float = 0.2,
        cancel_event: asyncio.Event | None = None,
        on_delta: DeltaCallback | None = None,
        role_hint: str = "executor",
    ) -> LLMResponse:
        t0 = time.perf_counter()
        tools_list = tools or []
        self.calls.append(
            {
                "role_hint": role_hint,
                "model": model,
                "temperature": temperature,
                "messages": json.loads(json.dumps(messages, ensure_ascii=False)),
                "tools": json.loads(json.dumps(tools_list, ensure_ascii=False)),
            }
        )

        if cancel_event and cancel_event.is_set():
            self.aborted_count += 1
            raise asyncio.CancelledError("Mock stream aborted before start.")

        if self._handler is not None:
            res = self._handler(messages, tools_list, role_hint)
            resp = await res if inspect.isawaitable(res) else res
        elif self._responses:
            resp = self._responses.pop(0)
        else:
            resp = LLMResponse(content='{"status": "done"}', finish_reason="stop")

        resp = resp.model_copy(deep=True)

        # Stream content chunks cooperatively so disconnect cancellation can abort mid-stream
        if resp.content:
            step_size = max(1, len(resp.content) // 4)
            chunks = [resp.content[i : i + step_size] for i in range(0, len(resp.content), step_size)]
            for piece in chunks:
                if cancel_event and cancel_event.is_set():
                    self.aborted_count += 1
                    raise asyncio.CancelledError("Mock stream aborted mid-stream.")
                if self.chunk_delay_sec > 0:
                    if cancel_event is not None:
                        with contextlib.suppress(asyncio.TimeoutError):
                            await asyncio.wait_for(cancel_event.wait(), timeout=self.chunk_delay_sec)
                        if cancel_event.is_set():
                            self.aborted_count += 1
                            raise asyncio.CancelledError("Mock stream aborted during chunk wait.")
                    else:
                        await asyncio.sleep(self.chunk_delay_sec)
                if on_delta is not None:
                    maybe = on_delta(piece)
                    if inspect.isawaitable(maybe):
                        await maybe
        elif self.chunk_delay_sec > 0:
            if cancel_event is not None:
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(cancel_event.wait(), timeout=self.chunk_delay_sec)
                if cancel_event.is_set():
                    self.aborted_count += 1
                    raise asyncio.CancelledError("Mock tool-call stream aborted during wait.")
            else:
                await asyncio.sleep(self.chunk_delay_sec)

        serialized = _serialize_prefix(messages, tools_list)
        if resp.usage.prompt_tokens == 0:
            prompt_tokens, cache_hit = self._compute_prefix_cache_tokens(serialized, role_hint)
            comp_raw = resp.content + json.dumps(
                [tc.model_dump() for tc in resp.tool_calls], ensure_ascii=False
            )
            completion_tokens = _approx_tokens(comp_raw)
            resp.usage = LLMUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                prompt_cache_hit_tokens=cache_hit,
                prompt_cache_miss_tokens=max(0, prompt_tokens - cache_hit),
                estimated_cost_rmb=estimate_deepseek_cost_rmb(
                    prompt_tokens, cache_hit, completion_tokens
                ),
            )

        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.latency_ms <= 0:
            resp.latency_ms = max(1.0, elapsed)
        if resp.ttft_ms <= 0:
            resp.ttft_ms = round(resp.latency_ms * 0.4, 2)
        if resp.tpot_ms <= 0 or resp.tokens_per_sec <= 0:
            tpot_ms, tps = compute_decode_metrics(
                completion_tokens=resp.usage.completion_tokens,
                ttft_ms=resp.ttft_ms,
                latency_ms=resp.latency_ms,
            )
            if resp.tpot_ms <= 0:
                resp.tpot_ms = tpot_ms
            if resp.tokens_per_sec <= 0:
                resp.tokens_per_sec = tps
        if not resp.model:
            resp.model = model
        if not resp.provider:
            resp.provider = self.provider
        return resp


def build_default_llm_client() -> BaseLLMClient:
    """Create default LLM client from environment (supports VLLM_BASE_URL or DeepSeek API)."""
    if os.getenv("REPOHARNESS_BACKEND", "").lower() == "vllm":
        return VLLMClient()
    return DeepSeekLLMClient()
