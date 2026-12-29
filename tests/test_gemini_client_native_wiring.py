"""Offline integration checks for Gemini routing and session ownership."""
import asyncio
import copy
import json
from unittest.mock import AsyncMock

import httpx
import pytest

from skydive_agent.config import LLMConfig
from skydive_agent.llm import gemini_http, gemini_native
from skydive_agent.llm.client import LLMCallResult, UnifiedDualModeLLM


@pytest.mark.parametrize("dialect,mode,url,native", [
    ("gemini", "openai_compat", gemini_http.DEFAULT_HTTP_URL, False),
    ("gemini", "native", "https://proxy.example/v1", True),
    ("gemini", "auto", gemini_http.DEFAULT_HTTP_URL, True),
    ("gemini", "auto", "", True),
    ("gemini", "auto", "https://proxy.example/v1", False),
    ("gemini_native", "openai_compat", "", True),
    ("deepseek", "native", "https://proxy.example/v1", False),
    ("qwen4", "native", "https://proxy.example/v1", False),
    ("openai_compat", "native", "https://proxy.example/v1", False),
])
def test_selection(dialect, mode, url, native):
    cfg = LLMConfig(dialect=dialect, base_url=url, gemini_http_transport=mode)
    llm = UnifiedDualModeLLM(cfg)
    try:
        assert llm._is_gemini_native() is native
        for strategy in ("stateless_compact", "block_evict", "sliding_window"):
            cfg.gemini_wire_cache_strategy = strategy
            assert llm.manages_wire_images is (native and strategy != "sliding_window")
    finally:
        asyncio.run(llm.aclose())


@pytest.mark.parametrize("mode", ["native", "openai_compat"])
def test_fast_and_reflect(mode):
    requests = []

    def respond(request):
        body = json.loads(request.content)
        requests.append((request.url.path, body))
        if mode == "native":
            text = "tap" if len(requests) == 1 else "{}"
            event = {"candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
                     "usageMetadata": {"promptTokenCount": 12}}
        elif body["stream"]:
            event = {"choices": [{"delta": {"content": "tap"}}]}
        else:
            return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})
        return httpx.Response(200, text=f"data: {json.dumps(event)}\n\n", headers={"content-type": "text/event-stream"})

    async def run():
        cfg = LLMConfig(dialect="gemini", base_url="", model="gemini-pro", fast_model="gemini-3.5-flash",
                        gemini_http_transport=mode, api_key_cleared=True)
        messages = [
            {"role": "user", "content": "[MODE: LOW_THINK_REFLECT]"},
            {"role": "assistant", "content": '{"next_action_plan":"click"}'},
            {"role": "user", "content": "go"},
        ]
        original = copy.deepcopy(messages)
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            llm = UnifiedDualModeLLM(cfg, http_client=client)
            assert llm._ensure_hedge_client() is None
            assert [part async for part in llm.stream_fast_action(messages)] == ["tap"]
            assert messages == original
            assert "# plan: click" in str(requests[0])
            assert "next_action_plan" not in str(requests[0])
            if mode == "native":
                assert llm.last_ttft_ms is not None
                assert llm.last_finish_reason == "STOP"
                assert llm.last_usage["prompt_tokens"] == 12
            else:
                assert requests[0][1]["reasoning_effort"] == "minimal"
            assert (await llm.reflect_low_thinking(messages)).content == "{}"
            assert cfg.fast_model in str(requests[0])
            assert cfg.model in str(requests[1])
            assert "next_action_plan" in str(requests[1])
            await llm.aclose()
            assert not client.is_closed

    asyncio.run(run())


def test_native_rescue_preserves_schema_and_config():
    async def run():
        cfg = LLMConfig(dialect="gemini_native", reflect_reasoning_effort="high")
        llm = UnifiedDualModeLLM(cfg)
        reflect = AsyncMock(side_effect=[LLMCallResult(" ", "reason"), LLMCallResult("{}")])
        llm._native_transport.reflect_low_thinking = reflect
        messages = [{"role": "user", "content": "reflect"}]
        schema = {"type": "object"}
        try:
            result = await llm.reflect_low_thinking(messages, response_schema=schema)
            assert result.content == "{}"
            first, retry = reflect.await_args_list
            assert first.kwargs["cfg"] is cfg
            assert cfg.reflect_reasoning_effort == "high"
            assert retry.kwargs["cfg"].reflect_reasoning_effort == "minimal"
            assert retry.kwargs["response_schema"] is schema
            assert "reason" in retry.args[0][-1]["content"]
            assert messages[-1]["content"] == "reflect"
        finally:
            await llm.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("dialect", ["gemini_native", "gemini", "deepseek"])
def test_session_pools_and_prewarm(dialect):
    async def run():
        cfg = LLMConfig(dialect=dialect, gemini_hedge_enabled=True)
        parent = UnifiedDualModeLLM(cfg, coord_space="normalized")
        parent._native_state["evict_watermark"] = 7
        child = parent.for_session("child")
        assert child.coord_space == "normalized"
        assert child._native_transport.latency_window is parent._native_transport.latency_window
        for name in ("disallowed_minimal", "disallowed_budget", "disallowed_media_res"):
            assert child._native_state[name] is parent._native_state[name]
        assert child._native_state["evict_watermark"] == 0
        child._native_state["evict_watermark"] = 3
        assert parent._native_state["evict_watermark"] == 7
        child._native_transport.last_hedged = True
        assert not parent._native_transport.last_hedged
        assert parent._hedge_client is None
        warm = AsyncMock(return_value=4.5)
        child._native_transport.prewarm = warm
        if dialect == "deepseek":
            assert await child.prewarm() == 0
            warm.assert_not_awaited()
            hedge = child._ensure_hedge_client()
        else:
            assert await child.prewarm() == 4.5
            hedge = child._ensure_hedge_client()
            assert warm.await_count == 2
            warmed_clients = {call.args[0] for call in warm.await_args_list}
            assert warmed_clients == {parent._client, hedge}
        assert hedge is parent._ensure_hedge_client() and hedge is not parent._client
        await child.aclose()
        assert not hedge.is_closed and not parent._client.is_closed
        await parent.aclose()
        assert hedge.is_closed and parent._client.is_closed

    asyncio.run(run())


def test_hedging_disabled_by_default():
    async def run():
        cfg = LLMConfig(dialect="gemini_native")
        assert cfg.gemini_hedge_enabled is False
        llm = UnifiedDualModeLLM(cfg)
        try:
            warm = AsyncMock(return_value=2.0)
            llm._native_transport.prewarm = warm
            assert llm._ensure_hedge_client() is None
            assert await llm.prewarm() == 2.0
            assert warm.await_count == 1
            assert warm.await_args_list[0].args[0] is llm._client
        finally:
            await llm.aclose()

    asyncio.run(run())


@pytest.mark.parametrize("raw, expected", [
    ('```json\n{"should_continue":false}\n```', True),
    ('Plan {bad} then {"task_completed":true,"next_action_plan":"stop"} done', True),
    ('Plan {"should_continue":true}', False),
    ('{"verb":"tap","task_completed":true,"should_continue":false}', False),
    ('Action {"verb":"tap","args":{"task_completed":true,"should_continue":false}}', False),
])
def test_wrapped_reflection_detection(raw, expected):
    assert gemini_http.is_leaked_reflection_json(raw) is expected


def test_client_closes_native_generator_immediately():
    async def run():
        closed = asyncio.Event()

        async def stream(*args, **kwargs):
            try:
                yield "tap"
            finally:
                closed.set()

        cfg = LLMConfig(dialect="gemini_native", api_key_cleared=True)
        llm = UnifiedDualModeLLM(cfg)
        try:
            llm._native_transport.stream_fast_action = stream
            gen = llm.stream_fast_action([])
            assert await anext(gen) == "tap"
            await gen.aclose()
            assert closed.is_set()
        finally:
            await llm.aclose()

    asyncio.run(run())
