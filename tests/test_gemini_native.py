"""Deterministic unit tests for Gemini Native REST transport, image cache, and Pre-TTFT hedging."""
from __future__ import annotations

import asyncio
import base64
import copy
import io
import json
import time
from typing import Any, AsyncIterator

import httpx
import pytest
from PIL import Image

from skydive_agent.config import LLMConfig
from skydive_agent.llm import gemini_native
from skydive_agent.llm.gemini_native import (
    AdaptiveLatencyWindow,
    DEFAULT_NATIVE_BASE_URL,
    GeminiNativeTransport,
    build_native_headers,
    build_native_stream_url,
    enforce_max_output_tokens,
    normalize_media_resolution,
    normalize_usage,
    resolve_native_base_url,
    resolve_thinking_config,
    translate_messages_to_native,
)
from skydive_agent.llm.image_cache import ImageWireCache, supports_webp
from skydive_agent.types import ReflectionDecision


def _make_png_bytes(width: int, height: int, color: tuple[int, int, int] = (20, 120, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _data_url(raw: bytes, mime: str = "image/png") -> str:
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def _sse_event(payload: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(payload)}\n\n".encode("utf-8")


def _gemini_text_chunk(
    text: str,
    *,
    thought: bool = False,
    finish_reason: str | None = None,
    usage: dict[str, Any] | None = None,
) -> bytes:
    part: dict[str, Any] = {"text": text}
    if thought:
        part["thought"] = True
    cand: dict[str, Any] = {"content": {"role": "model", "parts": [part]}}
    if finish_reason:
        cand["finishReason"] = finish_reason
    ev: dict[str, Any] = {"candidates": [cand]}
    if usage is not None:
        ev["usageMetadata"] = usage
    return _sse_event(ev)


class _GatedSSEStream(httpx.AsyncByteStream):
    """Async byte stream yielding SSE chunks controlled by asyncio events and tracking cleanup."""

    def __init__(
        self,
        chunks: list[bytes],
        *,
        gate: asyncio.Event | None = None,
        on_start: asyncio.Event | None = None,
        inter_chunk_gate: asyncio.Event | None = None,
        raise_after_gate: BaseException | None = None,
    ) -> None:
        self._chunks = chunks
        self._gate = gate
        self._on_start = on_start
        self._inter_chunk_gate = inter_chunk_gate
        self._raise_after_gate = raise_after_gate
        self.closed = False
        self.cancelled = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self._on_start is not None:
            self._on_start.set()
        try:
            if self._gate is not None:
                await self._gate.wait()
            if self._raise_after_gate is not None:
                raise self._raise_after_gate
            for idx, chunk in enumerate(self._chunks):
                if idx > 0 and self._inter_chunk_gate is not None:
                    await self._inter_chunk_gate.wait()
                yield chunk
        except asyncio.CancelledError:
            self.cancelled = True
            raise

    async def aclose(self) -> None:
        self.closed = True


def _make_cfg(**overrides: Any) -> LLMConfig:
    cfg = LLMConfig(
        dialect="gemini_native",
        base_url=DEFAULT_NATIVE_BASE_URL,
        model="gemini-helium",
        api_key_value="test-secret-key",
        action_max_tokens=64,
        reflect_max_tokens=128,
        timeout_s=10.0,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def test_url_normalization_and_auth_headers():
    assert resolve_native_base_url("") == DEFAULT_NATIVE_BASE_URL
    assert resolve_native_base_url(None) == DEFAULT_NATIVE_BASE_URL
    assert resolve_native_base_url("https://generativelanguage.googleapis.com") == DEFAULT_NATIVE_BASE_URL
    assert resolve_native_base_url("https://generativelanguage.googleapis.com/v1beta/") == DEFAULT_NATIVE_BASE_URL
    assert resolve_native_base_url("https://generativelanguage.googleapis.com/v1beta/openai/") == DEFAULT_NATIVE_BASE_URL
    assert (
        resolve_native_base_url("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions/")
        == DEFAULT_NATIVE_BASE_URL
    )
    assert (
        resolve_native_base_url("https://generativelanguage.googleapis.com/v1beta/chat/completions")
        == DEFAULT_NATIVE_BASE_URL
    )
    assert (
        resolve_native_base_url("https://proxy.example.com/v1beta/openai?key=LEAK")
        == "https://proxy.example.com/v1beta"
    )

    url = build_native_stream_url("https://generativelanguage.googleapis.com/v1beta/openai", "models/gemini-4-helium")
    assert url == "https://generativelanguage.googleapis.com/v1beta/models/gemini-4-helium:streamGenerateContent?alt=sse"
    assert "key=" not in url

    headers = build_native_headers("my-api-key", session_id="sess-1")
    assert headers["x-goog-api-key"] == "my-api-key"
    assert "Authorization" not in headers
    assert headers["X-SkyDive-Session-Id"] == "sess-1"


def test_image_cache_lru_and_pixel_downscale_guard():
    cache = ImageWireCache(maxsize=2)
    raw_large = _make_png_bytes(600, 300, (10, 20, 30))
    url_large = _data_url(raw_large)

    # Pixel space guard: allow_downscale=False MUST keep original dimensions even when max_edge > 0.
    px1 = cache.encode(url_large, fmt="jpeg", max_edge=200, quality=80, allow_downscale=False)
    assert (px1.width, px1.height) == (600, 300)
    assert px1.mime_type == "image/jpeg"
    assert cache.hits == 0 and cache.misses == 1

    # Second identical pixel request hits LRU.
    px2 = cache.encode(raw_large, fmt="jpeg", max_edge=200, quality=80, allow_downscale=False)
    assert px2 == px1
    assert cache.hits == 1 and cache.misses == 1

    # Normalized space: allow_downscale=True downscales AND uses a separate cache key (no collision).
    norm = cache.encode(url_large, fmt="jpeg", max_edge=200, quality=80, allow_downscale=True)
    assert max(norm.width, norm.height) == 200
    assert (norm.width, norm.height) == (200, 100)
    assert cache.misses == 2
    assert len(cache) == 2

    # Adding a 3rd distinct entry evicts the LRU entry (px1).
    raw_small = _make_png_bytes(40, 40, (200, 100, 50))
    w_small = cache.encode(raw_small, fmt="webp", max_edge=0, quality=75, allow_downscale=False)
    if supports_webp():
        assert w_small.mime_type == "image/webp"
    else:
        assert w_small.mime_type == "image/jpeg"
    assert len(cache) == 2

    # px1 was evicted (since norm was accessed more recently than px1), so re-encoding misses.
    prev_misses = cache.misses
    cache.encode(raw_large, fmt="jpeg", max_edge=200, quality=80, allow_downscale=False)
    assert cache.misses == prev_misses + 1


def test_stateless_compact_prefix_stability_across_10_steps():
    cache = ImageWireCache(maxsize=16)
    system_msg = {"role": "system", "content": "You are a fast GUI agent."}
    history: list[dict[str, Any]] = [system_msg]
    prev_system: dict[str, Any] | None = None
    prev_contents: list[dict[str, Any]] = []

    for step in range(10):
        img = _data_url(_make_png_bytes(32, 32, (step * 20 % 255, 50, 100)))
        history.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"step {step}"},
                    {"type": "image_url", "image_url": {"url": img}},
                ],
            }
        )
        snapshot = copy.deepcopy(history)
        sys_inst, contents = translate_messages_to_native(
            history,
            strategy="stateless_compact",
            max_live_images=1,
            image_cache=cache,
        )
        # Caller messages must never be mutated.
        assert history == snapshot

        # System instruction stays immutable across all 10 steps.
        if prev_system is not None:
            assert sys_inst == prev_system
        prev_system = sys_inst

        assert contents[0]["role"] == "user"
        # Only the final turn may carry inlineData; all historical images are [img].
        inline_in_history = sum(
            1 for turn in contents[:-1] for p in turn["parts"] if "inlineData" in p
        )
        inline_in_last = sum(1 for p in contents[-1]["parts"] if "inlineData" in p)
        assert inline_in_history == 0
        assert inline_in_last == 1

        # Exact prefix stability: every turn before the previous final turn is byte-for-byte identical.
        if prev_contents:
            stable_len = len(prev_contents) - 1
            assert json.dumps(contents[:stable_len], sort_keys=True) == json.dumps(
                prev_contents[:stable_len], sort_keys=True
            )

        prev_contents = contents
        history.append({"role": "assistant", "content": f"click {step} 100"})


def test_prefix_strategies_merging_and_motion_sequence():
    cache = ImageWireCache(maxsize=16)
    imgs = [_data_url(_make_png_bytes(16, 16, (i * 30 % 255, 0, 0))) for i in range(6)]

    # Consecutive same-role turns merge and leading model turn gets a user prefix.
    msgs_merge = [
        {"role": "assistant", "content": "prior model msg"},
        {"role": "assistant", "content": "second model msg"},
        {"role": "user", "content": "u1"},
        {"role": "user", "content": "u2"},
    ]
    _, merged = translate_messages_to_native(msgs_merge, strategy="stateless_compact", image_cache=cache)
    assert [t["role"] for t in merged] == ["user", "model", "user"]
    assert len(merged[1]["parts"]) == 2
    assert len(merged[2]["parts"]) == 2

    # Motion sequence with 3 images in the final user turn under stateless_compact.
    msgs_motion = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": imgs[0]}}]},
        {"role": "assistant", "content": "ok"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "motion"},
                {"type": "image_url", "image_url": {"url": imgs[1]}},
                {"type": "image_url", "image_url": {"url": imgs[2]}},
                {"type": "image_url", "image_url": {"url": imgs[3]}},
            ],
        },
    ]
    _, motion = translate_messages_to_native(
        msgs_motion, strategy="stateless_compact", max_live_images=3, image_cache=cache
    )
    assert sum(1 for p in motion[0]["parts"] if "inlineData" in p) == 0
    assert {"text": "[img]"} in motion[0]["parts"]
    assert sum(1 for p in motion[-1]["parts"] if "inlineData" in p) == 3

    # block_evict: append-only until evict_high, then batch-evicts to evict_keep with monotonic watermark.
    evict_state: dict[str, Any] = {}
    evict_msgs: list[dict[str, Any]] = []
    live_counts: list[int] = []
    watermarks: list[int] = []
    for i in range(6):
        evict_msgs.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"t{i}"},
                    {"type": "image_url", "image_url": {"url": imgs[i]}},
                ],
            }
        )
        evict_msgs.append({"role": "assistant", "content": f"a{i}"})
        _, out = translate_messages_to_native(
            evict_msgs,
            strategy="block_evict",
            evict_high=3,
            evict_keep=1,
            state=evict_state,
            image_cache=cache,
        )
        live = sum(1 for t in out for p in t["parts"] if "inlineData" in p)
        live_counts.append(live)
        watermarks.append(evict_state["evict_watermark"])
    assert live_counts == [1, 2, 3, 1, 2, 3]
    assert watermarks == [0, 0, 0, 3, 3, 3]

    # sliding_window: keeps last N images across turns.
    _, slid = translate_messages_to_native(
        evict_msgs, strategy="sliding_window", max_live_images=2, image_cache=cache
    )
    assert sum(1 for t in slid for p in t["parts"] if "inlineData" in p) == 2
    assert sum(1 for t in slid for p in t["parts"] if p == {"text": "[img]"}) == 4


def test_thinking_config_max_tokens_and_media_resolution():
    for model in ("gemini-helium", "gemini-4-helium", "gemini-3.5-flash-lite", "gemini-3.5-flash", "gemini-3.1-flash-lite"):
        assert resolve_thinking_config(model, mode="fast") == {"thinkingLevel": "MINIMAL"}
    for model in ("gemini-3.6-flash", "gemini-2.5-flash", "gemini-2.5-pro"):
        assert resolve_thinking_config(model, mode="fast") == {"thinkingBudget": 0}
    for model in ("gemini-4-hydrogen", "gemini-4-neon"):
        assert resolve_thinking_config(model, mode="fast") == {"thinkingLevel": "LOW"}

    # Disallowed minimal forces LOW.
    assert resolve_thinking_config("gemini-3.8-flash", mode="fast", disallowed_minimal={"gemini-3.8-flash"}) == {
        "thinkingLevel": "LOW"
    }

    # Max output token floors prevent hidden-thought truncation.
    assert enforce_max_output_tokens("gemini-helium", 64, mode="fast") == 1024
    assert enforce_max_output_tokens("gemini-4-helium", 512, mode="reflect") == 4096
    assert enforce_max_output_tokens("gemini-helium", 2048, mode="fast") == 2048

    assert normalize_media_resolution("LOW") == "MEDIA_RESOLUTION_LOW"
    assert normalize_media_resolution("MEDIA_RESOLUTION_MEDIUM") == "MEDIA_RESOLUTION_MEDIUM"
    assert normalize_media_resolution("high") == "MEDIA_RESOLUTION_HIGH"
    assert normalize_media_resolution("") is None
    assert normalize_media_resolution("AUTO") is None

    usage = normalize_usage(
        {
            "promptTokenCount": 700,
            "candidatesTokenCount": 25,
            "thoughtsTokenCount": 40,
            "cachedContentTokenCount": 500,
            "totalTokenCount": 765,
        }
    )
    assert usage == {
        "prompt_tokens": 700,
        "completion_tokens": 25,
        "thoughts_tokens": 40,
        "total_tokens": 765,
        "prompt_tokens_details": {"cached_tokens": 500},
    }


def test_adaptive_latency_window_and_cooldown():
    now = [100.0]
    win = AdaptiveLatencyWindow(window_size=32, clock=lambda: now[0])

    # Cold defaults.
    assert win.hedge_delay_s("gemini-helium", "fast") == pytest.approx(1.8)
    assert win.hedge_delay_s("gemini-helium", "reflect") == pytest.approx(4.5)
    # Manual override.
    assert win.hedge_delay_s("gemini-helium", "fast", override_ms=250) == pytest.approx(0.25)

    # Record samples -> adaptive delay engages after >= 4 samples; maxlen=32 caps history.
    for i in range(40):
        win.record_success("gemini-helium", "fast", 0.8)
    assert win.sample_count("gemini-helium", "fast") == 32
    assert win.hedge_delay_s("gemini-helium", "fast") == pytest.approx(1.0)

    # 429 cooldown suppresses hedging for 30s.
    win.record_rate_limit("gemini-helium", "fast", cooldown_s=30.0)
    assert win.in_cooldown("gemini-helium", "fast")
    assert not win.can_hedge("gemini-helium", "fast", enabled=True)
    now[0] += 30.1
    assert not win.in_cooldown("gemini-helium", "fast")
    assert win.can_hedge("gemini-helium", "fast", enabled=True)


def test_400_auto_negotiation_and_shared_state_memoization():
    async def run() -> None:
        seen_bodies: list[dict[str, Any]] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_bodies.append(body)
            assert request.headers.get("x-goog-api-key") == "test-secret-key"
            assert "key=" not in str(request.url)
            gen = body["generationConfig"]
            if gen.get("thinkingConfig", {}).get("thinkingLevel") == "MINIMAL":
                return httpx.Response(
                    400,
                    json={"error": {"code": 400, "message": "Thinking level MINIMAL is not supported for this model"}},
                )
            if "mediaResolution" in gen:
                return httpx.Response(
                    400,
                    json={"error": {"code": 400, "message": "Unknown name mediaResolution in generationConfig"}},
                )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_GatedSSEStream(
                    [
                        _gemini_text_chunk("thinking...", thought=True),
                        _gemini_text_chunk("click 10 20", finish_reason="STOP", usage={"promptTokenCount": 120, "candidatesTokenCount": 4, "thoughtsTokenCount": 10, "cachedContentTokenCount": 80}),
                    ]
                ),
            )

        shared_state: dict[str, Any] = {}
        transport = GeminiNativeTransport(shared_state=shared_state)
        cfg = _make_cfg(model="gemini-3.8-flash", gemini_media_resolution="MEDIA_RESOLUTION_MEDIUM")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            # First call negotiates MINIMAL -> LOW, then drops mediaResolution.
            chunks = [
                c
                async for c in transport.stream_fast_action(
                    [{"role": "user", "content": "go"}],
                    cfg=cfg,
                    client=client,
                    coord_space="pixel",
                )
            ]
            assert chunks == ["click 10 20"]
            assert len(seen_bodies) == 3
            assert "gemini-3.8-flash" in shared_state["disallowed_minimal"]
            assert "gemini-3.8-flash" in shared_state["disallowed_media_res"]
            assert transport.last_finish_reason == "STOP"
            assert transport.last_usage["prompt_tokens_details"]["cached_tokens"] == 80
            assert transport.last_usage["thoughts_tokens"] == 10

            # Second call sends LOW and omits mediaResolution directly (1 HTTP call).
            chunks2 = [
                c
                async for c in transport.stream_fast_action(
                    [{"role": "user", "content": "go again"}],
                    cfg=cfg,
                    client=client,
                    coord_space="pixel",
                )
            ]
            assert chunks2 == ["click 10 20"]
            assert len(seen_bodies) == 4
            last_gen = seen_bodies[-1]["generationConfig"]
            assert last_gen["thinkingConfig"] == {"thinkingLevel": "LOW"}
            assert "mediaResolution" not in last_gen
            assert last_gen["maxOutputTokens"] == 1024

    asyncio.run(run())


def test_hedge_winner_lock_zero_duplicates_and_primary_cleanup():
    async def run() -> None:
        primary_started = asyncio.Event()
        primary_gate = asyncio.Event()
        primary_stream = _GatedSSEStream(
            [_gemini_text_chunk("PRIMARY_SHOULD_NOT_YIELD")],
            gate=primary_gate,
            on_start=primary_started,
        )
        hedge_stream = _GatedSSEStream(
            [
                _gemini_text_chunk("hidden reasoning", thought=True),
                _gemini_text_chunk("HEDGE_1 "),
                _gemini_text_chunk("HEDGE_2", finish_reason="STOP", usage={"promptTokenCount": 50, "candidatesTokenCount": 6}),
            ]
        )
        calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=primary_stream if calls == 1 else hedge_stream,
            )

        cfg = _make_cfg(gemini_hedge_enabled=True, gemini_hedge_delay_ms=40)
        transport = GeminiNativeTransport()
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as primary_client,
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hedge_client,
        ):
            chunks = [
                c
                async for c in transport.stream_fast_action(
                    [{"role": "user", "content": "tap"}],
                    cfg=cfg,
                    client=primary_client,
                    hedge_client=hedge_client,
                )
            ]

        assert chunks == ["HEDGE_1 ", "HEDGE_2"]
        assert calls == 2
        assert transport.last_hedged is True
        assert transport.last_hedge_won is True
        assert transport.last_ttft_ms is not None and transport.last_ttft_ms >= 0.0
        assert transport.last_usage["prompt_tokens"] == 50
        assert primary_stream.closed is True
        assert primary_stream.cancelled is True
        assert hedge_stream.closed is True

    asyncio.run(run())


def test_hedge_primary_wins_after_hedge_launched_cancels_hedge():
    async def run() -> None:
        hedge_started = asyncio.Event()
        primary_gate = asyncio.Event()
        hedge_gate = asyncio.Event()

        primary_stream = _GatedSSEStream(
            [_gemini_text_chunk("PRIMARY_WIN", finish_reason="STOP")],
            gate=primary_gate,
        )
        hedge_stream = _GatedSSEStream(
            [_gemini_text_chunk("HEDGE_LOSER")],
            gate=hedge_gate,
            on_start=hedge_started,
        )
        calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=primary_stream if calls == 1 else hedge_stream,
            )

        async def release_primary_after_hedge() -> None:
            await hedge_started.wait()
            primary_gate.set()

        cfg = _make_cfg(gemini_hedge_enabled=True, gemini_hedge_delay_ms=25)
        transport = GeminiNativeTransport()
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as primary_client,
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hedge_client,
        ):
            releaser = asyncio.create_task(release_primary_after_hedge())
            chunks = [
                c
                async for c in transport.stream_fast_action(
                    [{"role": "user", "content": "tap"}],
                    cfg=cfg,
                    client=primary_client,
                    hedge_client=hedge_client,
                )
            ]
            await releaser

        assert chunks == ["PRIMARY_WIN"]
        assert transport.last_hedged is True
        assert transport.last_hedge_won is False
        assert hedge_stream.closed is True
        assert hedge_stream.cancelled is True

    asyncio.run(run())


def test_empty_primary_eof_triggers_hedge_instead_of_claiming_win():
    async def run() -> None:
        calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(
                    200,
                    headers={"content-type": "text/event-stream"},
                    stream=_GatedSSEStream([_gemini_text_chunk("hidden", thought=True, finish_reason="STOP")]),
                )
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_GatedSSEStream([_gemini_text_chunk("click 500 680", finish_reason="STOP")]),
            )

        cfg = _make_cfg(gemini_hedge_enabled=True, gemini_hedge_delay_ms=10_000)
        transport = GeminiNativeTransport()
        t0 = time.monotonic()
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as primary_client,
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hedge_client,
        ):
            chunks = [
                c
                async for c in transport.stream_fast_action(
                    [{"role": "user", "content": "tap"}],
                    cfg=cfg,
                    client=primary_client,
                    hedge_client=hedge_client,
                )
            ]
        assert chunks == ["click 500 680"]
        assert calls == 2
        assert (time.monotonic() - t0) < 1.0
        assert transport.last_hedged is True
        assert transport.last_hedge_won is True

    asyncio.run(run())


@pytest.mark.parametrize("error_kind", ["503", "502", "500", "504", "connect", "timeout"])
def test_retryable_primary_error_triggers_immediate_hedge(error_kind: str):
    async def run() -> None:
        calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                if error_kind == "connect":
                    raise httpx.ConnectError("connection reset", request=request)
                if error_kind == "timeout":
                    raise httpx.ReadTimeout("timed out", request=request)
                return httpx.Response(int(error_kind), text="transient error")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_GatedSSEStream([_gemini_text_chunk("RECOVERED", finish_reason="STOP")]),
            )

        # Very large hedge delay proves primary error fired hedge IMMEDIATELY without waiting.
        cfg = _make_cfg(gemini_hedge_enabled=True, gemini_hedge_delay_ms=10_000)
        transport = GeminiNativeTransport()
        t0 = time.monotonic()
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as primary_client,
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hedge_client,
        ):
            chunks = [
                c
                async for c in transport.stream_fast_action(
                    [{"role": "user", "content": "tap"}],
                    cfg=cfg,
                    client=primary_client,
                    hedge_client=hedge_client,
                )
            ]
        elapsed = time.monotonic() - t0
        assert chunks == ["RECOVERED"]
        assert calls == 2
        assert elapsed < 1.0
        assert transport.last_hedged is True
        assert transport.last_hedge_won is True

    asyncio.run(run())


@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 429])
def test_non_retryable_status_never_hedges_and_429_sets_cooldown(status_code: int):
    async def run() -> None:
        calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(status_code, text="fatal client error")

        now = [50.0]
        win = AdaptiveLatencyWindow(clock=lambda: now[0])
        transport = GeminiNativeTransport(latency_window=win)
        cfg = _make_cfg(gemini_hedge_enabled=True, gemini_hedge_delay_ms=20)
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as primary_client,
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hedge_client,
        ):
            with pytest.raises(gemini_native.GeminiNativeError) as exc_info:
                async for _ in transport.stream_fast_action(
                    [{"role": "user", "content": "tap"}],
                    cfg=cfg,
                    client=primary_client,
                    hedge_client=hedge_client,
                ):
                    pass

        assert exc_info.value.status_code == status_code
        assert calls == 1
        assert transport.last_hedged is False
        if status_code == 429:
            assert win.in_cooldown("gemini-helium", "fast")
            assert not win.can_hedge("gemini-helium", "fast")
        else:
            assert not win.in_cooldown("gemini-helium", "fast")

    asyncio.run(run())


def test_reflect_uses_sse_hedging_schema_and_prewarm():
    async def run() -> None:
        seen_urls: list[str] = []
        seen_payloads: list[dict[str, Any]] = []
        primary_gate = asyncio.Event()
        primary_stream = _GatedSSEStream([_gemini_text_chunk("{}")], gate=primary_gate)
        calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            seen_urls.append(str(request.url))
            if request.method == "GET":
                return httpx.Response(200, json={"models": []})
            calls += 1
            seen_payloads.append(json.loads(request.content.decode("utf-8")))
            if calls == 1:
                return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=primary_stream)
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=_GatedSSEStream(
                    [
                        _gemini_text_chunk("step 1 check", thought=True),
                        _gemini_text_chunk(
                            '{"task_completed": true, "should_continue": false, "next_action_plan": ""}',
                            finish_reason="STOP",
                            usage={"promptTokenCount": 200, "candidatesTokenCount": 18, "thoughtsTokenCount": 35},
                        ),
                    ]
                ),
            )

        transport = GeminiNativeTransport()
        cfg = _make_cfg(gemini_hedge_enabled=True, gemini_hedge_delay_ms=30, reflect_max_tokens=100)
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as primary_client,
            httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hedge_client,
        ):
            warm_ms = await transport.prewarm(primary_client, cfg.base_url, api_key="test-secret-key")
            assert warm_ms >= 0.0
            result = await transport.reflect_low_thinking(
                [{"role": "user", "content": "verify"}],
                cfg=cfg,
                client=primary_client,
                hedge_client=hedge_client,
                response_schema=ReflectionDecision,
            )

        assert seen_urls[0].endswith("/models?pageSize=1")
        assert all(":streamGenerateContent?alt=sse" in u for u in seen_urls[1:])
        gen = seen_payloads[0]["generationConfig"]
        assert gen["maxOutputTokens"] == 4096
        assert gen["responseMimeType"] == "application/json"
        assert "responseSchema" in gen
        assert "additionalProperties" not in json.dumps(gen["responseSchema"])
        assert result.content == '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'
        assert result.reasoning_content == "step 1 check"
        assert result.usage["thoughts_tokens"] == 35
        assert result.ttft_ms is not None
        assert transport.last_hedged is True
        assert transport.last_hedge_won is True
        assert primary_stream.closed is True

    asyncio.run(run())


@pytest.mark.parametrize("mode,floor", [("fast", 12.0), ("reflect", 18.0)])
def test_adaptive_timeout_respects_base(mode, floor):
    win = AdaptiveLatencyWindow()
    for _ in range(10):
        win.record_success("model", mode, 0.1)
    assert win.attempt_timeout_s("model", mode) == floor
    assert win.attempt_timeout_s("model", mode, base_timeout_s=0.01) == 0.01
    for ms in (10, 5000):
        assert win.hedge_delay_s("model", mode, override_ms=ms) == ms / 1000


@pytest.mark.parametrize("base,expected", [(60.0, [12.0, 15.0]), (3.0, [3.0, 3.0])])
def test_empty_timeout_reports_actual_attempt_budget(base, expected):
    async def run():
        cfg = _make_cfg(timeout_s=base, gemini_hedge_enabled=True)
        transport = GeminiNativeTransport()
        for _ in range(10):
            transport.latency_window.record_success(cfg.model, "fast", 0.1)
        budgets = []

        async def handler(request):
            budgets.append(request.extensions["timeout"]["read"])
            raise httpx.ReadTimeout("", request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(httpx.ReadTimeout) as error:
                async for _ in transport.stream_fast_action(
                    [{"role": "user", "content": "tap"}], cfg=cfg, client=client, hedge_client=client
                ):
                    pytest.fail("unexpected response")
        assert budgets == expected
        assert str(error.value) == f"ReadTimeout: timed out after {expected[-1]}s"

    asyncio.run(run())


def test_prewarm_both_pools_concurrently(monkeypatch):
    from skydive_agent.llm.client import UnifiedDualModeLLM

    async def run():
        llm = UnifiedDualModeLLM(_make_cfg(gemini_hedge_enabled=True))
        started = set()
        ready = asyncio.Event()

        async def warm(client, base):
            started.add(client)
            if len(started) == 2:
                ready.set()
            await ready.wait()
            if client is llm._hedge_client:
                raise RuntimeError("warmup failed")
            return 4.5

        monkeypatch.setattr(llm._native_transport, "prewarm", warm)
        try:
            assert await asyncio.wait_for(llm.prewarm(), 2) == 4.5
            assert started == {llm._client, llm._hedge_client}
        finally:
            await llm.aclose()

    asyncio.run(run())


def test_block_evict_zero_keep_and_rollover():
    state = {}
    transport = GeminiNativeTransport(shared_state=state)
    cfg = _make_cfg(gemini_wire_cache_strategy="block_evict", gemini_image_evict_high=2,
                    gemini_image_evict_keep=0)
    image = {"type": "image_url", "image_url": {"url": _data_url(_make_png_bytes(8, 8))}}
    for count, expected in [(3, 0), (1, 1)]:
        payload = transport.build_payload([{"role": "user", "content": [image] * count}],
                                          cfg=cfg, model=cfg.model, mode="fast")
        assert sum("inlineData" in p for c in payload["contents"] for p in c["parts"]) == expected
        assert state["evict_watermark"] == (3 if count == 3 else 0)
    state["evict_watermark"] = 1
    translate_messages_to_native([{"role": "user", "content": [image]}], strategy="block_evict", state=state)
    assert state["evict_watermark"] == 0


@pytest.mark.parametrize("sse", [False, True])
def test_error_redaction(sse):
    async def run():
        message = "denied fake-secret ?key=first&key=second"
        body = _sse_event({"error": {"code": 403, "message": message}}) if sse else message.encode()
        mock = httpx.MockTransport(lambda req: httpx.Response(200 if sse else 403, content=body))
        async with httpx.AsyncClient(transport=mock) as client:
            gen = GeminiNativeTransport().stream_fast_action(
                [{"role": "user", "content": "go"}], cfg=_make_cfg(), client=client, api_key="fake-secret"
            )
            with pytest.raises(gemini_native.GeminiNativeError) as error:
                await anext(gen)
            for text in (str(error.value), error.value.body):
                assert "denied" in text
                assert all(secret not in text for secret in ("fake-secret", "first", "second"))

    asyncio.run(run())


def test_gateway_query_and_early_stream_close():
    async def run():
        base = "https://gw.example/v1beta/openai/?tenant=a%20b&key=legacy"
        stream = _GatedSSEStream([_gemini_text_chunk("tap"), b""], inter_chunk_gate=asyncio.Event())
        urls = []

        def respond(request):
            urls.append(str(request.url))
            return httpx.Response(200, stream=stream) if request.method == "POST" else httpx.Response(200)

        transport = GeminiNativeTransport()
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            await transport.prewarm(client, base)
            gen = transport.stream_fast_action(
                [{"role": "user", "content": "go"}], cfg=_make_cfg(), client=client, endpoint_base=base
            )
            assert await anext(gen) == "tap"
            await gen.aclose()
            assert stream.closed and stream.cancelled
            assert urls == [
                "https://gw.example/v1beta/models?tenant=a%20b&pageSize=1",
                "https://gw.example/v1beta/models/gemini-helium:streamGenerateContent?tenant=a%20b&alt=sse",
            ]

    asyncio.run(run())
