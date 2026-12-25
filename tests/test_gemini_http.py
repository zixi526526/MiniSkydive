"""Offline unit tests for Gemini OpenAI-compatible HTTP VLM support."""
from __future__ import annotations

import asyncio
import copy
import json

import httpx
import pytest

from skydive_agent.config import LLMConfig, load_config
from skydive_agent.llm import gemini_http
from skydive_agent.llm.client import UnifiedDualModeLLM


def test_is_gemini_http_detection():
    # Official HTTPS endpoint (with or without explicit :443, regardless of dialect)
    assert gemini_http.is_gemini_http(LLMConfig(dialect="deepseek", base_url=gemini_http.DEFAULT_HTTP_URL))
    assert gemini_http.is_gemini_http(
        LLMConfig(dialect="openai", base_url="https://generativelanguage.googleapis.com:443/v1beta/openai")
    )
    # Explicit HTTP dialect aliases, including custom proxies
    for dialect in ("gemini", "GEMINI", "gemini_http", "gemini-http", " Gemini_Http "):
        assert gemini_http.is_gemini_http_dialect(dialect)
        assert gemini_http.is_gemini_http(LLMConfig(dialect=dialect, base_url="https://proxy.example.com/v1"))
    # Negative cases: realtime dialects, WS URLs, live model IDs, non-Google hosts, insecure/malformed URLs
    for dialect in ("gemini_live", "gemini-live", "openai_realtime", "openai-realtime", "realtime"):
        assert not gemini_http.is_gemini_http(LLMConfig(dialect=dialect, base_url=gemini_http.DEFAULT_HTTP_URL))
    for url in (
        "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
        "ws://generativelanguage.googleapis.com/ws",
        "http://generativelanguage.googleapis.com/v1beta/openai",
        "https://generativelanguage.googleapis.com:8443/v1beta/openai",
        "https://user@generativelanguage.googleapis.com/v1beta/openai",
        "https://api.openai.com/v1",
        "http://127.0.0.1:8000/v1",
    ):
        assert not gemini_http.is_official_gemini_http_url(url)
        assert not gemini_http.is_gemini_http(LLMConfig(dialect="deepseek", base_url=url))
    # Official HTTPS host with bidiGenerateContent is still rejected as realtime by is_gemini_http
    bidi_https = "https://generativelanguage.googleapis.com/v1beta/models/gemini:bidiGenerateContent"
    assert gemini_http.is_official_gemini_http_url(bidi_https)
    assert not gemini_http.is_gemini_http(LLMConfig(dialect="gemini_http", base_url=bidi_https))
    for model in ("gemini-live-1", "gemini-4-live", "models/gemini_live", "gemini-2.0-flash-live"):
        assert not gemini_http.is_gemini_http(
            LLMConfig(dialect="gemini_http", base_url=gemini_http.DEFAULT_HTTP_URL, model=model)
        )


def test_model_normalization_and_effort_helpers():
    assert gemini_http.resolve_model("models/gemini-helium") == "gemini-helium"
    assert gemini_http.resolve_model("models/gemini-4-helium") == "gemini-4-helium"
    assert gemini_http.resolve_model("") == "gemini-helium"
    assert gemini_http.resolve_model(None) == "gemini-helium"
    assert gemini_http.resolve_model("your-vision-model") == "gemini-helium"
    assert gemini_http.resolve_model("gemini-4-neon") == "gemini-4-neon"

    assert gemini_http.supports_minimal_effort("gemini-helium")
    assert gemini_http.supports_minimal_effort("models/gemini-4-helium")
    assert gemini_http.supports_minimal_effort("gemini-3.5-flash")
    assert gemini_http.supports_minimal_effort("gemini-flash-lite")
    assert not gemini_http.supports_minimal_effort("gemini-4-neon")

    assert gemini_http.resolve_reflect_effort(LLMConfig(model="gemini-helium", reflect_reasoning_effort="disabled")) == "minimal"
    assert gemini_http.resolve_reflect_effort(LLMConfig(model="gemini-4-neon", reflect_reasoning_effort="off")) == "low"
    assert gemini_http.resolve_reflect_effort(LLMConfig(model="gemini-4-neon", reflect_reasoning_effort="minimal")) == "low"
    assert gemini_http.resolve_reflect_effort(LLMConfig(model="gemini-helium", reflect_reasoning_effort="high")) == "high"
    assert gemini_http.resolve_reflect_effort(LLMConfig(model="gemini-helium", reflect_reasoning_effort="bogus")) == "low"


@pytest.mark.parametrize("model", ["gemini-helium", "models/gemini-4-helium", "gemini-3.5-flash"])
def test_fast_and_reflect_payloads_minimal_models(model):
    cfg = LLMConfig(
        dialect="gemini_http",
        base_url=gemini_http.DEFAULT_HTTP_URL,
        model=model,
        action_max_tokens=768,
        reflect_max_tokens=1024,
        reflect_reasoning_effort="off",
    )
    llm = UnifiedDualModeLLM(cfg)
    expected_model = gemini_http.resolve_model(model)

    fast = llm.build_fast_action_payload([{"role": "user", "content": "hi"}])
    assert fast["model"] == expected_model
    assert fast["reasoning_effort"] == "minimal"
    assert fast["max_tokens"] == 2048
    assert fast["stream"] is True
    assert fast["stream_options"] == {"include_usage": True}
    assert "temperature" not in fast
    assert "chat_template_kwargs" not in fast

    reflect = llm.build_low_reflect_payload([{"role": "user", "content": "check"}])
    assert reflect["model"] == expected_model
    assert reflect["reasoning_effort"] == "minimal"
    assert reflect["max_tokens"] == 4096
    assert reflect["response_format"] == {"type": "json_object"}
    assert "temperature" not in reflect
    assert "chat_template_kwargs" not in reflect


def test_fast_and_reflect_payloads_non_minimal_and_override():
    cfg = LLMConfig(
        dialect="gemini",
        base_url="https://proxy.example.com/v1",
        model="models/gemini-4-neon",
        action_max_tokens=768,
        reflect_max_tokens=2048,
        reflect_reasoning_effort="minimal",
    )
    llm = UnifiedDualModeLLM(cfg)
    fast = llm.build_fast_action_payload([{"role": "user", "content": "hi"}])
    assert fast["model"] == "gemini-4-neon"
    assert fast["reasoning_effort"] == "low"
    assert fast["max_tokens"] == 4096
    assert "chat_template_kwargs" not in fast

    reflect = llm.build_low_reflect_payload([{"role": "user", "content": "check"}])
    assert reflect["model"] == "gemini-4-neon"
    assert reflect["reasoning_effort"] == "low"
    assert reflect["max_tokens"] == 4096
    assert "chat_template_kwargs" not in reflect

    cfg.gemini_fast_reasoning_effort = "high"
    fast_override = llm.build_fast_action_payload([{"role": "user", "content": "hi"}])
    assert fast_override["reasoning_effort"] == "high"
    assert fast_override["max_tokens"] == 4096

    cfg.gemini_fast_reasoning_effort = "none"
    fast_none = llm.build_fast_action_payload([{"role": "user", "content": "hi"}])
    assert fast_none["reasoning_effort"] == "none"
    assert fast_none["max_tokens"] == 2048


def test_non_gemini_payloads_unchanged():
    ds = UnifiedDualModeLLM(LLMConfig(dialect="deepseek", model="vision-model-fast"))
    assert ds.build_fast_action_payload([{"role": "user", "content": "hi"}]) == {
        "model": "vision-model-fast",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 768,
        "temperature": 0.1,
        "chat_template_kwargs": {"enable_thinking": False, "thinking_mode": "chat"},
    }
    assert ds.build_low_reflect_payload([{"role": "user", "content": "r"}]) == {
        "model": "vision-model-fast",
        "messages": [{"role": "user", "content": "r"}],
        "stream": False,
        "temperature": 0.2,
        "max_tokens": 6144,
        "response_format": {"type": "json_object"},
        "chat_template_kwargs": {
            "enable_thinking": True,
            "reasoning_effort": "low",
            "thinking_mode": "thinking",
        },
    }

    q4 = UnifiedDualModeLLM(LLMConfig(dialect="qwen4", model="Qwen4-35B-A3B"))
    assert q4.build_fast_action_payload([{"role": "user", "content": "hi"}]) == {
        "model": "Qwen4-35B-A3B",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": 768,
        "temperature": 0.1,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    assert q4.build_low_reflect_payload([{"role": "user", "content": "r"}]) == {
        "model": "Qwen4-35B-A3B",
        "messages": [{"role": "user", "content": "r"}],
        "stream": False,
        "temperature": 0.2,
        "max_tokens": 6144,
        "response_format": {"type": "json_object"},
        "reasoning_effort": "low",
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
    }


def test_stream_fast_minimal_400_fallback_and_memoization_across_for_session():
    seen: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode())
        seen.append(body)
        if body.get("reasoning_effort") == "minimal":
            return httpx.Response(
                400,
                json={"error": {"message": "Thinking level MINIMAL is not supported for this model"}},
            )
        sse = 'data: {"choices":[{"delta":{"content":"click 10 20\\n"}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    async def run():
        cfg = LLMConfig(
            dialect="gemini_http",
            base_url=gemini_http.DEFAULT_HTTP_URL,
            model="gemini-3.5-flash",
            api_key_value="mock",
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
            parent = UnifiedDualModeLLM(cfg, http_client=hc)
            chunks = [c async for c in parent.stream_fast_action([{"role": "user", "content": "go"}])]
            assert "".join(chunks) == "click 10 20\n"
            # Sibling session inherits memoized disallowed-minimal set: goes straight to "low"
            child = parent.for_session("s_child")
            chunks2 = [c async for c in child.stream_fast_action([{"role": "user", "content": "go2"}])]
            assert "".join(chunks2) == "click 10 20\n"

    asyncio.run(run())
    assert [(b["reasoning_effort"], b["max_tokens"]) for b in seen] == [
        ("minimal", 2048),
        ("low", 4096),
        ("low", 4096),
    ]


def test_reflect_minimal_400_fallback_and_rescue_role_alternation():
    requests_log: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode())
        requests_log.append(body)
        if body.get("reasoning_effort") == "minimal":
            return httpx.Response(400, text='{"error":{"message":"Thinking level MINIMAL is not supported"}}')
        if len(requests_log) == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "", "reasoning_content": "thought"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50},
                },
            )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 20},
            },
        )

    async def run():
        cfg = LLMConfig(
            dialect="gemini_http",
            base_url=gemini_http.DEFAULT_HTTP_URL,
            model="gemini-flash-custom",
            reflect_reasoning_effort="disabled",
            api_key_value="mock",
        )
        orig_msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,abc"}}, {"type": "text", "text": "look"}]},
        ]
        snapshot = copy.deepcopy(orig_msgs)
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
            llm = UnifiedDualModeLLM(cfg, http_client=hc)
            res = await llm.reflect_low_thinking(orig_msgs)
            assert '"task_completed": true' in res.content
            assert res.usage == {"prompt_tokens": 120, "completion_tokens": 20}
            assert llm.last_usage == {"prompt_tokens": 120, "completion_tokens": 20}
        assert orig_msgs == snapshot

    asyncio.run(run())
    assert len(requests_log) == 3
    assert [(b["reasoning_effort"], b["max_tokens"]) for b in requests_log] == [
        ("minimal", 6144),
        ("low", 6144),
        ("low", 2048),
    ]
    rescue_msgs = requests_log[2]["messages"]
    assert [m["role"] for m in rescue_msgs] == ["system", "user"]
    assert isinstance(rescue_msgs[1]["content"], list)
    assert len(rescue_msgs[1]["content"]) == 3
    assert rescue_msgs[1]["content"][-1]["type"] == "text"
    assert "Output ONLY the final valid JSON" in rescue_msgs[1]["content"][-1]["text"]


def test_rescue_minimal_400_fallback_when_initial_reflect_used_high():
    requests_log: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode())
        requests_log.append(body)
        if body.get("reasoning_effort") == "high":
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "", "reasoning_content": "deep thought"}}]},
            )
        if body.get("reasoning_effort") == "minimal":
            return httpx.Response(400, text="Thinking level MINIMAL is not supported for this model")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'}}]},
        )

    async def run():
        cfg = LLMConfig(
            dialect="gemini_http",
            base_url=gemini_http.DEFAULT_HTTP_URL,
            model="gemini-3.5-flash",
            reflect_reasoning_effort="high",
            api_key_value="mock",
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
            llm = UnifiedDualModeLLM(cfg, http_client=hc)
            res = await llm.reflect_low_thinking([{"role": "user", "content": "check"}])
            assert '"task_completed": true' in res.content
            assert "gemini-3.5-flash" in llm._gemini_no_minimal_models

    asyncio.run(run())
    assert [(b["reasoning_effort"], b["max_tokens"]) for b in requests_log] == [
        ("high", 6144),
        ("minimal", 1024),
        ("low", 2048),
    ]
    assert [m["role"] for m in requests_log[2]["messages"]] == ["user"]
    assert "check\n\n[Completed reasoning excerpt]" in requests_log[2]["messages"][0]["content"]


def test_merge_rescue_instruction_immutability_and_roles():
    text_msgs = [{"role": "user", "content": "hello"}]
    merged_text = gemini_http.merge_rescue_instruction(text_msgs, "JSON only")
    assert text_msgs == [{"role": "user", "content": "hello"}]
    assert merged_text == [{"role": "user", "content": "hello\n\nJSON only"}]

    empty_text_msgs = [{"role": "user", "content": ""}]
    assert gemini_http.merge_rescue_instruction(empty_text_msgs, "JSON only") == [
        {"role": "user", "content": "JSON only"}
    ]

    non_user_msgs = [{"role": "assistant", "content": "done"}]
    assert gemini_http.merge_rescue_instruction(non_user_msgs, "JSON only") == [
        {"role": "assistant", "content": "done"},
        {"role": "user", "content": "JSON only"},
    ]
    assert non_user_msgs == [{"role": "assistant", "content": "done"}]


def test_gemini_http_skips_dedup_probe_model_len_and_prefill():
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(f"{req.method} {req.url}")
        return httpx.Response(500)

    async def run():
        cfg = LLMConfig(dialect="gemini_http", base_url=gemini_http.DEFAULT_HTTP_URL, model="gemini-helium")
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as hc:
            llm = UnifiedDualModeLLM(cfg, http_client=hc)
            assert await llm._ensure_dedup_probe() is False
            assert llm._dedup_checked is True
            assert await llm.detect_max_model_len() is None
            assert await llm.prefill_cache([{"role": "user", "content": "hi"}]) == 0.0

    asyncio.run(run())
    assert calls == []


def test_activate_fallback_preserves_gemini_openai_url():
    cfg = LLMConfig(
        dialect="deepseek",
        base_url="http://127.0.0.1:8000/v1",
        model="local",
        fallback_base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        fallback_model="gemini-helium",
    )
    llm = UnifiedDualModeLLM(cfg)
    assert llm._activate_fallback("ConnectError") is True
    assert llm.cfg.base_url == "https://generativelanguage.googleapis.com/v1beta/openai"

    cfg2 = LLMConfig(
        dialect="deepseek",
        base_url="http://127.0.0.1:8000/v1",
        model="local",
        fallback_base_url="https://fallback.example.com",
    )
    llm2 = UnifiedDualModeLLM(cfg2)
    assert llm2._activate_fallback("ConnectError") is True
    assert llm2.cfg.base_url == "https://fallback.example.com/v1"


def test_llm_config_api_key_and_env_override(monkeypatch):
    for env in ("SKYDIVE_LLM_API_KEY", "SKYDIVE_DS_LLM_API_KEY", "SKYDIVE_API_TOKEN"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-test")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test")

    for dialect in ("gemini", "GEMINI", "gemini_http", "gemini-http"):
        assert LLMConfig(dialect=dialect, base_url=gemini_http.DEFAULT_HTTP_URL).api_key() == "gemini-test"
        assert LLMConfig(dialect=dialect, base_url="https://proxy.example.com/v1").api_key() is None
        assert LLMConfig(dialect=dialect, base_url="http://generativelanguage.googleapis.com/v1beta/openai").api_key() is None

    monkeypatch.setenv("SKYDIVE_GEMINI_FAST_REASONING_EFFORT", " low ")
    loaded = load_config()
    assert loaded.llm.gemini_fast_reasoning_effort == "low"


def test_gemini_http_blank_base_url_defaults_endpoint_and_uses_gemini_env_key(monkeypatch):
    for env in ("SKYDIVE_LLM_API_KEY", "SKYDIVE_DS_LLM_API_KEY", "SKYDIVE_API_TOKEN"):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-env-key")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-env-key")

    llm = UnifiedDualModeLLM(LLMConfig(dialect="gemini", base_url="", model="gemini-helium"))
    assert llm._endpoint() == f"{gemini_http.DEFAULT_HTTP_URL}/chat/completions"
    assert llm._headers()["Authorization"] == "Bearer gemini-env-key"


def _img_part(tag: str) -> dict:
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{tag}"}}


def _image_urls(messages: list[dict]) -> list[str]:
    urls: list[str] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    urls.append(part["image_url"]["url"])
    return urls


def test_prune_wire_images_fast_path_and_non_positive():
    assert gemini_http.DEFAULT_HTTP_MAX_INLINE_IMAGES == 3
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [_img_part("a"), {"type": "text", "text": "t1"}]},
        {"role": "user", "content": [_img_part("b"), _img_part("c")]},
    ]
    assert gemini_http.prune_wire_images(msgs, 3) is msgs
    assert gemini_http.prune_wire_images(msgs, 5) is msgs
    assert gemini_http.prune_wire_images(msgs, 0) is msgs
    assert gemini_http.prune_wire_images(msgs, -2) is msgs


def test_prune_wire_images_multiturn_multi_image_preserves_text_and_immutability():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [_img_part("1")]},  # image-only turn
        {"role": "assistant", "content": "ok1"},
        {"role": "user", "content": [_img_part("2"), {"type": "text", "text": "mid"}, _img_part("3")]},
        {"role": "assistant", "content": "ok2"},
        {"role": "user", "content": [_img_part("4"), _img_part("5"), {"type": "text", "text": "now"}]},
    ]
    snapshot = copy.deepcopy(msgs)

    pruned = gemini_http.prune_wire_images(msgs, 3)
    assert msgs == snapshot
    assert pruned is not msgs
    assert _image_urls(pruned) == [
        "data:image/jpeg;base64,3",
        "data:image/jpeg;base64,4",
        "data:image/jpeg;base64,5",
    ]
    assert pruned[1]["content"] == [{"type": "text", "text": "[earlier screenshot omitted]"}]
    assert pruned[2] == {"role": "assistant", "content": "ok1"}
    assert pruned[3]["content"] == [
        {"type": "text", "text": "[earlier screenshot omitted]"},
        {"type": "text", "text": "mid"},
        _img_part("3"),
    ]
    assert pruned[5]["content"] == [_img_part("4"), _img_part("5"), {"type": "text", "text": "now"}]
    # Ensure caller message dict and content list objects were not reused when modified
    assert pruned[1] is not msgs[1]
    assert pruned[1]["content"] is not msgs[1]["content"]
    assert pruned[3] is not msgs[3]
    assert pruned[3]["content"] is not msgs[3]["content"]


def test_wire_image_pruning_gemini_fast_reflect_rescue_vs_deepseek():
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [_img_part("1"), {"type": "text", "text": "step1"}]},
        {"role": "user", "content": [_img_part("2"), {"type": "text", "text": "step2"}]},
        {"role": "user", "content": [_img_part("3"), {"type": "text", "text": "step3"}]},
        {"role": "user", "content": [_img_part("4"), {"type": "text", "text": "step4"}]},
    ]
    snapshot = copy.deepcopy(msgs)
    expected_kept = ["data:image/jpeg;base64,3", "data:image/jpeg;base64,4"]
    expected_all = [f"data:image/jpeg;base64,{i}" for i in range(1, 5)]

    gemini_requests: list[dict] = []

    def gemini_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode())
        gemini_requests.append(body)
        if body.get("stream"):
            sse = 'data: {"choices":[{"delta":{"content":"done\\n"}}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        if len(gemini_requests) == 2:
            # Trigger rescue on empty content
            return httpx.Response(200, json={"choices": [{"message": {"content": "", "reasoning_content": "r"}}]})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'}}]},
        )

    ds_requests: list[dict] = []

    def ds_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode())
        ds_requests.append(body)
        if body.get("stream"):
            sse = 'data: {"choices":[{"delta":{"content":"done\\n"}}]}\n\ndata: [DONE]\n\n'
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"task_completed": true, "should_continue": false, "next_action_plan": ""}'}}]},
        )

    async def run():
        gem_cfg = LLMConfig(
            dialect="gemini",
            base_url=gemini_http.DEFAULT_HTTP_URL,
            model="gemini-helium",
            api_key_value="mock",
            gemini_http_max_inline_images=2,
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(gemini_handler)) as hc:
            llm = UnifiedDualModeLLM(gem_cfg, http_client=hc)
            _ = [c async for c in llm.stream_fast_action(msgs)]
            res = await llm.reflect_low_thinking(msgs)
            assert '"task_completed": true' in res.content

        ds_cfg = LLMConfig(
            dialect="deepseek",
            base_url="http://127.0.0.1:8000/v1",
            model="deepseek-vl",
            api_key_value="mock",
            gemini_http_max_inline_images=2,
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(ds_handler)) as hc:
            llm = UnifiedDualModeLLM(ds_cfg, http_client=hc)
            llm._dedup_checked = True
            _ = [c async for c in llm.stream_fast_action(msgs)]
            res = await llm.reflect_low_thinking(msgs)
            assert '"task_completed": true' in res.content

    asyncio.run(run())
    assert msgs == snapshot
    # fast, reflect, and rescue all prune to the newest 2 images on Gemini
    assert len(gemini_requests) == 3
    for body in gemini_requests:
        assert _image_urls(body["messages"]) == expected_kept
    assert "Output ONLY the final valid JSON" in gemini_requests[2]["messages"][-1]["content"][-1]["text"]
    # deepseek sends all 4 images untouched on both fast and reflect
    assert len(ds_requests) == 2
    for body in ds_requests:
        assert _image_urls(body["messages"]) == expected_all


def test_gemini_http_max_inline_images_env_override(monkeypatch):
    monkeypatch.delenv("SKYDIVE_GEMINI_HTTP_MAX_INLINE_IMAGES", raising=False)
    assert load_config().llm.gemini_http_max_inline_images == 3

    monkeypatch.setenv("SKYDIVE_GEMINI_HTTP_MAX_INLINE_IMAGES", " 5 ")
    assert load_config().llm.gemini_http_max_inline_images == 5

    monkeypatch.setenv("SKYDIVE_GEMINI_HTTP_MAX_INLINE_IMAGES", "0")
    assert load_config().llm.gemini_http_max_inline_images == 0

    monkeypatch.setenv("SKYDIVE_GEMINI_HTTP_MAX_INLINE_IMAGES", "-4")
    assert load_config().llm.gemini_http_max_inline_images == 0

    monkeypatch.setenv("SKYDIVE_GEMINI_HTTP_MAX_INLINE_IMAGES", "not-an-int")
    assert load_config().llm.gemini_http_max_inline_images == 3
