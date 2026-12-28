"""Dual-mode vision client for OpenAI-compatible and native Gemini HTTP APIs."""
from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import os
import time
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, AsyncIterator, Protocol
from urllib.parse import urlparse

import httpx

from . import gemini_http
from ..config import LLMConfig, sanitize_api_token, sanitize_ascii_field


def _is_temperature_rejection(status_code: int, body: str) -> bool:
    if status_code != 400 or "temperature" not in body.lower():
        return False
    low = body.lower()
    return any(k in low for k in ("invalid temperature", "only 1 is allowed", "unsupported", "not supported", "does not support"))


def _valid_temperature(value: float | None) -> bool:
    return value is not None and value >= 0


def _ensure_loopback_no_proxy() -> None:
    """Prevent macOS system proxies (e.g. ClashX/Surge) from intercepting local 127.0.0.1/localhost LLM tunnels."""
    for key in ("NO_PROXY", "no_proxy"):
        cur = os.environ.get(key, "")
        items = [x.strip() for x in cur.split(",") if x.strip()]
        changed = False
        for host in ("127.0.0.1", "localhost", "::1"):
            if host not in items:
                items.append(host)
                changed = True
        if changed:
            os.environ[key] = ",".join(items)


def _with_rescue_instruction(messages: list[dict[str, Any]], instruction: str) -> list[dict[str, Any]]:
    """Append a rescue instruction without creating two consecutive `user` messages.

    Strict chat templates (e.g. Qwen) reject user/user alternation violations with HTTP 400.
    Reflection prompts always end with a user turn, so the rescue text is merged into it instead.
    """
    msgs = list(messages)
    if msgs and msgs[-1].get("role") == "user":
        last = dict(msgs[-1])
        content = last.get("content")
        if isinstance(content, list):
            last["content"] = [*content, {"type": "text", "text": instruction}]
        elif isinstance(content, str) and content:
            last["content"] = f"{content}\n\n{instruction}"
        else:
            last["content"] = instruction
        msgs[-1] = last
        return msgs
    msgs.append({"role": "user", "content": instruction})
    return msgs


@dataclass
class LLMCallResult:
    content: str
    reasoning_content: str = ""
    elapsed_ms: float = 0.0
    ttft_ms: float | None = None
    usage: dict[str, Any] = field(default_factory=dict)


class DualModeLLM(Protocol):
    last_usage: dict[str, Any]
    last_ttft_ms: float | None

    def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]: ...
    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult: ...
    async def aclose(self) -> None: ...


class UnifiedDualModeLLM:
    def __init__(
        self,
        cfg: LLMConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
        session_id: str | None = None,
        coord_space: str = "pixel",
    ):
        # gemini_native imports LLMCallResult from this module.
        from . import gemini_native

        self.cfg = cfg
        self.coord_space = coord_space
        self.session_id: str = session_id or f"s_{uuid.uuid4().hex[:16]}"
        _ensure_loopback_no_proxy()
        self._owns_client = http_client is None
        self._client = http_client or self._new_http_client()
        self._hedge_client: httpx.AsyncClient | None = None
        self._pool_owner = self
        self._native_state: dict[str, Any] = {}
        self._native_transport = gemini_native.GeminiNativeTransport(shared_state=self._native_state)
        self.last_hedged = False
        self.last_hedge_won = False
        self.last_finish_reason: str | None = None
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms: float | None = None
        self._dedup_checked: bool = False
        self._dedup_enabled: bool = False
        self._uploaded_img_keys: set[str] = set()
        self._fallback_active: bool = False
        self._omit_temperature: bool = False
        self._gemini_no_minimal_models: set[str] = set()

    def _new_http_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=httpx.Timeout(self.cfg.timeout_s, connect=10.0),
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8, keepalive_expiry=60.0),
            http2=importlib.util.find_spec("h2") is not None,
        )

    def _ensure_hedge_client(self) -> httpx.AsyncClient | None:
        if not self.cfg.gemini_hedge_enabled:
            return None
        if self._pool_owner is not self:
            return self._pool_owner._ensure_hedge_client()
        if not self._owns_client:
            return self._client
        if self._hedge_client is None:
            self._hedge_client = self._new_http_client()
        return self._hedge_client

    def for_session(self, session_id: str) -> "UnifiedDualModeLLM":
        """Create a lightweight session-isolated client sharing the underlying HTTP pool."""
        from . import gemini_native

        child = UnifiedDualModeLLM(
            self.cfg, http_client=self._client, session_id=session_id, coord_space=self.coord_space
        )
        child._pool_owner = self._pool_owner
        for name in ("disallowed_minimal", "disallowed_budget", "disallowed_media_res"):
            child._native_state[name] = self._native_state[name]
        child._native_transport = gemini_native.GeminiNativeTransport(
            latency_window=self._native_transport.latency_window, shared_state=child._native_state
        )
        child._dedup_checked = self._dedup_checked
        child._dedup_enabled = self._dedup_enabled
        child._fallback_active = self._fallback_active
        child._omit_temperature = self._omit_temperature
        child._gemini_no_minimal_models = self._gemini_no_minimal_models
        return child

    def _can_fallback(self) -> bool:
        fb_url = (self.cfg.fallback_base_url or "").strip().rstrip("/")
        return bool(fb_url) and not self._fallback_active and fb_url != self.cfg.base_url.rstrip("/")

    def _activate_fallback(self, reason: str) -> bool:
        if not self._can_fallback():
            return False
        fb_url = self.cfg.fallback_base_url.strip().rstrip("/")
        if not fb_url.endswith(("/v1", "/openai")) and "/v1beta/" not in fb_url.lower():
            fb_url = f"{fb_url}/v1"
        self.cfg.base_url = fb_url
        if self.cfg.fallback_model:
            self.cfg.model = self.cfg.fallback_model.strip()
        if self.cfg.fallback_api_key_value:
            self.cfg.api_key_value = self.cfg.fallback_api_key_value.strip()
            self.cfg.api_key_cleared = False
        self._fallback_active = True
        self._dedup_checked = True
        self._dedup_enabled = False
        self._uploaded_img_keys.clear()
        print(
            f"[LLM FALLBACK] Primary unreachable ({reason}) -> switched to {self.cfg.base_url} ({self.cfg.model})",
            flush=True,
        )
        return True

    def _base_root(self) -> str:
        b = self.cfg.base_url.rstrip("/")
        return b[:-3] if b.endswith("/v1") else b

    async def _ensure_dedup_probe(self) -> bool:
        if self._dedup_checked:
            return self._dedup_enabled
        self._dedup_checked = True
        if self._is_gemini_http():
            self._dedup_enabled = False
            return False
        try:
            resp = await self._client.get(f"{self._base_root()}/_dedup_health", timeout=1.5)
            if resp.status_code == 200 and resp.json().get("image_dedup") is True:
                self._dedup_enabled = True
                print(f"[LLM] Image-dedup proxy detected at {self._base_root()} (1x upload per frame)", flush=True)
        except Exception:
            self._dedup_enabled = False
        return self._dedup_enabled

    def _compress_images(self, messages: list[dict[str, Any]], *, force_upload_keys: set[str] | None = None) -> tuple[list[dict[str, Any]], list[str]]:
        """Replace previously uploaded base64 screenshots with `cache://<sha256>` references."""
        if not self._dedup_enabled:
            return messages, []
        force = force_upload_keys or set()
        newly_sent: list[str] = []
        out_msgs: list[dict[str, Any]] = []
        for msg in messages:
            content = msg.get("content")
            if not isinstance(content, list):
                out_msgs.append(msg)
                continue
            new_parts: list[Any] = []
            changed = False
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    iu = part.get("image_url")
                    url = iu.get("url") if isinstance(iu, dict) else None
                    if isinstance(url, str) and url.startswith("data:image/"):
                        key = hashlib.sha256(url.encode("ascii")).hexdigest()[:24]
                        changed = True
                        if key in self._uploaded_img_keys and key not in force:
                            new_parts.append({"type": "image_url", "image_url": {"url": f"cache://{key}"}})
                        else:
                            new_parts.append({"type": "image_url", "image_url": {"url": url, "cache_key": key}})
                            newly_sent.append(key)
                        continue
                new_parts.append(part)
            out_msgs.append({**msg, "content": new_parts} if changed else msg)
        return out_msgs, newly_sent

    def _is_opencode_endpoint(self) -> bool:
        u = (self.cfg.base_url or "").strip().lower()
        key = sanitize_api_token(self.cfg.api_key(endpoint=self._endpoint()))
        return ("opencode.ai" in u) or key.startswith("oc_sk_")

    def _is_kimi_endpoint(self) -> bool:
        if (self.cfg.dialect or "").strip().lower() == "kimi":
            return True
        u = (self.cfg.base_url or "").strip().lower()
        return any(h in u for h in ("api.kimi.com", "api.kimi.ai", "api.moonshot.cn", "api.moonshot.ai"))

    def _headers(self) -> dict[str, str]:
        safe_sid = sanitize_ascii_field(self.session_id) or "default"
        headers = {
            "Content-Type": "application/json",
            "X-SkyDive-Session-Id": safe_sid,
        }
        if key := sanitize_api_token(self.cfg.api_key(endpoint=self._endpoint())):
            headers["Authorization"] = f"Bearer {key}"
        if self._is_opencode_endpoint():
            headers["x-opencode-session"] = safe_sid if safe_sid.startswith("ses_") else f"ses_{safe_sid}"
        return headers

    def _endpoint(self) -> str:
        raw_base = sanitize_ascii_field(self.cfg.base_url)
        if self._is_gemini_http():
            raw_base, _ = gemini_http.strip_url_query_key(raw_base)
        base = raw_base.rstrip("/")
        if not base and self._is_gemini_http():
            base = gemini_http.DEFAULT_HTTP_URL
        head, sep, query = base.partition("?")
        endpoint = f"{head.rstrip('/')}/chat/completions"
        return f"{endpoint}?{query}" if sep and query else endpoint

    def _is_gemini_http(self) -> bool:
        return gemini_http.is_gemini_http(self.cfg)

    def _is_gemini_native(self) -> bool:
        if not self._is_gemini_http():
            return False
        if gemini_http.is_gemini_native_dialect(self.cfg.dialect):
            return True
        mode = (getattr(self.cfg, "gemini_http_transport", "openai_compat") or "openai_compat").strip().lower()
        return mode == "native" or (mode == "auto" and (
            gemini_http.is_official_gemini_http_url(self.cfg.base_url) or not sanitize_ascii_field(self.cfg.base_url)
        ))

    @property
    def manages_wire_images(self) -> bool:
        strategy = (getattr(self.cfg, "gemini_wire_cache_strategy", "") or "").strip().lower()
        return self._is_gemini_native() and strategy in ("stateless_compact", "block_evict")

    def _native_options(self) -> dict[str, Any]:
        from . import gemini_native

        base = gemini_native.resolve_native_base_url(self.cfg.base_url)
        return {
            "client": self._client,
            "hedge_client": self._ensure_hedge_client(),
            "endpoint_base": base,
            "api_key": self.cfg.api_key(endpoint=base),
            "coord_space": self.coord_space,
            "session_id": self.session_id,
        }

    def _sync_native_stats(self) -> None:
        transport = self._native_transport
        self.last_ttft_ms = transport.last_ttft_ms
        self.last_usage = transport.last_usage
        self.last_hedged = transport.last_hedged
        self.last_hedge_won = transport.last_hedge_won
        self.last_finish_reason = transport.last_finish_reason

    async def prewarm(self) -> float:
        if not self._is_gemini_http():
            return 0.0
        from . import gemini_native

        base = gemini_native.resolve_native_base_url(self.cfg.base_url)
        hedge = self._ensure_hedge_client()
        if hedge is None or hedge is self._client:
            return await self._native_transport.prewarm(self._client, base)
        results = await asyncio.gather(
            self._native_transport.prewarm(self._client, base),
            self._native_transport.prewarm(hedge, base),
            return_exceptions=True,
        )
        return max((ms for ms in results if isinstance(ms, (int, float))), default=0.0)

    def _supports_template_kwargs(self) -> bool:
        d = (self.cfg.dialect or "").strip().lower()
        u = (self.cfg.base_url or "").strip().lower()
        if d in (
            "openai",
            "gemini",
            "gemini_http",
            "gemini-http",
            "gemini_native",
            "gemini-native",
            "openai_realtime",
            "gemini_live",
        ):
            return False
        if self._is_deepseek_official():
            return False
        if "api.openai.com" in u or "generativelanguage.googleapis.com" in u or self._is_opencode_endpoint():
            return False
        return True

    def _is_deepseek_official(self) -> bool:
        """api.deepseek.com ignores `chat_template_kwargs`; it needs top-level `thinking` / `reasoning_effort`."""
        try:
            return urlparse((self.cfg.base_url or "").strip()).hostname == "api.deepseek.com"
        except ValueError:
            return False

    def build_fast_action_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "max_tokens": self.cfg.action_max_tokens,
        }
        if self._is_kimi_endpoint():
            payload["reasoning_effort"] = self.cfg.fast_reasoning_effort
            return payload
        if self._is_gemini_http():
            effort = gemini_http.resolve_fast_effort(self.cfg, disallowed_minimal=self._gemini_no_minimal_models)
            payload["model"] = gemini_http.resolve_fast_model(self.cfg)
            payload["max_tokens"] = gemini_http.fast_max_tokens(self.cfg.action_max_tokens, effort)
            payload["reasoning_effort"] = effort
            # Gemini thinking models warn against low temperatures (e.g. 0.1), which can trigger repetition loops.
            payload.pop("temperature", None)
            return payload
        if _valid_temperature(self.cfg.action_temperature) and not self._omit_temperature:
            payload["temperature"] = self.cfg.action_temperature
        if self._is_deepseek_official():
            payload["thinking"] = {"type": "disabled"}
        elif self._supports_template_kwargs():
            template_kwargs: dict[str, Any] = {"enable_thinking": False}
            if self.cfg.dialect.lower() == "deepseek":
                template_kwargs["thinking_mode"] = "chat"
            payload["chat_template_kwargs"] = template_kwargs
        return payload

    def build_low_reflect_payload(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": False,
            "max_tokens": self.cfg.reflect_max_tokens,
            "response_format": {"type": "json_object"},
        }
        if self._is_kimi_endpoint():
            payload["reasoning_effort"] = self.cfg.reflect_reasoning_effort
            return payload
        if self._is_gemini_http():
            effort = gemini_http.resolve_reflect_effort(self.cfg, disallowed_minimal=self._gemini_no_minimal_models)
            payload["model"] = gemini_http.resolve_model(self.cfg.model)
            payload["max_tokens"] = gemini_http.reflect_max_tokens(self.cfg.reflect_max_tokens)
            payload["reasoning_effort"] = effort
            payload.pop("temperature", None)
            return payload
        if _valid_temperature(self.cfg.reflect_temperature) and not self._omit_temperature:
            payload["temperature"] = self.cfg.reflect_temperature
        if self._is_deepseek_official():
            # `thinking.type` wins over `reasoning_effort`, and an empty effort is rejected with HTTP 422.
            effort = (self.cfg.reflect_reasoning_effort or "").strip().lower()
            if effort in ("none", "disabled"):
                payload["thinking"] = {"type": "disabled"}
            else:
                payload["thinking"] = {"type": "enabled"}
                if effort:
                    payload["reasoning_effort"] = effort
        elif self._supports_template_kwargs():
            template_kwargs: dict[str, Any] = {
                "enable_thinking": True,
                "reasoning_effort": self.cfg.reflect_reasoning_effort,
            }
            if self.cfg.dialect.lower() == "deepseek":
                template_kwargs["thinking_mode"] = "thinking"
            else:
                payload["reasoning_effort"] = self.cfg.reflect_reasoning_effort
            payload["chat_template_kwargs"] = template_kwargs
        return payload

    async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        await self._ensure_dedup_probe()
        self.last_usage = {}
        self.last_ttft_ms = None
        if self._is_gemini_http():
            messages = gemini_http.strip_reflect_json_for_fast(messages)
        if self._is_gemini_native():
            gen = self._native_transport.stream_fast_action(
                messages, cfg=self.cfg, model=gemini_http.resolve_fast_model(self.cfg), **self._native_options()
            )
            try:
                async for chunk in gen:
                    self._sync_native_stats()
                    yield chunk
            finally:
                await gen.aclose()
                self._sync_native_stats()
            return
        t0 = time.perf_counter()

        force_keys: set[str] | None = None
        dedup_retried = False
        for attempt in range(3):
            src_msgs = (
                gemini_http.prune_wire_images(messages, self.cfg.gemini_http_max_inline_images)
                if self._is_gemini_http()
                else messages
            )
            wire_msgs, newly_sent = self._compress_images(src_msgs, force_upload_keys=force_keys)
            payload = self.build_fast_action_payload(wire_msgs)
            yielded_any = False
            try:
                async with self._client.stream("POST", self._endpoint(), headers=self._headers(), json=payload) as resp:
                    if resp.status_code == 409 and not dedup_retried:
                        dedup_retried = True
                        raw_err = await resp.aread()
                        try:
                            missing = set(json.loads(raw_err).get("missing_keys") or [])
                        except Exception:
                            missing = set(self._uploaded_img_keys)
                        self._uploaded_img_keys.difference_update(missing)
                        force_keys = missing or set(self._uploaded_img_keys)
                        continue
                    if resp.status_code in (502, 503, 504) and self._activate_fallback(f"HTTP {resp.status_code}"):
                        force_keys = None
                        continue
                    if resp.status_code >= 400:
                        raw_err_text = (await resp.aread()).decode("utf-8", errors="replace")
                        if "temperature" in payload and _is_temperature_rejection(resp.status_code, raw_err_text[:300]):
                            self._omit_temperature = True
                            continue
                        if (
                            attempt < 2
                            and self._is_gemini_http()
                            and payload.get("reasoning_effort") == "minimal"
                            and gemini_http.is_minimal_unsupported_error(resp.status_code, raw_err_text[:1000])
                        ):
                            self._gemini_no_minimal_models.add(payload["model"].lower())
                            continue
                        raise RuntimeError(f"Fast action LLM HTTP {resp.status_code}: {raw_err_text[:300]}")
                    self._uploaded_img_keys.update(newly_sent)
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            ev = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue
                        if ev.get("error") is not None:
                            # Normal stream completion would flush a potentially truncated action.
                            raise RuntimeError("Fast action LLM stream error")
                        if isinstance(ev.get("usage"), dict):
                            self.last_usage = ev["usage"]
                        choices = ev.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        content = delta.get("content")
                        if content:
                            if self.last_ttft_ms is None:
                                self.last_ttft_ms = (time.perf_counter() - t0) * 1000.0
                            yielded_any = True
                            yield content
                    break
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.ReadTimeout) as exc:
                if not yielded_any and self._activate_fallback(type(exc).__name__):
                    force_keys = None
                    continue
                raise

    @staticmethod
    def _rescue_messages(messages: list[dict[str, Any]], reasoning: str) -> list[dict[str, Any]]:
        rescue_instruction = (
            f"[Completed reasoning excerpt]\n{reasoning[-2000:]}\n\n"
            "Output ONLY the final valid JSON object with exact keys: "
            "task_completed, should_continue, next_action_plan."
        )
        return _with_rescue_instruction(messages, rescue_instruction)

    async def reflect_low_thinking(
        self, messages: list[dict[str, Any]], *, response_schema: Any = None
    ) -> LLMCallResult:
        if self._is_gemini_native():
            options = self._native_options()
            options.update(model=gemini_http.resolve_model(self.cfg.model), response_schema=response_schema)
            try:
                result = await self._native_transport.reflect_low_thinking(messages, cfg=self.cfg, **options)
                if result.content.strip():
                    return result
                rescue = await self._native_transport.reflect_low_thinking(
                    self._rescue_messages(messages, result.reasoning_content),
                    cfg=replace(self.cfg, reflect_reasoning_effort="minimal"),
                    **options,
                )
                rescue.elapsed_ms += result.elapsed_ms
                rescue.reasoning_content = result.reasoning_content or rescue.reasoning_content
                return rescue
            finally:
                self._sync_native_stats()
        await self._ensure_dedup_probe()
        t0 = time.perf_counter()
        force_keys: set[str] | None = None
        resp: httpx.Response | None = None
        dedup_retried = False
        for attempt in range(3):
            src_msgs = (
                gemini_http.prune_wire_images(messages, self.cfg.gemini_http_max_inline_images)
                if self._is_gemini_http()
                else messages
            )
            wire_msgs, newly_sent = self._compress_images(src_msgs, force_upload_keys=force_keys)
            payload = self.build_low_reflect_payload(wire_msgs)
            try:
                resp = await self._client.post(self._endpoint(), headers=self._headers(), json=payload)
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.ReadTimeout) as exc:
                if self._activate_fallback(type(exc).__name__):
                    force_keys = None
                    continue
                raise
            if resp.status_code == 409 and not dedup_retried:
                dedup_retried = True
                try:
                    missing = set(resp.json().get("missing_keys") or [])
                except Exception:
                    missing = set(self._uploaded_img_keys)
                self._uploaded_img_keys.difference_update(missing)
                force_keys = missing or set(self._uploaded_img_keys)
                continue
            if resp.status_code in (502, 503, 504) and self._activate_fallback(f"HTTP {resp.status_code}"):
                force_keys = None
                continue
            if "temperature" in payload and _is_temperature_rejection(resp.status_code, resp.text[:300]):
                self._omit_temperature = True
                continue
            if (
                attempt < 2
                and self._is_gemini_http()
                and payload.get("reasoning_effort") == "minimal"
                and gemini_http.is_minimal_unsupported_error(resp.status_code, resp.text[:1000])
            ):
                self._gemini_no_minimal_models.add(gemini_http.resolve_model(self.cfg.model).lower())
                continue
            if resp.status_code < 400:
                self._uploaded_img_keys.update(newly_sent)
            break
        assert resp is not None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            raise RuntimeError(f"Reflection LLM HTTP {resp.status_code}: {resp.text[:300]}")
        data = resp.json()
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        self.last_usage = usage
        choices = data.get("choices") or []
        msg = choices[0].get("message") if choices else {}
        content = (msg.get("content") or "").strip() if isinstance(msg, dict) else ""
        reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip() if isinstance(msg, dict) else ""
        if not content:
            # Reasoning hit reflect_max_tokens inside <think>; rescue strict JSON immediately with thinking disabled.
            rescue_msgs = self._rescue_messages(wire_msgs, reasoning)
            rescue_payload = self.build_fast_action_payload(rescue_msgs)
            rescue_payload["stream"] = False
            rescue_payload.pop("stream_options", None)
            rescue_payload["max_tokens"] = (
                gemini_http.rescue_max_tokens(str(rescue_payload.get("reasoning_effort") or ""))
                if self._is_gemini_http()
                else 512
            )
            rescue_payload["response_format"] = {"type": "json_object"}
            r2 = await self._client.post(self._endpoint(), headers=self._headers(), json=rescue_payload)
            if (
                self._is_gemini_http()
                and r2.status_code == 400
                and rescue_payload.get("reasoning_effort") == "minimal"
                and gemini_http.is_minimal_unsupported_error(r2.status_code, r2.text[:1000])
            ):
                self._gemini_no_minimal_models.add(rescue_payload["model"].lower())
                rescue_payload["reasoning_effort"] = "low"
                rescue_payload["max_tokens"] = gemini_http.rescue_max_tokens("low")
                r2 = await self._client.post(self._endpoint(), headers=self._headers(), json=rescue_payload)
            if r2.status_code < 400:
                d2 = r2.json()
                r2_usage = d2.get("usage") if isinstance(d2.get("usage"), dict) else {}
                if r2_usage:
                    usage = r2_usage
                    self.last_usage = r2_usage
                c2 = d2.get("choices") or []
                m2 = c2[0].get("message") if c2 else {}
                content = (m2.get("content") or "").strip() if isinstance(m2, dict) else ""
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return LLMCallResult(
            content=content,
            reasoning_content=reasoning,
            elapsed_ms=elapsed_ms,
            usage=usage,
        )

    async def prefill_cache(self, messages: list[dict[str, Any]]) -> float:
        """Warm-up prefill request (max_tokens=1) to populate GPU KV cache after a window rollover.

        For dual-template endpoints where `chat` and `thinking` templates use distinct prefix headers,
        warms BOTH the fast (`chat`) and slow (`thinking/low`) prefix trees so the next fast AND
        slow calls both hit 100% of the rolled-over KV cache immediately.
        """
        if self._is_gemini_http():
            return 0.0

        if self._is_deepseek_official():
            return 0.0  # long uncached prompts are already fast there; two extra full-context requests only add cost
        await self._ensure_dedup_probe()
        req_msgs = list(messages)
        if not req_msgs or req_msgs[-1].get("role") != "user":
            req_msgs.append({"role": "user", "content": "[PREFILL]"})
        req_msgs, newly_sent = self._compress_images(req_msgs)

        async def _send(payload: dict[str, Any]) -> None:
            resp = await self._client.post(self._endpoint(), headers=self._headers(), json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"Prefill HTTP {resp.status_code}: {resp.text[:200]}")

        fast_payload = self.build_fast_action_payload(req_msgs)
        fast_payload["stream"] = False
        fast_payload.pop("stream_options", None)
        fast_payload["max_tokens"] = 1

        t0 = time.perf_counter()
        if self.cfg.dialect.lower() == "deepseek":
            slow_payload = self.build_low_reflect_payload(req_msgs)
            slow_payload.pop("response_format", None)
            slow_payload["max_tokens"] = 1
            await asyncio.gather(_send(fast_payload), _send(slow_payload))
        else:
            await _send(fast_payload)
        self._uploaded_img_keys.update(newly_sent)
        return (time.perf_counter() - t0) * 1000.0

    async def detect_max_model_len(self) -> int | None:
        """Query OpenAI-compatible `/v1/models` to read deployed server `max_model_len` (best-effort)."""
        if self._is_gemini_http():
            return None
        try:
            url = f"{self.cfg.base_url.rstrip('/')}/models"
            resp = await self._client.get(url, headers=self._headers(), timeout=3.0)
            if resp.status_code >= 400:
                return None
            items = resp.json().get("data") or []
            for item in items:
                if isinstance(item, dict) and item.get("id") == self.cfg.model:
                    val = item.get("max_model_len")
                    if isinstance(val, int) and val > 0:
                        return val
            for item in items:
                if isinstance(item, dict) and isinstance(item.get("max_model_len"), int):
                    return int(item["max_model_len"])
        except Exception:
            return None
        return None

    async def release_remote_session(self) -> None:
        """Best-effort cleanup of this session's image-dedup bucket on the remote proxy."""
        if not self._dedup_enabled or not self._uploaded_img_keys:
            return
        try:
            await self._client.delete(
                f"{self._base_root()}/_dedup_session/{self.session_id}",
                headers=self._headers(),
                timeout=2.0,
            )
        except Exception:
            pass
        finally:
            self._uploaded_img_keys.clear()

    async def aclose(self) -> None:
        await self.release_remote_session()
        if self._owns_client:
            try:
                await self._client.aclose()
            finally:
                if self._hedge_client is not None:
                    await self._hedge_client.aclose()
