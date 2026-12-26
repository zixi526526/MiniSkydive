"""Gemini OpenAI-compatible HTTP VLM helpers (`gemini-helium`, `gemini-4-helium`, Flash/Pro/Neon).

Live Google endpoint notes (`https://generativelanguage.googleapis.com/v1beta/openai`):
- `chat_template_kwargs` is rejected with HTTP 400; use top-level `reasoning_effort` instead.
- Hidden thought tokens count against `max_tokens`, so enforce safe floors to avoid empty `length` replies.
- Models containing `helium`/`flash`/`lite` generally accept `reasoning_effort="minimal"`; others fall back to `"low"`.
"""
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlparse

from ..config import sanitize_api_token, sanitize_ascii_field

if TYPE_CHECKING:
    from ..config import LLMConfig

DEFAULT_HTTP_MODEL = "gemini-helium"
DEFAULT_HTTP_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_HTTP_MAX_INLINE_IMAGES = 3
VALID_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh"})

_NATIVE_DIALECTS = frozenset({"gemini_native", "gemini-native"})
_GEMINI_HTTP_DIALECTS = _NATIVE_DIALECTS | frozenset({"gemini", "gemini_http", "gemini-http"})
_REALTIME_DIALECTS = frozenset({"gemini_live", "gemini-live", "openai_realtime", "openai-realtime", "realtime"})


def is_gemini_native_dialect(dialect: str | None) -> bool:
    return (dialect or "").strip().lower() in _NATIVE_DIALECTS


def is_gemini_http_dialect(dialect: str | None) -> bool:
    """Return True for Gemini HTTP dialect aliases."""
    return (dialect or "").strip().lower() in _GEMINI_HTTP_DIALECTS


def uses_native_transport(cfg: LLMConfig) -> bool:
    if not is_gemini_http(cfg):
        return False
    if is_gemini_native_dialect(cfg.dialect):
        return True
    mode = (cfg.gemini_http_transport or "openai_compat").strip().lower()
    return mode == "native" or (mode == "auto" and (
        is_official_gemini_http_url(cfg.base_url) or not sanitize_ascii_field(cfg.base_url)
    ))


def is_official_gemini_http_url(url: str | None) -> bool:
    """Return True strictly for official HTTPS `generativelanguage.googleapis.com` endpoints."""
    parsed = urlparse(sanitize_ascii_field(url))
    return (
        parsed.scheme.lower() == "https"
        and parsed.netloc.lower().removesuffix(":443") == "generativelanguage.googleapis.com"
    )


def strip_url_query_key(url: str) -> tuple[str, str]:
    """Strip any `?key=` query parameter while preserving other gateway query parameters."""
    head, fragment, anchor = url.partition("#")
    base, sep, query = head.partition("?")
    if not sep:
        return url, ""
    kept: list[str] = []
    token = ""
    for part in query.split("&"):
        if not part:
            continue
        name, _, value = part.partition("=")
        if unquote(name).lower() == "key":
            token = sanitize_api_token(unquote(value))
        else:
            kept.append(part)
    return base + ("?" + "&".join(kept) if kept else "") + fragment + anchor, token


def normalize_http_dialect(dialect: str | None) -> str:
    """Normalize Gemini HTTP dialect aliases while keeping other dialects intact."""
    d = (dialect or "").strip().lower()
    if d in _NATIVE_DIALECTS:
        return "gemini_native"
    if d in _GEMINI_HTTP_DIALECTS:
        return "gemini"
    return (dialect or "").strip()


def gemini_http_origin(cfg: LLMConfig) -> tuple[str, str] | None:
    """Return credential origin tuple for Gemini HTTP / official Google hosts, or None for non-Gemini."""
    dialect = (cfg.dialect or "").strip().lower()
    if dialect in ("openai_realtime", "openai-realtime", "realtime"):
        return None
    if dialect and dialect not in ("gemini_live", "gemini-live") and not is_gemini_http_dialect(dialect):
        return None
    url = sanitize_ascii_field(cfg.base_url)
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    default_port = ":443" if scheme in ("https", "wss") else (":80" if scheme in ("http", "ws") else "")
    netloc = parsed.netloc.lower().removesuffix(default_port) if default_port else parsed.netloc.lower()
    if host == "generativelanguage.googleapis.com" and scheme in ("https", "wss"):
        if netloc == "generativelanguage.googleapis.com":
            return ("google", "generativelanguage.googleapis.com")
        return ("custom_gemini", f"{scheme}://{netloc}")
    if is_gemini_http_dialect(dialect):
        if not url:
            return ("google", "generativelanguage.googleapis.com")
        if scheme and netloc:
            return ("custom_gemini", f"{scheme}://{netloc}")
        return ("custom_gemini", url.lower())
    return None


def is_gemini_http(cfg: LLMConfig) -> bool:
    """Return True when `cfg` targets Gemini HTTP (excluding realtime WS/Live)."""
    dialect = (cfg.dialect or "").strip().lower()
    if dialect in _REALTIME_DIALECTS:
        return False
    base_lower = sanitize_ascii_field(cfg.base_url).lower()
    if base_lower.startswith(("ws://", "wss://")) or "bidigeneratecontent" in base_lower:
        return False
    model_lower = sanitize_ascii_field(cfg.model).lower()
    if "gemini" in model_lower and ("-live" in model_lower or "_live" in model_lower or model_lower.endswith("live")):
        return False
    return is_gemini_http_dialect(cfg.dialect) or is_official_gemini_http_url(cfg.base_url)


def resolve_model(model: str | None) -> str:
    """Normalize a Gemini model ID for OpenAI-compatible HTTP calls."""
    value = sanitize_ascii_field(model).removeprefix("models/")
    return DEFAULT_HTTP_MODEL if value in ("", "your-vision-model") else value


def resolve_fast_model(cfg: LLMConfig) -> str:
    return resolve_model(sanitize_ascii_field(getattr(cfg, "fast_model", "")) or cfg.model)


def _json_object(raw: str) -> dict[str, Any] | None:
    try:
        obj = json.loads(raw.strip())
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def is_leaked_reflection_json(raw: str) -> bool:
    markers = {"task_completed", "should_continue", "next_action_plan"}
    text = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.I | re.S)
    if fence:
        text = fence.group(1)
    decoder = json.JSONDecoder()
    start = text.find("{")
    while start >= 0:
        try:
            obj, end = decoder.raw_decode(text, start)
        except ValueError:
            end = start + 1
        else:
            required = 1 if start == 0 and end == len(text) else 2
            if "verb" not in obj and len(markers & obj.keys()) >= required:
                return True
        start = text.find("{", end)
    return False


def strip_reflect_json_for_fast(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace completed planner exchanges in a copy of the fast request history."""
    result = messages.copy()
    markers = ("[MODE: LOW_THINK_REFLECT]", "[MODE: LOW_THINK_STATE_CLEANUP]")
    for i, user in enumerate(messages[:-1]):
        reply = messages[i + 1]
        if user.get("role") != "user" or reply.get("role") != "assistant":
            continue
        content = user.get("content")
        parts = content if isinstance(content, list) else []
        texts = [p.get("text", "") for p in parts if isinstance(p, dict) and p.get("type") == "text"]
        if isinstance(content, str):
            texts = [content]
        if not any(marker in text for text in texts if isinstance(text, str) for marker in markers):
            continue
        raw = reply.get("content")
        obj = _json_object(raw) if isinstance(raw, str) else None
        if obj is None or "verb" in obj:
            continue
        summary = obj.get("next_action_plan") or obj.get("remaining_active_watches")
        if isinstance(summary, list):
            summary = ", ".join(item for item in summary if isinstance(item, str))
        if not isinstance(summary, str) or not summary.strip():
            summary = "task completed" if obj.get("task_completed") else "planner check complete"
        summary = " ".join(summary.replace("{", "").replace("}", "").split())
        images = [p for p in parts if isinstance(p, dict) and p.get("type") == "image_url"]
        check = "[PLANNER_CHECK]"
        result[i] = {**user, "content": [{"type": "text", "text": check}, *images] if parts else check}
        result[i + 1] = {**reply, "content": f"# plan: {summary}"}
    return result


def supports_minimal_effort(model: str | None) -> bool:
    """Return True for Gemini families that support `reasoning_effort='minimal'`."""
    name = resolve_model(model).lower()
    return any(tok in name for tok in ("helium", "flash", "lite"))


def resolve_fast_effort(cfg: LLMConfig, *, disallowed_minimal: set[str] | None = None) -> str:
    """Resolve `reasoning_effort` for fast action streaming."""
    name = resolve_fast_model(cfg).lower()
    configured = sanitize_ascii_field(getattr(cfg, "gemini_fast_reasoning_effort", "")).lower()
    if configured in VALID_EFFORTS:
        effort = configured
    else:
        effort = "minimal" if supports_minimal_effort(name) else "low"
    if effort == "minimal" and disallowed_minimal and name in disallowed_minimal:
        return "low"
    return effort


def resolve_reflect_effort(cfg: LLMConfig, *, disallowed_minimal: set[str] | None = None) -> str:
    """Resolve `reasoning_effort` for low-thinking reflection calls."""
    name = resolve_model(cfg.model).lower()
    configured = sanitize_ascii_field(cfg.reflect_reasoning_effort).lower()
    if configured in ("disabled", "off"):
        effort = "minimal" if supports_minimal_effort(name) else "low"
    elif configured in VALID_EFFORTS:
        effort = configured
    else:
        effort = "low"
    if effort == "minimal" and (not supports_minimal_effort(name) or (disallowed_minimal and name in disallowed_minimal)):
        return "low"
    return effort


def fast_max_tokens(configured: int, effort: str) -> int:
    """Ensure fast HTTP responses have headroom for hidden thought tokens."""
    floor = 2048 if effort in ("none", "minimal") else 4096
    return max(int(configured), floor)


def reflect_max_tokens(configured: int) -> int:
    """Ensure reflection HTTP responses have headroom for hidden thought tokens."""
    return max(int(configured), 4096)


def rescue_max_tokens(effort: str) -> int:
    """Return `max_tokens` floor for empty-content JSON rescue requests."""
    return 1024 if effort in ("none", "minimal") else 2048


def is_minimal_unsupported_error(status_code: int, body: str) -> bool:
    """Return True when HTTP 400 indicates the model rejects `reasoning_effort='minimal'`."""
    if status_code != 400:
        return False
    low = (body or "").lower()
    return "minimal" in low and (
        "thinking" in low or "reasoning" in low or "not supported" in low or "unsupported" in low
    )


def merge_rescue_instruction(messages: list[dict[str, Any]], instruction: str) -> list[dict[str, Any]]:
    """Append `instruction` without mutating caller messages or creating consecutive `user` turns."""
    if messages and messages[-1].get("role") == "user":
        last = messages[-1]
        content = last.get("content")
        if isinstance(content, list):
            merged_content: Any = [*content, {"type": "text", "text": instruction}]
        elif isinstance(content, str):
            merged_content = f"{content}\n\n{instruction}" if content else instruction
        else:
            merged_content = instruction
        return [*messages[:-1], {**last, "content": merged_content}]
    return [*messages, {"role": "user", "content": instruction}]


def prune_wire_images(messages: list[dict[str, Any]], max_images: int) -> list[dict[str, Any]]:
    """Keep only the newest `max_images` `image_url` parts without mutating caller messages."""
    if max_images <= 0:
        return messages
    total_images = sum(
        1
        for msg in messages
        if isinstance(content := msg.get("content"), list)
        for part in content
        if isinstance(part, dict) and part.get("type") == "image_url"
    )
    if total_images <= max_images:
        return messages
    to_omit = total_images - max_images
    out_msgs: list[dict[str, Any]] = []
    for msg in messages:
        content = msg.get("content")
        if to_omit <= 0 or not isinstance(content, list):
            out_msgs.append(msg)
            continue
        changed = False
        new_parts: list[Any] = []
        for part in content:
            if to_omit > 0 and isinstance(part, dict) and part.get("type") == "image_url":
                new_parts.append({"type": "text", "text": "[earlier screenshot omitted]"})
                to_omit -= 1
                changed = True
            else:
                new_parts.append(part)
        out_msgs.append({**msg, "content": new_parts} if changed else msg)
    return out_msgs
