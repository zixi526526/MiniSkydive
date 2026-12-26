"""High-performance Gemini Native REST transport, prefix-cache strategies & Pre-TTFT hedging.

Empirical findings from live Google API probes baked into defaults:
- ``gemini-helium`` / ``gemini-4-helium``: ``thinkingLevel: "MINIMAL"`` + ``maxOutputTokens >= 1024``
  avoids hidden-thought truncation (``>= 4096`` for reflect).
- ``gemini-3.5-flash-lite`` / ``gemini-3.5-flash`` / ``gemini-3.1-flash-lite``:
  ``thinkingLevel: "MINIMAL"`` yields 0 thinking tokens and ~755-980 ms TTFT.
- ``gemini-3.6-flash`` / ``gemini-2.5-*``: ``thinkingBudget: 0`` yields 0 thinking tokens.
- ``gemini-3.8-flash`` / ``gemini-4-hydrogen`` / ``gemini-4-neon``: HTTP 400 on ``MINIMAL``
  triggers automatic fallback to ``thinkingLevel: "LOW"``, memoized in shared state.
- ``mediaResolution``: ``MEDIA_RESOLUTION_LOW`` / ``MEDIUM`` / ``HIGH`` included unless
  empty/``"AUTO"`` or rejected with HTTP 400 (memoized in shared state).
- Auth strictly uses the ``x-goog-api-key`` header (never ``?key=``).
"""
from __future__ import annotations

import asyncio
import json
import math
import re
import threading
import time
from collections import deque
from typing import Any, AsyncIterator, Callable
from urllib.parse import unquote_plus, urlsplit, urlunsplit

import httpx

from . import gemini_http
from .client import LLMCallResult
from .image_cache import DEFAULT_IMAGE_CACHE, ImageWireCache
from ..config import sanitize_api_token, sanitize_ascii_field

DEFAULT_NATIVE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_NATIVE_MODEL = gemini_http.DEFAULT_HTTP_MODEL
DEFAULT_PREFIX_STRATEGY = "stateless_compact"
DEFAULT_IMAGE_PLACEHOLDER = "[img]"
DEFAULT_MEDIA_RESOLUTION = "MEDIA_RESOLUTION_MEDIUM"

VALID_PREFIX_STRATEGIES = frozenset({"stateless_compact", "block_evict", "sliding_window"})
_MEDIA_RESOLUTION_MAP: dict[str, str] = {
    "LOW": "MEDIA_RESOLUTION_LOW",
    "MEDIA_RESOLUTION_LOW": "MEDIA_RESOLUTION_LOW",
    "MEDIUM": "MEDIA_RESOLUTION_MEDIUM",
    "MED": "MEDIA_RESOLUTION_MEDIUM",
    "MEDIA_RESOLUTION_MEDIUM": "MEDIA_RESOLUTION_MEDIUM",
    "HIGH": "MEDIA_RESOLUTION_HIGH",
    "MEDIA_RESOLUTION_HIGH": "MEDIA_RESOLUTION_HIGH",
}

_RETRYABLE_STATUS_CODES = frozenset({500, 502, 503, 504})
_NON_RETRYABLE_STATUS_CODES = frozenset({400, 401, 403, 404, 429})
_COLD_HEDGE_DELAY_S: dict[str, float] = {"fast": 1.8, "reflect": 4.5}
_HEDGE_DELAY_BOUNDS_S: dict[str, tuple[float, float]] = {"fast": (0.4, 4.0), "reflect": (1.0, 10.0)}
_COLD_ATTEMPT_TIMEOUT_S: dict[str, float] = {"fast": 15.0, "reflect": 30.0}
_MIN_ATTEMPT_TIMEOUT_S: dict[str, float] = {"fast": 12.0, "reflect": 18.0}
_RATE_LIMIT_COOLDOWN_S = 30.0
_LATENCY_WINDOW_SIZE = 32
_ADAPTIVE_MIN_SAMPLES = 4


class GeminiNativeError(RuntimeError):
    """Error raised by the Gemini Native REST transport."""

    def __init__(self, message: str, *, status_code: int | None = None, body: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class _RetryableAttemptError(GeminiNativeError):
    pass


class _NonRetryableAttemptError(GeminiNativeError):
    pass


def resolve_native_base_url(base_url: str | None) -> str:
    """Normalize an endpoint base URL to the Gemini Native REST root.

    Strips any ``?key=`` query credential, trailing ``/``, ``/chat/completions``,
    and ``/openai``. Defaults to ``https://generativelanguage.googleapis.com/v1beta``.
    """
    cleaned = sanitize_ascii_field(base_url)
    if not cleaned:
        return DEFAULT_NATIVE_BASE_URL
    cleaned, _ = gemini_http.strip_url_query_key(cleaned)
    parsed = urlsplit(cleaned)
    path = parsed.path.rstrip("/")
    for suffix in ("/chat/completions", "/openai"):
        if path.lower().endswith(suffix):
            path = path[:-len(suffix)].rstrip("/")
    if not path and parsed.netloc.lower().removesuffix(":443") == "generativelanguage.googleapis.com":
        path = "/v1beta"
    return urlunsplit(parsed._replace(path=path, fragment="")) or DEFAULT_NATIVE_BASE_URL


def _native_url(base: str | None, suffix: str, name: str, value: str) -> str:
    parsed = urlsplit(resolve_native_base_url(base))
    params = [
        part for part in parsed.query.split("&")
        if part and unquote_plus(part.partition("=")[0]) != name
    ]
    params.append(f"{name}={value}")
    return urlunsplit(parsed._replace(path=parsed.path + suffix, query="&".join(params)))


def _redact_secret(text: str, api_key: str | None) -> str:
    text = re.sub(r"""[?&]key=[^&\s"'#]*""", "[REDACTED]", text, flags=re.I)
    return text.replace(api_key, "[REDACTED]") if api_key else text


def resolve_model(model: str | None) -> str:
    """Normalize a Gemini model ID (strips leading ``models/``)."""
    return gemini_http.resolve_model(model)


def build_native_stream_url(endpoint_base: str | None, model: str | None) -> str:
    """Build the ``:streamGenerateContent?alt=sse`` URL without query credentials."""
    return _native_url(endpoint_base, f"/models/{resolve_model(model)}:streamGenerateContent", "alt", "sse")


def build_native_headers(api_key: str | None, *, session_id: str | None = None) -> dict[str, str]:
    """Build HTTP headers using ``x-goog-api-key`` exclusively (never ``Authorization`` or ``?key=``)."""
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }
    if key := sanitize_api_token(api_key):
        headers["x-goog-api-key"] = key
    if session_id and (safe_sid := sanitize_ascii_field(session_id)):
        headers["X-SkyDive-Session-Id"] = safe_sid
    return headers


def normalize_media_resolution(raw: str | None) -> str | None:
    """Map user/config media resolution values to Gemini REST enum names, or ``None`` to omit."""
    if raw is None:
        return None
    norm = sanitize_ascii_field(raw).upper()
    if norm in ("", "AUTO", "NONE", "DEFAULT"):
        return None
    return _MEDIA_RESOLUTION_MAP.get(norm)


def uses_thinking_budget(model: str | None) -> bool:
    """Return True for Gemini families where ``thinkingBudget: 0`` gives 0 thinking tokens."""
    name = resolve_model(model).lower()
    return ("3.6-flash" in name) or ("gemini-2.5" in name) or name.startswith("2.5-")


def enforce_max_output_tokens(model: str | None, configured: int, *, mode: str) -> int:
    """Enforce safe ``maxOutputTokens`` floors so hidden thoughts do not truncate replies."""
    _ = model  # Safe floors apply to helium/3.x/4.x and are harmless on 2.5-*.
    floor = 4096 if mode == "reflect" else 1024
    return max(int(configured), floor)


def resolve_thinking_config(
    model: str | None,
    *,
    mode: str,
    cfg: Any = None,
    disallowed_minimal: set[str] | None = None,
    disallowed_budget: set[str] | None = None,
) -> dict[str, Any]:
    """Choose ``thinkingConfig`` matching live Gemini API probe findings."""
    name = resolve_model(model).lower()
    dis_min = disallowed_minimal if disallowed_minimal is not None else set()
    dis_bud = disallowed_budget if disallowed_budget is not None else set()

    if mode == "reflect":
        configured = sanitize_ascii_field(getattr(cfg, "reflect_reasoning_effort", "low")).lower() if cfg else "low"
        if configured in ("off", "disabled", "none", "minimal"):
            if uses_thinking_budget(name) and name not in dis_bud:
                return {"thinkingBudget": 0}
            if gemini_http.supports_minimal_effort(name) and name not in dis_min:
                return {"thinkingLevel": "MINIMAL"}
            return {"thinkingLevel": "LOW"}
        if configured in ("low", "medium", "high"):
            return {"thinkingLevel": configured.upper()}
        return {"thinkingLevel": "LOW"}

    configured = sanitize_ascii_field(getattr(cfg, "gemini_fast_reasoning_effort", "")).lower() if cfg else ""
    explicit_budget = getattr(cfg, "gemini_thinking_budget", None) if cfg else None
    if explicit_budget is not None and name not in dis_bud:
        return {"thinkingBudget": int(explicit_budget)}
    if configured in ("low", "medium", "high"):
        return {"thinkingLevel": configured.upper()}
    if uses_thinking_budget(name) and name not in dis_bud:
        return {"thinkingBudget": 0}
    if name in dis_min:
        return {"thinkingLevel": "LOW"}
    if gemini_http.supports_minimal_effort(name) or configured == "minimal":
        return {"thinkingLevel": "MINIMAL"}
    return {"thinkingLevel": "LOW"}


def is_thinking_minimal_error(status_code: int, body: str) -> bool:
    """Return True when HTTP 400 rejects ``thinkingLevel: 'MINIMAL'``."""
    if gemini_http.is_minimal_unsupported_error(status_code, body):
        return True
    if status_code != 400:
        return False
    low = (body or "").lower()
    return "minimal" in low and ("invalid" in low or "thinking" in low or "level" in low)


def is_thinking_budget_error(status_code: int, body: str) -> bool:
    """Return True when HTTP 400 rejects ``thinkingBudget``."""
    if status_code != 400:
        return False
    low = (body or "").lower()
    return "thinkingbudget" in low or "thinking_budget" in low or "thinking budget" in low


def is_media_resolution_error(status_code: int, body: str) -> bool:
    """Return True when HTTP 400 rejects ``mediaResolution``."""
    if status_code != 400:
        return False
    low = (body or "").lower()
    return "mediaresolution" in low or "media_resolution" in low or "media resolution" in low


def normalize_usage(usage_metadata: dict[str, Any] | None) -> dict[str, Any]:
    """Normalize Gemini ``usageMetadata`` into the OpenAI-style usage dict."""
    if not isinstance(usage_metadata, dict) or not usage_metadata:
        return {}
    prompt = int(usage_metadata.get("promptTokenCount") or 0)
    completion = int(usage_metadata.get("candidatesTokenCount") or 0)
    thoughts = int(usage_metadata.get("thoughtsTokenCount") or 0)
    cached = int(usage_metadata.get("cachedContentTokenCount") or 0)
    total = int(usage_metadata.get("totalTokenCount") or (prompt + completion + thoughts))
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "thoughts_tokens": thoughts,
        "total_tokens": total,
        "prompt_tokens_details": {"cached_tokens": cached},
    }


def _sanitize_response_schema(schema: Any) -> dict[str, Any] | None:
    if schema is None:
        return None
    if hasattr(schema, "model_json_schema") and callable(schema.model_json_schema):
        raw = schema.model_json_schema()
    elif isinstance(schema, dict):
        raw = schema
    else:
        return None

    def _clean(node: Any) -> Any:
        if isinstance(node, list):
            return [_clean(item) for item in node]
        if not isinstance(node, dict):
            return node
        out: dict[str, Any] = {}
        for k, v in node.items():
            if k in ("additionalProperties", "$schema"):
                continue
            out[k] = _clean(v)
        return out

    return _clean(raw)


def _extract_image_url(part: dict[str, Any]) -> str | None:
    if part.get("type") != "image_url":
        return None
    iu = part.get("image_url")
    if isinstance(iu, dict):
        url = iu.get("url")
        return url if isinstance(url, str) and url else None
    if isinstance(iu, str) and iu:
        return iu
    return None


def _encode_inline_data(
    url: str,
    *,
    cache: ImageWireCache,
    fmt: str,
    max_edge: int,
    quality: int,
    allow_downscale: bool,
) -> dict[str, Any]:
    encoded = cache.encode(
        url,
        fmt=fmt,
        max_edge=max_edge,
        quality=quality,
        allow_downscale=allow_downscale,
    )
    return {
        "inlineData": {
            "mimeType": encoded.mime_type,
            "data": encoded.b64,
        }
    }


def _compact_fast_history(messages: list[dict[str, Any]], turns: int) -> list[dict[str, Any]]:
    """Select prior exchanges plus the live prompt, without changing rolling memory."""
    roles = [str(m.get("role") or "user").strip().lower() for m in messages]
    keep = {i for i, role in enumerate(roles) if role in ("system", "developer")}
    dialogue = [i for i in range(len(messages)) if i not in keep]
    if not dialogue:
        return messages

    # Memory drops tags on export. Only inspect the runtime header for task
    # boundaries, never quoted instructions inside recall or command output.
    users = []
    anchors: dict[str, int] = {}
    planner_checks: list[int] = []
    for i in dialogue:
        if roles[i] == "tool":
            anchors["tool"] = i
        if roles[i] != "user":
            continue
        content = messages[i].get("content")
        if isinstance(content, list):
            content = next((p.get("text") for p in content
                            if isinstance(p, dict) and p.get("type") == "text"), "")
        text = content if isinstance(content, str) else ""
        if text.startswith("[USER STOPPED TASK (") or re.match(
            r"^\[MODE: FAST_ACTION\]\n(?:Timestamp: [^\n]*\n)?(?:New user|User) request \(", text
        ):
            users.clear()
            anchors.clear()
            planner_checks.clear()
        users.append(i)
        # strip_reflect_json_for_fast emits this exact pair. Never recover
        # the original observation or promote an arbitrary action as a plan.
        if text == "[PLANNER_CHECK]" and i + 1 < len(messages) and roles[i + 1] == "assistant":
            reply = messages[i + 1].get("content")
            if isinstance(reply, str) and re.fullmatch(r"# plan: [^\r\n]+", reply):
                planner_checks.append(i)
                anchors.pop("plan", None)
        if text.startswith("[ARCHIVED MEMORY SUMMARY"):
            anchors["summary"] = i
        if text.startswith("[MODE: LOW_THINK_REFLECT]"):
            anchors["reflection"] = i
            if "\n[BASH TOOL RESULT]" in text or "\n[RECALLED HISTORY FROM " in text:
                anchors["feedback"] = i
        elif text.startswith(("[FAST]", "[MODE: FAST_ACTION]")):
            if "\nPlan: " in text or "\nActive plan from planner:" in text or "\nExecute the planner's" in text:
                anchors["plan"] = i
            if "\nLive stream updates" in text:
                anchors["updates"] = i

    if not users:
        return messages
    keep.add(users[0])
    start = users[max(0, len(users) - turns - 1)]
    keep.update(i for i in dialogue if i >= start)
    for i in anchors.values():
        keep.add(i)
        # Keep the planner response paired with its observation.
        if i in (anchors.get("reflection"), anchors.get("feedback"), anchors.get("summary")):
            for j in range(i + 1, len(messages)):
                if roles[j] in ("system", "developer"):
                    continue
                if roles[j] == "assistant":
                    keep.add(j)
                break

    if planner_checks:
        for i in planner_checks[:-1]:
            keep.difference_update((i, i + 1))
        latest = planner_checks[-1]
        keep.update((latest, latest + 1))

    # Only assistant observations from this task can outlive the action window.
    # Remove superseded notes even from exchanges retained for other reasons.
    note_found = False
    cleaned = {}
    for i in reversed(dialogue):
        if i < users[0]:
            break
        if roles[i] != "assistant" or (note_found and i not in keep):
            continue
        content = messages[i].get("content")
        parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
        remaining = []
        changed = False
        for part in reversed(parts):
            text = part.get("text") if isinstance(part, dict) and part.get("type") == "text" else None
            if not isinstance(text, str) or "# state:" not in text:
                remaining.append(part)
                continue
            lines = []
            for line in reversed(text.splitlines(keepends=True)):
                if not line.lstrip().startswith("# state:"):
                    lines.append(line)
                    continue
                changed = True
                body = line.lstrip()[len("# state:"):].strip()
                if body and not note_found:
                    note_found = True
                    note = "# state: " + body[:160]
                    if i in keep:
                        lines.append(note + ("\n" if line[-1].isspace() else ""))
                    else:
                        cleaned[i] = note
            if lines:
                remaining.append({**part, "text": "".join(reversed(lines))})
        if changed and i in keep:
            remaining.reverse()
            cleaned[i] = remaining if isinstance(content, list) else (remaining[0]["text"] if remaining else "")

    result = []
    def remove_plan_echo(text: str, index: int) -> str:
        if not text.startswith("[FAST]"):
            return text
        # Only remove a generated trailing echo of an actual preceding plan.
        # The initial request and live user updates may contain literal "Plan:" lines.
        previous = next((i for i in reversed(planner_checks) if i < index), None)
        if previous is None:
            return text
        summary = messages[previous + 1]["content"].removeprefix("# plan: ")
        return text.removesuffix("\nPlan: " + summary)

    for i in sorted(keep | cleaned.keys()):
        if i in cleaned and not cleaned[i]:
            continue
        msg = messages[i] if i in keep else {"role": "assistant"}
        content = cleaned.get(i, msg.get("content"))
        if i in cleaned:
            msg = {**msg, "content": content}
        if planner_checks and roles[i] == "user":
            if isinstance(content, str):
                content = remove_plan_echo(content, i)
            elif isinstance(content, list):
                content = [
                    {**p, "text": remove_plan_echo(p["text"], i)}
                    if isinstance(p, dict) and isinstance(p.get("text"), str) else p
                    for p in content
                ]
            msg = {**msg, "content": content}
        # Omission can merge previously separate user turns. Strip historical
        # images before translation, including already encoded native parts.
        if i != dialogue[-1] and isinstance(content, list):
            msg = {**msg, "content": [p for p in content if isinstance(p, dict) and p.get("type") == "text"]}
        result.append(msg)
    return result


def translate_messages_to_native(
    messages: list[dict[str, Any]],
    *,
    strategy: str = DEFAULT_PREFIX_STRATEGY,
    max_live_images: int = 1,
    image_placeholder: str = DEFAULT_IMAGE_PLACEHOLDER,
    evict_high: int = 8,
    evict_keep: int = 2,
    evict_watermark: int | None = None,
    state: dict[str, Any] | None = None,
    image_cache: ImageWireCache | None = None,
    image_format: str = "jpeg",
    image_max_edge: int = 0,
    image_quality: int = 75,
    allow_downscale: bool = False,
    coord_space: str | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Translate OpenAI-style chat messages into Gemini Native ``(systemInstruction, contents)``.

    Never mutates caller ``messages``. Strictly merges consecutive same-role turns and
    guarantees ``contents[0]["role"] == "user"`` when ``contents`` is non-empty.

    Strategies:
    - ``"stateless_compact"``: immutable ``systemInstruction``, every image in ``contents[:-1]``
      replaced by ``image_placeholder``, and only the last ``max_live_images`` image(s) kept
      inline in ``contents[-1]`` (when it is a ``user`` turn).
    - ``"block_evict"``: keep images append-only up to ``evict_high``, then batch-evict oldest
      down to ``evict_keep`` using a monotonic watermark (persisted in ``state["evict_watermark"]``
      when ``state`` is provided).
    - ``"sliding_window"``: keep only the last ``max_live_images`` images across all turns.
    """
    norm_strategy = (strategy or DEFAULT_PREFIX_STRATEGY).strip().lower()
    if norm_strategy not in VALID_PREFIX_STRATEGIES:
        raise ValueError(f"Unknown Gemini prefix strategy: {strategy!r}")

    effective_allow_downscale = (coord_space == "normalized") if coord_space is not None else bool(allow_downscale)
    cache = image_cache if image_cache is not None else DEFAULT_IMAGE_CACHE

    system_texts: list[str] = []
    merged_turns: list[tuple[str, list[Any]]] = []

    for msg in messages:
        raw_role = str(msg.get("role") or "user").strip().lower()
        content = msg.get("content")
        if raw_role in ("system", "developer"):
            if isinstance(content, str):
                if content:
                    system_texts.append(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        txt = part.get("text")
                        if isinstance(txt, str) and txt:
                            system_texts.append(txt)
            continue

        gemini_role = "model" if raw_role == "assistant" else "user"
        turn_parts: list[Any] = []
        if isinstance(content, str):
            if content:
                turn_parts.append({"text": content})
        elif isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    txt = part.get("text")
                    if isinstance(txt, str) and txt:
                        turn_parts.append({"text": txt})
                elif (url := _extract_image_url(part)) is not None:
                    turn_parts.append(("__image__", url))
                elif "inlineData" in part:
                    turn_parts.append(part)
                elif "inline_data" in part:
                    turn_parts.append(part)

        if not turn_parts:
            continue
        if merged_turns and merged_turns[-1][0] == gemini_role:
            merged_turns[-1][1].extend(turn_parts)
        else:
            merged_turns.append((gemini_role, turn_parts))

    if merged_turns and merged_turns[0][0] != "user":
        merged_turns.insert(0, ("user", [{"text": "(conversation context)"}]))

    # Assign monotonic global image indices across all merged turns.
    total_images = sum(
        1 for _, parts in merged_turns for item in parts if isinstance(item, tuple) and item[0] == "__image__"
    )

    keep_indices: set[int]
    if norm_strategy == "stateless_compact":
        keep_indices = set()
        if merged_turns and merged_turns[-1][0] == "user":
            last_turn_img_indices: list[int] = []
            offset = 0
            for t_idx, (_, parts) in enumerate(merged_turns):
                for item in parts:
                    if isinstance(item, tuple) and item[0] == "__image__":
                        if t_idx == len(merged_turns) - 1:
                            last_turn_img_indices.append(offset)
                        offset += 1
            if max_live_images <= 0:
                keep_indices.update(last_turn_img_indices)
            else:
                keep_indices.update(last_turn_img_indices[-max_live_images:])
    elif norm_strategy == "block_evict":
        base_wm = 0
        if state is not None:
            base_wm = int(state.get("evict_watermark", 0) or 0)
        if evict_watermark is not None:
            base_wm = max(base_wm, int(evict_watermark))
        wm = 0 if total_images <= base_wm else max(0, base_wm)
        high = max(1, int(evict_high))
        keep = max(0, min(high, int(evict_keep)))
        if (total_images - wm) > high:
            wm = max(wm, total_images - keep)
        if state is not None:
            state["evict_watermark"] = wm
        keep_indices = set(range(wm, total_images))
    else:  # sliding_window
        if max_live_images <= 0 or total_images <= max_live_images:
            keep_indices = set(range(total_images))
        else:
            keep_indices = set(range(total_images - max_live_images, total_images))

    contents: list[dict[str, Any]] = []
    img_idx = 0
    for role, parts in merged_turns:
        rendered_parts: list[dict[str, Any]] = []
        for item in parts:
            if isinstance(item, tuple) and item[0] == "__image__":
                url = item[1]
                if img_idx in keep_indices:
                    if url.startswith("data:"):
                        rendered_parts.append(
                            _encode_inline_data(
                                url,
                                cache=cache,
                                fmt=image_format,
                                max_edge=image_max_edge,
                                quality=image_quality,
                                allow_downscale=effective_allow_downscale,
                            )
                        )
                    else:
                        rendered_parts.append({"text": image_placeholder})
                else:
                    rendered_parts.append({"text": image_placeholder})
                img_idx += 1
            else:
                rendered_parts.append(item)
        if not rendered_parts:
            rendered_parts.append({"text": ""})
        contents.append({"role": role, "parts": rendered_parts})

    system_instruction: dict[str, Any] | None = None
    if system_texts:
        system_instruction = {"parts": [{"text": "\n\n".join(system_texts)}]}
    return system_instruction, contents


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = max(0.0, min(1.0, pct)) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


class AdaptiveLatencyWindow:
    """Tracks winner TTFTs per ``(model, mode)`` to compute adaptive hedge delays & 429 cooldowns."""

    def __init__(
        self,
        *,
        window_size: int = _LATENCY_WINDOW_SIZE,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._window_size = max(1, int(window_size))
        self._clock = clock if clock is not None else time.monotonic
        self._lock = threading.Lock()
        self._samples: dict[tuple[str, str], deque[float]] = {}
        self._cooldown_until: dict[tuple[str, str], float] = {}

    @staticmethod
    def _key(model: str | None, mode: str) -> tuple[str, str]:
        return (resolve_model(model).lower(), (mode or "fast").strip().lower())

    def record_success(self, model: str | None, mode: str, ttft_s: float) -> None:
        if not math.isfinite(ttft_s) or ttft_s <= 0.0:
            return
        key = self._key(model, mode)
        with self._lock:
            dq = self._samples.get(key)
            if dq is None:
                dq = deque(maxlen=self._window_size)
                self._samples[key] = dq
            dq.append(float(ttft_s))

    def record_rate_limit(
        self,
        model: str | None,
        mode: str | None = None,
        *,
        cooldown_s: float = _RATE_LIMIT_COOLDOWN_S,
    ) -> None:
        deadline = self._clock() + max(0.0, float(cooldown_s))
        model_key = resolve_model(model).lower()
        targets = (mode.strip().lower(),) if mode else ("fast", "reflect")
        with self._lock:
            for m in targets:
                prev = self._cooldown_until.get((model_key, m), 0.0)
                self._cooldown_until[(model_key, m)] = max(prev, deadline)

    def cooldown_until(self, model: str | None, mode: str) -> float:
        key = self._key(model, mode)
        with self._lock:
            return self._cooldown_until.get(key, 0.0)

    def in_cooldown(self, model: str | None, mode: str) -> bool:
        return self._clock() < self.cooldown_until(model, mode)

    def can_hedge(self, model: str | None, mode: str, *, enabled: bool = True) -> bool:
        return bool(enabled) and not self.in_cooldown(model, mode)

    def sample_count(self, model: str | None, mode: str) -> int:
        key = self._key(model, mode)
        with self._lock:
            dq = self._samples.get(key)
            return len(dq) if dq is not None else 0

    def hedge_delay_s(self, model: str | None, mode: str, *, override_ms: int = 0) -> float:
        if override_ms and int(override_ms) > 0:
            return int(override_ms) / 1000.0
        norm_mode = (mode or "fast").strip().lower()
        cold = _COLD_HEDGE_DELAY_S.get(norm_mode, _COLD_HEDGE_DELAY_S["fast"])
        lo, hi = _HEDGE_DELAY_BOUNDS_S.get(norm_mode, _HEDGE_DELAY_BOUNDS_S["fast"])
        key = self._key(model, norm_mode)
        with self._lock:
            dq = self._samples.get(key)
            vals = list(dq) if dq else []
        if len(vals) < _ADAPTIVE_MIN_SAMPLES:
            return cold
        p80 = _percentile(vals, 0.80)
        return max(lo, min(hi, p80 * 1.25))

    def attempt_timeout_s(self, model: str | None, mode: str, *, base_timeout_s: float = 60.0) -> float:
        norm_mode = (mode or "fast").strip().lower()
        base = float(base_timeout_s)
        cold = min(base, _COLD_ATTEMPT_TIMEOUT_S.get(norm_mode, 15.0))
        floor = min(base, _MIN_ATTEMPT_TIMEOUT_S.get(norm_mode, 4.0))
        key = self._key(model, norm_mode)
        with self._lock:
            dq = self._samples.get(key)
            vals = list(dq) if dq else []
        if len(vals) < _ADAPTIVE_MIN_SAMPLES:
            return cold
        p95 = _percentile(vals, 0.95)
        return max(floor, min(base, p95 * 3.0))


def _ensure_shared_state(state: dict[str, Any] | None) -> dict[str, Any]:
    target = state if state is not None else {}
    target.setdefault("disallowed_minimal", set())
    target.setdefault("disallowed_budget", set())
    target.setdefault("disallowed_media_res", set())
    target.setdefault("evict_watermark", 0)
    return target


class GeminiNativeTransport:
    """Native Gemini REST streaming transport with prefix-cache control & Pre-TTFT hedging."""

    def __init__(
        self,
        *,
        latency_window: AdaptiveLatencyWindow | None = None,
        image_cache: ImageWireCache | None = None,
        shared_state: dict[str, Any] | None = None,
    ) -> None:
        self.latency_window = latency_window if latency_window is not None else AdaptiveLatencyWindow()
        self.image_cache = image_cache if image_cache is not None else DEFAULT_IMAGE_CACHE
        self._default_state = _ensure_shared_state(shared_state)

        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms: float | None = None
        self.last_hedged: bool = False
        self.last_hedge_won: bool = False
        self.fast_visual_context: Callable[[], list[dict[str, Any]]] | None = None
        self.fast_audio_context: Callable[[bool], list[dict[str, Any]]] | None = None
        self.last_finish_reason: str | None = None
        self.last_reasoning_content: str = ""

    def _state(self, override: dict[str, Any] | None) -> dict[str, Any]:
        return _ensure_shared_state(override if override is not None else self._default_state)

    def build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        cfg: Any,
        model: str,
        mode: str,
        coord_space: str = "pixel",
        response_schema: Any = None,
        shared_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        state = self._state(shared_state)
        model_key = resolve_model(model).lower()
        strategy = str(
            getattr(cfg, "gemini_wire_cache_strategy", None)
            or getattr(cfg, "gemini_prefix_strategy", None)
            or DEFAULT_PREFIX_STRATEGY
        )
        if mode == "fast" and strategy.strip().lower() == "stateless_compact":
            turns = getattr(cfg, "gemini_fast_history_turns", 0)
            if isinstance(turns, int) and turns > 0:
                messages = _compact_fast_history(messages, turns)
        raw_max_live = getattr(cfg, "gemini_max_live_images", None)
        if raw_max_live is None:
            # Default 1 for stateless_compact, but allow up to 5 when a motion sequence
            # places multiple images in the final user turn.
            max_live_images = self._default_max_live_images(messages, strategy)
        else:
            max_live_images = int(raw_max_live)

        evict_high = int(getattr(cfg, "gemini_image_evict_high", None) or getattr(cfg, "gemini_evict_high", 8) or 8)
        raw_keep = getattr(cfg, "gemini_image_evict_keep", None)
        if raw_keep is None:
            raw_keep = getattr(cfg, "gemini_evict_keep", None)
        evict_keep = int(raw_keep if raw_keep is not None else 2)
        img_fmt = str(getattr(cfg, "gemini_wire_image_format", None) or getattr(cfg, "gemini_image_format", "jpeg") or "jpeg")
        img_max_edge = int(
            getattr(cfg, "gemini_wire_max_edge", None)
            if getattr(cfg, "gemini_wire_max_edge", None) is not None
            else (getattr(cfg, "gemini_image_max_edge", 0) or 0)
        )
        img_quality = int(
            getattr(cfg, "gemini_wire_image_quality", None)
            or getattr(cfg, "gemini_image_quality", 65)
            or 65
        )

        system_instruction, contents = translate_messages_to_native(
            messages,
            strategy=strategy,
            max_live_images=max_live_images,
            image_placeholder=str(getattr(cfg, "gemini_image_placeholder", DEFAULT_IMAGE_PLACEHOLDER) or DEFAULT_IMAGE_PLACEHOLDER),
            evict_high=evict_high,
            evict_keep=evict_keep,
            state=state,
            image_cache=self.image_cache,
            image_format=img_fmt,
            image_max_edge=img_max_edge,
            image_quality=img_quality,
            coord_space=coord_space,
        )

        # Visual memory is session-local, opt-in, and never replaces the live image.
        if mode == "fast" and contents and contents[-1]["role"] == "user":
            parts = contents[-1]["parts"]
            has_preview = False
            if self.fast_visual_context:
                images = [i for i, part in enumerate(parts)
                          if part.get("inlineData", {}).get("mimeType", "").startswith("image/")]
                if len(images) == 1:
                    reference = self.fast_visual_context()
                    has_preview = any(
                        p.get("inlineData", {}).get("mimeType", "").startswith("image/")
                        for p in reference
                    )
                    parts[images[0]:images[0]] = reference
            if self.fast_audio_context:
                parts.extend(self.fast_audio_context(has_preview))

        configured_tokens = (
            int(getattr(cfg, "reflect_max_tokens", 6144) or 6144)
            if mode == "reflect"
            else int(getattr(cfg, "action_max_tokens", 768) or 768)
        )
        gen_cfg: dict[str, Any] = {
            "maxOutputTokens": enforce_max_output_tokens(model, configured_tokens, mode=mode),
            "thinkingConfig": resolve_thinking_config(
                model,
                mode=mode,
                cfg=cfg,
                disallowed_minimal=state["disallowed_minimal"],
                disallowed_budget=state["disallowed_budget"],
            ),
        }

        if model_key not in state["disallowed_media_res"]:
            mode_attr = "gemini_reflect_media_resolution" if mode == "reflect" else "gemini_fast_media_resolution"
            raw_media_res = getattr(cfg, mode_attr, None)
            if raw_media_res is None:
                raw_media_res = getattr(cfg, "gemini_media_resolution", DEFAULT_MEDIA_RESOLUTION)
            if media_res := normalize_media_resolution(raw_media_res):
                gen_cfg["mediaResolution"] = media_res

        if mode == "fast":
            gen_cfg["stopSequences"] = ["\n\n", "```"]
        elif mode == "reflect":
            gen_cfg["responseMimeType"] = "application/json"
            if (clean_schema := _sanitize_response_schema(response_schema)) is not None:
                gen_cfg["responseSchema"] = clean_schema

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_cfg,
        }
        if system_instruction is not None:
            payload["systemInstruction"] = system_instruction
        return payload

    @staticmethod
    def _default_max_live_images(messages: list[dict[str, Any]], strategy: str) -> int:
        if (strategy or DEFAULT_PREFIX_STRATEGY).strip().lower() != "stateless_compact":
            return 3
        trailing_imgs = 0
        for msg in reversed(messages):
            role = str(msg.get("role") or "").strip().lower()
            if role in ("system", "developer"):
                continue
            if role == "assistant":
                break
            content = msg.get("content")
            if isinstance(content, list):
                trailing_imgs += sum(
                    1 for part in content if isinstance(part, dict) and _extract_image_url(part) is not None
                )
        return max(1, min(5, trailing_imgs))

    def _maybe_negotiate_400(
        self,
        exc: _NonRetryableAttemptError,
        payload: dict[str, Any],
        *,
        model: str,
        state: dict[str, Any],
    ) -> bool:
        """Record unsupported feature from HTTP 400 into shared state; return True to retry."""
        if exc.status_code != 400:
            return False
        model_key = resolve_model(model).lower()
        gen_cfg = payload.get("generationConfig") or {}
        thinking_cfg = gen_cfg.get("thinkingConfig") or {}

        if (
            thinking_cfg.get("thinkingLevel") == "MINIMAL"
            and model_key not in state["disallowed_minimal"]
            and is_thinking_minimal_error(exc.status_code, exc.body)
        ):
            state["disallowed_minimal"].add(model_key)
            return True

        if (
            "thinkingBudget" in thinking_cfg
            and model_key not in state["disallowed_budget"]
            and is_thinking_budget_error(exc.status_code, exc.body)
        ):
            state["disallowed_budget"].add(model_key)
            return True

        if (
            "mediaResolution" in gen_cfg
            and model_key not in state["disallowed_media_res"]
            and is_media_resolution_error(exc.status_code, exc.body)
        ):
            state["disallowed_media_res"].add(model_key)
            return True

        return False

    async def _stream_hedged_sse(
        self,
        *,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        client: httpx.AsyncClient,
        hedge_client: httpx.AsyncClient | None,
        model: str,
        mode: str,
        cfg: Any,
    ) -> AsyncIterator[str]:
        """Run one SSE generation call with optional Pre-TTFT hedging and atomic winner lock."""
        hedge_enabled = bool(getattr(cfg, "gemini_hedge_enabled", True))
        can_hedge = hedge_client is not None and self.latency_window.can_hedge(
            model, mode, enabled=hedge_enabled
        )
        hedge_attr = "gemini_reflect_hedge_delay_ms" if mode == "reflect" else "gemini_fast_hedge_delay_ms"
        override_ms = int(getattr(cfg, hedge_attr, None) or getattr(cfg, "gemini_hedge_delay_ms", 0) or 0)
        hedge_delay_s = self.latency_window.hedge_delay_s(model, mode, override_ms=override_ms)
        base_timeout_s = float(getattr(cfg, "timeout_s", 60.0) or 60.0)
        attempt_timeout_s = self.latency_window.attempt_timeout_s(model, mode, base_timeout_s=base_timeout_s)
        if not hedge_enabled and getattr(cfg, "gemini_retry_before_output", False):
            attempt_timeout_s = base_timeout_s

        t0 = time.perf_counter()
        out_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        early_hedge_event = asyncio.Event()

        winner_id: int | None = None
        suppress_hedge = False
        hedge_slot_open = can_hedge
        launched_count = 1
        finished_count = 0
        hedged = False
        hedge_won = False
        terminal_error_sent = False
        first_error: BaseException | None = None
        last_error: BaseException | None = None
        empty_result: tuple[dict[str, Any], str | None, str] | None = None

        attempt_tasks: dict[int, asyncio.Task[None]] = {}
        scheduler_task: asyncio.Task[None] | None = None

        def _cancel_loser(keep_id: int) -> None:
            nonlocal scheduler_task
            if scheduler_task is not None and not scheduler_task.done():
                scheduler_task.cancel()
            for aid, task in list(attempt_tasks.items()):
                if aid != keep_id and not task.done():
                    task.cancel()

        def _claim_winner(attempt_id: int) -> bool:
            nonlocal winner_id, suppress_hedge, hedge_slot_open, hedge_won
            if winner_id is not None:
                return winner_id == attempt_id
            winner_id = attempt_id
            suppress_hedge = True
            hedge_slot_open = False
            hedge_won = attempt_id == 1
            ttft_s = max(1e-6, time.perf_counter() - t0)
            self.last_ttft_ms = ttft_s * 1000.0
            self.last_hedged = hedged
            self.last_hedge_won = hedge_won
            self.latency_window.record_success(model, mode, ttft_s)
            _cancel_loser(attempt_id)
            return True

        async def _run_attempt(attempt_id: int, http_client: httpx.AsyncClient) -> None:
            nonlocal finished_count, suppress_hedge, hedge_slot_open, terminal_error_sent, first_error, last_error, empty_result
            timeout_s = attempt_timeout_s
            if attempt_id == 1:
                timeout_s = max(attempt_timeout_s, min(base_timeout_s, 15.0))
            local_usage: dict[str, Any] = {}
            local_finish_reason: str | None = None
            local_reasoning: list[str] = []

            try:
                async with http_client.stream(
                    "POST",
                    url,
                    headers=headers,
                    json=payload,
                    timeout=timeout_s,
                ) as resp:
                    api_key = headers.get("x-goog-api-key")
                    status = resp.status_code
                    if status >= 400:
                        raw_body = (await resp.aread()).decode("utf-8", errors="replace")
                        raw_body = _redact_secret(raw_body, api_key)
                        if status == 429:
                            self.latency_window.record_rate_limit(
                                model, mode, cooldown_s=_RATE_LIMIT_COOLDOWN_S
                            )
                            raise _NonRetryableAttemptError(
                                f"Gemini native HTTP 429: {raw_body[:300]}",
                                status_code=429,
                                body=raw_body,
                            )
                        if status in _NON_RETRYABLE_STATUS_CODES:
                            raise _NonRetryableAttemptError(
                                f"Gemini native HTTP {status}: {raw_body[:300]}",
                                status_code=status,
                                body=raw_body,
                            )
                        if status in _RETRYABLE_STATUS_CODES:
                            raise _RetryableAttemptError(
                                f"Gemini native HTTP {status}: {raw_body[:300]}",
                                status_code=status,
                                body=raw_body,
                            )
                        raise _NonRetryableAttemptError(
                            f"Gemini native HTTP {status}: {raw_body[:300]}",
                            status_code=status,
                            body=raw_body,
                        )

                    async for line in resp.aiter_lines():
                        if winner_id is not None and winner_id != attempt_id:
                            return
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            ev = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        if isinstance(ev.get("error"), dict):
                            err_obj = ev["error"]
                            code = err_obj.get("code")
                            msg = str(err_obj.get("message") or "Gemini native stream error")
                            msg = _redact_secret(msg, api_key)
                            error_body = _redact_secret(json.dumps(err_obj), api_key)
                            status_int = int(code) if isinstance(code, int) else None
                            if winner_id == attempt_id:
                                raise _NonRetryableAttemptError(msg, status_code=status_int, body=error_body)
                            if status_int == 429:
                                self.latency_window.record_rate_limit(
                                    model, mode, cooldown_s=_RATE_LIMIT_COOLDOWN_S
                                )
                                raise _NonRetryableAttemptError(msg, status_code=429, body=error_body)
                            if status_int in _NON_RETRYABLE_STATUS_CODES:
                                raise _NonRetryableAttemptError(msg, status_code=status_int, body=error_body)
                            raise _RetryableAttemptError(msg, status_code=status_int, body=error_body)

                        if isinstance(ev.get("usageMetadata"), dict):
                            local_usage = normalize_usage(ev["usageMetadata"])

                        candidates = ev.get("candidates") or []
                        if not candidates:
                            pf = ev.get("promptFeedback")
                            if isinstance(pf, dict) and pf.get("blockReason"):
                                local_finish_reason = str(pf["blockReason"])
                            continue
                        cand = candidates[0] if isinstance(candidates[0], dict) else {}
                        if fr := cand.get("finishReason"):
                            local_finish_reason = str(fr)
                        content = cand.get("content") or {}
                        parts = content.get("parts") or []
                        for part in parts:
                            if not isinstance(part, dict):
                                continue
                            text = part.get("text")
                            if not isinstance(text, str) or not text:
                                continue
                            if part.get("thought") is True:
                                local_reasoning.append(text)
                                continue
                            if _claim_winner(attempt_id):
                                out_queue.put_nowait(("text", text))
                            else:
                                return

                # Clean EOF: if this attempt already claimed win by emitting text, finish cleanly.
                # If nobody has emitted non-thought text yet, DO NOT kill a running/available hedge
                # with a spurious empty stream; save empty_result and let the other replica win.
                if winner_id == attempt_id:
                    out_queue.put_nowait(
                        ("done", (local_usage, local_finish_reason, "".join(local_reasoning)))
                    )
                elif winner_id is None:
                    empty_result = (local_usage, local_finish_reason, "".join(local_reasoning))
                    if hedge_slot_open:
                        early_hedge_event.set()
            except asyncio.CancelledError as exc:
                # An independently cancelled HTTP stream must not leave the
                # consumer blocked or look like a retryable empty response.
                if winner_id == attempt_id or (winner_id is None and not can_hedge):
                    terminal_error_sent = True
                    out_queue.put_nowait(("error", exc))
                raise
            except _NonRetryableAttemptError as exc:
                if first_error is None:
                    first_error = exc
                last_error = exc
                if winner_id == attempt_id:
                    out_queue.put_nowait(("error", exc))
                elif winner_id is None:
                    suppress_hedge = True
                    hedge_slot_open = False
                    early_hedge_event.set()
            except (_RetryableAttemptError, httpx.TransportError, httpx.TimeoutException) as exc:
                if isinstance(exc, httpx.TransportError) and not str(exc).strip():
                    detail = (
                        f"timed out after {timeout_s}s"
                        if isinstance(exc, httpx.TimeoutException)
                        else "transport error"
                    )
                    exc.args = (f"{type(exc).__name__}: {detail}",)
                if first_error is None:
                    first_error = exc
                last_error = exc
                if winner_id == attempt_id:
                    out_queue.put_nowait(("error", exc))
                elif winner_id is None and attempt_id == 0:
                    early_hedge_event.set()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
                last_error = exc
                if winner_id == attempt_id:
                    out_queue.put_nowait(("error", exc))
                elif winner_id is None:
                    suppress_hedge = True
                    hedge_slot_open = False
                    early_hedge_event.set()
            finally:
                finished_count += 1
                if (
                    not terminal_error_sent
                    and winner_id is None
                    and finished_count >= launched_count
                    and not hedge_slot_open
                ):
                    terminal_error_sent = True
                    self.last_hedged = hedged
                    self.last_hedge_won = False
                    if empty_result is not None:
                        out_queue.put_nowait(("done", empty_result))
                    else:
                        err = last_error or first_error or GeminiNativeError("All Gemini native attempts failed")
                        out_queue.put_nowait(("error", err))

        async def _schedule_hedge() -> None:
            nonlocal hedge_slot_open, hedged, launched_count, terminal_error_sent
            try:
                try:
                    await asyncio.wait_for(early_hedge_event.wait(), timeout=hedge_delay_s)
                except asyncio.TimeoutError:
                    pass
                if suppress_hedge or winner_id is not None or hedge_client is None:
                    hedge_slot_open = False
                    if not terminal_error_sent and winner_id is None and finished_count >= launched_count:
                        terminal_error_sent = True
                        self.last_hedged = hedged
                        self.last_hedge_won = False
                        if empty_result is not None:
                            out_queue.put_nowait(("done", empty_result))
                        else:
                            err = last_error or first_error or GeminiNativeError("Primary Gemini native attempt failed")
                            out_queue.put_nowait(("error", err))
                    return
                hedged = True
                launched_count = 2
                hedge_slot_open = False
                attempt_tasks[1] = asyncio.create_task(_run_attempt(1, hedge_client))
            except asyncio.CancelledError:
                hedge_slot_open = False
                raise

        attempt_tasks[0] = asyncio.create_task(_run_attempt(0, client))
        if can_hedge:
            scheduler_task = asyncio.create_task(_schedule_hedge())

        try:
            while True:
                kind, value = await out_queue.get()
                if kind == "text":
                    yield value
                elif kind == "done":
                    usage, finish_reason, reasoning = value
                    self.last_usage = usage
                    self.last_finish_reason = finish_reason
                    self.last_reasoning_content = reasoning
                    self.last_hedged = hedged
                    self.last_hedge_won = hedge_won
                    return
                elif kind == "error":
                    raise value
        finally:
            if scheduler_task is not None and not scheduler_task.done():
                scheduler_task.cancel()
            for task in attempt_tasks.values():
                if not task.done():
                    task.cancel()
            to_await: list[asyncio.Task[Any]] = list(attempt_tasks.values())
            if scheduler_task is not None:
                to_await.append(scheduler_task)
            if to_await:
                await asyncio.gather(*to_await, return_exceptions=True)

    async def stream_fast_action(
        self,
        messages: list[dict[str, Any]],
        *,
        cfg: Any,
        client: httpx.AsyncClient,
        hedge_client: httpx.AsyncClient | None = None,
        model: str | None = None,
        endpoint_base: str | None = None,
        api_key: str | None = None,
        coord_space: str = "pixel",
        session_id: str | None = None,
        shared_state: dict[str, Any] | None = None,
    ) -> AsyncIterator[str]:
        """Stream non-thought fast action text chunks from ``:streamGenerateContent?alt=sse``."""
        state = self._state(shared_state)
        resolved_model = resolve_model(model if model is not None else getattr(cfg, "model", None))
        resolved_base = endpoint_base if endpoint_base is not None else getattr(cfg, "base_url", None)
        url = build_native_stream_url(resolved_base, resolved_model)
        resolved_key = api_key if api_key is not None else (
            cfg.api_key(endpoint=url) if hasattr(cfg, "api_key") else None
        )
        headers = build_native_headers(resolved_key, session_id=session_id)

        self.last_usage = {}
        self.last_ttft_ms = None
        self.last_hedged = False
        self.last_hedge_won = False
        self.last_finish_reason = None
        self.last_reasoning_content = ""

        retry = bool(getattr(cfg, "gemini_retry_before_output", False)) and not getattr(cfg, "gemini_hedge_enabled", True)
        for attempt in range(4):
            payload = self.build_payload(
                messages,
                cfg=cfg,
                model=resolved_model,
                mode="fast",
                coord_space=coord_space,
                shared_state=state,
            )
            yielded_any = False
            try:
                gen = self._stream_hedged_sse(
                    url=url,
                    headers=headers,
                    payload=payload,
                    client=client,
                    hedge_client=hedge_client,
                    model=resolved_model,
                    mode="fast",
                    cfg=cfg,
                )
                try:
                    async for chunk in gen:
                        yielded_any = True
                        yield chunk
                finally:
                    await gen.aclose()
                if (retry and attempt < 3 and not yielded_any
                        and self.last_finish_reason in (None, "", "STOP")):
                    retry = False
                    continue
                return
            except httpx.TransportError:
                if not retry or yielded_any or attempt == 3:
                    raise
                retry = False
                continue
            except _NonRetryableAttemptError as exc:
                if not yielded_any and attempt < 3 and self._maybe_negotiate_400(
                    exc, payload, model=resolved_model, state=state
                ):
                    continue
                raise

    async def reflect_low_thinking(
        self,
        messages: list[dict[str, Any]],
        *,
        cfg: Any,
        client: httpx.AsyncClient,
        hedge_client: httpx.AsyncClient | None = None,
        model: str | None = None,
        endpoint_base: str | None = None,
        api_key: str | None = None,
        coord_space: str = "pixel",
        response_schema: Any = None,
        session_id: str | None = None,
        shared_state: dict[str, Any] | None = None,
    ) -> LLMCallResult:
        """Run reflection via ``:streamGenerateContent?alt=sse`` so stalled sockets hedge cleanly."""
        state = self._state(shared_state)
        resolved_model = resolve_model(model if model is not None else getattr(cfg, "model", None))
        resolved_base = endpoint_base if endpoint_base is not None else getattr(cfg, "base_url", None)
        url = build_native_stream_url(resolved_base, resolved_model)
        resolved_key = api_key if api_key is not None else (
            cfg.api_key(endpoint=url) if hasattr(cfg, "api_key") else None
        )
        headers = build_native_headers(resolved_key, session_id=session_id)

        self.last_usage = {}
        self.last_ttft_ms = None
        self.last_hedged = False
        self.last_hedge_won = False
        self.last_finish_reason = None
        self.last_reasoning_content = ""

        t0 = time.perf_counter()
        for attempt in range(4):
            payload = self.build_payload(
                messages,
                cfg=cfg,
                model=resolved_model,
                mode="reflect",
                coord_space=coord_space,
                response_schema=response_schema,
                shared_state=state,
            )
            chunks: list[str] = []
            try:
                async for chunk in self._stream_hedged_sse(
                    url=url,
                    headers=headers,
                    payload=payload,
                    client=client,
                    hedge_client=hedge_client,
                    model=resolved_model,
                    mode="reflect",
                    cfg=cfg,
                ):
                    chunks.append(chunk)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                return LLMCallResult(
                    content="".join(chunks).strip(),
                    reasoning_content=self.last_reasoning_content.strip(),
                    elapsed_ms=elapsed_ms,
                    ttft_ms=self.last_ttft_ms,
                    usage=dict(self.last_usage),
                )
            except _NonRetryableAttemptError as exc:
                if not chunks and attempt < 3 and self._maybe_negotiate_400(
                    exc, payload, model=resolved_model, state=state
                ):
                    continue
                raise

        raise GeminiNativeError("Exhausted Gemini native negotiation retries")

    async def prewarm(
        self,
        client: httpx.AsyncClient,
        endpoint_base: str | None = None,
        *,
        api_key: str | None = None,
        timeout_s: float = 5.0,
    ) -> float:
        """Warm the TCP+TLS keep-alive pool with a lightweight GET request; returns elapsed ms."""
        url = _native_url(endpoint_base, "/models", "pageSize", "1")
        headers: dict[str, str] = {"Accept": "application/json"}
        if key := sanitize_api_token(api_key):
            headers["x-goog-api-key"] = key
        t0 = time.perf_counter()
        try:
            resp = await client.get(url, headers=headers, timeout=timeout_s)
            await resp.aclose()
        except httpx.HTTPError:
            pass
        return (time.perf_counter() - t0) * 1000.0
