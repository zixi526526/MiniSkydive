"""Core types and strict schemas for skydive-agent."""
from __future__ import annotations

import base64
import io
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


def format_ts(ts: float | None = None) -> str:
    dt = datetime.fromtimestamp(ts if ts is not None else time.time())
    return dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


@dataclass(frozen=True)
class ScreenFrame:
    """One captured desktop screenshot with exact timestamp and optional persisted path."""

    jpeg_bytes: bytes
    width: int
    height: int
    seq: int = 0
    ts: float = field(default_factory=time.time)
    mime_type: str = "image/jpeg"
    saved_path: str | None = None
    display_bounds: tuple[int, int, int, int] | None = None
    display_id: str | int | None = None

    @property
    def ts_str(self) -> str:
        return format_ts(self.ts)

    def data_url(self) -> str:
        cached = self.__dict__.get("_cached_data_url")
        if cached is None:
            b64 = base64.b64encode(self.jpeg_bytes).decode("ascii")
            cached = f"data:{self.mime_type};base64,{b64}"
            try:
                object.__setattr__(self, "_cached_data_url", cached)
            except (AttributeError, TypeError):
                pass
        return cached

    def thumb_gray_64x36(self) -> Any:
        if "_cached_thumb_64x36" not in self.__dict__:
            try:
                import numpy as np
                from PIL import Image

                with Image.open(io.BytesIO(self.jpeg_bytes)) as image:
                    image.draft("L", (64, 36))
                    thumb = np.asarray(image.convert("L").resize((64, 36)), dtype=np.int16)
                    thumb.setflags(write=False)
            except Exception:
                thumb = None
            object.__setattr__(self, "_cached_thumb_64x36", thumb)
        return self.__dict__["_cached_thumb_64x36"]

    def downscale_cached(self, max_edge: int, jpeg_quality: int = 65) -> ScreenFrame:
        if max_edge <= 0 or max(self.width, self.height) <= max_edge:
            return self
        cache = self.__dict__.setdefault("_downscale_cache", {})
        key = (max_edge, jpeg_quality)
        if key in cache:
            return cache[key]
        try:
            from PIL import Image

            with Image.open(io.BytesIO(self.jpeg_bytes)) as image:
                scale = max_edge / max(image.size)
                if scale >= 1:
                    return self
                size = tuple(max(1, int(n * scale)) for n in image.size)
                resized = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                resized.save(buf, format="JPEG", quality=jpeg_quality)
        except Exception:
            return self
        result = ScreenFrame(
            buf.getvalue(),
            *size,
            seq=self.seq,
            ts=self.ts,
            display_bounds=self.display_bounds,
            display_id=self.display_id,
        )
        if len(cache) >= 2:
            cache.pop(next(iter(cache)))
        cache[key] = result
        return result

    def estimate_image_tokens(self, default_tokens: int = 900) -> int:
        if self.width > 0 and self.height > 0:
            return max(512, min(1600, (self.width * self.height) // 600))
        return default_tokens


def masked_frame_diff(
    prev: ScreenFrame | None,
    curr: ScreenFrame,
    *,
    roi_norm: tuple[float, float, float, float] | None = None,
    threshold: int = 15,
) -> float:
    """Return changed fraction, treating missing or unreadable frames as new."""
    if prev is None:
        return 1.0
    a, b = prev.thumb_gray_64x36(), curr.thumb_gray_64x36()
    if a is None or b is None:
        return 1.0
    x0, y0, x1, y1 = 0, 1, 64, 36
    if roi_norm is not None:
        cx, cy, hw, hh = roi_norm
        x0, x1 = max(0, int((cx - hw) * 64)), min(64, int((cx + hw) * 64))
        y0, y1 = max(1, int((cy - hh) * 36)), min(36, int((cy + hh) * 36))
    if x0 >= x1 or y0 >= y1:
        return 0.0
    delta = a[y0:y1, x0:x1] - b[y0:y1, x0:x1]
    return float((abs(delta) >= threshold).mean())


@dataclass(frozen=True)
class ActionCommand:
    verb: str
    args: dict[str, Any]
    raw: str
    emitted_at: float = field(default_factory=time.time)


@dataclass(frozen=True)
class ActionResult:
    command: ActionCommand
    ok: bool = True
    error: str | None = None
    elapsed_ms: float = 0.0
    simulated: bool = False
    finished_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw": self.command.raw,
            "verb": self.command.verb,
            "args": self.command.args,
            "ok": self.ok,
            "error": self.error,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "simulated": self.simulated,
            "ts": format_ts(self.finished_at),
        }


class ReflectionDecision(BaseModel):
    """Strict 3-key JSON output produced by the post-action low-thinking reflection call."""

    task_completed: bool = Field(description="True if the user's goal is completely done.")
    should_continue: bool = Field(description="True if another fast-action step is needed.")
    next_action_plan: str = Field(
        default="",
        description="Concrete next-step plan (including any user-facing `say` reply) when should_continue is true; empty when complete.",
    )


@dataclass(frozen=True)
class EngineEvent:
    type: Literal[
        "vad.speech_start",
        "vad.speech_end",
        "asr.partial",
        "asr.final",
        "frame.captured",
        "input.accepted",
        "task.started",
        "action.emit",
        "action.result",
        "assistant.reply",
        "reflection.json",
        "history.recalled",
        "bash.result",
        "context.stats",
        "context.prefilled",
        "task.completed",
        "task.stopped",
        "error",
    ]
    data: dict[str, Any]
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "ts": format_ts(self.ts), "data": self.data}
