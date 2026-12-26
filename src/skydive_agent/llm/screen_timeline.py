"""Opt-in, in-memory visual history for a single live task.

Input screenshots must come from the same authorized viewport as the live
frame. Timestamps are seconds relative to a shared audio/video clock.
"""

from __future__ import annotations

import base64
import io
import math
import threading
from collections import deque
from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class Scene:
    at: float
    image: Image.Image
    signature: np.ndarray


class ScreenTimeline:
    """Keep stable scene changes and recent snapshots, never full-size frames."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._recent: deque[Scene] = deque(maxlen=64)
        self._anchors: list[Scene] = []
        self._size: tuple[int, int] | None = None

    def clear(self) -> None:
        with self._lock:
            self._recent.clear()
            self._anchors.clear()
            self._size = None

    @staticmethod
    def _distance(left: Scene, right: Scene) -> float:
        # Count changed cells, discount small cursor and compression noise.
        diff = np.abs(left.signature - right.signature)
        return float(np.mean(np.max(diff, axis=2) > 23))

    def observe(self, image: Image.Image, at: float) -> bool:
        if not math.isfinite(at) or at < 0:
            raise ValueError("Invalid capture time")
        thumb = image.copy()
        thumb.thumbnail((384, 216), Image.Resampling.BILINEAR)
        thumb = thumb.convert("RGB")
        scene = Scene(at, thumb, np.asarray(thumb.resize((48, 27)), dtype=np.int16))
        with self._lock:
            if self._size != image.size:
                self._size = image.size
                self._anchors.clear()
                self._recent.clear()
            if self._recent:
                last = self._recent[-1]
                if at <= last.at:
                    return False
                delta = self._distance(scene, last)
                if delta < 0.018 and at - last.at < 2.0:
                    return False
                # Retain representative stable views for cross-stage recall.
                if at - last.at >= 0.7 and delta >= 0.05:
                    if all(self._distance(last, a) > 0.04 for a in self._anchors):
                        self._anchors.append(last)
                        if len(self._anchors) > 5:
                            self._anchors.pop(0)
            self._recent.append(scene)
            return True

    def select(self, now: float, onsets: Sequence[float] = ()) -> list[Scene]:
        with self._lock:
            frames = [s for s in self._recent if 0 <= now - s.at <= 14]
            anchors = [s for s in self._anchors if 0 <= now - s.at <= 120]
        if not frames:
            return []
        chosen = []
        for s in reversed(frames[:-1]):
            if now - s.at < 0.22 or (chosen and chosen[-1].at - s.at < 0.54):
                continue
            if self._distance(s, frames[-1]) < 0.018:
                continue
            if chosen and self._distance(s, chosen[-1]) < 0.018:
                continue
            chosen.append(s)
            if len(chosen) == 8:
                break
        # An onset often falls inside an otherwise unremarkable static view.
        # Prefer that view to a later animation frame, without using future pixels.
        for onset in reversed(onsets[-3:]):
            if not 0 <= now - onset <= 14:
                continue
            prev = next((s for s in reversed(frames) if s.at <= onset), None)
            if (
                prev is None
                or onset - prev.at > 2.0
                or any(s.at == prev.at for s in chosen)
            ):
                continue
            if len(chosen) >= 8:
                chosen.pop(
                    min(range(len(chosen)), key=lambda i: abs(chosen[i].at - prev.at))
                )
            chosen.append(prev)
        for s in reversed(anchors):
            if all(abs(s.at - c.at) >= 0.45 for c in chosen):
                chosen.append(s)
            if len(chosen) == 9:
                break
        return sorted(chosen, key=lambda s: s.at)

    def parts(self, now: float, onsets: Sequence[float] = ()) -> list[dict]:
        """Read-only previews precede the unmodified, separately encoded live view."""
        frames = self.select(now, onsets)
        live = {
            "text": f"Live screen at {now:.2f}s. Use only this final image for coordinates."
        }
        audible = [t for t in onsets[-5:] if 0 <= now - t <= 14]
        if audible:
            live["text"] = (
                "Recent audio onsets (s): "
                + ", ".join(f"{t:.2f}" for t in audible)
                + ". "
                + live["text"]
            )
        if not frames:
            return [live]
        cols = min(3, math.ceil(math.sqrt(len(frames))))
        rows = math.ceil(len(frames) / cols)
        cell_w, cell_h = 320, 180
        sheet = Image.new("RGB", (cols * cell_w, rows * (cell_h + 22)), "#151820")
        draw = ImageDraw.Draw(sheet)
        try:
            font = ImageFont.load_default(size=16)
        except TypeError:  # Pillow 10.0
            font = ImageFont.load_default()
        for i, s in enumerate(frames):
            x, y = (i % cols) * cell_w, (i // cols) * (cell_h + 22)
            tile = s.image.copy()
            tile.thumbnail((cell_w - 2, cell_h))
            sheet.paste(tile, (x + (cell_w - tile.width) // 2, y + 22))
            draw.text((x + 5, y + 1), f"{s.at:.2f}s", fill="white", font=font)
        out = io.BytesIO()
        sheet.save(out, format="JPEG", quality=76)
        return [
            {
                "text": "Earlier screens in capture order, in seconds on the audio clock. Reference only."
            },
            {
                "inlineData": {
                    "mimeType": "image/jpeg",
                    "data": base64.b64encode(out.getvalue()).decode(),
                }
            },
            live,
        ]


class AudioOnsets:
    """Detect energy onsets in successive signed, mono 16 kHz PCM chunks.

    This is a timing cue, not a speech classifier. No audio is stored.
    """

    def __init__(self, threshold: float = 350, quiet_s: float = 0.38):
        if not (0 < threshold <= 32768 and 0 <= quiet_s <= 5):
            raise ValueError("Invalid onset detector parameters")
        self.threshold = threshold
        self.quiet_s = quiet_s
        self._last_sound = -math.inf
        self._times: deque[float] = deque(maxlen=24)
        self._lock = threading.Lock()

    def push(self, pcm: bytes, end_s: float) -> None:
        if not pcm or len(pcm) % 2 or not math.isfinite(end_s):
            raise ValueError("Expected a complete PCM16 block and a finite end time")
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        with self._lock:
            for i in range(0, len(samples), 320):
                block = samples[i : i + 320]
                at = end_s - (len(samples) - i) / 16000
                if (
                    at < self._last_sound
                    or float(np.mean(block * block)) < self.threshold**2
                ):
                    continue
                if at - self._last_sound >= self.quiet_s:
                    self._times.append(max(0.0, at))
                self._last_sound = at + len(block) / 16000

    def recent(self) -> tuple[float, ...]:
        with self._lock:
            return tuple(self._times)
