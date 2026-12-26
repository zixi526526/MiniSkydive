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

    def __init__(self, compact: bool = False) -> None:
        self._compact = compact
        self._lock = threading.RLock()
        self._stable_since = 0.0
        self._last_capture = -math.inf
        self._changed = -math.inf
        self._sent = -math.inf
        self._heard = -math.inf
        self._recent: deque[Scene] = deque(maxlen=64)
        self._anchors: list[Scene] = []
        self._size: tuple[int, int] | None = None

    def clear(self) -> None:
        with self._lock:
            self._recent.clear()
            self._anchors.clear()
            self._size = None
            self._last_capture = self._changed = self._sent = self._heard = -math.inf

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
            if at <= self._last_capture:
                return False
            if self._size != image.size:
                self.clear()
                self._size = image.size
            self._last_capture = at
            if not self._recent:
                self._stable_since = at
            else:
                last = self._recent[-1]
                delta = self._distance(scene, last)
                if delta < 0.018:
                    if at - last.at < 2.0:
                        return False
                else:
                    # Heartbeats refresh the sample without restarting the dwell time.
                    if delta >= 0.05:
                        self._changed = at
                        if at - self._stable_since >= 0.7:
                            self._anchors = [
                                a for a in self._anchors
                                if at - a.at <= 120 and self._distance(last, a) > 0.04
                            ]
                            if len(self._anchors) >= 5:
                                self._anchors.pop(1)  # Keep the earliest stage.
                            self._anchors.append(last)
                    self._stable_since = at
            self._recent.append(scene)
            return True

    def select(self, now: float, onsets: Sequence[float] = ()) -> list[Scene]:
        with self._lock:
            frames = [s for s in self._recent if 0 <= now - s.at <= 14]
            anchors = [s for s in self._anchors if 0 <= now - s.at <= 120]
        if not frames:
            return []
        limit = 6 if self._compact else 9
        chosen: list[Scene] = []

        def add(scene: Scene) -> None:
            if len(chosen) < limit and all(
                self._distance(scene, other) >= 0.018 for other in [frames[-1], *chosen]
            ):
                chosen.append(scene)

        # Reserve space for speech context and an older stage before sampling motion.
        for onset in reversed(onsets[-3:]):
            if 0 <= now - onset <= 14:
                prev = next((s for s in reversed(frames) if s.at <= onset), None)
                if prev and onset - prev.at <= 2:
                    add(prev)
        for anchor in reversed(anchors):
            if now - anchor.at > 14:
                add(anchor)
                if any(c is anchor for c in chosen):
                    break
        for scene in reversed(frames[:-1]):
            if len(chosen) == limit:
                break
            if now - scene.at >= 0.22 and all(
                abs(c.at - scene.at) >= 0.54 for c in chosen
            ):
                add(scene)
        for anchor in reversed(anchors):
            add(anchor)
        return sorted(chosen, key=lambda s: s.at)

    def parts(self, now: float, onsets: Sequence[float] = ()) -> list[dict]:
        """Read-only previews precede the unmodified, separately encoded live view."""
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
        with self._lock:
            onset = max(audible, default=-math.inf)
            changed = self._sent < self._changed <= now and now - self._changed <= 14
            if not changed and onset <= self._heard:
                return [live]
            if not 0 <= now - self._last_capture <= 2:
                return [live]
            frames = self.select(now, audible)
            self._heard = max(self._heard, onset)
            if changed:
                self._sent = self._changed
            if not frames:
                return [live]
        cols = min(3, math.ceil(math.sqrt(len(frames))))
        rows = math.ceil(len(frames) / cols)
        cell_w, cell_h = (240, 135) if self._compact else (320, 180)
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
        fmt = "WEBP" if self._compact else "JPEG"
        sheet.save(out, format=fmt, quality=55 if self._compact else 76)
        return [
            {
                "text": "Earlier screens in capture order, in seconds on the audio clock. Reference only."
            },
            {
                "inlineData": {
                    "mimeType": f"image/{fmt.lower()}",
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
        self._origin: float | None = None
        self._samples = 0
        self._last_sound = -math.inf
        self._times: deque[float] = deque(maxlen=24)
        self._lock = threading.Lock()

    def push(self, pcm: bytes, end_s: float) -> None:
        if not pcm or len(pcm) % 2 or not math.isfinite(end_s):
            raise ValueError("Expected a complete PCM16 block and a finite end time")
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        with self._lock:
            start = end_s - len(samples) / 16000
            # Anchor to session time once. Only a substantial forward gap
            # indicates a discontinuity in the otherwise contiguous PCM stream.
            if self._origin is None:
                self._origin = start
            gap = start - (self._origin + self._samples / 16000)
            if gap >= 0.38:
                self._samples += round(gap * 16000)
            for i in range(0, len(samples), 320):
                block = samples[i : i + 320]
                if float(np.mean(block * block)) < self.threshold**2:
                    continue
                index = self._samples + i
                if index - self._last_sound >= round(self.quiet_s * 16000):
                    self._times.append(max(0.0, self._origin + index / 16000))
                self._last_sound = index + len(block)
            self._samples += len(samples)

    def recent(self) -> tuple[float, ...]:
        with self._lock:
            return tuple(self._times)
