"""Bounded, model-directed feedback primitives for isolated viewports.

This module has no OS access. The host must supply a capture function and an
authorization-checked input callback, and cancel on loss of the target.
"""

from __future__ import annotations

import asyncio
import time
from typing import Awaitable, Callable

from PIL import Image, ImageChops

from ..types import ActionCommand, ActionResult
from .patch_tracker import PatchTracker
from .visual_trigger import VisualTrigger


class Feedback:
    """Execute a finite model-specified action, with no persistent key bindings."""

    def __init__(
        self,
        capture: Callable[[], Image.Image],
        perform: Callable[[ActionCommand], Awaitable[ActionResult]],
        active: Callable[[], Awaitable[bool]],
        *,
        recent_frames: Callable[[], list[Image.Image]] | None = None,
        max_cue_ms: int = 4000,
        max_events: int = 12,
    ) -> None:
        if type(max_cue_ms) is not int or not 50 <= max_cue_ms <= 30000:
            raise ValueError("invalid cue duration")
        if type(max_events) is not int or not 1 <= max_events <= 64:
            raise ValueError("invalid event cap")
        self.max_cue_ms = max_cue_ms
        self.max_events = max_events
        self.capture = capture
        self.perform = perform
        self.active = active
        self.recent_frames = recent_frames

    async def execute(self, command: ActionCommand) -> ActionResult:
        start = time.monotonic()
        a = command.args
        duration = a.get("ms")

        def result(error=None):
            return ActionResult(
                command,
                ok=error is None,
                error=error,
                elapsed_ms=(time.monotonic() - start) * 1000,
            )

        limit_ms = self.max_cue_ms if command.verb == "cue" else 4000
        if type(duration) is not int or not 50 <= duration <= limit_ms:
            return result("invalid_duration")
        deadline = start + duration / 1000

        def valid(n):
            return type(n) is int and 0 <= n <= 1000

        if not await self.active():
            return result("inactive")
        if command.verb == "track":
            x, y = a.get("x"), a.get("y")
            if not valid(x) or not valid(y):
                return result("invalid_position")
            # Optionally replay observations collected while the model was deciding.
            # The first frame must be the one whose coordinates the model used.
            previous = self.recent_frames() if self.recent_frames else []
            if self.recent_frames and not previous:
                return result("stale_reference")
            im = previous[0] if previous else self.capture()
            tracker = PatchTracker()
            if not tracker.start(
                im, round(x * (im.width - 1) / 1000), round(y * (im.height - 1) / 1000)
            ):
                return result("insufficient_texture")
            if previous:
                for frame in [*previous[1:], self.capture()]:
                    point = tracker.update(frame)
                    if point is None:
                        return result("lost_before_press")
                    x = round(point[0] * 1000 / (im.width - 1))
                    y = round(point[1] * 1000 / (im.height - 1))
            if not await self.active() or time.monotonic() >= deadline:
                return result("inactive")
            last = dict(x=x, y=y)
            try:
                if not (
                    await self.perform(ActionCommand("mouse_down", last, "mouse_down"))
                ).ok:
                    return result("press_failed")
                while time.monotonic() < deadline:
                    await asyncio.sleep(0.025)
                    if not await self.active():
                        return result("inactive")
                    point = tracker.update(self.capture())
                    if point is None:
                        return result("lost_target")
                    if time.monotonic() >= deadline:
                        break
                    pos = dict(
                        x=round(point[0] * 1000 / (im.width - 1)),
                        y=round(point[1] * 1000 / (im.height - 1)),
                    )
                    if pos != last:
                        if not (
                            await self.perform(ActionCommand("move", pos, "move"))
                        ).ok:
                            return result("move_failed")
                        last = pos
            finally:
                # Release in place, including cancellation and focus loss.
                release = await self.perform(ActionCommand("mouse_up", {}, "mouse_up"))
            return result(None if release.ok else "release_failed")
        if command.verb == "pulse":
            key, interval = a.get("key"), a.get("interval")
            if (
                not isinstance(key, str)
                or not (
                    key in ("space", "enter")
                    or (
                        len(key) == 1 and key in "abcdefghijklmnopqrstuvwxyz;0123456789"
                    )
                )
                or type(interval) is not int
                or not 150 <= interval <= duration
            ):
                return result("invalid_pulse")
            next_at = start
            for _ in range(min(8, self.max_events)):
                if next_at >= deadline:
                    break
                await asyncio.sleep(max(0, next_at - time.monotonic()))
                if not await self.active() or time.monotonic() >= deadline:
                    return result("inactive")
                # Do not catch up missed ticks by issuing a burst of stale events.
                next_at = time.monotonic() + interval / 1000
                if not (
                    await self.perform(
                        ActionCommand("press", dict(keys=[key]), "press " + key)
                    )
                ).ok:
                    return result("key_failed")
            return result()
        if command.verb != "cue":
            return result("unsupported")
        specs = a.get("bindings")
        if not isinstance(specs, list) or not 1 <= len(specs) <= 12:
            return result("invalid_bindings")
        watches = []
        for spec in specs:
            if not isinstance(spec, list) or len(spec) != 4:
                return result("invalid_binding")
            key, x, y, r = spec
            if not (
                isinstance(key, str)
                and (
                    key == "space"
                    or (
                        len(key) == 1 and key in "abcdefghijklmnopqrstuvwxyz;0123456789"
                    )
                )
                and valid(x)
                and valid(y)
                and valid(r)
                and 4 <= r <= 80
            ):
                return result("invalid_binding")
            watches.append((key, VisualTrigger(x, y, r)))
        count = 0
        origin = None
        while time.monotonic() < deadline:
            if not await self.active():
                return result("inactive")
            image = self.capture()
            # A binding only applies to its original screen, not a later
            # modal or transition. Ignore small local animations.
            view = image.convert("L").resize((48, 27))
            if origin is None:
                origin = view
            else:
                histogram = ImageChops.difference(origin, view).histogram()
                if sum(histogram[24:]) > 0.30 * 48 * 27:
                    return result("scene_changed")
            tick = time.monotonic()
            for key, watch in watches:
                if watch.update(image, tick):
                    if time.monotonic() >= deadline or not await self.active():
                        return result("inactive")
                    if not (
                        await self.perform(
                            ActionCommand("press", dict(keys=[key]), "press " + key)
                        )
                    ).ok:
                        return result("key_failed")
                    count += 1
                    if count >= self.max_events:
                        return result()
            await asyncio.sleep(0.025)
        return result()
