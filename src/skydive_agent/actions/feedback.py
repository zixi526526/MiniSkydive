"""Bounded, model-directed feedback primitives for isolated viewports.

This module has no OS access. The host must supply a capture function and an
authorization-checked input callback, and cancel on loss of the target.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import Awaitable, Callable

from PIL import Image, ImageChops

from ..types import ActionCommand, ActionResult
from .patch_tracker import PatchTracker
from .visual_trigger import VisualTrigger

_log = logging.getLogger(__name__)


class _Expired(Exception):
    pass


class Feedback:
    """Execute a finite model-specified action, with no persistent key bindings."""

    def __init__(
        self,
        capture: Callable[[], Image.Image | Awaitable[Image.Image]],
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
        completed = []
        outcome = "cancelled"

        async def send(action):
            _log.info(
                "feedback %x attempt %s %s", id(command), action.verb, action.args
            )
            response = await self.perform(action)
            if response.ok:
                completed.append(action.raw)
            else:
                _log.warning("feedback %x failed %s", id(command), action.verb)
            return response

        try:
            try:
                response = await self._execute(command, send, start)
            except _Expired:
                response = ActionResult(
                    command, elapsed_ms=(time.monotonic() - start) * 1000
                )
            outcome = response.error or "ok"
            return response
        except Exception as exc:
            outcome = type(exc).__name__
            raise
        finally:
            _log.log(
                logging.INFO if outcome == "ok" else logging.WARNING,
                "feedback %x %s outcome=%s completed=%s",
                id(command),
                command.verb,
                outcome,
                completed,
            )

    async def _capture(self):
        if inspect.iscoroutinefunction(self.capture):
            return await self.capture()
        frame = await asyncio.to_thread(self.capture)
        return await frame if inspect.isawaitable(frame) else frame

    async def _execute(self, command, send, start):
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

        async def observe(read):
            # Bound reads only. Inputs and cleanup must resolve their ownership.
            timeout = asyncio.timeout(max(0, deadline - time.monotonic()))
            try:
                async with timeout:
                    value = await read()
            except TimeoutError:
                if timeout.expired():
                    raise _Expired from None
                raise
            if time.monotonic() >= deadline:
                raise _Expired
            return value

        async def stopped():
            if time.monotonic() >= deadline:
                return result()
            focused = await observe(self.active)
            if time.monotonic() >= deadline:
                return result()
            return None if focused else result("inactive")

        if stop := await stopped():
            return stop
        if command.verb == "track":
            x, y = a.get("x"), a.get("y")
            if not valid(x) or not valid(y):
                return result("invalid_position")
            # Optionally replay observations collected while the model was deciding.
            # The first frame must be the one whose coordinates the model used.
            previous = self.recent_frames() if self.recent_frames else []
            if self.recent_frames and not previous:
                return result("stale_reference")
            im = previous[0] if previous else await observe(self._capture)
            tracker = PatchTracker()
            if not tracker.start(
                im, round(x * (im.width - 1) / 1000), round(y * (im.height - 1) / 1000)
            ):
                return result("insufficient_texture")
            if previous:
                for frame in [*previous[1:], await observe(self._capture)]:
                    point = tracker.update(frame)
                    if point is None:
                        return result("lost_before_press")
                    x = round(point[0] * 1000 / (im.width - 1))
                    y = round(point[1] * 1000 / (im.height - 1))
            if stop := await stopped():
                return stop
            last = {"x": x, "y": y}
            # Resolve an in-flight press before deciding whether we own a release.
            down = None
            press = asyncio.create_task(
                send(ActionCommand("mouse_down", last, "mouse_down"))
            )
            try:
                try:
                    down = await asyncio.shield(press)
                except asyncio.CancelledError:
                    down = await press
                    raise
                if not down.ok:
                    return result("press_failed")
                error = None
                while time.monotonic() < deadline:
                    await asyncio.sleep(0.025)
                    if stop := await stopped():
                        error = stop.error
                        break
                    point = tracker.update(await observe(self._capture))
                    if stop := await stopped():
                        error = stop.error
                        break
                    if point is None:
                        error = "lost_target"
                        break
                    pos = {
                        "x": round(point[0] * 1000 / (im.width - 1)),
                        "y": round(point[1] * 1000 / (im.height - 1)),
                    }
                    if pos != last:
                        if not (await send(ActionCommand("move", pos, "move"))).ok:
                            error = "move_failed"
                            break
                        last = pos
            except _Expired:
                error = None
            finally:
                if down is not None and down.ok:
                    release = await asyncio.shield(
                        send(ActionCommand("mouse_up", {}, "mouse_up"))
                    )
                    if not release.ok:
                        error = "release_failed"
            return result(error)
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
                if stop := await stopped():
                    return stop
                # Do not catch up missed ticks by issuing a burst of stale events.
                next_at = time.monotonic() + interval / 1000
                if not (
                    await send(ActionCommand("press", {"keys": [key]}, "press " + key))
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
        guard = None
        if "guard" in a:
            region = a["guard"]
            if not (
                isinstance(region, list)
                and len(region) == 3
                and all(valid(v) for v in region)
                and region[2] > 0
            ):
                return result("invalid_guard")
            guard = VisualTrigger(*region)
        count = 0
        ready_at = start
        origin = None
        while time.monotonic() < deadline:
            if stop := await stopped():
                return stop
            image = await observe(self._capture)
            tick = time.monotonic()
            if tick >= deadline:
                break
            if guard and guard.update(image, tick):
                return result("guard_changed")
            # A binding only applies to its original screen, not a later
            # modal or transition. Ignore small local animations.
            view = image.convert("L").resize((48, 27))
            if origin is None:
                origin = view
            else:
                histogram = ImageChops.difference(origin, view).histogram()
                if sum(histogram[24:]) > 0.30 * 48 * 27:
                    return result("scene_changed")
            # Consume every edge, including losers and edges during cooldown.
            # Stable ties follow the model's binding order.
            edges = [
                (key, watch.score)
                for key, watch in watches
                if watch.update(image, tick)
            ]
            if edges and tick >= ready_at:
                key, _ = max(edges, key=lambda edge: edge[1])
                if stop := await stopped():
                    return stop
                if not (
                    await send(ActionCommand("press", {"keys": [key]}, "press " + key))
                ).ok:
                    return result("key_failed")
                count += 1
                if count >= self.max_events:
                    return result()
                ready_at = time.monotonic() + 0.080
            await asyncio.sleep(0.025)
        return result()
