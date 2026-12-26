import asyncio

import numpy as np
import pytest
from PIL import Image

from skydive_agent.actions.feedback import Feedback
from skydive_agent.types import ActionCommand, ActionResult


async def active():
    return True


@pytest.mark.parametrize(
    "args",
    [
        {"ms": 999999, "bindings": [["a", 0, 0, 10]]},
        {"ms": 200, "bindings": [["alt+f4", 30, 50, 10]]},
        {"ms": 200, "bindings": [["a", -1, 50, 10]]},
        {"ms": 200, "bindings": [["a", 1, 1, 20]] * 13},
    ],
)
def test_refuse_invalid_cue_before_capture(args):
    def fail(*_args):
        raise AssertionError("no input permitted")

    command = ActionCommand("cue", args, "")
    assert not asyncio.run(Feedback(fail, fail, active).execute(command)).ok


def test_edge_event_is_not_repeated():
    frames = [Image.new("RGB", (128, 128), "black") for _ in range(2)]
    frames[1].paste("white", (55, 55, 73, 73))
    keys = []

    async def send(cmd):
        keys.append(cmd.args["keys"][0])
        return ActionResult(cmd)

    f = Feedback(lambda: frames.pop(0) if len(frames) > 1 else frames[0], send, active)
    assert asyncio.run(
        f.execute(
            ActionCommand("cue", {"ms": 180, "bindings": [["j", 500, 500, 26]]}, "")
        )
    ).ok
    assert keys == ["j"]


def test_release_on_cancellation():
    img = Image.fromarray(
        np.random.default_rng(5).integers(0, 256, (128, 128, 3), dtype=np.uint8)
    )
    actions = []

    async def exercise():
        down = asyncio.Event()

        async def send(cmd):
            actions.append(cmd.verb)
            down.set()
            return ActionResult(cmd)

        f = Feedback(lambda: img, send, active)
        job = asyncio.create_task(
            f.execute(ActionCommand("track", {"x": 500, "y": 500, "ms": 4000}, ""))
        )
        await asyncio.wait_for(down.wait(), 0.5)
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job

    asyncio.run(exercise())
    assert actions == ["mouse_down", "mouse_up"]


def test_stale_tracking_observation_never_presses():
    async def send(cmd):
        raise AssertionError("must not touch the mouse")

    f = Feedback(lambda: None, send, active, recent_frames=list)
    assert (
        asyncio.run(
            f.execute(ActionCommand("track", {"x": 200, "y": 200, "ms": 200}, ""))
        ).error
        == "stale_reference"
    )


def test_track_catches_up_before_pressing():
    view = Image.fromarray(
        np.random.default_rng(432).integers(0, 256, (160, 200, 3), dtype=np.uint8)
    )
    frames = [
        view.transform(view.size, Image.Transform.AFFINE, (1, 0, -i * 10, 0, 1, 0))
        for i in range(4)
    ]
    actions = []

    async def send(cmd):
        actions.append(cmd)
        return ActionResult(cmd)

    f = Feedback(lambda: frames[-1], send, active, recent_frames=lambda: frames[:-1])
    res = asyncio.run(
        f.execute(ActionCommand("track", {"x": 500, "y": 500, "ms": 100}, ""))
    )
    assert res.ok
    assert actions[0].verb == "mouse_down" and 645 < actions[0].args["x"] < 660
    assert actions[-1].verb == "mouse_up"


def test_pulse_rechecks_focus_and_rejects_shortcuts():
    keys = []

    async def focused():
        return not keys

    async def send(cmd):
        keys.append(cmd.args["keys"][0])
        return ActionResult(cmd)

    f = Feedback(lambda: None, send, focused)

    def run(key):
        return asyncio.run(
            f.execute(
                ActionCommand("pulse", {"key": key, "interval": 150, "ms": 390}, "")
            )
        )

    assert run("ctrl+w").error == "invalid_pulse" and not keys
    assert run("a").error == "inactive" and keys == ["a"]


def test_cue_expires_on_scene_transition():
    frames = iter([Image.new("RGB", (100, 100), c) for c in ("black", "white")])

    async def forbid(cmd):
        raise AssertionError("scene-wide changes must not trigger a binding")

    feedback = Feedback(lambda: next(frames), forbid, active)
    result = asyncio.run(
        feedback.execute(
            ActionCommand("cue", {"ms": 500, "bindings": [["w", 500, 500, 10]]}, "")
        )
    )
    assert result.error == "scene_changed"


def cue(**kwargs):
    return ActionCommand(
        "cue", {"ms": 200, "bindings": [["a", 500, 500, 40]], **kwargs}, ""
    )


@pytest.mark.parametrize(
    "guard", [None, [1, 2], [True, 0, 10], [0, 0, 0], [0, 0, 1001]]
)
def test_invalid_guard(guard):
    def forbid(*args):
        pytest.fail("invalid guard reached capture or input")

    assert (
        asyncio.run(Feedback(forbid, forbid, active).execute(cue(guard=guard))).error
        == "invalid_guard"
    )


def test_guard_stops_before_simultaneous_edge():
    first = Image.new("RGB", (100, 100))
    changed = first.copy()
    changed.paste("red", (0, 0, 10, 10))
    changed.paste("white", (45, 45, 55, 55))
    frames = iter([first, changed])

    async def capture():
        return next(frames)

    async def forbid(cmd):
        pytest.fail("guard must win")

    assert (
        asyncio.run(
            Feedback(capture, forbid, active).execute(cue(guard=[0, 0, 100]))
        ).error
        == "guard_changed"
    )


def test_strongest_edge_and_cross_key_cooldown():
    first = Image.new("L", (100, 100))
    second = first.copy()
    second.paste(255, (48, 46, 56, 54))
    third = second.copy()
    third.paste(255, (56, 46, 64, 54))
    frames = iter([first, second])
    keys = []

    async def send(cmd):
        keys.extend(cmd.args["keys"])
        return ActionResult(cmd)

    f = Feedback(lambda: next(frames, third), send, active)
    command = cue(
        bindings=[["a", 460, 500, 40], ["b", 520, 500, 40], ["c", 600, 500, 40]]
    )
    assert asyncio.run(f.execute(command)).ok
    assert keys == ["b"]


def test_async_capture_deadline_is_normal():
    async def capture():
        await asyncio.Event().wait()

    async def forbid(cmd):
        pytest.fail("expired")

    async def exercise():
        return await asyncio.wait_for(
            Feedback(capture, forbid, active).execute(cue(ms=50)), 0.5
        )

    assert asyncio.run(exercise()).ok


def test_sync_capture_off_loop_and_cancel():
    import threading

    ready = threading.Event()

    async def exercise():
        loop = asyncio.get_running_loop()
        entered = asyncio.Event()

        def capture():
            loop.call_soon_threadsafe(entered.set)
            assert ready.wait(1)
            return Image.new("L", (100, 100))

        task = asyncio.create_task(Feedback(capture, None, active).execute(cue()))
        try:
            await asyncio.wait_for(entered.wait(), 0.5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            ready.set()

    asyncio.run(exercise())


@pytest.mark.parametrize("accepted", [True, False])
def test_cancel_during_press_only_releases_owned_button(accepted):
    img = Image.fromarray(
        np.random.default_rng(3).integers(0, 256, (128, 128), dtype=np.uint8)
    )
    actions = []

    async def exercise():
        started = asyncio.Event()
        finish = asyncio.Event()

        async def send(cmd):
            actions.append(cmd.verb)
            started.set()
            await finish.wait()
            return ActionResult(cmd, ok=accepted)

        job = asyncio.create_task(
            Feedback(lambda: img, send, active).execute(
                ActionCommand("track", {"x": 500, "y": 500, "ms": 500}, "")
            )
        )
        await asyncio.wait_for(started.wait(), 0.5)
        job.cancel()
        finish.set()
        with pytest.raises(asyncio.CancelledError):
            await job

    asyncio.run(exercise())
    assert actions == (["mouse_down", "mouse_up"] if accepted else ["mouse_down"])


def test_track_exception_releases_and_audits_partial_actions(caplog):
    img = Image.fromarray(
        np.random.default_rng(3).integers(0, 256, (128, 128), dtype=np.uint8)
    )
    actions = []

    async def capture():
        if actions:
            raise RuntimeError("capture failed")
        return img

    async def send(cmd):
        actions.append(cmd.verb)
        return ActionResult(cmd)

    with pytest.raises(RuntimeError):
        asyncio.run(
            Feedback(capture, send, active).execute(
                ActionCommand("track", {"x": 500, "y": 500, "ms": 500}, "")
            )
        )
    assert actions == ["mouse_down", "mouse_up"]
    assert "outcome=RuntimeError" in caplog.text
    assert "completed=['mouse_down', 'mouse_up']" in caplog.text


def test_track_releases_when_capture_stalls():
    actions = []

    async def capture():
        if actions:
            await asyncio.Event().wait()
        return Image.fromarray(
            np.random.default_rng(3).integers(0, 256, (128, 128), dtype=np.uint8)
        )

    async def send(cmd):
        actions.append(cmd.verb)
        return ActionResult(cmd)

    async def exercise():
        command = ActionCommand("track", {"x": 500, "y": 500, "ms": 100}, "")
        return await asyncio.wait_for(
            Feedback(capture, send, active).execute(command), 0.5
        )

    assert asyncio.run(exercise()).ok
    assert actions == ["mouse_down", "mouse_up"]
