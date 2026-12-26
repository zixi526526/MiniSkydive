import asyncio

import numpy as np
from PIL import Image
import pytest

from skydive_agent.actions.feedback import Feedback
from skydive_agent.types import ActionCommand, ActionResult


async def active():
    return True


@pytest.mark.parametrize(
    "args",
    [
        dict(ms=999999, bindings=[["a", 0, 0, 10]]),
        dict(ms=200, bindings=[["alt+f4", 30, 50, 10]]),
        dict(ms=200, bindings=[["a", -1, 50, 10]]),
        dict(ms=200, bindings=[["a", 1, 1, 20]] * 13),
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
            ActionCommand("cue", dict(ms=180, bindings=[["j", 500, 500, 26]]), "")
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
            f.execute(ActionCommand("track", dict(x=500, y=500, ms=4000), ""))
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

    f = Feedback(lambda: None, send, active, recent_frames=lambda: [])
    assert (
        asyncio.run(
            f.execute(ActionCommand("track", dict(x=200, y=200, ms=200), ""))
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
    res = asyncio.run(f.execute(ActionCommand("track", dict(x=500, y=500, ms=100), "")))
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
            f.execute(ActionCommand("pulse", dict(key=key, interval=150, ms=390), ""))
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
            ActionCommand("cue", dict(ms=500, bindings=[["w", 500, 500, 10]]), "")
        )
    )
    assert result.error == "scene_changed"
