import asyncio
import subprocess
import threading
from unittest.mock import AsyncMock, Mock, call

import pytest

from skydive_agent.actions import linux_executor as linux
from skydive_agent.actions.parser import parse_action_line
from skydive_agent.types import ScreenFrame


@pytest.fixture
def inputs(monkeypatch):
    events = []
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    monkeypatch.setattr(linux.time, "sleep", events.append)

    def runner(argv, stdin):
        events.append(" ".join(argv))
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    def run(line, **timing):
        executor = linux.LinuxExecutor(
            runner=runner, bounds_provider=lambda: (10, 20, 200, 100), **timing
        )
        frame = ScreenFrame(jpeg_bytes=b"x", width=100, height=50, seq=1)
        return asyncio.run(executor.execute(parse_action_line(line), frame))

    return events, run


def test_default_drag_and_press_are_batched(inputs):
    events, run = inputs
    assert run("drag 0 0 60 30").ok
    assert run("press right").ok
    drag, press = events
    assert drag.count("mousemove") == 13
    assert drag.endswith("mousemove 130 80 mouseup 1")
    assert press == "xdotool key --clearmodifiers Right"


def test_drag_pauses_before_motion_and_release(inputs):
    events, run = inputs
    assert run("drag 0 0 60 30", drag_step_ms=16).ok
    expected = ["xdotool mousemove 10 20 mousedown 1", "sleep 0.016"]
    for i in range(1, 13):
        expected.extend([f"mousemove {10 + 10 * i} {20 + 5 * i}", "sleep 0.016"])
    assert events == [" ".join([*expected, "mouseup 1"])]


def test_only_single_key_is_held(inputs):
    events, run = inputs
    for line in ("press right", "press cmd+l", "click 5 5"):
        assert run(line, drag_step_ms=16, key_hold_ms=60).ok
    assert events == [
        "xdotool keydown --clearmodifiers Right",
        0.060,
        "xdotool keyup Right",
        "xdotool key --clearmodifiers ctrl+l",
        "xdotool mousemove 20 30 click 1",
    ]


@pytest.mark.parametrize(
    "line,release",
    [
        ("drag 0 0 60 30", "xdotool mouseup 1"),
        ("press right", "xdotool keyup Right"),
    ],
)
def test_interrupted_wait_releases_input(inputs, monkeypatch, line, release):
    events, run = inputs

    def interrupt(seconds):
        raise RuntimeError("interrupted")

    if line.startswith("drag"):
        original = linux.LinuxExecutor._run_cmd

        def fail_drag(self, argv, **kwargs):
            if "mousedown" in argv:
                interrupt(0)
            return original(self, argv, **kwargs)

        monkeypatch.setattr(linux.LinuxExecutor, "_run_cmd", fail_drag)
    else:
        monkeypatch.setattr(linux.time, "sleep", interrupt)
    result = run(line, drag_step_ms=16, key_hold_ms=60)
    assert not result.ok and result.error == "interrupted"
    assert events[-1] == release


@pytest.mark.parametrize(
    "options", [{"drag_step_ms": -1}, {"key_hold_ms": 1001}, {"drag_step_ms": 1.5}]
)
def test_invalid_timing(options):
    with pytest.raises(ValueError):
        linux.LinuxExecutor(**options)


def test_xtest_releases_after_interrupted_hold(monkeypatch):
    backend = linux._XTestFallback.__new__(linux._XTestFallback)
    backend._x11 = Mock()
    backend._x11.XOpenDisplay.return_value = 1
    backend._x11.XKeysymToKeycode.return_value = 42
    backend._xtst = Mock()
    sleep = Mock(side_effect=RuntimeError("interrupted"))
    monkeypatch.setattr(linux.time, "sleep", sleep)

    with pytest.raises(RuntimeError, match="interrupted"):
        backend.press_keys(["Right"], hold_ms=60)
    sleep.assert_called_once_with(0.060)
    assert backend._xtst.XTestFakeKeyEvent.call_args_list == [
        call(1, 42, 1, 0),
        call(1, 42, 0, 0),
    ]
    backend._x11.XCloseDisplay.assert_called_once_with(1)


@pytest.fixture
def keyboard(monkeypatch):
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    runner = Mock(return_value=subprocess.CompletedProcess([], 0))
    return linux.LinuxExecutor(runner=runner), runner


@pytest.mark.parametrize("key,name", [("A", "a"), ("7", "7"), ("right", "Right"), ("space", "space")])
def test_hold_success(keyboard, key, name):
    executor, runner = keyboard
    assert asyncio.run(executor.hold_key(key, 50, AsyncMock(return_value=True)))
    assert runner.call_args_list == [
        call(["xdotool", "keydown", name], None),
        call(["xdotool", "keyup", name], None),
    ]


@pytest.mark.parametrize("key,ms", [
    ("ctrl+a", 50), ("Shift", 50), ("Alt", 50), ("Escape", 50), ("é", 50),
    (None, 50), ("a", 49), ("a", 1201), ("a", 50.0), ("a", True),
])
def test_hold_invalid(keyboard, key, ms):
    executor, runner = keyboard
    active = AsyncMock(return_value=True)
    assert not asyncio.run(executor.hold_key(key, ms, active))
    active.assert_not_called()
    runner.assert_not_called()


def test_hold_unavailable(keyboard, monkeypatch):
    executor, runner = keyboard
    active = AsyncMock(return_value=True)
    assert not asyncio.run(executor.hold_key("a", 50, AsyncMock(return_value=False)))
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    assert not asyncio.run(executor.hold_key("a", 50, active))
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    monkeypatch.setattr(executor, "_has_tool", lambda name: False)
    assert not asyncio.run(executor.hold_key("a", 50, active))
    runner.assert_not_called()


@pytest.mark.parametrize("outcome", [False, RuntimeError("focus")])
def test_hold_focus_loss(keyboard, outcome):
    executor, runner = keyboard
    active = AsyncMock(side_effect=[True, outcome])
    assert not asyncio.run(executor.hold_key("w", 1200, active))
    assert runner.call_args == call(["xdotool", "keyup", "w"], None)


@pytest.mark.parametrize("failure", [OSError(), subprocess.CompletedProcess([], 1)])
@pytest.mark.parametrize("index", [0, 1])
def test_hold_command_failure(keyboard, failure, index):
    executor, runner = keyboard
    results = [runner.return_value] * 2
    results[index] = failure
    runner.side_effect = results
    assert not asyncio.run(executor.hold_key("s", 50, AsyncMock(return_value=True)))
    assert runner.call_args == call(["xdotool", "keyup", "s"], None)


def test_cancel_during_keydown(keyboard):
    executor, runner = keyboard
    finished = []

    async def scenario():
        started = asyncio.Event()
        proceed = threading.Event()
        loop = asyncio.get_running_loop()

        def command(argv, stdin):
            if argv[1] == "keydown":
                loop.call_soon_threadsafe(started.set)
                assert proceed.wait(2)
            finished.append(argv[1])
            return runner.return_value

        runner.side_effect = command
        task = asyncio.create_task(executor.hold_key("a", 1200, AsyncMock(return_value=True)))
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        await asyncio.sleep(0)
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished == ["keydown", "keyup"]

    asyncio.run(scenario())


def test_cancel_while_polling(keyboard):
    executor, runner = keyboard

    async def scenario():
        polling = asyncio.Event()

        async def active():
            if runner.called:
                polling.set()
                await asyncio.Event().wait()
            return True

        task = asyncio.create_task(executor.hold_key("w", 1200, active))
        await asyncio.wait_for(polling.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert runner.call_args == call(["xdotool", "keyup", "w"], None)

    asyncio.run(scenario())


def test_cancel_drag_waits_for_emergency_release(monkeypatch):
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")

    async def scenario():
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        proceed = threading.Event()
        events = []

        def runner(argv, stdin):
            events.append(argv)
            if "mousedown" in argv:
                loop.call_soon_threadsafe(started.set)
                assert proceed.wait(2)
                return subprocess.CompletedProcess(argv, 1)
            return subprocess.CompletedProcess(argv, 0)

        executor = linux.LinuxExecutor(
            runner=runner, bounds_provider=lambda: (0, 0, 100, 50), drag_step_ms=16
        )
        frame = ScreenFrame(jpeg_bytes=b"x", width=100, height=50, seq=1)
        task = asyncio.create_task(executor.execute(parse_action_line("drag 0 0 60 30"), frame))
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        await asyncio.sleep(0)
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert events[-1] == ["xdotool", "mouseup", "1"]

    asyncio.run(scenario())


@pytest.mark.parametrize("duration,success", [(60, True), (500, False)])
def test_hold_expiry_during_focus_poll(keyboard, duration, success):
    executor, runner = keyboard
    started = False

    async def active():
        nonlocal started
        if started:
            await asyncio.sleep(1)
        started = True
        return True

    assert asyncio.run(executor.hold_key("s", duration, active)) is success
    assert runner.call_args_list == [
        call(["xdotool", "keydown", "s"], None),
        call(["xdotool", "keyup", "s"], None),
    ]


def test_hold_does_not_swallow_host_timeout(keyboard):
    executor, runner = keyboard
    active = AsyncMock(side_effect=[True, TimeoutError()])
    assert not asyncio.run(executor.hold_key("s", 100, active))
    assert runner.call_args == call(["xdotool", "keyup", "s"], None)
