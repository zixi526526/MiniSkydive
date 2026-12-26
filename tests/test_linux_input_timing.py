import asyncio
import subprocess
from unittest.mock import Mock, call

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
    expected = ["xdotool mousemove 10 20 mousedown 1", 0.016]
    for i in range(1, 13):
        expected.extend([f"xdotool mousemove {10 + 10 * i} {20 + 5 * i}", 0.016])
    assert events == [*expected, "xdotool mouseup 1"]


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
