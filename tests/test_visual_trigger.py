from time import perf_counter

import pytest
from PIL import Image, ImageDraw

from skydive_agent.actions.visual_trigger import VisualTrigger


def test_moving_block_and_return():
    detector = VisualTrigger(500, 500, 50)
    frames = []
    for x in (300, 350, 410, 440, 480, 520, 560, 440):
        image = Image.new("RGB", (1000, 500))
        image.paste("red", (x, 225, x + 60, 275))
        frames.append(image)
    assert [detector.update(f, i * 0.1) for i, f in enumerate(frames)] == [
        False,
        False,
        True,
        False,
        False,
        False,
        False,
        True,
    ]


def test_cooldown_consumes_edge_and_reset_clears_it():
    detector = VisualTrigger(500, 500, 100)
    dark = Image.new("L", (100, 100))
    light = Image.new("L", dark.size, 255)
    assert not detector.update(dark, 0)
    assert detector.update(light, 0.01)
    assert not detector.update(dark, 0.02)
    assert not detector.update(light, 0.03)
    assert not detector.update(light, 1)
    assert not detector.update(dark, 1.01)
    assert detector.update(light, 1.02)
    detector.reset()
    assert not detector.update(light, 1.03)
    assert detector.update(dark, 1.04)


@pytest.mark.parametrize("corner", [0, 1000])
def test_clipped_corner_and_resize(corner):
    detector = VisualTrigger(corner, corner, 1)
    for size in [(301, 201), (401, 301)]:
        image = Image.new("RGB", size)
        assert not detector.update(image, 0)
        image.putpixel(tuple((v - 1) * corner // 1000 for v in size), (0, 255, 0))
        assert detector.update(image, 0.1)


def test_cursor_jitter_and_hysteresis():
    detector = VisualTrigger(500, 500, 50)
    image = Image.new("RGB", (1000, 600))
    assert not detector.update(image, 0)
    for x in range(460, 540, 5):
        frame = Image.new("RGB", image.size, (5, 3, 6))
        ImageDraw.Draw(frame).polygon([(x, 280), (x, 302), (x + 14, 296)], "white")
        assert not detector.update(frame, x / 100)
    for t, level, expected in [(6, 50, True), (7, 30, False), (8, 50, False)]:
        image.paste((level, 0, 0), (450, 270, 550, 330))
        assert detector.update(image, t) is expected


def test_local_sampling_speed():
    detector = VisualTrigger(500, 500, 30)
    image = Image.new("RGB", (1920, 1080))
    detector.update(image, 0)
    start = perf_counter()
    for i in range(300):
        assert not detector.update(image, i / 60)
    elapsed = perf_counter() - start
    print(f"{elapsed * 1000 / 300:.3f} ms/frame")
    assert elapsed < 3


def test_score_tracks_suppressed_changes_and_resets():
    detector = VisualTrigger(500, 500, 50)
    for tick, level in enumerate([0, 128, 255]):
        assert detector.update(Image.new("L", (100, 100), level), tick) == (tick == 1)
        assert detector.score == pytest.approx(level / 255)
    detector.reset()
    assert detector.score == 0
