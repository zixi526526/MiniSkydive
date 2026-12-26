import numpy as np
import pytest
from PIL import Image, ImageDraw

from skydive_agent.actions.patch_tracker import PatchTracker


_rng = np.random.default_rng(17)
_BACKGROUND = Image.fromarray(_rng.integers(0, 256, (768, 1366, 3), dtype=np.uint8))
_TARGET = Image.fromarray(_rng.integers(0, 256, (33, 33, 3), dtype=np.uint8))


def frame(*points, cursor=None):
    image = _BACKGROUND.copy()
    for x, y in points:
        image.paste(_TARGET, (x - 16, y - 16))
    if cursor:
        x, y = cursor
        ImageDraw.Draw(image).ellipse((x - 7, y - 7, x + 7, y + 7), fill="white")
    return image


def test_motion_with_stationary_cursor_and_distracting_background():
    tracker = PatchTracker()
    old = (500, 400)
    assert tracker.start(frame(old, cursor=old), *old)
    for point in [(500, 400), (511, 403), (533, 391), (505, 388), (505, 388)]:
        assert tracker.update(frame(point, cursor=old)) == point
        old = point


@pytest.mark.parametrize("points", [[], [(535, 400)], [(480, 400), (520, 400)]])
def test_loss_speed_and_ambiguity(points):
    tracker = PatchTracker()
    assert tracker.start(frame((500, 400)), 500, 400)
    assert tracker.update(frame(*points)) is None
    assert tracker.update(frame((500, 400))) is None


def test_low_texture_and_edges():
    tracker = PatchTracker()
    blank = Image.new("RGB", _BACKGROUND.size)
    ImageDraw.Draw(blank).ellipse((93, 93, 107, 107), fill="white")
    assert not tracker.start(blank, 100, 100)
    for point in [(-1, 20), (1366, 768), (100, 760)]:
        assert not tracker.start(_BACKGROUND, *point)
    assert tracker.start(frame((22, 100)), 22, 100)
    assert tracker.update(frame((10, 100))) is None


def test_occlusion():
    tracker = PatchTracker()
    assert tracker.start(frame((500, 400)), 500, 400)
    image = frame((506, 400))
    ImageDraw.Draw(image).rectangle((506, 380, 530, 420), fill="black")
    assert tracker.update(image) is None


def test_pointer_alone_is_insufficient():
    image = Image.new("RGB", _BACKGROUND.size, "gray")
    ImageDraw.Draw(image).polygon(
        [
            (500, 400),
            (500, 420),
            (505, 415),
            (509, 423),
            (513, 421),
            (509, 413),
            (517, 413),
        ],
        fill="white",
        outline="black",
    )
    assert not PatchTracker().start(image, 500, 400)
