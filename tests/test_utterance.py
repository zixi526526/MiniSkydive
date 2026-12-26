import pytest

from skydive_agent.audio.utterance import context_offset


def test_boundary_inside_sound_after_pause():
    pcm = b"\0\0" * 16000 + b"\x00\x09" * 64000
    used = 3 * 32000
    assert context_offset(pcm, used) == round(0.86 * 32000)
    assert context_offset(pcm[:used], used) == context_offset(pcm, used)


def test_sustained_and_silent_limits():
    assert context_offset(b"\0\x04" * 96000, 192000) == 32000
    assert context_offset(b"\0\0" * 96000, 192000) == 180000
    assert context_offset(b"\0\0" * 6000, 12000) == 0
    assert context_offset(b"", 0) == 0


@pytest.mark.parametrize("bad", [-2, 3, 18])
def test_invalid_cursor(bad):
    with pytest.raises(ValueError):
        context_offset(bytes(16), bad)
