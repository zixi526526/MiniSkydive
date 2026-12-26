import base64
import io

import pytest
from PIL import Image

from skydive_agent.config import LLMConfig
from skydive_agent.llm.gemini_native import GeminiNativeTransport
from skydive_agent.llm.screen_timeline import ScreenTimeline


def test_timeline_debounces_and_caps_fixed_viewport():
    t = ScreenTimeline()
    im = Image.new("RGB", (320, 180), "red")
    assert t.observe(im, 0)
    assert not t.observe(im, 0.1)
    assert not t.observe(im, 0.05)
    assert len(t.parts(0.1)) == 1
    for i in range(1, 60):
        t.observe(
            Image.new("RGB", im.size, (i * 39 % 255, i * 57 % 255, i % 2 * 255)), i
        )
    frames = t.select(59.125)
    assert 1 <= len(frames) <= 9
    assert all(0 <= f.at < 59.125 for f in frames)
    assert [f.at for f in frames] == sorted(f.at for f in frames)
    atlas = t.parts(59.125)[1]["inlineData"]
    image = Image.open(io.BytesIO(base64.b64decode(atlas["data"])))
    assert image.width <= 960 and image.height <= 606
    assert t.observe(Image.new("RGB", (200, 100), "blue"), 60)
    assert t.select(60.25) == []
    with pytest.raises(ValueError):
        t.observe(im, float("nan"))


def test_retains_earlier_stable_scene_and_resets():
    t = ScreenTimeline()
    t.observe(Image.new("RGB", (120, 90), "red"), 1)
    t.observe(Image.new("RGB", (120, 90), "green"), 3)
    t.observe(Image.new("RGB", (120, 90), "blue"), 21)
    assert 1 in [s.at for s in t.select(21.1)]
    assert t.select(200) == []
    t.clear()
    assert not t.select(22)


def test_reference_only_in_fast_live_turn():
    tr = GeminiNativeTransport()
    cfg = LLMConfig(gemini_wire_cache_strategy="stateless_compact")
    url = io.BytesIO()
    Image.new("RGB", (128, 96), "white").save(url, format="PNG")
    messages = [
        dict(
            role="user",
            content=[
                dict(
                    type="image_url",
                    image_url=dict(
                        url="data:image/png;base64,"
                        + base64.b64encode(url.getvalue()).decode()
                    ),
                )
            ],
        )
    ]
    build = lambda mode: tr.build_payload(
        messages, cfg=cfg, model="gemini-helium", mode=mode
    )["contents"][-1]["parts"]
    expected = build("fast")
    tr.fast_visual_context = lambda: [{"text": "prior observations"}]
    assert build("fast") == [{"text": "prior observations"}, *expected]
    assert build("reflect") == expected
    messages[0]["content"] = "no image"
    assert build("fast") == [{"text": "no image"}]


def test_audio_onsets_keep_the_preceding_view():
    from skydive_agent.llm.screen_timeline import AudioOnsets

    onsets = AudioOnsets()
    sound = b"\x20\x08" * 800
    onsets.push(sound, 0.15)
    onsets.push(sound, 0.20)
    onsets.push(b"\0\0" * 800, 0.25)
    onsets.push(sound, 0.9)
    assert onsets.recent() == pytest.approx((0.1, 0.85))
    timeline = ScreenTimeline()
    for i, color in enumerate(["red", "blue", "red", "yellow", "green"]):
        timeline.observe(Image.new("RGB", (100, 100), color), i * 0.2)
    assert 0 in [s.at for s in timeline.select(0.97, onsets.recent())]
    assert "0.10, 0.85" in timeline.parts(0.97, onsets.recent())[-1]["text"]
    assert "onsets" not in timeline.parts(60, onsets.recent())[-1]["text"]
    with pytest.raises(ValueError):
        onsets.push(b"x", 2)


def test_session_does_not_inherit_or_retain_reference_provider():
    import asyncio
    from skydive_agent.llm.client import UnifiedDualModeLLM

    async def exercise():
        parent = UnifiedDualModeLLM(LLMConfig(dialect="gemini"))
        parent.set_fast_visual_context(lambda: [{"text": "private"}])
        child = parent.for_session("another")
        assert child._native_transport.fast_visual_context is None
        assert parent._native_transport.fast_visual_context()[0]["text"] == "private"
        await child.aclose()
        await parent.aclose()
        assert parent._native_transport.fast_visual_context is None

    asyncio.run(exercise())


@pytest.mark.parametrize("count", [1, 3, 4, 5, 6])
def test_compact_motion_retains_up_to_five_annotated_frames(count):
    image = io.BytesIO()
    Image.new("RGB", (32, 32), "white").save(image, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(image.getvalue()).decode()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": url}} for _ in range(count)
            ],
        }
    ]
    wire = GeminiNativeTransport().build_payload(
        messages,
        cfg=LLMConfig(gemini_wire_cache_strategy="stateless_compact"),
        model="gemini-helium",
        mode="fast",
    )
    assert sum("inlineData" in x for x in wire["contents"][-1]["parts"]) == min(
        5, count
    )
