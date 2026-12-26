import asyncio
import base64
import io

import pytest
from PIL import Image

from skydive_agent.config import LLMConfig
from skydive_agent.audio.utterance import window_offset
from skydive_agent.llm.client import UnifiedDualModeLLM
from skydive_agent.llm.gemini_native import GeminiNativeTransport


@pytest.mark.parametrize("continuous", [False, True])
def test_audio_cursor_preserves_unread_data(continuous):
    raw = bytes(12 * 32000)
    assert window_offset(raw, 32000, continuous=continuous, paired=True) <= 32000
    assert (
        window_offset(raw, 11 * 32000, continuous=continuous, paired=True) == 4 * 32000
    )
    assert (
        window_offset(raw, 11 * 32000, continuous=continuous, paired=False)
        == 11 * 32000 - 12000
    )
    with pytest.raises(ValueError):
        window_offset(raw, 1, continuous=continuous, paired=True)


@pytest.mark.parametrize(
    "mode, preview, expected",
    [("fast", False, [False]), ("fast", True, [True]), ("reflect", True, [])],
)
def test_audio_callback_only_for_fast_and_actual_preview(mode, preview, expected):
    events = []
    image = io.BytesIO()
    Image.new("RGB", (50, 50)).save(image, "PNG")
    data = base64.b64encode(image.getvalue()).decode()
    t = GeminiNativeTransport()
    t.fast_visual_context = lambda: (
        [{"inlineData": {"mimeType": "image/webp", "data": "preview"}}]
        if preview
        else [{"text": "timestamp"}]
    )
    t.fast_audio_context = lambda paired: (
        events.append(paired) or [{"text": "authorized audio"}]
    )
    msg = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64," + data},
                }
            ],
        }
    ]
    p = t.build_payload(msg, cfg=LLMConfig(), model="gemini-helium", mode=mode)
    assert events == expected
    assert ("authorized audio" in str(p)) == (mode == "fast")
    if expected:
        assert p["contents"][-1]["parts"][-1] == {"text": "authorized audio"}


def test_audio_callback_cleared_on_close():
    async def test():
        client = UnifiedDualModeLLM(
            LLMConfig(api_key_value="fixture", base_url="https://offline.invalid")
        )
        client.set_fast_audio_context(lambda paired: [])
        await client.aclose()
        assert client._native_transport.fast_audio_context is None

    asyncio.run(test())
