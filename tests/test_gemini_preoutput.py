import asyncio
import httpx
import pytest

from skydive_agent.llm.gemini_native import GeminiNativeTransport
from skydive_agent.config import LLMConfig


@pytest.mark.parametrize(
    "outcome", ["timeout", "empty", "safety", "partial", "cancel", "two_failures"]
)
def test_limited_retry_before_output(outcome):
    calls = []
    cfg = LLMConfig(
        gemini_retry_before_output=True, gemini_hedge_enabled=False, timeout_s=20
    )

    async def simulate(req):
        calls.append(req.extensions["timeout"]["read"])
        if len(calls) == 1 or outcome == "two_failures":
            if outcome in ("timeout", "two_failures"):
                raise httpx.ReadTimeout("offline")
            if outcome == "cancel":
                raise asyncio.CancelledError()
            if outcome == "safety":
                return httpx.Response(
                    200, text='data: {"promptFeedback":{"blockReason":"SAFETY"}}\n\n'
                )
            if outcome == "empty":
                return httpx.Response(200, text="")

        class Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b'data: {"candidates":[{"content":{"parts":[{"text":"noop"}]}}]}\n\n'
                if outcome == "partial":
                    raise httpx.ReadError("offline")

        return httpx.Response(200, stream=Stream())

    got = []

    async def exercise():
        async with httpx.AsyncClient(transport=httpx.MockTransport(simulate)) as client:
            async for delta in GeminiNativeTransport().stream_fast_action(
                [{"role": "user", "content": "test"}],
                cfg=cfg,
                model="gemini-helium",
                client=client,
                api_key="test",
            ):
                got.append(delta)

    if outcome in ("partial", "two_failures", "cancel"):
        with pytest.raises(
            asyncio.CancelledError if outcome == "cancel" else httpx.TransportError
        ):
            asyncio.run(exercise())
    else:
        asyncio.run(exercise())
    assert calls == [20.0] * (
        2 if outcome in ("timeout", "two_failures", "empty") else 1
    )
    assert got == (["noop"] if outcome in ("timeout", "empty", "partial") else [])
