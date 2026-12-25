"""Tests for consistent coord_space='normalized' (0..1000) instructions across prompts, reflector, and runtime."""
from __future__ import annotations

import asyncio
import copy
import hashlib
import io
import json
import time
from pathlib import Path
from typing import Any, AsyncIterator

from PIL import Image

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.actions.parser import parse_action_line
from skydive_agent.agent import SHARED_SYSTEM_PROMPT, SkyDiveRuntime, build_system_prompt
from skydive_agent.agent.reflector import PostActionReflector
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig
from skydive_agent.context.history_store import HistoryStore
from skydive_agent.context.memory import SharedKVCacheMemory32K
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionResult, ScreenFrame


_PIXEL_PROMPT_SHA256: dict[tuple[str, str], str] = {
    ("macos", "darwin"): "e6cc81e7b92e9653414daa144b12b023c68f4df947f9ace06da7aaf435290f26",
    ("macos", "linux"): "e6cc81e7b92e9653414daa144b12b023c68f4df947f9ace06da7aaf435290f26",
    ("macos", "win32"): "87ee0f2e7f3076a319fdc07abc83a59d6f62e3b994cf46efaadea051b37eb16d",
    ("windows", "darwin"): "527401659a6eac23acecc605e816df5791b60772edd1e95e19f00b45ab11df3a",
    ("windows", "linux"): "527401659a6eac23acecc605e816df5791b60772edd1e95e19f00b45ab11df3a",
    ("windows", "win32"): "bff7a70c8ba001d759065ca45bf6bb3c518e385d8121faee01153bfc1b75ea10",
    ("linux", "darwin"): "03d4857bd72c76ac1992b07d5c72517ee6bbace8435d2adc1c4c75fed50be279",
    ("linux", "linux"): "03d4857bd72c76ac1992b07d5c72517ee6bbace8435d2adc1c4c75fed50be279",
    ("linux", "win32"): "d8d5f23c82b89deb2daf2a5ab2c8233b723f67d61c534d040b645b471053f445",
    ("android", "darwin"): "e44aaeca968b385f5a289ab90a09510c82e3f62c5e4257b8bdd6e93d23b2c9a2",
    ("android", "linux"): "e44aaeca968b385f5a289ab90a09510c82e3f62c5e4257b8bdd6e93d23b2c9a2",
    ("android", "win32"): "dcf4e7209b7defc0cb7b910285a38e5124972112987495e8dee0f507dc009ca0",
}


def _jpeg(w: int = 1280, h: int = 720, color: tuple[int, int, int] = (24, 32, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="JPEG", quality=60)
    return buf.getvalue()


def _text_of(message: dict[str, Any]) -> str:
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))


class _RecordingDualLLM:
    def __init__(self, fast_script: list[str] | None = None, reflect_decisions: list[dict[str, Any]] | None = None) -> None:
        self.fast_script = list(fast_script or ['click 500 500\n', 'done "clicked"\n'])
        self.reflect_decisions = list(
            reflect_decisions
            or [{"task_completed": True, "should_continue": False, "next_action_plan": ""}]
        )
        self.fast_calls: list[list[dict[str, Any]]] = []
        self.reflect_calls: list[list[dict[str, Any]]] = []
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms: float | None = 1.0

    async def stream_fast_action(self, messages: list[dict[str, Any]]) -> AsyncIterator[str]:
        self.fast_calls.append(copy.deepcopy(messages))
        idx = min(len(self.fast_calls) - 1, len(self.fast_script) - 1)
        yield self.fast_script[idx]

    async def reflect_low_thinking(self, messages: list[dict[str, Any]]) -> LLMCallResult:
        self.reflect_calls.append(copy.deepcopy(messages))
        idx = min(len(self.reflect_calls) - 1, len(self.reflect_decisions) - 1)
        return LLMCallResult(
            content=json.dumps(self.reflect_decisions[idx]),
            reasoning_content="",
            usage={"prompt_tokens": 120, "completion_tokens": 15},
            elapsed_ms=2.0,
        )

    async def aclose(self) -> None:
        return None


def test_build_system_prompt_pixel_is_byte_identical_and_normalized_uses_0_1000() -> None:
    assert build_system_prompt("macos", coord_space="pixel") == SHARED_SYSTEM_PROMPT
    assert build_system_prompt("macos") == SHARED_SYSTEM_PROMPT

    for (target, host), expected_sha in _PIXEL_PROMPT_SHA256.items():
        pixel_prompt = build_system_prompt(target, host_platform=host, coord_space="pixel")
        actual_sha = hashlib.sha256(pixel_prompt.encode("utf-8")).hexdigest()
        assert actual_sha == expected_sha, f"pixel prompt drifted for {target}/{host}"
        assert "exact screenshot pixel coordinates" in pixel_prompt
        assert "exact image pixel coordinates" in pixel_prompt
        assert "0..W, 0..H" in pixel_prompt

        norm_prompt = build_system_prompt(target, host_platform=host, coord_space="normalized")
        for placeholder in (
            "__COORD_SYSTEM_RULE__",
            "__FAST_COORD_RULE__",
            "__REFLECT_COORD_HINT__",
            "__RUN_BASH_SHELL_HINT__",
            "__DEVICE_INTRO__",
            "__STROKE_HINT__",
            "__PLATFORM_TIPS__",
            "__OVERLAY_SURFACE_RULE__",
            "__CANVAS_APP_EXAMPLE__",
        ):
            assert placeholder not in norm_prompt

        assert "normalized `0..1000` coordinates" in norm_prompt
        assert "1000 1000" in norm_prompt
        assert "X` horizontal left-to-right, `Y` vertical top-to-bottom" in norm_prompt
        assert "red crosshair on the updated screenshot marks where the last action actually landed" in norm_prompt
        assert "Coordinates (X, Y) are normalized 0..1000 integers (0 0 = top-left, 1000 1000 = bottom-right)." in norm_prompt
        assert "(step 1 with exact normalized coordinates X, Y in 0..1000 for the immediate next UI element + subsequent milestones so the fast executor stays on track)" in norm_prompt
        # Scroll delta remains in pixels.
        assert "scroll X Y DX DY   (pixels; DY>0 scrolls down, DY<0 scrolls up)" in norm_prompt

        # Must not contradict normalized mode with pixel coordinate instructions.
        for forbidden in (
            "exact screenshot pixel coordinates",
            "exact image pixel coordinates",
            "0..W, 0..H",
            "W×H",
            "`W H` = bottom-right corner",
        ):
            assert forbidden not in norm_prompt


def test_reflector_evaluate_respects_coord_space() -> None:
    frame = ScreenFrame(jpeg_bytes=_jpeg(1280, 720), width=1280, height=720, seq=7, ts=time.time())
    cmd = parse_action_line("click 500 500")
    assert cmd is not None
    results = [ActionResult(command=cmd, ok=True, simulated=True)]

    llm_default = _RecordingDualLLM()
    mem_default = SharedKVCacheMemory32K(build_system_prompt("macos", coord_space="pixel"))
    asyncio.run(
        PostActionReflector(llm_default).evaluate(
            goal="open menu",
            step=1,
            action_results=results,
            memory=mem_default,
            post_action_frame=frame,
            history_path="/tmp/history.txt",
        )
    )
    pixel_text = _text_of(llm_default.reflect_calls[0][-1])
    assert "(1280x720 px; use pixel coordinates X in 0..1280, Y in 0..720)" in pixel_text
    assert "with exact pixel coordinates for the immediate next step" in pixel_text
    assert "0..1000" not in pixel_text

    llm_norm = _RecordingDualLLM()
    mem_norm = SharedKVCacheMemory32K(build_system_prompt("macos", coord_space="normalized"))
    asyncio.run(
        PostActionReflector(llm_norm).evaluate(
            goal="open menu",
            step=1,
            action_results=results,
            memory=mem_norm,
            post_action_frame=frame,
            history_path="/tmp/history.txt",
            coord_space="normalized",
        )
    )
    norm_text = _text_of(llm_norm.reflect_calls[0][-1])
    assert "(1280x720; use normalized coordinates X in 0..1000, Y in 0..1000)" in norm_text
    assert "with exact normalized 0..1000 coordinates for the immediate next step" in norm_text
    assert "use pixel coordinates" not in norm_text
    assert "exact pixel coordinates" not in norm_text

    # No-frame fallback keeps normalized instruction in the final line.
    asyncio.run(
        PostActionReflector(llm_norm).evaluate(
            goal="open menu",
            step=2,
            action_results=results,
            memory=mem_norm,
            post_action_frame=None,
            history_path="/tmp/history.txt",
            coord_space="normalized",
        )
    )
    no_frame_text = _text_of(llm_norm.reflect_calls[1][-1])
    assert "No new screenshot attached" in no_frame_text
    assert "with exact normalized 0..1000 coordinates for the immediate next step" in no_frame_text
    assert "exact pixel coordinates" not in no_frame_text


def test_runtime_normalized_prompt_sync_and_fast_reflect_flow(tmp_path: Path) -> None:
    cfg = AppConfig(
        agent=AgentConfig(
            device_target="windows",
            coord_space="normalized",
            dry_run=True,
            auto_capture_screen=False,
            reflect_mode="always",
            fast_burst_max_steps=1,
            post_action_fresh_timeout_ms=50,
        )
    )
    cfg.context.runs_dir = str(tmp_path / "runs")
    cfg.context.persistent_desktop_memory = False

    def frame_provider(seq: int) -> ScreenFrame:
        return ScreenFrame(jpeg_bytes=_jpeg(1280, 720), width=1280, height=720, seq=seq, ts=time.time() + 1.0)

    llm = _RecordingDualLLM(
        fast_script=['click 500 500\n', 'done "clicked"\n'],
        reflect_decisions=[
            {"task_completed": False, "should_continue": True, "next_action_plan": 'done "clicked"'},
            {"task_completed": True, "should_continue": False, "next_action_plan": ""},
        ],
    )
    rt = SkyDiveRuntime(
        cfg,
        llm=llm,
        asr=MockASR(),
        executor=DryRunExecutor(),
        history=HistoryStore(tmp_path / "runs", session_id="norm-runtime"),
        frame_provider=frame_provider,
    )
    assert rt.memory.system_prompt == build_system_prompt("windows", coord_space="normalized")

    # Switching target preserves normalized 0..1000 system prompt.
    rt.cfg.agent.device_target = "android"
    assert rt.sync_target_prompt() is True
    expected_sys = build_system_prompt("android", coord_space="normalized")
    assert rt.memory.system_prompt == expected_sys
    assert "0..1000" in expected_sys
    assert "0..W, 0..H" not in expected_sys

    res = asyncio.run(rt.submit_text("点击屏幕中间", wait=True))
    assert res["status"] == "completed"
    assert len(llm.fast_calls) == 2
    assert len(llm.reflect_calls) == 2

    # System prompt is identical across fast & reflect calls and uses normalized coords.
    for call_msgs in llm.fast_calls + llm.reflect_calls:
        assert call_msgs[0]["content"] == expected_sys

    # First fast prompt carries the initial frame and states normalized 0..1000 (not pixel resolution).
    fast_user_1 = _text_of(llm.fast_calls[0][-1])
    assert "Coordinates: normalized 0..1000." in fast_user_1
    assert "Screenshot resolution:" not in fast_user_1
    # Follow-up fast prompt also never reverts to pixel resolution wording.
    fast_user_2 = _text_of(llm.fast_calls[1][-1])
    assert "Screenshot resolution:" not in fast_user_2

    # Reflect call after click carries post-action frame and states normalized 0..1000 in both places.
    reflect_user = _text_of(llm.reflect_calls[0][-1])
    assert "(1280x720; use normalized coordinates X in 0..1000, Y in 0..1000)" in reflect_user
    assert "with exact normalized 0..1000 coordinates for the immediate next step" in reflect_user
    assert "use pixel coordinates" not in reflect_user
    assert "exact pixel coordinates" not in reflect_user
