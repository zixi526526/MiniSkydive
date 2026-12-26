"""Comprehensive tests for Gemini fast runtime profile, batching, adaptive settle, and reflector overrides."""
from __future__ import annotations

import asyncio
import copy
import io
import json
import time
from pathlib import Path
from typing import Any, AsyncIterator
from unittest.mock import AsyncMock, patch

from PIL import Image, ImageDraw

from skydive_agent.actions.bash_tool import BashExecResult
from skydive_agent.actions.executor import CallbackExecutor, DryRunExecutor
from skydive_agent.actions.parser import parse_action_line
from skydive_agent.agent.prompts import (
    build_gemini_cleanup_system_prompt,
    build_gemini_fast_system_prompt,
    build_gemini_reflect_system_prompt,
    build_system_prompt,
)
from skydive_agent.agent.reflector import PostActionReflector
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, ContextConfig, LLMConfig, VADConfig
from skydive_agent.context.history_store import HistoryRecallResult, HistoryStore
from skydive_agent.context.memory import SharedKVCacheMemory32K
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.types import ActionCommand, ActionResult, ScreenFrame


def _jpeg(
    w: int = 320,
    h: int = 180,
    bg: tuple[int, int, int] = (20, 26, 38),
    box: tuple[int, int, int, int] | None = None,
    box_color: tuple[int, int, int] = (240, 220, 40),
) -> bytes:
    im = Image.new("RGB", (w, h), bg)
    if box is not None:
        ImageDraw.Draw(im).rectangle(box, fill=box_color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=75)
    return buf.getvalue()


def _text_of(msg: dict[str, Any]) -> str:
    content = msg.get("content", "")
    if isinstance(content, str):
        return content
    return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))


def _gemini_llm_cfg() -> LLMConfig:
    return LLMConfig(
        dialect="gemini_http",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        model="gemini-helium",
    )


class _ScriptedLLM:
    def __init__(
        self,
        fast_script: list[str],
        reflect_decisions: list[dict[str, Any]] | None = None,
        *,
        cfg: LLMConfig | None = None,
        manages_wire_images: bool = False,
    ) -> None:
        self.fast_script = list(fast_script)
        self.reflect_decisions = list(
            reflect_decisions
            or [{"task_completed": True, "should_continue": False, "next_action_plan": ""}]
        )
        self.cfg = cfg or _gemini_llm_cfg()
        self.manages_wire_images = manages_wire_images
        self.last_usage: dict[str, Any] = {}
        self.last_ttft_ms: float | None = 1.0
        self.fast_calls: list[list[dict[str, Any]]] = []
        self.reflect_calls: list[list[dict[str, Any]]] = []
        self.prefill_called = 0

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
            usage={"prompt_tokens": 100, "completion_tokens": 12},
            elapsed_ms=2.0,
        )

    async def prefill_cache(self, messages: list[dict[str, Any]]) -> float:
        self.prefill_called += 1
        return 1.0

    async def aclose(self) -> None:
        return None


# ------------------------------------------------------------------ 1. Reflector overrides
def test_reflector_system_prompt_override_does_not_mutate_memory() -> None:
    fast_sys = build_gemini_fast_system_prompt("macos", coord_space="pixel", allow_batching=True)
    reflect_sys = build_gemini_reflect_system_prompt("macos", coord_space="pixel")
    cleanup_sys = build_gemini_cleanup_system_prompt()
    mem = SharedKVCacheMemory32K(fast_sys)
    llm = _ScriptedLLM(
        [],
        reflect_decisions=[
            {"task_completed": False, "should_continue": True, "next_action_plan": "next"},
            {"task_completed": False, "should_continue": True, "next_action_plan": "next"},
            {"task_completed": True, "should_continue": False, "next_action_plan": ""},
            {"resolved_items": ["alert"], "remaining_active_watches": ["watch"], "should_keep_watching": True},
        ],
    )
    ref = PostActionReflector(llm)
    frame = ScreenFrame(jpeg_bytes=_jpeg(), width=320, height=180, seq=1)
    cmd = parse_action_line("click 10 20")
    assert cmd is not None

    async def _run() -> None:
        await ref.evaluate(
            goal="g",
            step=1,
            action_results=[ActionResult(command=cmd, ok=True)],
            memory=mem,
            post_action_frame=frame,
            history_path="/tmp/h.txt",
            system_prompt_override=reflect_sys,
        )
        await ref.evaluate_with_recall(
            goal="g",
            step=1,
            memory=mem,
            recalled=HistoryRecallResult(start_ts_str="00:00:00", end_ts_str="00:01:00"),
            history_path="/tmp/h.txt",
            system_prompt_override=reflect_sys,
        )
        await ref.evaluate_with_bash(
            goal="g",
            step=1,
            memory=mem,
            bash_result=BashExecResult(command="ls", exit_code=0, stdout="ok", stderr="", elapsed_ms=1.0),
            system_prompt_override=reflect_sys,
        )
        await ref.cleanup_proactive_state(
            spoken_summary="done",
            current_watches=["watch"],
            memory=mem,
            step=2,
            system_prompt_override=cleanup_sys,
        )

    asyncio.run(_run())
    assert mem.system_prompt == fast_sys
    assert llm.reflect_calls[0][0]["content"] == reflect_sys
    assert llm.reflect_calls[1][0]["content"] == reflect_sys
    assert llm.reflect_calls[2][0]["content"] == reflect_sys
    assert llm.reflect_calls[3][0]["content"] == cleanup_sys


# ------------------------------------------- 2. Compact Gemini profile & leaked JSON quarantine
def test_gemini_fast_profile_helpers_prompts_and_quarantine(tmp_path: Path) -> None:
    cfg = AppConfig(
        llm=_gemini_llm_cfg(),
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            device_target="linux",
            coord_space="pixel",
            dry_run=True,
            gemini_fast_profile="auto",
            gemini_batch_max_gui_actions=2,
            adaptive_settle_enabled="auto",
            fast_burst_max_steps=4,
        ),
    )
    llm = _ScriptedLLM(
        fast_script=[
            '{"task_completed": false, "should_continue": true, "next_action_plan": "click 10 20"}',
            "click 100 90\n",
            'done "ok"\n',
        ],
        reflect_decisions=[
            {"task_completed": False, "should_continue": True, "next_action_plan": "click 100 90"},
            {"task_completed": True, "should_continue": False, "next_action_plan": ""},
        ],
        cfg=cfg.llm,
    )
    rt = SkyDiveRuntime(
        cfg,
        llm=llm,
        asr=MockASR(),
        executor=DryRunExecutor(),
        history=HistoryStore(tmp_path, session_id="gemini-fast"),
        frame_provider=lambda seq: ScreenFrame(jpeg_bytes=_jpeg(), width=320, height=180, seq=seq, ts=time.time() + 1.0),
    )

    assert rt._is_gemini_http_mode() is True
    assert rt._use_gemini_fast_profile() is True
    assert rt._use_adaptive_settle() is True
    assert rt.memory.system_prompt == build_gemini_fast_system_prompt("linux", coord_space="pixel", allow_batching=True)

    # Target switch keeps compact Gemini fast prompt
    rt.cfg.agent.device_target = "windows"
    assert rt.sync_target_prompt() is True
    assert rt.memory.system_prompt == build_gemini_fast_system_prompt("windows", coord_space="pixel", allow_batching=True)

    res = asyncio.run(rt.submit_text("test quarantine", wait=True))
    assert res["status"] == "completed"

    # Leaked JSON was quarantined in memory instead of committed raw!
    assistant_msgs = [m["content"] for m in rt.memory.messages() if m["role"] == "assistant"]
    assert "# leaked_json_dropped\nnoop" in assistant_msgs
    assert not any('"next_action_plan": "click 10 20"' in str(c) for c in assistant_msgs)

    # Reflection call received compact reflect system prompt override without mutating memory.
    assert llm.reflect_calls[0][0]["content"] == build_gemini_reflect_system_prompt("windows", coord_space="pixel")
    assert rt.memory.system_prompt == build_gemini_fast_system_prompt("windows", coord_space="pixel", allow_batching=True)

    # Step 1 fast prompt and post-reflect fast prompt use ultra-compact output cue.
    assert _text_of(llm.fast_calls[0][-1]).strip().endswith("Command lines only.")
    # Step 3 is a fast continuation (after step 2 click) -> compact continuation header with Prev.
    cont_txt = _text_of(llm.fast_calls[2][-1])
    assert cont_txt.startswith("[FAST] s3\nPrev: ")
    assert "test quarantine" in _text_of(llm.fast_calls[0][-1])
    assert "Goal:" not in cont_txt and "test quarantine" not in cont_txt
    assert "Command lines only." not in cont_txt
    assert "Inspect the latest screenshot and stream updates" not in cont_txt
    assert "Screenshot resolution:" in cont_txt

    # Off mode restores standard system prompt
    rt.cfg.agent.gemini_fast_profile = "off"
    rt.cfg.agent.adaptive_settle_enabled = "off"
    assert rt._use_gemini_fast_profile() is False
    assert rt._use_adaptive_settle() is False
    assert rt.sync_target_prompt() is True
    assert rt.memory.system_prompt == build_system_prompt("windows", coord_space="pixel")


def test_gemini_cleanup_prompt_override_used_on_proactive_watch(tmp_path: Path) -> None:
    cfg = AppConfig(
        llm=_gemini_llm_cfg(),
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(dry_run=True, gemini_fast_profile="on", proactive_screen_watch=True),
    )
    llm = _ScriptedLLM(
        fast_script=['say "watching"\ndone "ok"\n', 'say "alert fired"\n'],
        reflect_decisions=[
            {"resolved_items": ["alert"], "remaining_active_watches": [], "should_keep_watching": False},
        ],
        cfg=cfg.llm,
    )
    rt = SkyDiveRuntime(
        cfg,
        llm=llm,
        asr=MockASR(),
        executor=DryRunExecutor(),
        history=HistoryStore(tmp_path, session_id="gemini-cleanup"),
    )

    async def _run() -> None:
        await rt.submit_text("let me know when done", wait=True)
        await rt.submit_screen_watch(ScreenFrame(jpeg_bytes=_jpeg(), width=320, height=180, seq=1), change_ratio=0.5, wait=True)
        await rt.aclose()

    asyncio.run(_run())
    assert len(llm.reflect_calls) == 1
    assert llm.reflect_calls[0][0]["content"] == build_gemini_cleanup_system_prompt()


# ------------------------------------------------------- 3. Progress-aware cycle detection
def test_progress_aware_cycle_detection_allows_progress_catches_stuck_and_hard_cap(tmp_path: Path) -> None:
    # A. Same click 3 times WITH visual progress, then `done` -> NO reflection triggered on step 2 or 3!
    frames_prog = [_jpeg(bg=(i * 70 % 255, 40, 120)) for i in range(6)]
    idx_prog = {"i": 0}

    def prov_prog(seq: int) -> ScreenFrame:
        jpg = frames_prog[min(idx_prog["i"], len(frames_prog) - 1)]
        idx_prog["i"] += 1
        return ScreenFrame(jpeg_bytes=jpg, width=320, height=180, seq=seq, ts=time.time() + 1.0)

    cfg_a = AppConfig(
        llm=_gemini_llm_cfg(),
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=True,
            fast_burst_max_steps=10,
            gemini_reflect_policy="on_anomaly",
        ),
    )
    llm_a = _ScriptedLLM(["click 160 90\n", "click 160 90\n", "click 160 90\n", 'done "pages done"\n'])
    rt_a = SkyDiveRuntime(
        cfg_a,
        llm=llm_a,
        asr=MockASR(),
        executor=DryRunExecutor(),
        history=HistoryStore(tmp_path, session_id="cycle-progress"),
        frame_provider=prov_prog,
    )
    res_a = asyncio.run(rt_a.submit_text("click next", wait=True))
    assert res_a["status"] == "completed"
    assert len(llm_a.reflect_calls) == 0

    # B. Same click 2 times WITHOUT visual progress -> triggers reflection immediately!
    same_jpg = _jpeg(bg=(40, 40, 40))
    llm_b = _ScriptedLLM(["click 160 90\n", "click 160 90\n", 'done "recovered"\n'])
    rt_b = SkyDiveRuntime(
        cfg_a,
        llm=llm_b,
        asr=MockASR(),
        executor=DryRunExecutor(),
        history=HistoryStore(tmp_path, session_id="cycle-stuck"),
        frame_provider=lambda seq: ScreenFrame(jpeg_bytes=same_jpg, width=320, height=180, seq=seq, ts=time.time() + 1.0),
    )
    res_b = asyncio.run(rt_b.submit_text("click stuck button", wait=True))
    assert res_b["status"] == "completed"
    assert len(llm_b.reflect_calls) >= 1
    assert "repeating loop" in _text_of(llm_b.reflect_calls[0][-1])

    # C. Hard cap: 6 identical consecutive signatures WITH visual progress -> triggers reflection at step 6!
    idx_cap = {"i": 0}
    distinct = [_jpeg(bg=((i * 41) % 255, (i * 97) % 255, (i * 151) % 255)) for i in range(12)]

    def prov_cap(seq: int) -> ScreenFrame:
        jpg = distinct[idx_cap["i"] % len(distinct)]
        idx_cap["i"] += 1
        return ScreenFrame(jpeg_bytes=jpg, width=320, height=180, seq=seq, ts=time.time() + 1.0)

    llm_c = _ScriptedLLM(["click 160 90\n"] * 6 + ['done "stopped"\n'])
    rt_c = SkyDiveRuntime(
        cfg_a,
        llm=llm_c,
        asr=MockASR(),
        executor=DryRunExecutor(),
        history=HistoryStore(tmp_path, session_id="cycle-hardcap"),
        frame_provider=prov_cap,
    )
    res_c = asyncio.run(rt_c.submit_text("click 6 times", wait=True))
    assert res_c["status"] == "completed"
    assert len(llm_c.reflect_calls) >= 1
    assert "repeating loop" in _text_of(llm_c.reflect_calls[0][-1])


# ------------------------------------------------------- 4. Safe visible-sequence batching
def test_batching_allows_safe_pairs_defers_barriers_caps_two_and_defers_done(tmp_path: Path) -> None:
    for script, expected_exec, expected_deferred in [
        ("click 50 50\nclick 250 120\nclick 300 150\n", ["click", "click"], ["deferred_batch_barrier"]),
        ("drag 20 20 80 80\nclick 200 100\n", ["drag", "click"], []),
        ('click 50 50\ntype "hello"\n', ["click", "type"], []),
        ("click 50 50\npress tab\n", ["click", "press"], []),
        ('open_app "Safari"\nclick 50 50\n', ["open_app"], ["deferred_batch_barrier"]),
        ('open_url "https://example.com"\nclick 50 50\n', ["open_url"], ["deferred_batch_barrier"]),
        ("press enter\nclick 50 50\n", ["press"], ["deferred_batch_barrier"]),
        ("hotkey cmd+w\nclick 50 50\n", ["hotkey"], ["deferred_batch_barrier"]),
        ("wait 60\nclick 50 50\n", ["wait"], ["deferred_batch_barrier"]),
        ('click 50 50\ndone "finished"\n', ["click"], ["deferred_unverified_done"]),
    ]:
        ran: list[str] = []

        async def _exec(cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
            ran.append(cmd.verb)
            return ActionResult(command=cmd, ok=True, simulated=False)

        base_jpg = _jpeg()
        cfg = AppConfig(
            llm=_gemini_llm_cfg(),
            vad=VADConfig(backend="energy"),
            agent=AgentConfig(
                dry_run=False,
                gemini_fast_profile="on",
                gemini_batch_max_gui_actions=2,
                batch_inter_action_ms=10,
                post_action_settle_ms=0,
                fast_burst_max_steps=1,
            ),
        )
        llm = _ScriptedLLM([script, 'done "verified"\n'])
        rt = SkyDiveRuntime(
            cfg,
            llm=llm,
            asr=MockASR(),
            executor=CallbackExecutor(_exec),
            history=HistoryStore(tmp_path, session_id=f"batch-{abs(hash(script))}"),
            fresh_frame_provider=lambda seq: ScreenFrame(jpeg_bytes=base_jpg, width=320, height=180, seq=seq, ts=time.time() + 0.01),
        )
        rt.update_frame(base_jpg, 320, 180)
        res = asyncio.run(rt.submit_text("batch test", wait=True))
        actions = res["steps"][0]["actions"]
        actual_exec = [a["verb"] for a in actions if not a["error"]]
        actual_def = [a["error"] for a in actions if a["error"]]
        assert actual_exec == expected_exec, f"{script!r}: got exec={actual_exec}"
        assert actual_def == expected_deferred, f"{script!r}: got deferred={actual_def}"


def test_batching_visual_guard_aborts_and_annotate_skips_simulated(tmp_path: Path) -> None:
    base_jpg = _jpeg(w=320, h=180, bg=(20, 20, 30))
    roi_changed_jpg = _jpeg(w=320, h=180, bg=(20, 20, 30), box=(220, 100, 300, 160), box_color=(250, 250, 250))
    global_changed_jpg = _jpeg(w=320, h=180, bg=(240, 240, 240))

    # 1. Pointer line 2 aborted on ROI change; aborted_guard_frame reused; transition skips the marker.
    ran_roi: list[str] = []
    fresh_calls = {"n": 0}

    def roi_fresh(seq: int) -> ScreenFrame:
        fresh_calls["n"] += 1
        return ScreenFrame(jpeg_bytes=roi_changed_jpg, width=320, height=180, seq=seq, ts=time.time() + 0.01)

    async def _exec_roi(cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        ran_roi.append(cmd.raw)
        return ActionResult(command=cmd, ok=True, simulated=False)

    cfg = AppConfig(
        llm=_gemini_llm_cfg(),
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=False,
            gemini_fast_profile="on",
            gemini_batch_max_gui_actions=2,
            batch_inter_action_ms=10,
            post_action_settle_ms=0,
            gemini_reflect_policy="on_anomaly",
        ),
    )
    llm = _ScriptedLLM(["click 40 40\nclick 260 130\n", 'done "ok"\n'])
    rt = SkyDiveRuntime(
        cfg,
        llm=llm,
        asr=MockASR(),
        executor=CallbackExecutor(_exec_roi),
        history=HistoryStore(tmp_path, session_id="batch-roi-abort"),
        fresh_frame_provider=roi_fresh,
    )
    rt.update_frame(base_jpg, 320, 180)
    res = asyncio.run(rt.submit_text("roi guard", wait=True))
    assert ran_roi == ["click 40 40", 'done "ok"']
    assert res["steps"][0]["actions"][1]["error"] == "aborted_visual_change"
    assert res["steps"][0]["actions"][1]["simulated"] is True
    # Guard frame was reused as post-action frame instead of doing a second pull!
    assert fresh_calls["n"] == 1
    assert "red crosshair" not in _text_of(llm.fast_calls[1][-1])

    # 2. Global change aborts line 2 (`type`).
    ran_glob: list[str] = []

    async def _exec_glob(cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        ran_glob.append(cmd.raw)
        return ActionResult(command=cmd, ok=True, simulated=False)

    rt_glob = SkyDiveRuntime(
        cfg,
        llm=_ScriptedLLM(['click 40 40\ntype "nope"\n', 'done "ok"\n']),
        asr=MockASR(),
        executor=CallbackExecutor(_exec_glob),
        history=HistoryStore(tmp_path, session_id="batch-glob-abort"),
        fresh_frame_provider=lambda seq: ScreenFrame(jpeg_bytes=global_changed_jpg, width=320, height=180, seq=seq, ts=time.time() + 0.01),
    )
    rt_glob.update_frame(base_jpg, 320, 180)
    res_glob = asyncio.run(rt_glob.submit_text("global guard", wait=True))
    assert ran_glob == ["click 40 40", 'done "ok"']
    assert res_glob["steps"][0]["actions"][1]["error"] == "aborted_visual_change"

    # 3. Any mutating line 2 (pointer or `type`) aborts with aborted_guard_stale when guard_frame is None.
    rt_none_ptr = SkyDiveRuntime(
        cfg,
        llm=_ScriptedLLM(["click 40 40\nclick 260 130\n", 'done "ok"\n']),
        asr=MockASR(),
        executor=CallbackExecutor(lambda c, f: _async_ok(c)),
        history=HistoryStore(tmp_path, session_id="batch-none-ptr"),
    )
    rt_none_ptr.update_frame(base_jpg, 320, 180)
    res_none_ptr = asyncio.run(rt_none_ptr.submit_text("none ptr", wait=True))
    assert res_none_ptr["steps"][0]["actions"][1]["error"] == "aborted_guard_stale"

    rt_none_type = SkyDiveRuntime(
        cfg,
        llm=_ScriptedLLM(['click 40 40\ntype "blocked"\n', 'done "ok"\n']),
        asr=MockASR(),
        executor=CallbackExecutor(lambda c, f: _async_ok(c)),
        history=HistoryStore(tmp_path, session_id="batch-none-type"),
    )
    rt_none_type.update_frame(base_jpg, 320, 180)
    res_none_type = asyncio.run(rt_none_type.submit_text("none type", wait=True))
    assert res_none_type["steps"][0]["actions"][1]["error"] == "aborted_guard_stale"

    # 4. Line 1 failure aborts line 2.
    async def _fail_first(cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        return ActionResult(command=cmd, ok=False, error="boom", simulated=False)

    rt_fail = SkyDiveRuntime(
        cfg,
        llm=_ScriptedLLM(["click 40 40\nclick 100 100\n", 'done "ok"\n']),
        asr=MockASR(),
        executor=CallbackExecutor(_fail_first),
        history=HistoryStore(tmp_path, session_id="batch-fail-l1"),
        fresh_frame_provider=lambda seq: ScreenFrame(jpeg_bytes=base_jpg, width=320, height=180, seq=seq, ts=time.time() + 0.01),
    )
    rt_fail.update_frame(base_jpg, 320, 180)
    res_fail = asyncio.run(rt_fail.submit_text("fail l1", wait=True))
    assert res_fail["steps"][0]["actions"][1]["error"] == "aborted_visual_change"

    # 5. Live speech event aborts line 2.
    rt_speech = SkyDiveRuntime(
        cfg,
        llm=_ScriptedLLM(["click 40 40\nclick 100 100\n", 'done "ok"\n']),
        asr=MockASR(),
        executor=CallbackExecutor(lambda c, f: _async_set_speech(rt_speech, c)),
        history=HistoryStore(tmp_path, session_id="batch-speech"),
        fresh_frame_provider=lambda seq: ScreenFrame(jpeg_bytes=base_jpg, width=320, height=180, seq=seq, ts=time.time() + 0.01),
    )
    rt_speech.update_frame(base_jpg, 320, 180)
    res_speech = asyncio.run(rt_speech.submit_text("speech abort", wait=True))
    assert res_speech["steps"][0]["actions"][1]["error"] == "aborted_visual_change"

    # 6. Direct `_annotate_pointer_marker` check skips simulated and failed actions.
    c1 = parse_action_line("click 40 40")
    c2 = parse_action_line("click 260 130")
    c3 = parse_action_line("click 300 160")
    assert c1 and c2 and c3
    base_fr = ScreenFrame(jpeg_bytes=base_jpg, width=320, height=180, seq=1)
    _, pt = SkyDiveRuntime._annotate_pointer_marker(
        base_fr,
        [
            ActionResult(command=c1, ok=True, simulated=False),
            ActionResult(command=c2, ok=True, error="aborted_visual_change", simulated=True),
            ActionResult(command=c3, ok=False, error="failed", simulated=False),
        ],
        coord_space="pixel",
    )
    assert pt == (40, 40)


async def _async_ok(cmd: ActionCommand) -> ActionResult:
    return ActionResult(command=cmd, ok=True, simulated=False)


async def _async_set_speech(rt: SkyDiveRuntime, cmd: ActionCommand) -> ActionResult:
    rt._live_speech_event.set()
    return ActionResult(command=cmd, ok=True, simulated=False)


# ----------------------------------------- 5. Adaptive settle & pull-mode wait early wakeup
def test_adaptive_settle_transition_wait_and_single_frame_archive(tmp_path: Path) -> None:
    pre_jpg = _jpeg(bg=(20, 20, 20), box=(130, 70, 190, 110), box_color=(240, 240, 240))
    # Button disappeared at clicked ROI -> click_roi_diff >= 0.25!
    first_after_jpg = _jpeg(bg=(20, 20, 20))
    # Secondary visual transition arrives ~120ms later (new page loaded!)
    final_page_jpg = _jpeg(bg=(20, 120, 220))

    start_mono = {"t": 0.0}
    polls = {"n": 0}

    def fresh_prov(seq: int) -> ScreenFrame:
        polls["n"] += 1
        elapsed = time.monotonic() - start_mono["t"] if start_mono["t"] else 0.0
        jpg = final_page_jpg if elapsed >= 0.14 else first_after_jpg
        return ScreenFrame(jpeg_bytes=jpg, width=320, height=180, seq=seq, ts=time.time() + 0.001)

    async def _exec(cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        if cmd.verb == "click":
            start_mono["t"] = time.monotonic()
        return ActionResult(command=cmd, ok=True, simulated=False)

    cfg = AppConfig(
        llm=_gemini_llm_cfg(),
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=False,
            adaptive_settle_enabled="on",
            gemini_fast_profile="on",
            adaptive_settle_min_ms=30,
            adaptive_settle_poll_ms=35,
            adaptive_settle_transition_ms=700,
            adaptive_settle_stable_frames=2,
            post_action_settle_ms=250,
            gemini_reflect_policy="on_anomaly",
            async_frame_archive=False,
        ),
    )
    llm = _ScriptedLLM(["click 160 90\n", 'done "saw new page"\n'])
    hist = HistoryStore(tmp_path, session_id="adaptive-transition")
    saved_labels: list[str] = []
    orig_save = hist.save_frame

    def spy_save(frame: ScreenFrame, *, label: str = "frame") -> ScreenFrame:
        saved_labels.append(label)
        return orig_save(frame, label=label)

    hist.save_frame = spy_save  # type: ignore[method-assign]

    rt = SkyDiveRuntime(
        cfg,
        llm=llm,
        asr=MockASR(),
        executor=CallbackExecutor(_exec),
        history=hist,
        fresh_frame_provider=fresh_prov,
    )
    rt.update_frame(pre_jpg, 320, 180)
    t0 = time.monotonic()
    with patch.object(rt, "_annotate_pointer_marker", wraps=rt._annotate_pointer_marker) as marker:
        res = asyncio.run(rt.submit_text("submit form", wait=True))
        marker.assert_not_called()
    elapsed = time.monotonic() - t0

    assert res["status"] == "completed"
    # Saw secondary transition AND returned early well before 700ms transition cap!
    assert polls["n"] >= 4
    assert elapsed < 0.65
    # Only the SINGLE final post-action frame was archived (no poll frame spam).
    assert saved_labels.count("after_step_1") == 1


def test_pull_mode_wait_exits_early_and_passes_frame_to_next_step(tmp_path: Path) -> None:
    base_jpg = _jpeg(bg=(10, 10, 10))
    changed_jpg = _jpeg(bg=(220, 180, 30))
    t_action = {"t": 0.0}

    def fresh_prov(seq: int) -> ScreenFrame:
        elapsed = time.monotonic() - t_action["t"] if t_action["t"] else 0.0
        jpg = changed_jpg if elapsed >= 0.08 else base_jpg
        return ScreenFrame(jpeg_bytes=jpg, width=320, height=180, seq=seq, ts=time.time() + 0.001)

    cfg = AppConfig(
        llm=_gemini_llm_cfg(),
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(dry_run=False, gemini_reflect_policy="on_anomaly"),
    )
    llm = _ScriptedLLM(["wait 2000\n", 'done "changed"\n'])
    rt = SkyDiveRuntime(
        cfg,
        llm=llm,
        asr=MockASR(),
        executor=CallbackExecutor(lambda c, f: _async_ok(c)),
        history=HistoryStore(tmp_path, session_id="pull-wait"),
        fresh_frame_provider=fresh_prov,
    )
    rt.update_frame(base_jpg, 320, 180)
    t_action["t"] = time.monotonic()
    t0 = time.monotonic()
    res = asyncio.run(rt.submit_text("wait for animation", wait=True))
    elapsed = time.monotonic() - t0

    assert res["status"] == "completed"
    # Exited way earlier than 2000ms after change + 2 stable polls!
    assert elapsed < 1.0
    # Frame handed directly to step 2 prompt.
    assert any(
        isinstance(p, dict) and p.get("type") == "image_url"
        for p in llm.fast_calls[1][-1]["content"]
    )


# ----------------- 6. Reflection policy, async archive, prefill skip, manages_wire_images
def test_on_anomaly_reflect_policy_prefill_skip_wire_images_and_async_archive(tmp_path: Path) -> None:
    jpg = _jpeg()
    cfg = AppConfig(
        llm=_gemini_llm_cfg(),
        context=ContextConfig(prefill_on_rollover=True, runs_dir=str(tmp_path)),
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=True,
            gemini_reflect_policy="on_anomaly",
            reflect_mode="smart",
            async_frame_archive=True,
        ),
    )
    llm = _ScriptedLLM(
        fast_script=["click 20 20\n", 'done "clean"\n'],
        cfg=cfg.llm,
        manages_wire_images=True,
    )
    hist = HistoryStore(tmp_path, session_id="policy-test")
    async_calls: list[str] = []
    orig_async = hist.save_frame_async

    def spy_async(frame: ScreenFrame, *, label: str = "frame") -> ScreenFrame:
        async_calls.append(label)
        return orig_async(frame, label=label)

    hist.save_frame_async = spy_async  # type: ignore[method-assign]
    close_calls = {"n": 0}
    orig_close = hist.close

    def spy_close() -> None:
        close_calls["n"] += 1
        orig_close()

    hist.close = spy_close  # type: ignore[method-assign]

    rt = SkyDiveRuntime(
        cfg,
        llm=llm,
        asr=MockASR(),
        executor=DryRunExecutor(),
        history=hist,
        frame_provider=lambda seq: ScreenFrame(jpeg_bytes=jpg, width=320, height=180, seq=seq, ts=time.time() + 1.0),
    )

    # Seed > 6 images so `prune_old_images` would run if `manages_wire_images` were False.
    for i in range(8):
        rt.memory.append_user(f"turn {i}", frame=ScreenFrame(jpeg_bytes=jpg, width=320, height=180, seq=i + 1))
        rt.memory.append_assistant("noop")
    rt.memory._needs_prefill = True

    async def _run() -> dict[str, Any]:
        res = await rt.submit_text("clean click done", wait=True)
        # Also test _store_captured_frame and _ingest_live_frame use save_frame_async.
        rt._store_captured_frame(ScreenFrame(jpeg_bytes=jpg, width=320, height=180, seq=99), "store_test")
        rt._ingest_live_frame(ScreenFrame(jpeg_bytes=_jpeg(bg=(99, 10, 10)), width=320, height=180, seq=100), label="live_test")
        await rt.aclose()
        return res

    res = asyncio.run(_run())
    assert res["status"] == "completed"
    # Clean done skipped reflection!
    assert len(llm.reflect_calls) == 0
    # manages_wire_images=True prevented memory.prune_old_images!
    assert rt.memory.stats()["attached_images"] >= 8
    # Gemini HTTP mode skipped background prefill!
    assert llm.prefill_called == 0
    # Async archive was used and history.close() was called on aclose().
    assert "store_test" in async_calls
    assert "live_test" in async_calls
    assert close_calls["n"] == 1


def test_settle_poll_count_after_secondary_change_and_ordinary_change(tmp_path: Path) -> None:
    cfg = AppConfig(
        llm=_gemini_llm_cfg(),
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(adaptive_settle_min_ms=0, adaptive_settle_poll_ms=10,
                          adaptive_settle_stable_frames=2, async_frame_archive=False),
    )
    rt = SkyDiveRuntime(cfg, llm=_ScriptedLLM([]), asr=MockASR(), executor=DryRunExecutor(),
                        history=HistoryStore(tmp_path, session_id="settle-count"))
    cmd = parse_action_line("click 160 90")
    assert cmd
    for transition in (True, False):
        frames = [
            ScreenFrame(jpeg_bytes=_jpeg(bg=(v, v, v)), width=320, height=180, seq=i, ts=float(i))
            for i, v in enumerate([20, 100, 220, 220, 220])
        ]
        pull = AsyncMock(side_effect=frames[2:])
        with patch.object(rt, "_pull_fresh_candidate", pull):
            frame, fresh = asyncio.run(rt._capture_post_action_frame_adaptive(
                "settle", fresh_after=0, pre_turn_frame=frames[0],
                step_results=[ActionResult(command=cmd, ok=True, simulated=False)] if transition else [],
                cached_first_fresh=frames[1],
            ))
        assert fresh and frame is not None
        assert pull.await_count == (2 if transition else 3)


def test_fast_marker_retained_on_miss_or_failure(tmp_path: Path) -> None:
    for ok in (True, False):
        async def execute(cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
            return ActionResult(command=cmd, ok=ok, simulated=False, error=None if ok else "failed")

        cfg = AppConfig(
            llm=_gemini_llm_cfg(),
            vad=VADConfig(backend="energy"),
            agent=AgentConfig(dry_run=False, gemini_fast_profile="on", adaptive_settle_enabled="off", post_action_settle_ms=0,
                              gemini_reflect_policy="on_anomaly", async_frame_archive=False),
        )
        before = _jpeg(bg=(20, 20, 20))
        after = before if ok else _jpeg(bg=(220, 220, 220))
        rt = SkyDiveRuntime(
            cfg, llm=_ScriptedLLM(["click 160 90\n", 'done "ok"\n']), asr=MockASR(),
            executor=CallbackExecutor(execute), history=HistoryStore(tmp_path, session_id=f"marker-{ok}"),
            fresh_frame_provider=lambda seq: ScreenFrame(
                jpeg_bytes=after, width=320, height=180, seq=seq, ts=time.time() + 1),
        )
        rt.update_frame(before, 320, 180)
        annotate = rt._annotate_pointer_marker
        with patch.object(rt, "_annotate_pointer_marker", wraps=annotate) as marker:
            asyncio.run(rt.submit_text("click button", wait=True))
            marker.assert_called_once()
            _, point = annotate(*marker.call_args.args, **marker.call_args.kwargs)
            assert point == (160, 90)


# ------------------------------------------- 7. Rev-2 adversarial review regressions
def test_rev2_unverified_done_deferred_without_batching(tmp_path: Path) -> None:
    jpg = _jpeg()
    cfg_no_batch = AppConfig(
        llm=_gemini_llm_cfg(),
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=True,
            gemini_fast_profile="on",
            gemini_batch_max_gui_actions=1,
            gemini_reflect_policy="on_anomaly",
            fast_burst_max_steps=4,
        ),
    )
    llm_nb = _ScriptedLLM(['click 50 50\ndone "too early"\n', 'done "verified"\n'], cfg=cfg_no_batch.llm)
    rt_nb = SkyDiveRuntime(
        cfg_no_batch,
        llm=llm_nb,
        asr=MockASR(),
        executor=DryRunExecutor(),
        history=HistoryStore(tmp_path, session_id="rev2-done-nobatch"),
        frame_provider=lambda seq: ScreenFrame(jpeg_bytes=jpg, width=320, height=180, seq=seq, ts=time.time() + 1.0),
    )
    res_nb = asyncio.run(rt_nb.submit_text("click and done", wait=True))
    assert res_nb["status"] == "completed"
    assert res_nb["total_steps"] == 2
    assert res_nb["steps"][0]["actions"][1]["error"] == "deferred_unverified_done"
    assert res_nb["steps"][0]["actions"][1]["simulated"] is True
    assert "SKIPPED(deferred_unverified_done)" in _text_of(llm_nb.fast_calls[1][-1])

    # proactive_watch=True also disables batching_active; click + done must still defer done in Gemini HTTP mode.
    cfg_watch = AppConfig(
        llm=_gemini_llm_cfg(),
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=True,
            gemini_fast_profile="on",
            gemini_batch_max_gui_actions=2,
            gemini_reflect_policy="on_anomaly",
            fast_burst_max_steps=4,
        ),
    )
    llm_w = _ScriptedLLM(['click 50 50\ndone "too early"\n', 'done "verified"\n'], cfg=cfg_watch.llm)
    rt_w = SkyDiveRuntime(
        cfg_watch,
        llm=llm_w,
        asr=MockASR(),
        executor=DryRunExecutor(),
        history=HistoryStore(tmp_path, session_id="rev2-done-watch"),
        frame_provider=lambda seq: ScreenFrame(jpeg_bytes=jpg, width=320, height=180, seq=seq, ts=time.time() + 1.0),
    )
    res_w = asyncio.run(
        rt_w.submit_screen_watch(ScreenFrame(jpeg_bytes=jpg, width=320, height=180, seq=1), change_ratio=0.5, wait=True)
    )
    assert res_w["status"] == "completed"
    assert res_w["total_steps"] == 2
    assert res_w["steps"][0]["actions"][1]["error"] == "deferred_unverified_done"
    assert res_w["steps"][0]["actions"][1]["simulated"] is True


def test_rev2_last_gui_post_frame_fresh_persists_for_on_anomaly(tmp_path: Path) -> None:
    jpg = _jpeg()
    cfg = AppConfig(
        llm=_gemini_llm_cfg(),
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=False,
            gemini_fast_profile="on",
            gemini_reflect_policy="on_anomaly",
            adaptive_settle_enabled="off",
            post_action_settle_ms=0,
            post_action_fresh_timeout_ms=20,
            fast_burst_max_steps=4,
        ),
    )
    # Step 1 returns a stale frame (ts far in the past); step 2 emits done -> MUST trigger reflection!
    llm = _ScriptedLLM(
        fast_script=["click 20 20\n", 'done "done blindly"\n'],
        reflect_decisions=[{"task_completed": True, "should_continue": False, "next_action_plan": ""}],
        cfg=cfg.llm,
    )
    rt = SkyDiveRuntime(
        cfg,
        llm=llm,
        asr=MockASR(),
        executor=CallbackExecutor(lambda c, f: _async_ok(c)),
        history=HistoryStore(tmp_path, session_id="rev2-stale-persist"),
        frame_provider=lambda seq: ScreenFrame(jpeg_bytes=jpg, width=320, height=180, seq=seq, ts=1.0),
    )
    res = asyncio.run(rt.submit_text("stale then done", wait=True))
    assert res["status"] == "completed"
    assert len(llm.reflect_calls) == 1

    # Fresh pull-wait frame between stale GUI step 1 and done step 3 resets last_gui_post_frame_fresh -> skips reflection.
    call_n = {"n": 0}

    def fresh_only_on_wait(seq: int) -> ScreenFrame | None:
        call_n["n"] += 1
        # During wait (after step 1's timeout), return a fresh frame so pull_wait_frame is populated.
        return ScreenFrame(jpeg_bytes=jpg, width=320, height=180, seq=seq, ts=time.time() + 10.0) if call_n["n"] >= 2 else None

    llm_rec = _ScriptedLLM(
        fast_script=["click 20 20\n", "wait 120\n", 'done "verified after wait"\n'],
        cfg=cfg.llm,
    )
    rt_rec = SkyDiveRuntime(
        cfg,
        llm=llm_rec,
        asr=MockASR(),
        executor=CallbackExecutor(lambda c, f: _async_ok(c)),
        history=HistoryStore(tmp_path, session_id="rev2-stale-reset"),
        fresh_frame_provider=fresh_only_on_wait,
    )
    res_rec = asyncio.run(rt_rec.submit_text("stale then wait then done", wait=True))
    assert res_rec["status"] == "completed"
    assert len(llm_rec.reflect_calls) == 0


def test_rev2_skipped_formatting_in_runtime_and_reflector(tmp_path: Path) -> None:
    fast_sys = build_gemini_fast_system_prompt("macos", coord_space="pixel", allow_batching=True)
    mem = SharedKVCacheMemory32K(fast_sys)
    llm = _ScriptedLLM(
        [],
        reflect_decisions=[{"task_completed": True, "should_continue": False, "next_action_plan": ""}],
    )
    ref = PostActionReflector(llm)
    c_ok = parse_action_line("click 10 20")
    c_skip = parse_action_line("click 30 40")
    c_err = parse_action_line("click 50 60")
    assert c_ok and c_skip and c_err

    asyncio.run(
        ref.evaluate(
            goal="g",
            step=1,
            action_results=[
                ActionResult(command=c_ok, ok=True, simulated=True, error=None),
                ActionResult(command=c_skip, ok=True, simulated=True, error="aborted_guard_stale"),
                ActionResult(command=c_err, ok=False, simulated=False, error="boom"),
            ],
            memory=mem,
            post_action_frame=ScreenFrame(jpeg_bytes=_jpeg(), width=320, height=180, seq=1),
            history_path="/tmp/h.txt",
        )
    )
    prompt_txt = _text_of(llm.reflect_calls[0][-1])
    assert "click 10 20 -> ok" in prompt_txt
    assert "click 30 40 -> SKIPPED(aborted_guard_stale)" in prompt_txt
    assert "click 50 60 -> error: boom" in prompt_txt

    # Verify runtime pending_fast_summary reports SKIPPED(...) instead of OK.
    jpg = _jpeg()
    cfg = AppConfig(
        llm=_gemini_llm_cfg(),
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=False,
            gemini_fast_profile="on",
            gemini_batch_max_gui_actions=2,
            batch_inter_action_ms=5,
            post_action_settle_ms=0,
            fast_burst_max_steps=4,
        ),
    )
    llm_rt = _ScriptedLLM(['click 10 20\ntype "nope"\n', 'done "ok"\n'], cfg=cfg.llm)
    rt = SkyDiveRuntime(
        cfg,
        llm=llm_rt,
        asr=MockASR(),
        executor=CallbackExecutor(lambda c, f: _async_ok(c)),
        history=HistoryStore(tmp_path, session_id="rev2-skipped-summary"),
    )
    rt.update_frame(jpg, 320, 180)
    asyncio.run(rt.submit_text("check summary", wait=True))
    step2_prompt = _text_of(llm_rt.fast_calls[1][-1])
    assert "click 10 20 -> OK" in step2_prompt
    assert 'type "nope" -> SKIPPED(aborted_guard_stale)' in step2_prompt


def test_rev2_scroll_and_nav_press_keys_are_batch_barriers(tmp_path: Path) -> None:
    base_jpg = _jpeg()
    scripts = [
        "scroll 100 100 0 -3\nclick 50 50\n",
        "press f5\nclick 50 50\n",
        "press back\nclick 50 50\n",
        "press home\nclick 50 50\n",
        "press recent\nclick 50 50\n",
        "press win\nclick 50 50\n",
        "press super\nclick 50 50\n",
    ]
    for idx, script in enumerate(scripts):
        cfg = AppConfig(
            llm=_gemini_llm_cfg(),
            vad=VADConfig(backend="energy"),
            agent=AgentConfig(
                dry_run=False,
                gemini_fast_profile="on",
                gemini_batch_max_gui_actions=2,
                batch_inter_action_ms=5,
                post_action_settle_ms=0,
                fast_burst_max_steps=1,
            ),
        )
        rt = SkyDiveRuntime(
            cfg,
            llm=_ScriptedLLM([script, 'done "ok"\n'], cfg=cfg.llm),
            asr=MockASR(),
            executor=CallbackExecutor(lambda c, f: _async_ok(c)),
            history=HistoryStore(tmp_path, session_id=f"rev2-barrier-{idx}"),
            fresh_frame_provider=lambda seq: ScreenFrame(jpeg_bytes=base_jpg, width=320, height=180, seq=seq, ts=time.time() + 0.01),
        )
        rt.update_frame(base_jpg, 320, 180)
        res = asyncio.run(rt.submit_text("barrier check", wait=True))
        actions = res["steps"][0]["actions"]
        assert actions[0]["error"] is None, f"{script!r}: line 1 failed"
        assert actions[1]["error"] == "deferred_batch_barrier", f"{script!r}: got {actions[1]}"
        assert actions[1]["simulated"] is True


def test_rev2_dry_run_prechecks_post_pull_abort_and_non_pointer_stale_guard(tmp_path: Path) -> None:
    base_jpg = _jpeg()
    cfg_dry = AppConfig(
        llm=_gemini_llm_cfg(),
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=True,
            gemini_fast_profile="on",
            gemini_batch_max_gui_actions=2,
            batch_inter_action_ms=5,
            post_action_settle_ms=0,
            fast_burst_max_steps=1,
        ),
    )

    # A. dry_run=True aborts line 2 when line 1 fails.
    async def _fail_l1(cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        return ActionResult(command=cmd, ok=False, error="boom", simulated=True)

    rt_fail = SkyDiveRuntime(
        cfg_dry,
        llm=_ScriptedLLM(['click 10 20\ntype "nope"\n', 'done "ok"\n'], cfg=cfg_dry.llm),
        asr=MockASR(),
        executor=CallbackExecutor(_fail_l1),
        history=HistoryStore(tmp_path, session_id="rev2-dry-fail"),
    )
    res_fail = asyncio.run(rt_fail.submit_text("dry fail", wait=True))
    assert res_fail["steps"][0]["actions"][1]["error"] == "aborted_visual_change"
    assert res_fail["steps"][0]["actions"][1]["simulated"] is True

    # B. dry_run=True aborts line 2 when live speech event is set during line 1.
    rt_speech = SkyDiveRuntime(
        cfg_dry,
        llm=_ScriptedLLM(["click 10 20\nclick 30 40\n", 'done "ok"\n'], cfg=cfg_dry.llm),
        asr=MockASR(),
        executor=CallbackExecutor(lambda c, f: _async_set_speech(rt_speech, c)),
        history=HistoryStore(tmp_path, session_id="rev2-dry-speech"),
    )
    res_speech = asyncio.run(rt_speech.submit_text("dry speech", wait=True))
    assert res_speech["steps"][0]["actions"][1]["error"] == "aborted_visual_change"
    assert res_speech["steps"][0]["actions"][1]["simulated"] is True

    # C. Post-pull _live_speech_event aborts line 2 even when guard frame itself is unchanged.
    cfg_real = AppConfig(
        llm=_gemini_llm_cfg(),
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=False,
            gemini_fast_profile="on",
            gemini_batch_max_gui_actions=2,
            batch_inter_action_ms=5,
            post_action_settle_ms=0,
            fast_burst_max_steps=1,
        ),
    )
    ran_post: list[str] = []

    async def _exec_post(cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        ran_post.append(cmd.raw)
        return ActionResult(command=cmd, ok=True, simulated=False)

    def _pull_sets_speech(seq: int) -> ScreenFrame:
        rt_post._live_speech_event.set()
        return ScreenFrame(jpeg_bytes=base_jpg, width=320, height=180, seq=seq, ts=time.time() + 0.01)

    rt_post = SkyDiveRuntime(
        cfg_real,
        llm=_ScriptedLLM(['click 10 20\npress tab\n', 'done "ok"\n'], cfg=cfg_real.llm),
        asr=MockASR(),
        executor=CallbackExecutor(_exec_post),
        history=HistoryStore(tmp_path, session_id="rev2-post-pull-speech"),
        fresh_frame_provider=_pull_sets_speech,
    )
    rt_post.update_frame(base_jpg, 320, 180)
    res_post = asyncio.run(rt_post.submit_text("post pull speech", wait=True))
    assert ran_post == ["click 10 20"]
    assert res_post["steps"][0]["actions"][1]["error"] == "aborted_visual_change"

    # D. guard_frame is None aborts press/hotkey too with aborted_guard_stale.
    for idx, cmd2 in enumerate(["press tab", "hotkey cmd+c", 'type "abc"']):
        rt_stale = SkyDiveRuntime(
            cfg_real,
            llm=_ScriptedLLM([f"click 10 20\n{cmd2}\n", 'done "ok"\n'], cfg=cfg_real.llm),
            asr=MockASR(),
            executor=CallbackExecutor(lambda c, f: _async_ok(c)),
            history=HistoryStore(tmp_path, session_id=f"rev2-stale-{idx}"),
        )
        rt_stale.update_frame(base_jpg, 320, 180)
        res_stale = asyncio.run(rt_stale.submit_text("stale guard", wait=True))
        assert res_stale["steps"][0]["actions"][1]["error"] == "aborted_guard_stale"
        assert res_stale["steps"][0]["actions"][1]["simulated"] is True


def test_rev2_period2_and_period3_hard_repetition_caps(tmp_path: Path) -> None:
    distinct = [_jpeg(bg=((i * 41) % 255, (i * 97) % 255, (i * 151) % 255)) for i in range(16)]
    cfg = AppConfig(
        llm=_gemini_llm_cfg(),
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=True,
            fast_burst_max_steps=12,
            gemini_reflect_policy="on_anomaly",
        ),
    )

    # Period-2 repeated 3 times (6 steps) with visual changes >= 0.015 on every frame -> triggers reflection!
    idx2 = {"i": 0}

    def prov2(seq: int) -> ScreenFrame:
        jpg = distinct[idx2["i"] % len(distinct)]
        idx2["i"] += 1
        return ScreenFrame(jpeg_bytes=jpg, width=320, height=180, seq=seq, ts=time.time() + 1.0)

    llm2 = _ScriptedLLM(["click 10 10\n", "click 20 20\n"] * 3 + ['done "ok"\n'], cfg=cfg.llm)
    rt2 = SkyDiveRuntime(
        cfg,
        llm=llm2,
        asr=MockASR(),
        executor=DryRunExecutor(),
        history=HistoryStore(tmp_path, session_id="rev2-cycle-p2"),
        frame_provider=prov2,
    )
    res2 = asyncio.run(rt2.submit_text("period 2 loop", wait=True))
    assert res2["status"] == "completed"
    assert len(llm2.reflect_calls) >= 1
    assert "2-step repeating loop" in _text_of(llm2.reflect_calls[0][-1])

    # Period-3 repeated 3 times (9 steps) with visual changes >= 0.015 on every frame -> triggers reflection!
    idx3 = {"i": 0}

    def prov3(seq: int) -> ScreenFrame:
        jpg = distinct[idx3["i"] % len(distinct)]
        idx3["i"] += 1
        return ScreenFrame(jpeg_bytes=jpg, width=320, height=180, seq=seq, ts=time.time() + 1.0)

    llm3 = _ScriptedLLM(["click 10 10\n", "click 20 20\n", "click 30 30\n"] * 3 + ['done "ok"\n'], cfg=cfg.llm)
    rt3 = SkyDiveRuntime(
        cfg,
        llm=llm3,
        asr=MockASR(),
        executor=DryRunExecutor(),
        history=HistoryStore(tmp_path, session_id="rev2-cycle-p3"),
        frame_provider=prov3,
    )
    res3 = asyncio.run(rt3.submit_text("period 3 loop", wait=True))
    assert res3["status"] == "completed"
    assert len(llm3.reflect_calls) >= 1
    assert "3-step repeating loop" in _text_of(llm3.reflect_calls[0][-1])


def test_rev2_adaptive_settle_stall_cancel_and_guard_frame_anchor(tmp_path: Path) -> None:
    cfg = AppConfig(
        llm=_gemini_llm_cfg(),
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=False,
            gemini_fast_profile="on",
            adaptive_settle_enabled="on",
            adaptive_settle_min_ms=0,
            adaptive_settle_poll_ms=15,
            adaptive_settle_max_ms=180,
            adaptive_settle_transition_ms=180,
            adaptive_settle_stable_frames=2,
            async_frame_archive=False,
        ),
    )

    # A. Stalled capture (cand=None) never counts as stable; keeps polling until deadline.
    rt_stall = SkyDiveRuntime(
        cfg,
        llm=_ScriptedLLM([]),
        asr=MockASR(),
        executor=DryRunExecutor(),
        history=HistoryStore(tmp_path, session_id="rev2-stall-settle"),
    )
    f0 = ScreenFrame(jpeg_bytes=_jpeg(bg=(10, 10, 10)), width=320, height=180, seq=1, ts=1.0)
    f1 = ScreenFrame(jpeg_bytes=_jpeg(bg=(200, 200, 200)), width=320, height=180, seq=2, ts=2.0)
    pull_none = AsyncMock(return_value=None)
    with patch.object(rt_stall, "_pull_fresh_candidate", pull_none):
        out, fresh = asyncio.run(
            rt_stall._capture_post_action_frame_adaptive(
                "stall", fresh_after=0.0, pre_turn_frame=f0, step_results=[], cached_first_fresh=f1
            )
        )
    assert fresh is True and out is not None
    # With poll=15ms and max=180ms, it must NOT break after just 2 None pulls!
    assert pull_none.await_count >= 5

    # B. Cancel event exits adaptive settle poll loop immediately.
    rt_cancel = SkyDiveRuntime(
        cfg,
        llm=_ScriptedLLM([]),
        asr=MockASR(),
        executor=DryRunExecutor(),
        history=HistoryStore(tmp_path, session_id="rev2-cancel-settle"),
    )
    pulls_cancel = {"n": 0}

    async def _pull_then_cancel(fresh_after: float, timeout_ms: int) -> ScreenFrame | None:
        pulls_cancel["n"] += 1
        rt_cancel._cancel_event.set()
        return None

    with patch.object(rt_cancel, "_pull_fresh_candidate", side_effect=_pull_then_cancel):
        asyncio.run(
            rt_cancel._capture_post_action_frame_adaptive(
                "cancel", fresh_after=0.0, pre_turn_frame=f0, step_results=[], cached_first_fresh=f1
            )
        )
    assert pulls_cancel["n"] == 1

    # C. Pull-mode wait does NOT count cand=None as stable.
    cfg_wait = AppConfig(
        llm=_gemini_llm_cfg(),
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(dry_run=False, gemini_reflect_policy="on_anomaly"),
    )
    base_jpg = _jpeg(bg=(10, 10, 10))
    chg_jpg = _jpeg(bg=(240, 200, 40))
    wait_calls = {"n": 0}

    def _wait_pull(seq: int) -> ScreenFrame | None:
        wait_calls["n"] += 1
        if wait_calls["n"] == 1:
            return ScreenFrame(jpeg_bytes=chg_jpg, width=320, height=180, seq=seq, ts=time.time() + 0.01)
        return None

    rt_wait = SkyDiveRuntime(
        cfg_wait,
        llm=_ScriptedLLM(["wait 550\n", 'done "ok"\n'], cfg=cfg_wait.llm),
        asr=MockASR(),
        executor=CallbackExecutor(lambda c, f: _async_ok(c)),
        history=HistoryStore(tmp_path, session_id="rev2-wait-stall"),
        fresh_frame_provider=_wait_pull,
    )
    rt_wait.update_frame(base_jpg, 320, 180)
    t0 = time.monotonic()
    asyncio.run(rt_wait.submit_text("wait stall", wait=True))
    elapsed = time.monotonic() - t0
    # Must wait close to 550ms instead of early-exiting on 2 None pulls (~300ms)!
    assert elapsed >= 0.45
    assert wait_calls["n"] >= 4

    # D. aborted_guard_frame passes ts > last_exec_finished_ts even if a later `say` finishes afterwards.
    cfg_anchor = AppConfig(
        llm=_gemini_llm_cfg(),
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(
            dry_run=False,
            gemini_fast_profile="on",
            gemini_batch_max_gui_actions=2,
            batch_inter_action_ms=5,
            adaptive_settle_enabled="on",
            adaptive_settle_min_ms=0,
            adaptive_settle_poll_ms=10,
            adaptive_settle_max_ms=60,
            post_action_settle_ms=10,
            fast_burst_max_steps=1,
            async_frame_archive=False,
        ),
    )
    guard_ts_box = {"ts": 0.0}

    async def _exec_slow_say(cmd: ActionCommand, frame: ScreenFrame | None) -> ActionResult:
        if cmd.verb == "say":
            await asyncio.sleep(0.05)
        return ActionResult(command=cmd, ok=True, simulated=False)

    def _guard_frame_fn(seq: int) -> ScreenFrame:
        ts = time.time() + 0.001
        guard_ts_box["ts"] = ts
        return ScreenFrame(jpeg_bytes=chg_jpg, width=320, height=180, seq=seq, ts=ts)

    rt_anchor = SkyDiveRuntime(
        cfg_anchor,
        llm=_ScriptedLLM(['click 10 10\nclick 200 100\nsay "after abort"\n'], cfg=cfg_anchor.llm),
        asr=MockASR(),
        executor=CallbackExecutor(_exec_slow_say),
        history=HistoryStore(tmp_path, session_id="rev2-guard-anchor"),
        fresh_frame_provider=_guard_frame_fn,
    )
    rt_anchor.update_frame(base_jpg, 320, 180)
    orig_adaptive = rt_anchor._capture_post_action_frame_adaptive
    seen_fresh_after: list[tuple[float, float]] = []

    async def _spy_adaptive(*args: Any, **kwargs: Any) -> tuple[ScreenFrame | None, bool]:
        cf = kwargs.get("cached_first_fresh")
        fa = kwargs.get("fresh_after", 0.0)
        if cf is not None:
            seen_fresh_after.append((fa, cf.ts))
        return await orig_adaptive(*args, **kwargs)

    with patch.object(rt_anchor, "_capture_post_action_frame_adaptive", side_effect=_spy_adaptive):
        asyncio.run(rt_anchor.submit_text("anchor test", wait=True))
    assert seen_fresh_after, "expected aborted_guard_frame to be passed to adaptive settle"
    fa_val, cf_ts = seen_fresh_after[0]
    assert cf_ts > fa_val


def test_native_compact_continuation_keeps_static_screen(tmp_path: Path) -> None:
    """An unchanged viewport still needs to reach the model after planning."""
    cfg = AppConfig(
        llm=_gemini_llm_cfg(),
        context=ContextConfig(runs_dir=str(tmp_path), prefill_on_rollover=False),
        vad=VADConfig(backend="energy"),
        agent=AgentConfig(dry_run=True, gemini_fast_profile="on", reflect_mode="smart"),
    )
    cfg.llm.gemini_http_transport = "native"
    cfg.llm.gemini_wire_cache_strategy = "stateless_compact"
    llm = _ScriptedLLM(
        ["escalate \"observe\"\n", "done \"ready\"\n"],
        [{"task_completed": False, "should_continue": True, "next_action_plan": "read again"},
         {"task_completed": True, "should_continue": False, "next_action_plan": ""}],
        cfg=cfg.llm, manages_wire_images=True,
    )
    raw = _jpeg()
    rt = SkyDiveRuntime(
        cfg, llm=llm, asr=MockASR(), executor=DryRunExecutor(),
        history=HistoryStore(tmp_path,session_id="still"),
        frame_provider=lambda seq: ScreenFrame(raw, 320, 180, seq=seq),
    )

    async def run():
        try:
            await rt.submit_text("inspect the static page", wait=True)
        finally:
            await rt.aclose()

    asyncio.run(run())
    assert len(llm.fast_calls) == 2
    from skydive_agent.llm.gemini_native import GeminiNativeTransport
    p = GeminiNativeTransport().build_payload(llm.fast_calls[1], cfg=cfg.llm, model="gemini-helium", mode="fast")
    assert any("inlineData" in item for item in p["contents"][-1]["parts"])
