import pytest

from skydive_agent.agent.prompts import (
    build_gemini_cleanup_system_prompt,
    build_gemini_fast_system_prompt,
    build_gemini_reflect_system_prompt,
)
from skydive_agent.context.memory import SharedKVCacheMemory32K, estimate_text_tokens


@pytest.mark.parametrize("target", ["macos", "windows", "linux", "android"])
@pytest.mark.parametrize("space", ["pixel", "normalized"])
@pytest.mark.parametrize("batch", [True, False])
def test_fast_prompt(target, space, batch):
    prompt = build_gemini_fast_system_prompt(target, coord_space=space, allow_batching=batch)
    assert estimate_text_tokens(prompt) < 450
    assert target in prompt.lower()
    assert ("pixel" if space == "pixel" else "normalized 0..1000") in prompt
    assert "red crosshair" in prompt.lower()
    for key in ("task_completed", "should_continue", "next_action_plan", "LOW_THINK_REFLECT", "{", "}"):
        assert key not in prompt
    desktop, drawing = prompt.split("Overlay (")
    overlay, canvas = drawing.split("In-app canvas")
    for section, verbs in (
        (desktop, "say open_app open_url move click double_click right_click drag mouse_down mouse_up "
                  "scroll type press hotkey wait escalate noop done"),
        (overlay, "pen marker circle ellipse label caption clear"),
        (canvas, "stroke circle ellipse"),
    ):
        assert set(verbs.split()) <= {line.split()[0] for line in section.splitlines() if line.strip()}
    assert ("2 deterministic actions" in prompt) == batch
    assert ("At most 1 GUI action" in prompt) != batch
    assert "Never emit done" in prompt


@pytest.mark.parametrize("host", ["win32", "linux"])
def test_reflect_prompt(host):
    prompt = build_gemini_reflect_system_prompt("android", host_platform=host, coord_space="normalized")
    assert 180 <= estimate_text_tokens(prompt) <= 220
    assert ("cmd.exe" in prompt) == (host == "win32")
    for key in ("task_completed", "should_continue", "next_action_plan", "run_bash", "recall_history"):
        assert key in prompt


def test_cleanup_prompt():
    prompt = build_gemini_cleanup_system_prompt()
    assert 70 <= estimate_text_tokens(prompt) <= 90
    for key in ("resolved_items", "remaining_active_watches", "should_keep_watching"):
        assert key in prompt


@pytest.mark.parametrize("override", [None, "", "alternate"])
def test_prompt_override_is_call_local(override):
    memory = SharedKVCacheMemory32K("original")
    memory.append_user("request")
    before = memory.messages()
    expected = {"role": "system", "content": "original" if override is None else override}
    assert memory.messages(system_prompt_override=override) == [expected, *before[1:]]
    probe = memory.messages_with_ephemeral_user("[probe]", system_prompt_override=override)
    assert probe == [expected, *memory.messages_with_ephemeral_user("[probe]")[1:]]
    assert memory.system_prompt == "original"
    assert memory.messages() == before
