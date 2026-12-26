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


@pytest.mark.parametrize("allow_state", [False, True])
def test_revision_check_is_independent_of_state(allow_state):
    base = build_gemini_fast_system_prompt(allow_state=allow_state)
    checked = build_gemini_fast_system_prompt(allow_state=allow_state, revision_checks=True)
    assert checked.startswith(base)
    assert ("# state:" in checked) is allow_state
    assert "both its item and field" in checked and "both its item and field" not in base


def test_isolated_host_capabilities_are_explicit():
    for space in ("normalized", "pixel"):
        default = build_gemini_fast_system_prompt(coord_space=space)
        assert '"verb":"cue"' not in default and '"verb":"hold"' not in default
        offered = build_gemini_fast_system_prompt(coord_space=space, visual_cue=True, timed_hold=True)
        assert ('"verb":"cue"' in offered) == (space == "normalized")
        assert '"verb":"hold"' in offered


def test_opt_in_examples_parse_as_single_commands():
    from skydive_agent.actions.parser import parse_action_line
    text = build_gemini_fast_system_prompt(coord_space="normalized", visual_cue=True, timed_hold=True)
    commands = [parse_action_line(t.partition("}")[0] + "}") for t in text.split("one JSON line ")[1:]]
    assert [c.verb for c in commands] == ["cue", "hold"]
    assert len(commands[0].args["bindings"]) == 1 and commands[1].args["ms"] == 250
