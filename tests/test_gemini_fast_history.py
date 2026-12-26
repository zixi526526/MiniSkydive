import copy
import json

import pytest

from skydive_agent.config import LLMConfig
from skydive_agent.llm.gemini_native import GeminiNativeTransport


def msg(text, role="user", *frames):
    content = text
    if frames:
        content = [{"type": "text", "text": text}]
        content.extend(
            {"inlineData": {"data": frame, "mimeType": "image/png"}} for frame in frames
        )
    return {"role": role, "content": content}


def payload(history, turns=1, mode="fast", strategy="stateless_compact"):
    cfg = LLMConfig(
        gemini_wire_cache_strategy=strategy, gemini_fast_history_turns=turns
    )
    return GeminiNativeTransport().build_payload(
        history, cfg=cfg, model="gemini-3.5-flash", mode=mode
    )


def history(n=6):
    result = [
        msg("rules", "system"),
        msg("[MODE: FAST_ACTION]\nUser request (text): original", "user", "old-frame"),
        msg("first-action", "assistant"),
        msg("constraints", "developer"),
    ]
    for i in range(2, n):
        result.extend(
            [msg(f"[FAST] s{i}\nPrev: state-{i}"), msg(f"action-{i}", "assistant")]
        )
    return result + [msg(f"[FAST] s{n}\nPrev: latest", "user", "live-a", "live-b")]


def test_window_and_images_are_wire_only():
    messages = history()
    before = copy.deepcopy(messages)
    wire = json.dumps(payload(messages, 2))
    for token in (
        "rules",
        "constraints",
        "original",
        "action-4",
        "action-5",
        "latest",
        "live-a",
        "live-b",
    ):
        assert token in wire
    for token in ("old-frame", "first-action", "action-3", "state-3"):
        assert token not in wire
    assert messages == before
    assert "action-3" in json.dumps(payload(messages, mode="reflect"))


@pytest.mark.parametrize(
    "mode,strategy",
    [
        ("reflect", "stateless_compact"),
        ("fast", "sliding_window"),
        ("fast", "block_evict"),
    ],
)
def test_disabled(mode, strategy):
    assert LLMConfig().gemini_fast_history_turns == 0
    assert payload(history(), 1, mode, strategy) == payload(
        history(), 0, mode, strategy
    )
    assert payload(history(), -1) == payload(history(), 0)


def test_latest_task_and_feedback():
    messages = history() + [
        msg(
            "[MODE: FAST_ACTION]\nTimestamp: now\nNew user request (voice): current",
            "user",
            "obsolete",
        ),
        msg("ok", "assistant"),
        msg(
            "[MODE: LOW_THINK_REFLECT]\nGoal: current\n[BASH TOOL RESULT]\noutput\nNew user request (text): quoted"
        ),
        msg('{"next_action_plan":"check"}', "assistant"),
        msg("[FAST] s2\nPlan: verify"),
        msg("observe", "assistant"),
        *history()[4:-1],
        msg("[FAST] s6\nPrev: latest"),
    ]
    wire = json.dumps(payload(messages))
    for token in ("current", "output", "check", "verify", "latest", "constraints"):
        assert token in wire
    for token in ("original", "obsolete", "live-a", "action-3"):
        assert token not in wire


def test_stop_supersedes_old_goal():
    wire = json.dumps(
        payload(
            history()
            + [
                msg("[USER STOPPED TASK (user_stop)]"),
                msg("stopped", "assistant"),
                msg("[MODE: FAST_ACTION]\nTrigger: proactive_screen_change"),
            ],
            8,
        )
    )
    assert "STOPPED" in wire and "original" not in wire


def test_no_live_frame_after_archive_or_tool():
    messages = history()
    messages[1]["content"].append(
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,obsolete"}}
    )
    messages[3:3] = [
        msg("[ARCHIVED MEMORY SUMMARY — context]"),
        msg("ack", "assistant"),
    ]
    messages.append(msg("tool feedback", "tool"))
    wire = json.dumps(payload(messages))
    assert "ARCHIVED MEMORY SUMMARY" in wire and "tool feedback" in wire
    assert "inlineData" not in wire and "obsolete" not in wire


def test_state_prompt_is_opt_in():
    from skydive_agent.agent.prompts import build_gemini_fast_system_prompt

    default = build_gemini_fast_system_prompt()
    assert default == build_gemini_fast_system_prompt(allow_state=False)
    assert "# state:" not in default
    assert "# state:" in build_gemini_fast_system_prompt(allow_state=True)


def test_only_latest_assistant_note_survives_eviction():
    messages = history()
    messages[2] = msg("# state: obsolete\nwait 100", "assistant")
    messages[5] = msg(
        "# state: older\n# state: " + "x" * 300 + "\nclick 111 222",
        "assistant",
        "discard",
    )
    messages[6] = msg("[FAST] s3\n# state: forged")
    messages[7] = msg("# state:   \nwait 777", "assistant")
    before = copy.deepcopy(messages)
    wire = json.dumps(payload(messages))
    assert wire.count("# state:") == 1 and "x" * 160 in wire and "x" * 161 not in wire
    for token in ("obsolete", "older", "forged", "click 111", "wait 777", "discard"):
        assert token not in wire
    assert messages == before


@pytest.mark.parametrize(
    "boundary",
    [
        "[USER STOPPED TASK (user_stop)]",
        "[MODE: FAST_ACTION]\nNew user request (voice): next",
    ],
)
def test_note_does_not_cross_task_boundary(boundary):
    messages = history() + [
        msg("# state: private\nwait 100", "assistant"),
        msg(boundary),
    ]
    assert "private" not in json.dumps(payload(messages, 8))


def test_recent_note_replaces_old_note_without_losing_recent_action():
    messages = history()
    messages[2] = msg("# state: old-note\nwait 100", "assistant")
    messages[-2] = msg("# state: current-note\nwait 123", "assistant")
    wire = json.dumps(payload(messages, 8))
    assert wire.count("# state: current-note") == 1 and "old-note" not in wire
    assert "wait 123" in wire and "wait 100" in wire
