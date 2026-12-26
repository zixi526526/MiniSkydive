"""Frozen MiniSkydive HTTP agent. Only task text and 1920x1080 screenshots enter model context."""

import asyncio, hashlib, io, time, tempfile, re
from PIL import Image
from skydive_agent.actions.executor import CallbackExecutor
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AppConfig, VADConfig, apply_gemini_http_robust_preset
from skydive_agent.llm import gemini_http, gemini_native
from skydive_agent.types import ActionResult, ScreenFrame

CLOCK = time.monotonic
LIMIT = 30
POLICY = "Use the visible Ubuntu desktop GUI only. Do not open a terminal, run code, use network services, send messages, or install software. Complete the task in at most 30 steps. Do not assume success before visually checking the result."


def configure(key, folder):
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    ll = cfg.llm
    ll.dialect = "gemini"
    ll.base_url = gemini_http.DEFAULT_HTTP_URL
    ll.model = "gemini-helium"
    ll.api_key_value = key
    apply_gemini_http_robust_preset(cfg)
    ll.gemini_hedge_enabled = False
    ll.gemini_retry_before_output = True
    ll.timeout_s = 30
    ll.gemini_wire_max_edge = 1920
    ll.gemini_wire_image_quality = 80
    ll.gemini_fast_media_resolution = "MEDIA_RESOLUTION_HIGH"
    ll.gemini_fast_history_turns = 0
    ll.gemini_fast_state_notes = False
    agent = cfg.agent
    agent.device_target = "linux"
    agent.dry_run = False
    agent.max_steps_per_task = LIMIT
    agent.fast_burst_max_steps = 16
    agent.gemini_batch_max_gui_actions = 1
    agent.reflect_mode = "smart"
    agent.auto_capture_screen = False
    agent.proactive_screen_watch = False
    agent.allow_slow_bash = False
    agent.post_action_fresh_timeout_ms = 1800
    agent.adaptive_settle_enabled = "off"
    agent.post_action_settle_ms = 450
    cfg.context.runs_dir = folder
    cfg.context.persistent_desktop_memory = False
    cfg.context.restore_recent_memory = False
    return cfg


def as_gui(cmd):
    """Whitelist single GUI commands. All arguments are validated data, never model code."""
    v = cmd.verb
    a = cmd.args

    def point(end=""):
        x, y = a["x" + end], a["y" + end]
        if not all(type(n) is int and 0 <= n <= 1000 for n in (x, y)):
            raise ValueError
        return f"{round(x * 1919 / 1000)},{round(y * 1079 / 1000)}"

    clicks = {
        "click": "click",
        "double_click": "doubleClick",
        "right_click": "rightClick",
        "move": "moveTo",
    }
    if v in clicks:
        return f"pyautogui.{clicks[v]}({point()})"
    if v == "drag":
        return f"pyautogui.moveTo({point('1')}); pyautogui.dragTo({point('2')},duration=0.45)"
    if v == "scroll":
        dx, dy = a.get("dx", 0), a["dy"]
        if not all(type(n) is int and abs(n) <= 4000 for n in (dx, dy)):
            raise ValueError
        val = max(-20, min(20, -dy))
        if not val:
            raise ValueError
        return f"pyautogui.scroll({val},{point()})"
    if v in ("press", "hotkey"):
        alias = {
            "arrowup": "up",
            "arrowdown": "down",
            "arrowleft": "left",
            "arrowright": "right",
            "control": "ctrl",
            "return": "enter",
            "escape": "esc",
            "super": "win",
            "meta": "win",
            "cmd": "win",
            "pgup": "pageup",
            "pgdn": "pagedown",
            "del": "delete",
            "plus": "+",
            "minus": "-",
            "spacebar": "space",
        }
        keys = [alias.get(k.lower(), k.lower()) for k in a["keys"]]
        if not 1 <= len(keys) <= 4 or any(
            not re.fullmatch(
                r"[a-z0-9]|[-.,=+/;\[\]']|ctrl|alt|shift|win|enter|tab|esc|up|down|left|right|space|home|end|pageup|pagedown|backspace|delete|insert|f(?:[1-9]|1[0-2])",
                k,
            )
            for k in keys
        ):
            raise ValueError
        if {"ctrl", "alt"} <= set(keys) or {"alt", "f2"} <= set(keys):
            raise ValueError
        return (
            "pyautogui."
            + ("press" if len(keys) == 1 else "hotkey")
            + "("
            + ",".join(map(repr, keys))
            + ")"
        )
    if v == "type":
        s = a.get("text", "")
        if (
            not s
            or len(s) > 2000
            or not all(32 <= ord(c) <= 126 or c in "\n\t" for c in s)
        ):
            raise ValueError
        return f"pyautogui.write({s!r},interval=0.015)"
    if v == "wait":
        duration = a["ms"]
        if type(duration) != int or not 0 <= duration <= 10000:
            raise ValueError
        return f"time.sleep({duration / 1000})"
    raise ValueError


async def drive(key, goal, get_bytes, do_step, rec):
    start = CLOCK()
    calls = rec["calls"] = []
    actions = rec["actions"] = []
    errors = rec["errors"] = []
    captures = rec["captures"] = []
    turn = 0
    current = {}

    def frame(seq):
        ts = time.time()
        begin = CLOCK()
        with Image.open(io.BytesIO(get_bytes())) as im:
            if im.size != (1920, 1080):
                raise RuntimeError("geometry")
            b = io.BytesIO()
            im.convert("RGB").save(b, format="JPEG", quality=93)
        captures.append(round((CLOCK() - begin) * 1000))
        return ScreenFrame(b.getvalue(), 1920, 1080, seq=seq, ts=ts)

    async def act(cmd, fr):
        v = cmd.verb
        if v in ("noop", "done", "escalate", "say"):
            return ActionResult(command=cmd)
        if len(actions) >= LIMIT:
            return ActionResult(command=cmd, ok=False, error="step limit")
        row = {"at": round(CLOCK() - start, 3), "verb": v, "turn": turn}
        actions.append(row)
        try:
            script = as_gui(cmd)
        except (ValueError, KeyError, TypeError, AttributeError):
            row["blocked"] = True
            return ActionResult(
                command=cmd, ok=False, error="Unsupported GUI operation"
            )
        if v in (
            "click",
            "double_click",
            "move",
            "right_click",
            "drag",
            "scroll",
            "press",
            "hotkey",
            "wait",
        ):
            row["args"] = cmd.args
        elif v == "type":
            row["chars"] = len(cmd.args["text"])
        tick = CLOCK()
        ok = await asyncio.to_thread(do_step, script)
        row.update(ok=ok, duration_ms=round((CLOCK() - tick) * 1000))
        if not ok:
            errors.append("input_transport")
        return ActionResult(
            command=cmd, ok=ok, error=None if ok else "GUI input unconfirmed"
        )

    async def sent(request):
        nonlocal current
        if (
            request.url.host != "generativelanguage.googleapis.com"
            or "gemini-helium:" not in request.url.path
            or request.method != "POST"
            or len(calls) >= 70
        ):
            raise ValueError("unexpected request")
        current = dict(
            turn=turn,
            stage="reflect" if b"responseMimeType" in request.content else "fast",
            at=round(CLOCK() - start, 3),
            images=request.content.count(b"image/webp")
            + request.content.count(b"image/jpeg"),
            bytes=len(request.content),
        )
        calls.append(current)

    async def recv(response):
        current["http"] = response.status_code

    orig = gemini_native.normalize_usage

    def usage(d):
        if d:
            current["usage"] = {
                k: v for k, v in d.items() if type(v) == int and "token" in k.lower()
            }
        return orig(d)

    with tempfile.TemporaryDirectory(prefix="agent-") as folder:
        cfg = configure(key, folder)
        rt = SkyDiveRuntime(
            cfg,
            asr=MockASR(""),
            executor=CallbackExecutor(act),
            frame_provider=frame,
            fresh_frame_provider=frame,
        )
        rec["prompt_sha256"] = hashlib.sha256(
            rt._build_fast_system_prompt().encode()
        ).hexdigest()
        rt.llm._client.event_hooks = {"request": [sent], "response": [recv]}
        old = rt.llm.stream_fast_action

        async def stream(messages):
            nonlocal turn
            turn += 1
            tick = CLOCK()
            async for part in old(messages):
                if part.strip() and "first_ms" not in current:
                    current["first_ms"] = round(1000 * (CLOCK() - tick))
                yield part

        rt.llm.stream_fast_action = stream
        gemini_native.normalize_usage = usage

        def event(e):
            if e.type == "error":
                errors.append("agent_error")

        rt.on_event(event)
        try:
            async with asyncio.timeout(420):
                outcome = await rt.submit_text(
                    goal + "\n\n" + POLICY, source="text", wait=True
                )
            rec.update(
                agent_status=outcome.get("status"),
                steps=outcome.get("total_steps"),
                turns=turn,
            )
        finally:
            await rt.aclose()
            gemini_native.normalize_usage = orig
            rec["agent_s"] = round(CLOCK() - start, 3)
