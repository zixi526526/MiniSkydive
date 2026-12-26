import os, sys, logging, contextlib
import asyncio, time, hashlib, traceback, json
from pathlib import Path
from datetime import datetime, timezone


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


idx = int(sys.argv[1])
trial = sys.argv[2]
assert trial in ["base", "infra2", "infra3", "dry"]
folder = Path("runs") / trial / f"{idx:02}"
folder.mkdir(parents=True, exist_ok=True)
outfile = folder / "result.json"
assert not outfile.exists()
case = json.load(open("manifest.json"))[idx - 1]
cfgpath = (
    Path("upstream/evaluation_examples/examples")
    / case["category"]
    / (case["id"] + ".json")
)
cfg = json.loads(cfgpath.read_text())
assert cfg["id"] == case["id"] and case["instruction"] == cfg["instruction"]
rec = {
    "idx": idx,
    "trial": trial,
    **case,
    "start": now(),
    "phase": "init",
    "config_sha256": hashlib.sha256(cfgpath.read_bytes()).hexdigest(),
}


def write(phase):
    rec["phase"] = phase
    tmp = folder / "tmp"
    tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1))
    tmp.replace(folder / "progress.json")
    print(idx, phase, now(), rec.get("score"), file=sys.__stdout__, flush=True)


def main():
    key = sys.stdin.readline().strip() if trial != "dry" else ""
    if trial != "dry":
        assert len(key) > 15
    logging.disable(logging.CRITICAL)
    from envkit import make_env, frame_info, stats
    from agent import drive
    from PIL import Image
    import io

    def save(name, raw):
        rec[name] = frame_info(raw)
        Image.open(io.BytesIO(raw)).convert("RGB").save(
            folder / (name + ".jpg"), quality=85
        )

    start = time.monotonic()
    write("boot")
    env = make_env()
    try:
        rec["vm"] = stats(env)
        assert rec["vm"]["kvm"]
        rec["boot_s"] = round(time.monotonic() - start, 2)
        write("setup")
        obs = env.reset(task_config=cfg)
        assert obs["instruction"] == case["instruction"]
        time.sleep(2)
        get_bytes = env.controller.get_screenshot
        save("initial", get_bytes())
        rec["setup_s"] = round(time.monotonic() - start - rec["boot_s"], 2)

        def apply(script):
            if env._step_no >= 30:
                return False
            _, _, _, info = env.step(script, pause=0.2)
            return info.get("action_returncode", 0) == 0

        write("agent")
        if trial != "dry":
            asyncio.run(drive(key, obs["instruction"], get_bytes, apply, rec))
        rec["env_steps"] = env._step_no
        time.sleep(0.85)
        save("final", get_bytes())
        write("evaluate")
        score = float(env.evaluate())
        assert 0 <= score <= 1
        rec["score"] = score
        rec["status"] = (
            "scored"
            if not rec.get("errors") and rec.get("agent_status") != "error"
            else "review"
        )
        rec["elapsed_s"] = round(time.monotonic() - start, 2)
    finally:
        env.close()
    assert key == "" or key not in json.dumps(rec)


with (
    open(os.devnull, "w") as sink,
    contextlib.redirect_stdout(sink),
    contextlib.redirect_stderr(sink),
):
    try:
        main()
    except Exception as e:
        rec["status"] = "failed"
        rec["failed_phase"] = rec["phase"]
        rec["error_class"] = type(e).__name__
        rec["frames"] = [
            (Path(f.filename).name, f.name, f.lineno)
            for f in traceback.extract_tb(e.__traceback__)[-8:]
        ]
        rec["error_tags"] = [
            w
            for w in [
                "Timeout",
                "not found",
                "setup",
                "snapshot",
                "connect",
                "missing",
                "denied",
                "window",
                "screen",
                "file",
                "module",
                "image",
                "active",
                "NoneType",
                "API",
                "server",
                "update",
                "returncode",
                "checksum",
                "no attribute",
            ]
            if w.lower() in str(e).lower()
        ]
    rec["end"] = now()
    write(rec["status"])
    (folder / "progress.json").replace(outfile)
