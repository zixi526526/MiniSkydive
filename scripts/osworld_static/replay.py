"""Cross-check the frozen evidence. No evaluation VM, network, or API required."""

import json, hashlib, statistics, math, csv, sys
from datetime import datetime
from pathlib import Path
from collections import Counter


def load(f):
    return json.loads(Path(f).read_text())


def h(f):
    return hashlib.sha256(Path(f).read_bytes()).hexdigest()


def validate():
    items = load("manifest.json")
    raw = load("audit.json")
    tot = raw["summary"]
    exports = list(csv.DictReader(Path("summary.csv").open(encoding="utf-8-sig")))
    assert len(items) == 20 == len(set(i["id"] for i in items))
    checks = load("upstream/evaluation_examples/test_nogdrive.json")
    assert all(i["id"] in checks[i["category"]] for i in items)
    runs = []
    details = []
    usage = []
    latencies = []
    boot = []
    starts = []
    ends = []
    scores = []
    calls = 0
    for row in raw["attempts"]:
        i = row["idx"]
        f = Path("runs", row["trial"], f"{i:02}", "result.json")
        d = load(f)
        assert h(f) == row["result_sha256"] and d["id"] == items[i - 1]["id"]
        cfg = Path(
            "upstream/evaluation_examples/examples", d["category"], d["id"] + ".json"
        )
        assert (
            load(cfg)["instruction"] == d["instruction"]
            and h(cfg) == row["config_sha256"]
        )
        calls += len(d.get("calls", []))
        usage.extend(c["usage"] for c in d.get("calls", []) if "usage" in c)
        latencies.extend(
            c["first_ms"]
            for c in d.get("calls", [])
            if "first_ms" in c and c["stage"] == "fast"
        )
        starts.append(datetime.fromisoformat(d["start"]))
        ends.append(datetime.fromisoformat(d["end"]))
        assert (
            sum(
                e["result_sha256"] == h(f) and e["status"] == row["status"]
                for e in exports
            )
            == 1
        )
        if row["status"] != "scored":
            continue
        if i == 8 and row["source"] == "regraded-sqlite":
            evidence = load("regrade.json")
            assert evidence["base_result"] == h(f) and evidence["metric_source"] == h(
                "upstream/desktop_env/evaluators/metrics/general.py"
            )
            assert evidence["file_sha256"] == h(
                Path("cache", d["id"], "global-messages-db.sqlite")
            )
            score = evidence["score"]
        else:
            score = d["score"]
        assert row["score"] == score and row["success"] == (score == 1)
        assert d["env_steps"] == sum(bool(x.get("ok")) for x in d["actions"])
        assert d["env_steps"] <= 30 and d["steps"] <= 30
        assert d["vm"]["kvm"] and d["vm"]["cpu"] == "4" and d["vm"]["ram"] == "8G"
        for pic in ["initial", "final"]:
            assert (f.parent / (pic + ".jpg")).stat().st_size > 1000 and d[pic][
                "size"
            ] == [1920, 1080]
        scores.append(score)
        runs.append(i)
        boot.append(d["boot_s"])
        details.append(
            dict(
                idx=i,
                action_n=d["env_steps"],
                score=score,
                done=d["agent_status"] == "completed",
                calls=len(d["calls"]),
            )
        )
    assert sorted(runs) == list(range(1, 21))
    assert (
        math.isclose(statistics.mean(scores), tot["average"])
        and scores.count(1) == tot["passed"]
    )

    def count(k):
        return sum(t.get(k, 0) for t in usage)

    micro = (
        1.5 * (count("promptTokenCount") - count("cachedContentTokenCount"))
        + 0.075 * count("cachedContentTokenCount")
        + 7.5 * (count("candidatesTokenCount") + count("thoughtsTokenCount"))
    )
    assert math.isclose(tot["known_usd"], micro / 1e6, abs_tol=1e-8)
    assert tot["usage"] == len(usage) and tot["requests"] == calls
    assert (
        statistics.median(latencies) == tot["ttft_ms"]
        and sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1] == tot["p95_ms"]
    )
    for check in raw["controls"]:
        f = Path("runs/dry", f"{check['idx']:02}", "result.json")
        d = load(f)
        assert (
            h(f) == check["sha256"]
            and d.get("score") == check["score"]
            and not d.get("calls")
            and not d.get("actions")
        )
        assert d["id"] == items[d["idx"] - 1]["id"] and not d.get("env_steps")
    out = dict(
        count=len(runs),
        passed=scores.count(1),
        avg=statistics.mean(scores),
        first=min(starts).isoformat(),
        end=max(ends).isoformat(),
        calls=calls,
        measured=len(usage),
        usd=micro / 1e6,
        controls=raw["controls"],
        false_completion=[x["idx"] for x in details if x["done"] and x["score"] != 1],
        median_boot=statistics.median(boot),
        median_action_count=statistics.median([x["action_n"] for x in details]),
    )
    Path("verified.json").write_text(json.dumps(out, indent=2) + "\n")
    print({k: v for k, v in out.items() if k != "controls"})


if __name__ == "__main__":
    validate()
