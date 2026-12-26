"""Rebuild the reported baseline from the frozen task list and per-attempt JSON."""

import json, sys, hashlib, math, statistics, csv
from pathlib import Path
from collections import Counter
from datetime import datetime


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def med(a):
    return statistics.median(a) if a else None


def p95(a):
    return sorted(a)[math.ceil(len(a) * 0.95) - 1] if a else None


def usage(calls):
    us = [c["usage"] for c in calls if c.get("usage")]

    def count(k):
        return sum(i.get(k, 0) for i in us)

    inp, cache, out, think = [
        count(t)
        for t in [
            "promptTokenCount",
            "cachedContentTokenCount",
            "candidatesTokenCount",
            "thoughtsTokenCount",
        ]
    ]
    lat = [c["first_ms"] for c in calls if "first_ms" in c and c["stage"] == "fast"]
    assert 0 <= cache <= inp
    return dict(
        requests=len(calls),
        usage=len(us),
        tokens_in=inp,
        cached=cache,
        output=out,
        thinking=think,
        known_usd=round((1.5 * inp - 1.425 * cache + 7.5 * (out + think)) / 1e6, 8),
        reflect=sum(c["stage"] == "reflect" for c in calls),
        http_errors=sum((c.get("http") or 0) >= 400 for c in calls),
        no_image=sum(c["images"] == 0 for c in calls),
        ttft_ms=med(lat),
        p95_ms=p95(lat),
    )


def main(strict):
    files = Path("frozen.sha256").read_text().splitlines()
    for line in files:
        expected, name = line.split()
        assert sha(name) == expected, name
    items = json.load(open("manifest.json"))
    assert len(items) == len(set(t["id"] for t in items)) == 20
    assert list(Counter(t["category"] for t in items).values()) == [2] * 10
    applied = []
    attempts = []
    controls = []
    allcalls = []
    fingerprints = set()
    dates = []
    captures = []
    for i, c in enumerate(items, 1):
        found = False
        for kind in ["base", "infra2", "infra3", "dry"]:
            f = Path("runs", kind, f"{i:02}", "result.json")
            if not f.exists():
                continue
            d = json.loads(f.read_text())
            assert (
                d["idx"] == i
                and d["trial"] == kind
                and all(d[k] == v for k, v in c.items())
            )
            cfg = Path(
                "upstream/evaluation_examples/examples",
                c["category"],
                c["id"] + ".json",
            )
            if cfg.exists():
                assert sha(cfg) == d["config_sha256"]
            if kind == "dry":
                assert not d.get("calls")
                controls.append(
                    dict(idx=i, status=d["status"], score=d.get("score"), sha256=sha(f))
                )
                continue
            origin = d["status"]
            if kind == "base" and i == 8 and Path("regrade.json").is_file():
                artifact = json.loads(Path("regrade.json").read_text())
                assert (
                    d["failed_phase"] == "evaluate"
                    and d["error_class"] == "OperationalError"
                )
                assert artifact["base_result"] == sha(f) and artifact["id"] == c["id"]
                assert artifact["file_sha256"] == sha(
                    Path("cache", c["id"], "global-messages-db.sqlite")
                )
                assert artifact["metric_source"] == sha(
                    "upstream/desktop_env/evaluators/metrics/general.py"
                )
                assert artifact["config_sha256"] == d["config_sha256"]
                d = dict(d, score=artifact["score"], status="scored")
                origin = "regraded-sqlite"
            calls = d.get("calls", [])
            allcalls.extend(calls)
            for k in ["start", "end"]:
                dates.append(datetime.fromisoformat(d[k]))
            inputs = d.get("actions", [])
            row = dict(
                idx=i,
                category=c["category"],
                id=c["id"],
                trial=kind,
                source=origin,
                status=d["status"],
                score=d.get("score"),
                success=d.get("score") == 1 if "score" in d else None,
                agent_status=d.get("agent_status"),
                steps=d.get("steps"),
                env_steps=d.get("env_steps"),
                blocked=sum(a.get("blocked", False) for a in inputs),
                boot_s=d.get("boot_s"),
                setup_s=d.get("setup_s"),
                agent_s=d.get("agent_s"),
                elapsed_s=d.get("elapsed_s"),
                captures=len(d.get("captures", [])),
                capture_ms=med(d.get("captures", [])),
                **usage(calls),
                result_sha256=sha(f),
                config_sha256=d["config_sha256"],
            )
            attempts.append(row)
            if d["status"] == "scored":
                assert not found and 0 <= row["score"] <= 1
                assert (
                    d["vm"]["kvm"]
                    and d["vm"]["cpu"] == "4"
                    and d["vm"]["ram"] == "8G"
                    and not d["errors"]
                )
                assert (
                    d["initial"]["size"] == d["final"]["size"] == [1920, 1080]
                    and len(inputs) <= 30
                )
                assert d["steps"] <= 30 and d["env_steps"] <= 30 and d["turns"] <= 30
                assert len(calls) and all(
                    a["ok"] for a in inputs if not a.get("blocked")
                )
                captures.extend(d["captures"])
                fingerprints.add(d["prompt_sha256"])
                applied.append(row)
                found = True
        if strict:
            assert found, i
    assert len(fingerprints) <= 1
    scores = [r["score"] for r in applied]
    wrap = lambda v: round(statistics.mean(v), 3) if v else None
    summary = dict(
        planned=len(items),
        completed=len(scores),
        passed=scores.count(1.0),
        points=round(sum(scores), 5),
        average=wrap(scores),
        mean_steps=wrap([r["steps"] for r in applied]),
        mean_inputs=wrap([r["env_steps"] for r in applied]),
        mean_agent_s=wrap([r["agent_s"] for r in applied]),
        mean_elapsed_s=wrap(
            [r["elapsed_s"] for r in applied if r["elapsed_s"] is not None]
        ),
        boot_s=med([r["boot_s"] for r in applied]),
        capture_ms=med(captures),
        capture_p95=p95(captures),
        wall_s=(max(dates) - min(dates)).total_seconds() if dates else 0,
        **usage(allcalls),
        prompt_sha256=sorted(fingerprints),
        manifest_sha256=sha("manifest.json"),
    )
    summary["average"] = (sum(scores) / len(scores)) if scores else None
    print(summary)
    Path("audit.json").write_text(
        json.dumps(
            dict(summary=summary, controls=controls, attempts=attempts),
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    if attempts:
        with open("summary.csv", "w", newline="", encoding="utf-8-sig") as out:
            w = csv.DictWriter(out, fieldnames=list(attempts[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(attempts)


if __name__ == "__main__":
    main("--partial" not in sys.argv)
