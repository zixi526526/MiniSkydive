"""Verify the published OSWorld records against the pre-existing summaries, offline."""
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "osworld"
REPORT = HERE.parent / "2026-12-26-osworld-static20"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable integrity checks")
    tasks = read(HERE.parents[2] / "scripts/osworld_static/manifest.json")
    verified = read(REPORT / "verified.json")
    hashes = {c["id"]: c["sha256"] for c in read(DATA / "provenance.json")["configs"]}
    with (REPORT / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        summary = {int(r["idx"]): r for r in csv.DictReader(f)}
    controls = {r["idx"]: r for r in verified["controls"]}
    assert len(hashes) == len(tasks) == len(summary) == 20 and len(controls) == 6
    scores = []
    calls = []
    for group, ids in (("base", summary), ("dry", controls)):
        assert len(list((DATA / group).glob("*/result.json"))) == len(ids)
        for idx, ref in ids.items():
            path = DATA / group / f"{idx:02}" / "result.json"
            record = read(path)
            assert record["trial"] == group and record["idx"] == idx
            assert all(record[k] == v for k, v in tasks[idx - 1].items())
            assert record["config_sha256"] == hashes[record["id"]]
            if group == "dry":
                assert digest(path) == ref["sha256"]
                assert not record.get("calls") and not record.get("actions")
                assert record["score"] == ref["score"] == 0
                continue
            assert digest(path) == ref["result_sha256"]
            if ref["source"] == "regraded-sqlite":
                extra = read(REPORT / "regrade.json")
                assert idx == extra["idx"] == 8 and extra["base_result"] == digest(path)
                assert record["failed_phase"] == "evaluate" and extra["id"] == record["id"]
                assert extra["config_sha256"] == record["config_sha256"]
                score = extra["score"]
            else:
                assert record["status"] == "scored"
                score = record["score"]
            assert 0 <= score <= 1 and float(ref["score"]) == score
            scores.append(score)
            calls.extend(record["calls"])
    assert len(scores) == verified["count"] and scores.count(1) == verified["passed"]
    assert math.isclose(math.fsum(scores) / len(scores), verified["avg"])
    assert len(calls) == verified["calls"]
    assert sum(bool(c.get("usage")) for c in calls) == verified["measured"]
    print(f"{scores.count(1)}/{len(scores)} full credit, {verified['avg']:.2%} mean, "
          f"{len(controls)} controls, {len(calls)} requests")


if __name__ == "__main__":
    main()
