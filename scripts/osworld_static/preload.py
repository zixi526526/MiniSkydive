from pathlib import Path
import uuid, hashlib, json, concurrent.futures as cf, subprocess

m = json.load(open("manifest.json"))
jobs = {}
for item in m:
    g = item["category"]
    k = item["id"]
    task = json.load(open(f"upstream/evaluation_examples/examples/{g}/{k}.json"))
    folder = Path("cache") / k
    folder.mkdir(exist_ok=True, parents=True)
    for cfg in task["config"]:
        if cfg["type"] == "download":
            for x in cfg["parameters"]["files"]:
                u = x["url"]
                jobs[
                    folder
                    / (
                        str(uuid.uuid5(uuid.NAMESPACE_URL, u))
                        + "_"
                        + Path(x["path"]).name
                    )
                ] = u
    for obj in ["expected", "result"]:
        a = task["evaluator"].get(obj)
        for c in a if isinstance(a, list) else [a]:
            if c and c.get("type") == "cloud_file":
                for u, d in zip(
                    c["path"] if isinstance(c["path"], list) else [c["path"]],
                    c["dest"] if isinstance(c["dest"], list) else [c["dest"]],
                ):
                    assert Path(d).name == d
                    jobs[folder / d] = u


def fetch(pair):
    p, url = pair
    assert url.startswith("https://huggingface.co/datasets/xlangai/")
    q = p.with_name(p.name + ".part")
    if not p.exists():
        r = subprocess.run(
            ["curl", "--retry", "3", "-fsSL", "--max-time", "90", url, "-o", str(q)],
            stderr=subprocess.DEVNULL,
        )
        if r.returncode:
            return [str(p), "failed", r.returncode]
        assert (
            q.stat().st_size > 0
            and b"<!doctype html" not in q.read_bytes()[:128].lower()
        )
        q.replace(p)
    return [str(p), p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()]


with cf.ThreadPoolExecutor(4) as pool:
    for r in pool.map(fetch, jobs.items()):
        print(json.dumps(r), flush=True)
