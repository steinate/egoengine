from pathlib import Path
from collections import Counter
import json, sys


def snapshot(run):
    d = run / "a1-joint-replan"
    read = lambda p: json.loads(p.read_text())
    views = read(run / "a1-recorded-camera/body-view.json")
    total = 0
    done = 0
    ok = 0
    un = {}
    stale = []
    waiting = []
    for k, v in sorted(views.items()):
        p = d / "final" / k / "verify.json"
        ck = read(d / "final" / k / "check.json")
        if not p.exists():
            un[k] = ["unchecked"]
            continue
        x = read(p)
        if x["reasons"] or x["worker"] != ck["sha256"]:
            un[k] = x["reasons"] or ["superseded"]
            continue
        groups = ["aligned" if v["full_body"] else "tasks"]
        if v["full_body"] or v.get("eye_alternate"):
            groups.append("eyes")
        if v.get("eye_alternate"):
            groups.append("overview")
        total += len(groups)
        count = 0
        for g in groups:
            c = d / "review" / g / k / "render.json"
            if c.exists():
                if read(c)["inputs"][0] == x["worker"]:
                    done += 1
                    count += 1
                else:
                    stale.append((g, k))
            else:
                waiting.append((g, k))
        ok += count == len(groups)
    return dict(
        eligible=len(views) - len(un),
        finished_tasks=ok,
        finished_views=done,
        expected_views=total,
        withheld=un,
        outdated=stale,
        waiting=waiting,
    )


if __name__ == "__main__":
    x = snapshot(Path(sys.argv[1]))
    print({k: len(v) if k in ("outdated", "waiting") else v for k, v in x.items()})
