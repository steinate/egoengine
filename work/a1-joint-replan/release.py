"""Combine kinematic checks and visibility checks without changing camera parameters."""

from pathlib import Path
import sys
from joints import read, write


def finish(run):
    r = run / "a1-joint-replan"
    vis = read(r / "visibility.json")
    views = read(run / "a1-recorded-camera/body-view.json")
    out = {}
    for k, opts in vis.items():
        p = r / "final" / k
        qa = read(p / "verify.json")
        ck = read(p / "check.json")
        # These project-space measurements concern field of view, independently of occlusion.
        stats = {
            name: sum(x["fraction"] * (x["end"] - x["start"]) for x in events)
            / sum(x["end"] - x["start"] for x in events)
            for name, events in opts.items()
        }
        issues = []
        if max(stats.values()) < 0.5:
            issues.append("contact outside camera")
        if k == "open_the_microwave_from_scratch":
            issues.append("sleeve occlusion")
        out[k] = dict(
            worker=ck["sha256"],
            kinematic_reasons=qa["reasons"],
            visibility_reasons=issues,
            in_frame_fraction=stats,
            publish=not qa["reasons"] and not issues,
        )
    write(r / "release.json", out)
    print(
        "planned",
        len(out),
        "kinematic pass",
        sum(not v["kinematic_reasons"] for v in out.values()),
        "published",
        sum(v["publish"] for v in out.values()),
    )


if __name__ == "__main__":
    finish(Path(sys.argv[1]))
