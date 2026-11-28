"""Compare candidates on the same surface and force-direction checks, then select one clip."""

from validate import validate
from interaction import inspect
from windows import windows
from scene_contacts import HERE
import json, sys


def publish(key):
    versions = ["final", "contact"]
    if key.startswith("open_the_microwave"):
        versions = ["motion-polished", "contact"]
    if key.startswith("heat_the_food"):
        versions += ["polished", "lateral"]
    if key == "close_the_microwave_left_arm":
        versions += ["polished"]
    scores = []
    for v in versions:
        t = key + "-" + v
        out = HERE / t
        if not (out / "worker.npz").exists():
            raise FileNotFoundError(out)
        validate(key, t)
        inspect(key, t)
        h = json.load(open(out / "holdout.json"))
        contacts = json.load(open(out / "interaction.json"))
        peak = max(r["peak_mm"] for r in h["hands"].values())
        depth_ratio = max(
            r["frames_over_5mm"] / h["frames"] for r in h["hands"].values()
        )
        c = min(x["exact_patch_contact_pct"] for x in contacts)
        f = min(x["directional_support_pct"] for x in contacts)
        pinch = min(
            (
                x["opposed_normals_pct"]
                for x in contacts
                if x["opposed_normals_pct"] is not None
            ),
            default=100,
        )
        score = (
            max(0, peak - 4) * 2.2
            + depth_ratio * 55
            + (100 - c) * 0.65
            + (100 - f) * 0.9
            + (100 - pinch) * 0.20
        )
        scores.append((round(score, 5), v))
    score, v = min(scores)
    t = key + "-" + v
    out = HERE / t
    if key != "close_the_laptop":
        validate(key, t, True)
    windows(key, t)
    (HERE / key / "choice.json").write_text(
        json.dumps(dict(task=key, variant=v, scores=scores), indent=2)
    )
    print("CHOICE", key, v, scores, flush=True)


if __name__ == "__main__":
    publish(sys.argv[1])
