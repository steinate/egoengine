"""Verify source channels, rotation validity, and free/loaded full-timeline motion."""

import json
import sys

from stable_grasp import HERE, SOURCES, Human, fk, np


def summarize(key, variant):
    dest = HERE / (key + "-" + variant)
    previous = np.load(HERE / (key + "-" + SOURCES[key]) / "worker.npz")
    revised = np.load(dest / "worker.npz")
    assert set(previous.files) == set(revised.files)
    for name in previous.files:
        if name != "local":
            assert np.array_equal(previous[name], revised[name]), name
    assert np.array_equal(previous["local"][:, :, :3, 3], revised["local"][:, :, :3, 3])
    for joint in revised["local"].reshape(-1, 4, 4)[::8]:
        assert np.isfinite(joint).all() and abs(np.linalg.det(joint[:3, :3]) - 1) < 1e-4
    cs = json.loads((dest / "retarget.json").read_text())["contacts"]
    h = Human()
    h.world = revised["world_transform"]
    report = {}
    for variant, z in [("before", previous), ("after", revised)]:
        g = fk(h, z["local"])
        data = {}
        for side in ("L", "R"):
            inds = [h.idx(side + "_" + n) for n in ("Upperarm", "Forearm", "Hand")]
            active = np.zeros(len(g), bool)
            for r in cs:
                if r["side"][0].upper() == side:
                    active[r["start"] : r["end_exclusive"]] = True
            for name, mask in [
                ("full", np.ones(len(g), bool)),
                ("free", ~active),
                ("contact", active),
            ]:
                take = mask[2:] & mask[1:-1] & mask[:-2]
                if not take.any():
                    continue
                a = (
                    np.linalg.norm(
                        np.diff(g[:, :, :3, 3][:, inds], n=2, axis=0), axis=-1
                    )
                    * 1000
                )
                data.setdefault(side, {})[name] = dict(
                    zip(
                        ["shoulder", "elbow", "wrist"],
                        np.percentile(a[take], 95, axis=0).tolist(),
                    )
                )
        report[variant] = data
    (dest / "timeline-audit.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    summarize(*sys.argv[1:])
