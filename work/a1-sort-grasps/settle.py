"""Apply the least-displacing pose correction in a short interval around a measured contact violation."""

from refit import ROOT, RUN, Rig, read, write, restore, choose
import numpy as np, os, sys, hashlib, shutil


def resume(k, phase):
    dr = ROOT / "final" / k
    h = Rig(RUN)
    recipe = read(dr / "recipe.json")
    if phase == "combine":
        d = dict(np.load(dr / "worker.npz"))
        r = np.load(dr / "pass5.npz")
        ids = [j for j, n in enumerate(h.names) if n.startswith("R_")]
        d["local"][:, ids] = r["local"][:, ids]
    else:
        anchor = dr / "worker.npz"
        snap = dr / (phase + ".seed.npz")
        if not snap.exists():
            shutil.copyfile(anchor, snap)
        d = dict(np.load(snap))
        for e in recipe["events"]:
            clear = read(dr / "clearance.json")["after"]
            s = e["side"]
            b = e["start"]
            end = e["end_exclusive"]
            issues = [
                v["peak_frame"]
                for v in clear[e["object"]].values()
                if v["peak_mm"] > 2.55
            ]
            if (
                clear[s]["table_depth_mm"] > 2.55
                and b - 60 <= clear[s]["frame"] <= end + 60
            ):
                issues.append(clear[s]["frame"])
            bad = np.load(dr / (e["object"] + "-normal-opposition.npz"))["count"] == 0
            if bad.mean() > 0.035:
                issues += list(np.where(bad)[0] + b)
            if not issues:
                continue
            os.environ["A1_SORT_HOTSPOTS"] = ",".join(map(str, issues))
            os.environ["A1_SORT_PASS"] = "micro"
            choose(k, e, h, d, snap)
        for s in "LR":
            ids = {
                h.idx(s + "_" + x)
                for x in ["Clavicle", "Upperarm", "Forearm", "Hand"]
                + [
                    f + str(i)
                    for f in ["Thumb", "Index", "Mid", "Ring", "Pinky"]
                    for i in [1, 2, 3]
                ]
            }
            restore(h, d["local"], s, ids)
    np.savez_compressed(dr / "worker.npz", **d)
    digest = hashlib.sha256((dr / "worker.npz").read_bytes()).hexdigest()
    recipe["motion_sha256"] = digest
    write(dr / "recipe.json", recipe)
    dest = ROOT / "review/tasks" / k / "input.json"
    m = read(dest)
    m.update(worker=str(dr / "worker.npz"), worker_sha256=digest)
    write(dest, m)


if __name__ == "__main__":
    resume(*sys.argv[1:3])
