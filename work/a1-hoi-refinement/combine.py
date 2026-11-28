"""Select compatible native solutions per phase with a transition cost; recheck the blended motion."""

from solve_hoi import *
from validate import validate
from interaction import inspect
from scipy.ndimage import gaussian_filter1d
import sys


def mix(key, versions, suffix="combined"):
    variants = versions.split(",")
    base = HERE / (key + "-" + variants[0])
    info = json.load(open(base / "retarget.json"))
    data = dict(np.load(base / "worker.npz"))
    T = len(data["local"])
    h = Human()
    samples = []
    score = {s: [] for s in "LR"}
    for v in variants:
        out = HERE / (key + "-" + v)
        ret = json.load(open(out / "retarget.json"))
        assert ret["contacts"] == info["contacts"] or [
            (a["start"], a["end_exclusive"]) for a in ret["contacts"]
        ] == [(a["start"], a["end_exclusive"]) for a in info["contacts"]]
        if not (out / "depth-trace.npz").exists():
            validate(key, out.name)
        if not (out / "load-trace.json").exists():
            inspect(key, out.name)
        dp = np.load(out / "depth-trace.npz")
        ts = json.load(open(out / "load-trace.json"))
        p = np.load(out / "worker.npz")["local"]
        samples.append(p)
        for s in "LR":
            wr = h.idx(s + "_Hand")
            rr = Rotation.from_matrix(h.rest[wr, :3, :3].T @ p[:, wr, :3, :3])
            angle = np.abs(rr.as_euler("YXZ", degrees=True))
            speed = np.r_[0, np.rad2deg((rr[1:] * rr[:-1].inv()).magnitude())]
            cost = 2.0 * np.maximum(0.0, dp[s] - 3) ** 1.35 + 0.03 * dp[s]
            cost += 0.30 * np.maximum(angle - [100, 50, 50], 0).sum(
                1
            ) + 1.2 * np.maximum(speed - 12, 0)
            for row in ts:
                if row["side"] != s:
                    continue
                f = np.array(row["frame"])
                t = np.arange(f[0], min(T, f[-1] + 3))
                cost[t] += 2 * np.maximum(0.0, np.interp(t, f, row["gap"]) - 3) + 17 * (
                    1 - np.interp(t, f, row["supported"])
                )
                if row["opposed"]:
                    cost[t] += 4 * (1 - np.interp(t, f, row["opposed"]))
            score[s].append(cost)
    for s in "LR":
        costs = np.stack(score[s], axis=1)
        joints = [i for i, n in enumerate(h.names) if "/" + s + "_Clavicle" in n]
        M = len(variants)
        if not joints:
            raise RuntimeError("Missing arm joints")
        mats = np.stack([p[:, joints, :3, :3] for p in samples])
        poses = mats.reshape(M, T, -1)
        V = costs[0]
        back = []
        for t in range(1, T):
            dist = np.mean(
                (poses[:, t - 1][:, None] - poses[:, t][None, :]) ** 2, axis=-1
            )
            trans = (12 + 200 * dist) * (1 - np.eye(M))
            tok = V[:, None] + trans
            a = tok.argmin(0)
            V = tok[a, np.arange(M)] + costs[t]
            back.append(a)
        ix = [V.argmin()]
        for a in back[::-1]:
            ix.append(a[ix[-1]])
        weights = gaussian_filter1d(np.eye(M)[ix[::-1]], 2, axis=0, mode="nearest")
        mean = np.einsum("tm,mtjxy->tjxy", weights, mats)
        u, _, vh = np.linalg.svd(mean)
        u[:, :, :, -1] *= np.linalg.det(u @ vh)[:, :, None]
        data["local"][:, joints, :3, :3] = u @ vh
    out = HERE / (key + "-" + suffix)
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "worker.npz", **data)
    (out / "retarget.json").write_text(json.dumps(info, indent=2))
    validate(key, out.name)
    inspect(key, out.name)


if __name__ == "__main__":
    mix(*sys.argv[1:])
