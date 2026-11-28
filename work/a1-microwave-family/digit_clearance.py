"""Select small, smoothly varying finger-curl corrections against the sampled native handle shell."""

from common import *
from joints import exp
from contact import skin_points
from field import Panel
from scipy.ndimage import map_coordinates, gaussian_filter1d


def fit(k, seed, tag):
    dr = ROOT / "trials" / seed / k
    rec = read(dr / "recipe.json")
    p = rec["patch"]
    side = p["side"]
    h = Rig(RUN)
    data = dict(np.load(dr / "worker.npz"))
    base = data["local"]
    T = np.linalg.inv(np.load(ROOT / "profiles" / k / "model.npz")["T"])
    profile = ROOT / "profiles" / k
    panel = Panel(profile)
    grid = np.load(profile / "handle-shell.npz")
    org = grid["origin"]
    step = grid["step"]
    shell = grid["depth"]
    dom = np.load(RUN / "a1-joint-replan" / ("skin-" + side + ".npz"))["dom"]
    digits = ["Thumb", "Index", "Mid", "Ring", "Pinky"]
    ids = np.array(
        [[h.idx(side + "_" + name + str(i)) for i in (1, 2, 3)] for name in digits]
    )
    members = [np.flatnonzero(np.isin(dom, aa)) for aa in ids]
    goal = np.array(p["surface_targets"])
    original = np.array(read(profile / "patch.json")["surface_targets"])
    r = np.ptp(original[:, 1]) / 2 - 0.0008
    cen = [np.median(original[:, 0]), (max(original[:, 1]) + min(original[:, 1])) / 2]
    H = p["mesh_size"][2]
    b, e = p["window"]
    n = len(base)
    vals = np.arange(-12, 13, 1.5)
    configs = []
    costs = []
    for val in vals:
        state = base.copy()
        for js in ids:
            for j, w in zip(js, [0.24, 0.72, 1.0]):
                state[:, j, :3, :3] = state[:, j, :3, :3] @ exp(
                    np.array([0.0, 0.0, np.radians(val * w)])
                )
        G = h.fk(state, data["world_transform"])
        score = np.zeros((n, 5))
        for fr in np.array_split(np.arange(n), max(1, n // 18)):
            world = skin_points(RUN, side, G[fr], slice(None))
            pts = world @ T[fr, :3, :3].transpose(0, 2, 1) + T[fr, None, :3, 3]
            dep = panel.depth(pts)
            dep = np.maximum(
                dep,
                map_coordinates(
                    shell,
                    ((pts - org) / step).transpose(2, 0, 1),
                    order=1,
                    mode="constant",
                ),
            )
            rod = np.minimum.reduce(
                [
                    r - np.linalg.norm(pts[:, :, :2] - cen, axis=2),
                    pts[:, :, 2] - 0.23 * H,
                    0.76 * H - pts[:, :, 2],
                ]
            )
            dep = np.maximum(dep, rod)
            for i, vs in enumerate(members):
                peak = 1000 * dep[:, vs].max(1)
                pen = (
                    4 * np.maximum(peak - 2.25, 0) ** 2
                    + 0.08 * np.maximum(peak - 1, 0) ** 2
                )
                if i in p["slots"]:
                    j = p["slots"].index(i)
                    sign = 1 if j == 0 else -1
                    delta = pts[:, dom == ids[i, -1]] - goal[j]
                    face = sign * delta[:, :, 1] + 0.0008
                    loss = np.maximum.reduce(
                        [
                            np.maximum(-0.0015 - face, 0),
                            np.maximum(face - 0.0035, 0),
                            np.maximum(abs(delta[:, :, 0]) - 0.005, 0),
                            np.maximum(
                                np.linalg.norm(delta[:, :, [0, 2]], axis=2) - 0.015, 0
                            ),
                        ]
                    )
                    pen += 15 * (1000 * loss.min(1)) ** 2 * ((fr >= b) & (fr < e))
                score[fr, i] = pen + 0.0007 * val**2
        costs.append(score)
    cost = np.stack(costs, -1)
    chosen = np.zeros((n, 5))
    delta = np.abs(vals[None] - vals[:, None])
    trans = 0.06 * delta**2 + (delta > 3.0) * 1e5
    for i, js in enumerate(ids):
        dp = cost[0, i]
        back = []
        for frame in range(1, n):
            v = dp[:, None] + trans
            prev = v.argmin(0)
            back.append(prev)
            dp = v[prev, np.arange(len(vals))] + cost[frame, i]
        pick = dp.argmin()
        path = [pick]
        for prev in back[::-1]:
            pick = prev[pick]
            path.append(pick)
        chosen[:, i] = gaussian_filter1d(vals[path[::-1]], 1.5, mode="nearest")
        for jj, w in zip(js, [0.24, 0.72, 1.0]):
            base[:, jj, :3, :3] = base[:, jj, :3, :3] @ exp(
                np.c_[np.zeros((n, 2)), np.radians(chosen[:, i] * w)]
            )
    dest = ROOT / "trials" / tag / k
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "worker.npz", **data)
    rec.update(
        variant=tag,
        parent_trial=seed,
        parent_sha256=digest(dr / "worker.npz"),
        digit_curl_corrections_deg=chosen.tolist(),
    )
    write(dest / "recipe.json", rec)


if __name__ == "__main__":
    fit(*sys.argv[1:])
