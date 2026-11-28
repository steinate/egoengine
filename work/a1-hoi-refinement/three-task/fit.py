"""Fit an entire Worker motion with EgoDex finger synergy, local contact anchors and wrist phase."""

from common import *
import torch
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import make_interp_spline
from solve_hoi import rotation, sdf, field, surface
from scipy.spatial import cKDTree
from continuous import metrics


def solve(task):
    info, data, c, tri, M, aux = load(task)
    old, out = paths(task)
    side = c["side"][0].upper()
    h = Hand(Human(), side, data["local"], data["world_transform"])
    points = h.vertices(h.local).cpu().numpy()
    T = len(points)
    b, e = c["start"], c["end_exclusive"]
    idx = np.arange(T)
    joints = h.arm + h.digits
    skin = load_skin(h.h, side)
    dom = skin["ids"][np.arange(len(skin["ids"])), skin["weight"].argmax(1)]
    tips = h.tips
    P = points[:, tips]
    local = (P - M[:, None, :3, 3]) @ M[:, :3, :3]
    human = np.load(HERE / "references" / (task + ".npz"))
    a0, a1, a2, a3 = human["phase"]
    start = max(0, b - 55)
    end = min(T - 1, e + 38)
    xp = np.unique([0, start, b, e - 1, end, T - 1])
    phase = np.interp(
        idx,
        xp,
        [a0 if f <= start else a1 if f == b else a2 if f == e - 1 else a3 for f in xp],
    )

    def warped(arr):
        y = arr.reshape(len(arr), -1)
        return np.stack(
            [np.interp(phase, np.arange(len(y)), x) for x in y.T], axis=1
        ).reshape((T,) + arr.shape[1:])

    humanbend = warped(human["curl"]).clip(0, 1.65)
    wrist = warped(human["wrist"])
    # Use angles independent of handedness; for a mirrored hand reverse the wrist's twist.
    parity = -1 if human["hand"].item()[0].upper() != side else 1
    sign = h.sign
    targetrot = data["local"][:, joints, :3, :3].copy()
    strength = np.interp(idx, [start, b, e - 1, min(T, e + 45)], [0, 1, 1, 0])
    for j in range(5):
        for k in (1, 2):
            ix = 4 + 3 * j + k
            bone = joints[ix]
            real = sign * humanbend[:, j, k - 1]
            targetrot[:, ix] = (
                h.h.rest[bone, :3, :3]
                @ Rotation.from_rotvec(real[:, None] * [0, 0, 1]).as_matrix()
            )
    wrist_change = gaussian_filter1d(wrist, 3, axis=0).clip(-0.42, 0.42)
    targetrot[:, 3] = (
        targetrot[:, 3]
        @ Rotation.from_rotvec(
            wrist_change[:, [2, 1, 0]] * [0.44 * parity, 0.35, 0.4 * parity]
        ).as_matrix()
    )
    # Contact follows a stationary patch in the moving link's own coordinates.
    sample, _ = surface(tri, 180000)
    tree = cKDTree(sample)
    med = np.median(local[b:e], axis=0)
    targets = sample[tree.query(med)[1]]
    if task == "cup":
        # Preserve the thumb–index grip already fitted to this particular cup geometry.
        targets[:3] = 0.75 * med[:3] + 0.25 * targets[:3]
    if task == "drawer":
        # Front rail of StorageFurniture8, aligned to its CAD upper edge. The
        # thumb stays outside while index and middle descend behind the rail.
        face = tri.reshape(-1, 3)
        upper = face[face[:, 2] > face[:, 2].max() - 0.012]
        front = upper[upper[:, 0] < upper[:, 0].min() + 0.018]
        x = front[:, 0].min()
        back = front[:, 0].max()
        top = front[:, 2].max()
        targets = np.array(
            [
                [x - 0.0005, 0.003, top - 0.032],
                [back + 0.001, -0.004, top - 0.040],
                [back + 0.001, 0.011, top - 0.041],
                [back + 0.003, 0.025, top - 0.038],
                [back + 0.005, 0.039, top - 0.034],
            ]
        )
    if task == "cup":
        # Thread index and middle from the outside into the handle aperture;
        # the upper interior of the native handle then supports the cup's weight.
        targets = np.array(
            [
                [-0.001, 0.056, 0.036],
                [0.011, 0.039, 0.032],
                [0.009, 0.022, 0.039],
                [0.005, 0.009, 0.038],
                [-0.004, -0.004, 0.04],
            ]
        )
    trial = os.getenv("HOI_TRIAL", "")
    if trial and task == "drawer":
        # Only index and middle hook the back; the ulnar fingers clear the moving rim.
        depth = 0.034 if trial == "-hook" else 0.045
        targets = np.array(
            [
                [x - 0.002, 0.008, top - 0.021],
                [back + 0.001, -0.008, top - depth],
                [back + 0.001, 0.005, top - depth],
                [back + 0.019, 0.028, top - 0.006],
                [back + 0.030, 0.043, top + 0.001],
            ]
        )
    if trial and task == "cup":
        if trial == "-hook":
            targets = np.array(
                [
                    [-0.005, 0.055, 0.046],
                    [0.019, 0.036, 0.036],
                    [0.011, 0.015, 0.039],
                    [-0.002, -0.004, 0.044],
                    [-0.011, -0.018, 0.042],
                ]
            )
        else:
            # Alternative overhand rim pinch, leaving the outward-facing handle free.
            targets = np.array(
                [
                    [-0.037, 0.052, -0.010],
                    [-0.022, 0.044, 0.002],
                    [-0.027, 0.043, -0.014],
                    [-0.025, 0.049, -0.028],
                    [-0.021, 0.055, -0.037],
                ]
            )
    world = targets @ M[:, :3, :3].transpose(0, 2, 1) + M[:, None, :3, 3]
    gate = np.interp(
        idx, [max(0, b - 15), b, min(e, T - 1), min(T, e + 16)], [0, 1, 1, 0]
    )
    goal = P + (world - P) * gate[:, None, None]
    if task in ("drawer", "cup"):
        window = np.interp(idx, [max(0, b - 48), b - 18, b - 9, b], [0, 1, 1, 0])
        if task == "drawer":
            # Approach over the rim, not through the drawer front.
            vectors = np.tile([0.0, 0.0, 0.047], (5, 1))
        else:
            vectors = np.tile([-0.048, 0.0, 0.002], (5, 1))
            vectors[0, 1] = 0.014
        if trial and task == "drawer":
            window = np.interp(
                idx, [max(0, b - 65), b - 37, b - 15, b + 2], [0, 1, 1, 0]
            )
            vectors[:] = [0, 0, 0.092]
        if trial and task == "cup":
            window = np.interp(
                idx, [max(0, b - 60), b - 33, b - 18, b - 2], [0, 1, 1, 0]
            )
            if trial == "-hook":
                vectors = np.tile([-0.060, -0.010, 0.004], (5, 1))
                vectors[0, 1] = 0.026
            else:
                vectors = np.tile([-0.003, 0.069, 0.0], (5, 1))
        transition = np.interp(idx, [max(0, b - 65), b - 16, b], [0, 1, 1])
        transition[idx >= e] = np.interp(idx[idx >= e], [e - 1, min(T, e + 35)], [1, 0])
        desired = world + (window[:, None, None] * vectors) @ M[:, :3, :3].transpose(
            0, 2, 1
        )
        goal = P + transition[:, None, None] * (desired - P)
    grids = []
    if task != "cup":
        key = TASKS[task][0]
        parts, table, _ = geometry(key)
        for n, (t, m) in parts.items():
            g, lo, hi = field(t, BASE / key / (n + "-solid-sdf.npz"))
            grids.append((tensor(g)[None, None], tensor(lo), tensor(hi), tensor(m)))
    else:
        table = json.load(open(RUN / "a1-worker-contact/cup/source.json"))["table_top"]
        g, lo, hi = field(tri, out / "solid-sdf.npz")
        grids.append((tensor(g)[None, None], tensor(lo), tensor(hi), tensor(M)))
    knots = np.unique(np.r_[np.arange(0, T, 5), T - 1])
    B = tensor(make_interp_spline(knots, np.eye(len(knots)), k=3)(idx))
    v = torch.zeros((len(knots), len(joints), 3), device="cuda", requires_grad=True)
    limits = tensor(
        [[0.09, 0.09, 0.12], [0.32, 0.32, 0.32], [0.29, 0.06, 0.06], [0.55, 0.55, 0.55]]
        + [[0.14, 0.12, 0.7]] * 15
    )
    gt = tensor(goal)
    humanrot = tensor(targetrot)
    wt = tensor(strength)[:, None, None, None]
    oldrot = h.local[:, joints, :3, :3]
    opt = torch.optim.Adam([v], lr=0.032)
    dg = tensor(
        [1.0, 1.0, 0.8, 0.45, 0.35]
        if task in ("drawer", "cup")
        else [1.0, 1.0, 0.70, 0.11, 0.06]
    )
    g = tensor(gate)
    rM = tensor(M[:, :3, :3])
    origin = tensor(M[:, None, :3, 3])
    mask = tensor(np.interp(idx, [b - 30, b - 10, e - 1, min(T, e + 16)], [0, 1, 1, 0]))
    for it in range(285 if task in ("drawer", "cup") else 160):
        delta = (B @ v.flatten(1)).reshape(T, -1, 3).tanh() * limits
        loc = h.local.clone()
        rr = oldrot @ rotation(delta)
        loc[:, joints, :3, :3] = rr
        pts = h.vertices(loc)
        pads = pts[:, tips]
        err = ((pads - gt) * 100).square().sum(-1)
        dx = torch.stack([sdf(pts, k) for k in grids] + [pts[:, :, 2] - table]).amin(0)
        pen = (torch.relu(-dx - 0.001) * 100).square().amax(1)
        acc = (pads[2:] - 2 * pads[1:-1] + pads[:-2]) * 100
        pose = ((rr[:, 4:] - humanrot[:, 4:]) * wt).square().sum((-1, -2)).mean()
        wpose = ((rr[:, 3] - humanrot[:, 3]) * wt[:, 0]).square().mean()
        loss = (
            (err * (0.63 + g[:, None]) * dg).mean()
            * (20 if task in ("drawer", "cup") else 5)
            + 4 * (pen.mean() + pen.topk(max(3, T // 20)).values.mean())
            + 4 * pose
            + 9 * wpose
            + 2 * acc.square().sum(-1).mean()
            + 3 * (v[1:] - v[:-1]).square().mean()
            + 0.25 * delta.square().mean()
        )
        if trial and task == "drawer":
            lp = (pts - origin) @ rM
            # Below the upper rim, the entire index and middle phalanx must
            # remain behind the drawer front. Allows entry over the top edge.
            for f in (1, 2, 3, 4):
                sel = np.isin(dom, h.digits[3 * f : 3 * f + 3])
                above = lp[:, sel, 2] - (top + 0.001)
                inside = lp[:, sel, 0] - (back + 0.0015)
                violation = torch.relu(-torch.maximum(above, inside)) * 100
                loss = loss + 10 * (violation.square().amax(1) * mask).mean()
        if trial:
            loss = loss + 8 * acc.square().sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    data["local"] = loc.detach().cpu().numpy().astype(data["local"].dtype)
    np.savez_compressed(out / "worker.npz", **data)
    (out / "retarget.json").write_text(json.dumps(info, indent=2))
    result = {
        "reference": str(human["source"]),
        "source_hand": str(human["hand"]),
        "reference_frames": [int(x) for x in human["phase"]],
        "contact_window": [b, e],
        "before": metrics(h, h.local, [c]),
        "after": metrics(h, loc.detach(), [c]),
    }
    orig = np.load(old / "worker.npz")
    assert all(np.array_equal(orig[k], data[k]) for k in orig.files if k != "local")
    result["identical_arrays"] = [k for k in orig.files if k != "local"]
    (out / "fit.json").write_text(json.dumps(result, indent=2))
    print(task, result, flush=True)


if __name__ == "__main__":
    for task in sys.argv[1:]:
        solve(task)
