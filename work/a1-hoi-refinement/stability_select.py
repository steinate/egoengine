"""Select phase anchors using skin geometry, elbow acceleration and grasp coverage."""

from stable_grasp import *
from solve_hoi import field, sdf, tensor
from surface_fit import door_clearance, target
import torch


def quick(h, orig, world, parts, table, key, side):
    full, _, body = surface_skin(h, side, True)
    sk = Hand(h, side, orig, h.world, skin=full)
    grids = []
    for name, (tri, M) in parts.items():
        grid, lo, hi = field(tri, HERE / key / (name + "-solid-sdf.npz"))
        grids.append((tensor(grid)[None, None], tensor(lo), tensor(hi), tensor(M)))
    tri, M = parts["link0"]
    door = target(key, "link0", tri)[2] if "microwave" in key else None

    def test(loc, idx):
        vals = []
        for ids in np.array_split(idx, max(1, len(idx) // 12)):
            p = sk.vertices(tensor(loc[ids]))
            d = torch.stack(
                [sdf(p, (f, l, u, m[ids])) for f, l, u, m in grids]
                + [p[:, :, 2] - table]
            ).amin(0)
            dd = torch.zeros(len(ids), device=p.device)
            if door:
                mm = tensor(M[ids])
                dd = (
                    -door_clearance((p - mm[:, None, :3, 3]) @ mm[:, :3, :3], door)
                ).amax(1)
            vals.extend(
                torch.stack([-d[:, :body].amin(1), -d[:, body:].amin(1), dd], 1)
                .relu()
                .cpu()
                .numpy()
                * 1000
            )
        return np.asarray(vals)

    return test


def select(key):
    src = HERE / (key + "-" + SOURCES[key])
    out = HERE / (key + "-stable-arm")
    out.mkdir(exist_ok=True)
    data = dict(np.load(src / "worker.npz"))
    orig = data["local"].copy()
    info = json.loads((src / "retarget.json").read_text())
    cs = info["contacts"]
    h = Human()
    h.world = data["world_transform"]
    parts, table, _ = geometry(key)
    samples = {}
    baseline = evaluate(key, src, parts, table, samples)
    before = motion(h, orig, cs, parts)
    (out / "retarget.json").write_text(json.dumps(info))
    base = HERE / (key + "-stable-grasp")
    first = json.loads((base / "stability.json").read_text())
    anchors = {
        r["start"]: ref
        for r, ref in zip(
            sorted(cs, key=lambda c: (c["side"], c["start"])), first["refs"]
        )
    }
    sigma, fract, tr = first["settings"]
    if "scratch" in key:
        sigma, tr = 2.5, 12
    # Test representatives separately for each phase, including its transition frames.
    for j, r in enumerate(cs):
        side = r["side"][0].upper()
        s, e = r["start"], r["end_exclusive"]
        q = quick(h, orig, h.world, parts, table, key, side)
        idx = np.arange(max(0, s - tr - 2), min(len(orig), e + tr + 2), 3)
        pts = np.nan_to_num(samples[(side, s)].max(1), posinf=0.3)
        valid = s + np.where(pts < 0.0029)[0]
        candidates = np.unique(
            np.r_[anchors[s], np.quantile(valid, np.linspace(0, 1, 14)).astype(int)]
        )
        scores = []
        for f in candidates:
            ans = anchors.copy()
            ans[s] = f
            loc, _ = solve(h, orig, cs, parts, samples, sigma, fract, tr, ans, True)
            sk, coat, door = q(loc, idx).max(0)
            motion_cost = motion(h, loc, [r], parts)[0]["elbow_acc"]
            cost = (
                max(0, sk - baseline["skin_peak_mm"] - 0.2) * 5
                + max(0, coat - baseline["coat_peak_mm"] - 0.25) * 5
                + max(0, door - 0.85) * 12
                + motion_cost
                + 0.10 * sk
                + 0.10 * coat
            )
            scores.append(
                (
                    float(cost),
                    int(f),
                    [round(float(v), 2) for v in (sk, coat, door, motion_cost)],
                )
            )
        best = min(scores)
        anchors[s] = best[1]
        print(key, s, "anchor", sorted(scores)[:3], flush=True)
    loc, refs = solve(h, orig, cs, parts, samples, sigma, fract, tr, anchors, True)
    data["local"] = loc
    np.savez_compressed(out / "worker.npz", **data)
    audit = evaluate(key, out, parts, table)
    faces = []
    if "microwave" not in key:
        for r in cs:
            side = r["side"][0].upper()
            tri, M = parts[r["link"]]
            skin, _, _ = surface_skin(h, side, True)
            hand = Hand(h, side, loc, h.world, skin=skin)
            points = np.concatenate(
                [
                    hand.vertices(hand.local[i : i + 12]).cpu().numpy()
                    for i in range(0, len(M), 12)
                ]
            )
            top, depth = distance((points - M[:, None, :3, 3]) @ M[:, :3, :3], tri)
            faces.append(
                dict(
                    inside_mm=float(1000 * depth.max()),
                    wrong_side_mm=float(
                        1000 * top[r["start"] : r["end_exclusive"]].max()
                    ),
                )
            )
    report = dict(
        before=before,
        after=motion(h, loc, cs, parts),
        surface_before=baseline,
        surface_after=audit,
        lids=faces,
        refs=refs,
        source_variant=SOURCES[key],
        settings=[sigma, fract, tr],
    )
    (out / "stability.json").write_text(json.dumps(report, indent=2))
    print(key, report["after"], audit, faces, flush=True)


if __name__ == "__main__":
    select(sys.argv[1])
