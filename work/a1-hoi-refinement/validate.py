"""Evaluate every native palm, digit and forearm skin vertex and all original frames."""

from solve_hoi import *
from collections import defaultdict
import sys


def validate(key, folder, baseline=None):
    out = HERE / folder
    data = dict(np.load((SOURCE / key if baseline else out) / "worker.npz"))
    parts, table, raw = geometry(key)
    src, _ = inputs(key)
    info = json.load(open(out / "retarget.json"))
    assert np.array_equal(data["source_frame"], raw["frame_index"])
    assert np.array_equal(data["time"], raw["published_timestamp_s"])
    result = {
        "frames": len(data["local"]),
        "hands": {},
        "source": json.load(open(src / "source.json"))["table"].split("/")[-1],
    }
    grids = {}
    for n, (tri, mat) in parts.items():
        dist, lo, hi = field(tri, HERE / key / (n + "-solid-sdf.npz"))
        grids[n] = (tensor(dist)[None, None], tensor(lo), tensor(hi), tensor(mat))
    traces = {}
    for side in ("L", "R"):
        h = Hand(Human(), side, data["local"], data["world_transform"], dense=True)
        skin = load_skin(h.h, side, dense=True)
        dom = skin["ids"][np.arange(len(skin["ids"])), skin["weight"].argmax(1)]
        dep = defaultdict(list)
        contact = []
        for a in range(0, len(data["local"]), 24):
            b = min(len(data["local"]), a + 24)
            p = h.vertices(h.local[a:b])
            for n, (grid, lo, hi, mat) in grids.items():
                signed = sdf(p, (grid, lo, hi, mat[a:b]))
                dep[n].extend(F.relu(-signed.amin(1)).cpu().tolist())
                for i, row in enumerate(info["contacts"]):
                    if row["side"][0].upper() != side or row["link"] != n:
                        continue
                    begin = max(a, row["start"])
                    end = min(b, row["end_exclusive"])
                    if end <= begin:
                        continue
                    # A patch contains vertices near the selected native distal pad, not the entire digit.
                    tips = p[:, h.tips[row["digits"]]]
                    sep = torch.cdist(tips, p)
                    same = torch.as_tensor(
                        np.stack([dom == h.digits[3 * k + 2] for k in row["digits"]]),
                        device="cuda",
                    )
                    local = torch.where(
                        (sep < 0.012) & same[None],
                        torch.abs(signed[:, None, :]),
                        torch.inf,
                    ).amin(-1)
                    goal = local[begin - a : end - a]
                    req = (
                        goal[:, :2].amax(1)
                        if 0 in row["digits"]
                        else goal.kthvalue(2, dim=1).values
                    )
                    contact.extend(req.cpu().tolist())
            dep["table"].extend(F.relu(table - p[:, :, 2].amin(1)).cpu().tolist())
        depth = np.stack(list(dep.values())).max(0) * 1000
        gap = np.array(contact) * 1000
        traces[side] = depth
        result["hands"][side] = dict(
            vertices=len(h.weights),
            peak_mm=round(float(depth.max()), 2),
            initial_mm=round(float(depth[0]), 2),
            frames_over_5mm=int((depth > 5).sum()),
            worst_frame=int(depth.argmax()),
            per_part_peak_mm={n: round(max(v) * 1000, 2) for n, v in dep.items()},
            loaded_frames=len(gap),
            simultaneous_patch_within_5mm_pct=(
                round(float((gap <= 5).mean() * 100), 1) if len(gap) else None
            ),
            p95_patch_gap_mm=(
                round(float(np.quantile(gap, 0.95)), 1) if len(gap) else None
            ),
        )
    if not baseline:
        np.savez_compressed(out / "depth-trace.npz", **traces)
    (out / ("previous-holdout.json" if baseline else "holdout.json")).write_text(
        json.dumps(result, indent=2)
    )
    print(folder, result, flush=True)


if __name__ == "__main__":
    validate(*sys.argv[1:])
