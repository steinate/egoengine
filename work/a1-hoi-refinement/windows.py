"""Project native distal pads into the unmodified eye camera for a review-only magnifier."""

import sys
from solve_hoi import *
from scipy.ndimage import gaussian_filter1d


def windows(key, folder):
    out = HERE / folder
    w = dict(np.load(out / "worker.npz"))
    ret = json.load(open(out / "retarget.json"))
    M = np.linalg.inv(w["ego"])
    focal = 640 * ret["ego_focal_mm"] / 36
    result = {}
    for s in set(c["side"][0].upper() for c in ret["contacts"]):
        h = Hand(Human(), s, w["local"], w["world_transform"])
        with torch.no_grad():
            v = h.vertices(h.local)[:, h.tips].cpu().numpy()
        v = v @ M[:3, :3].T + M[:3, 3]
        z = -v[:, :, 2]
        xx = 319.5 + focal * v[:, :, 0] / np.maximum(0.025, z)
        yy = 179.5 - focal * v[:, :, 1] / np.maximum(0.025, z)
        x = gaussian_filter1d(xx.mean(1), 1.2)
        y = gaussian_filter1d(yy.mean(1), 1.2)
        result[s] = (
            np.stack([x.clip(60, 580), y.clip(60, 300)], 1).round().astype(int).tolist()
        )
    (out / "windows.json").write_text(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    windows(*sys.argv[1:])
