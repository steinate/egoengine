"""Diagnostic static native-skin projections; not rendered task acceptance."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from geometry import Skin, fk


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    rig = np.load(a.run / "human41/output/worker-mocap-prior.npz")
    names = [n.split("/")[-1] for n in rig["names"]]
    rest, parents = rig["rest"], rig["parents"]
    G = fk(rest[None], parents, np.eye(4))[0]
    for f in sorted((a.batch / "grasps").glob("*/grasp-??.json")):
        r = json.loads(f.read_text())
        e = r["event"]
        side = e["side"]
        sk = Skin(a.run / "a1-slender-grip" / ("skin-" + side + ".npz"), rig, side)
        w = names.index(side + "_Hand")
        fit = np.load(f.with_suffix(".npz"))
        H = fit["object_from_hand"]
        g = H @ np.linalg.inv(G[w]) @ G
        js = [
            names.index(side + "_" + d + str(k))
            for d in ("Thumb", "Index", "Mid", "Ring", "Pinky")
            for k in (1, 2, 3)
        ]
        for j, R in zip(js, fit["grip"]):
            local = rest[j].copy()
            local[:3, :3] = R
            g[j] = g[parents[j]] @ local
        v = sk.points(g) * 0.001
        field = np.load(e["field"])
        ijk = np.argwhere(abs(field["dist"]) < 0.0015)
        ijk = ijk[np.linspace(0, len(ijk) - 1, min(len(ijk), 5000)).astype(int)]
        points = field["lo"] + ijk[:, ::-1] / (
            np.array(field["dist"].shape[::-1]) - 1
        ) * (field["hi"] - field["lo"])
        anchors = np.array(e["anchors_object_local_m"])
        index = int(f.stem.split("-")[1])
        prior = np.load(a.batch / "priors" / f.parent.name / f"prior-{index:02d}.npz")
        candidate = r["qa"]["selected"]["candidate"]
        source = r["qa"]["prior_projection"]["source_candidate_ids"][candidate]
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        for row, (vertices, faces, title) in enumerate(
            (
                (prior["vertices"][source], prior["faces"], "GrabNet seed"),
                (v, sk.triangles, "Worker fitted"),
            )
        ):
            for ax, dims in zip(axes[row], ((0, 1), (0, 2), (1, 2))):
                xy = list(dims)
                ax.scatter(
                    points[:, dims[0]], points[:, dims[1]], s=1, c="gray", alpha=0.3
                )
                ax.add_collection(
                    PolyCollection(
                        vertices[faces][:, :, xy],
                        facecolors="#d89e80",
                        edgecolors="#664332",
                        linewidths=0.1,
                        alpha=0.6,
                    )
                )
                ax.scatter(
                    anchors[:, dims[0]], anchors[:, dims[1]], c=["blue", "green"], s=35
                )
                center = anchors.mean(0)
                ax.set_xlim(center[dims[0]] - 0.16, center[dims[0]] + 0.16)
                ax.set_ylim(center[dims[1]] - 0.16, center[dims[1]] + 0.16)
                ax.set_aspect("equal")
                ax.set_title(title + " " + "xyz"[dims[0]] + "xyz"[dims[1]])
        fig.suptitle(f.parent.name + " / " + f.stem + " / diagnostic only")
        fig.tight_layout()
        fig.savefig(a.output / (f.parent.name + "-" + f.stem + ".png"), dpi=140)
        plt.close(fig)


if __name__ == "__main__":
    main()
