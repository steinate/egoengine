"""Use a comfortable, above-table idle posture between independent reaches."""

from extract_mesh import ROOT, RUN, Rig, skin_points, read
from joints import exp, logrot
import numpy as np


def standby(k, d, events):
    h = Rig(RUN)
    g = h.fk(d["local"], d["world_transform"])
    n = len(g)
    fr = np.arange(n)
    for s in "LR":
        owned = [e for e in events if e["side"] == s]
        # Choose a source pose on this side with room above the table, and a wrist nearer the actor.
        xyz = g[:, h.idx(s + "_Hand"), :3, 3]
        near = np.array([0.22 if s == "R" else -0.22, -0.33, 0.90])
        ids = [
            j
            for j, nm in enumerate(h.names)
            if nm.startswith(s + "_")
            and any(
                u in nm
                for u in (
                    "Clavicle",
                    "Upperarm",
                    "Forearm",
                    "Hand",
                    "Thumb",
                    "Index",
                    "Mid",
                    "Ring",
                    "Pinky",
                    "Elbow",
                )
            )
        ]
        # Score a range of healthy poses from this actual native skeleton.
        samples = np.arange(0, n, 5)
        cloud = skin_points(RUN, s, g[samples], slice(None))
        low = cloud[:, :, 2].min(1)
        cost = np.linalg.norm(xyz[samples] - near, axis=1) + 3 * np.maximum(
            0.78 - low, 0
        )
        anchor = samples[np.argmin(cost)]
        rest = d["local"][anchor, ids, :3, :3].copy()
        # Relax digits while waiting; preserve native hand and forearm mesh.
        for j, idx in enumerate(ids):
            if any(
                f in h.names[idx] for f in ("Thumb", "Index", "Mid", "Ring", "Pinky")
            ):
                r = h.rest[idx, :3, :3]
                rest[j] = r @ exp(0.32 * logrot(r.T @ rest[j]))
        # Keep the elbow comfortably flexed and lift the idle hands further if no source pose clears the table.
        active = np.zeros(n)
        for e in owned:
            b = e["start"]
            z = e["end_exclusive"]
            w = np.clip(np.minimum((fr - b + 62) / 44, (z + 60 - fr) / 42), 0, 1)
            active = np.maximum(active, w * w * (3 - 2 * w))
        cur = d["local"][:, ids, :3, :3].copy()
        d["local"][:, ids, :3, :3] = rest @ exp(
            logrot(rest.transpose(0, 2, 1) @ cur) * active[:, None, None]
        )
    return d
