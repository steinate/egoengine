"""Verify contact on the registered moving mesh for each original interaction window."""

from pathlib import Path
import argparse
import hashlib
import numpy as np
from pxr import Usd, UsdGeom
import open3d as o3
from joints import Rig, read, write, geo, measure
from contact import skin_points


def windows(m):
    dirs = [Path(m["worker"]).parent, Path(m["original"])]
    if m.get("layout"):
        dirs.insert(
            0, Path(read(Path(m["layout"]) / "fit.json")["source_worker"]).parent
        )
    for dr in dirs:
        f = dr / "retarget.json"
        if f.exists():
            ev = read(f).get("contacts")
            if ev:
                return (
                    [dict(x, side=s) for s, row in ev.items() for x in row]
                    if isinstance(ev, dict)
                    else ev
                )
    raise ValueError("no contacts")


def triangles(prim):
    chunks = []
    time = Usd.TimeCode(0)
    origin = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time)).T
    for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
        if not child.IsA(UsdGeom.Mesh):
            continue
        me = UsdGeom.Mesh(child)
        if (
            "collis" in str(child.GetPath()).lower()
            or me.ComputeVisibility(time) == "invisible"
            or me.ComputePurpose() in ("guide", "proxy")
        ):
            continue
        pts = np.asarray(me.GetPointsAttr().Get(time))
        counts = np.array(me.GetFaceVertexCountsAttr().Get(time))
        ii = np.asarray(me.GetFaceVertexIndicesAttr().Get(time))
        if pts.ndim != 2 or not len(ii):
            continue
        X = np.linalg.solve(origin, np.asarray(me.ComputeLocalToWorldTransform(time)).T)
        p = pts @ X[:3, :3].T + X[:3, 3]
        head = np.cumsum(np.r_[0, counts[:-1]])
        for j in range(1, counts.max() - 1):
            h = head[counts > j + 1]
            chunks.append(p[np.stack([ii[h], ii[h + j], ii[h + j + 1]], 1)])
    if not chunks:
        raise ValueError("missing contact mesh " + str(prim.GetPath()))
    return np.concatenate(chunks)


class Geometry:
    def __init__(self, run, m, *, retain_mesh=False):
        self.material_meshes = {} if retain_mesh else None
        self.run = run
        self.m = m
        self.src = Path(m["original"])
        self.stage = None
        self.cache = {}
        self.n = m["frames"]

    def get(self, e):
        name = e.get("object", e.get("link", ""))
        key = Path(self.m["layout"]).name if self.m.get("layout") else self.m["key"]
        folder = self.run / "a1-hoi-quality" / key / "objects" / name
        if name in self.cache:
            return self.cache[name]
        if (folder / "field.npz").exists():
            tri = np.load(folder / "tri.npz")["tri"]
            T = np.load(folder / "field.npz")["T"]
        else:
            if self.stage is None:
                self.stage = Usd.Stage.Open(self.m["stage"])
            if (self.src / "scene-check.json").is_file():
                paths = list(
                    read(self.src / "scene-check.json")["object_matrix_max_abs"]
                )
                options = [
                    s
                    for s in paths
                    if name.casefold() in [part.casefold() for part in s.split("/")]
                ]
                if not options:
                    options = [s for s in paths if "contact_link" in s]
                    if len(options) > 1:
                        suffix = "_" + name[-1] if name and name[-1].isdigit() else ""
                        options = (
                            [s for s in options if s.endswith(suffix)] if suffix else []
                        )
                if len(options) != 1:
                    raise ValueError("ambiguous contact geometry " + name)
                prim = self.stage.GetPrimAtPath(options[0])
                xf = UsdGeom.Xformable(prim)
                T = np.stack(
                    [
                        np.asarray(
                            xf.ComputeLocalToWorldTransform(Usd.TimeCode(int(i)))
                        ).T
                        for i in range(self.n)
                    ]
                )
            elif (self.src / "objects.npz").exists():
                path = read(self.src / "retarget.json")["paths"][name]
                prim = self.stage.GetPrimAtPath(path)
                track = np.load(self.src / "objects.npz")[name]
                xf = UsdGeom.Xformable(prim)
                ops = xf.GetOrderedXformOps()
                opidx = next(
                    i
                    for i, op in enumerate(ops)
                    if str(op.GetOpName()) == "xformOp:transform:episode"
                )
                outer = (
                    np.eye(4)
                    if xf.GetResetXformStack()
                    else np.asarray(
                        UsdGeom.Xformable(
                            prim.GetParent()
                        ).ComputeLocalToWorldTransform(0)
                    ).T
                )
                inner = np.eye(4)
                for op in ops[:opidx]:
                    outer = outer @ np.asarray(op.GetOpTransform(0)).T
                for op in ops[opidx + 1 :]:
                    inner = inner @ np.asarray(op.GetOpTransform(0)).T
                T = outer @ track @ inner
            else:
                raise ValueError("no registered mesh track for " + name)
            tri = triangles(prim)
            # USD assets may use centimetres or anisotropic static scale.
            # Bake the stretch into the triangle mesh so distances are in world metres.
            initial = T.copy()
            stretch = T[0, :3, :3]
            T = T.copy()
            T[:, :3, :3] = T[:, :3, :3] @ np.linalg.inv(stretch)
            if not np.allclose(
                T[:, :3, :3].swapaxes(1, 2) @ T[:, :3, :3], np.eye(3), atol=0.0001
            ):
                self.cache[name] = (None, (tri, initial))
                return self.cache[name]
            tri = tri @ stretch.T
        if self.material_meshes is not None:
            self.material_meshes[name] = (tri, T)
        verts = np.ascontiguousarray(tri.reshape(-1, 3), dtype="f4")
        faces = np.arange(len(verts), dtype="uint32").reshape(-1, 3)
        scene = o3.t.geometry.RaycastingScene(nthreads=1)
        scene.add_triangles(verts, faces)
        self.cache[name] = (scene, np.linalg.inv(T))
        return self.cache[name]


def run_check(run, root, key):
    h = Rig(run)
    m = read(run / "a1-recorded-camera/tasks" / key / "input.json")
    out = root / "final" / key
    report = read(out / "check.json")
    src = dict(np.load(m["worker"]))
    d = dict(np.load(out / "worker.npz"))
    assert (
        report["source_sha256"] == m["worker_sha256"]
        and report["sha256"]
        == hashlib.sha256((out / "worker.npz").read_bytes()).hexdigest()
    )
    for k in set(src) - {"local"}:
        np.testing.assert_array_equal(src[k], d[k])
    np.testing.assert_array_equal(src["local"][:, :, :3, 3], d["local"][:, :, :3, 3])
    n = m["frames"]
    t = np.load(run / "a1-recorded-camera/tasks" / key / "extrinsics.npz")[
        "timestamp_s"
    ]
    scores, _ = measure(h, d["local"], t)
    assert np.isfinite(scores).all()
    a, b = [h.fk(x["local"], x["world_transform"]) for x in (src, d)]
    eyes = [h.idx("L_Eye"), h.idx("R_Eye")]
    eye = float(
        np.linalg.norm((a[:, eyes] - b[:, eyes])[:, :, :3, 3], axis=2).max() * 1000
    )
    wrist = {}
    native = {}
    for side in "LR":
        j = h.idx(side + "_Hand")
        R = b[:, j, :3, :3]
        wrist[side] = {
            "world_step_deg": float(geo(R[1:] @ R[:-1].swapaxes(1, 2)).max()),
            "world_half_second_deg": float(geo(R[15:] @ R[:-15].swapaxes(1, 2)).max()),
        }
        mesh = np.load(root / ("skin-" + side + ".npz"))
        dom = mesh["dom"]
        groups = [
            np.flatnonzero(dom == h.idx(side + "_" + digit + "3"))
            for digit in ("Thumb", "Index", "Mid", "Ring", "Pinky")
        ]
        ids = np.concatenate(groups)
        # Distal skin geometry is inspected, not only the target joint centres.
        native[side] = (
            [skin_points(run, side, g, ids) for g in (a, b)],
            np.repeat(np.arange(5), list(map(len, groups))),
        )
    geom = Geometry(run, m)
    evs = []
    failed = []
    for e in windows(m):
        side = e["side"][0].upper()
        first = max(0, int(e.get("begin", e.get("start", 0))))
        last = min(n, int(e.get("end", e.get("end_exclusive", n))))
        if last <= first:
            continue
        (ps, labels) = native[side]
        digits = e.get("digits", range(5))
        cols = np.isin(labels, list(digits))
        if not cols.any():
            raise ValueError("empty contact digit set")
        try:
            if "vertex" in e:
                layout = Path(m["layout"])
                fit = read(layout / "fit.json")
                stage = Usd.Stage.Open(fit["source"])
                attr = UsdGeom.Mesh(
                    stage.GetPrimAtPath("/root/model/triangles")
                ).GetPointsAttr()
                material = np.asarray(
                    [
                        attr.Get(int(i) + 1)[int(e["vertex"])]
                        for i in d["source_frame"][first:last]
                    ]
                )
                distances = [
                    np.linalg.norm(v[first:last, cols] - material[:, None], axis=2).min(
                        1
                    )
                    for v in ps
                ]
            else:
                scene, T = geom.get(e)
                distances = []
                if scene is None:
                    tri, mat = T
                    pair = [[], []]
                    faces = np.arange(tri.size // 3, dtype="uint32").reshape(-1, 3)
                    for i in range(first, last):
                        vtx = tri.reshape(-1, 3) @ mat[i, :3, :3].T + mat[i, :3, 3]
                        tree = o3.t.geometry.RaycastingScene(nthreads=1)
                        tree.add_triangles(np.ascontiguousarray(vtx, "f"), faces)
                        for j, v in enumerate(ps):
                            pair[j].append(
                                tree.compute_distance(
                                    o3.core.Tensor(
                                        np.ascontiguousarray(v[i, cols], "f")
                                    ),
                                    nthreads=1,
                                )
                                .numpy()
                                .min()
                            )
                    distances = [np.array(x) for x in pair]
                else:
                    inv = T[first:last]
                for v in (ps if scene is not None else []):
                    pts = (
                        v[first:last, cols] @ inv[:, :3, :3].swapaxes(-1, -2)
                        + inv[:, None, :3, 3]
                    )
                    ds = scene.compute_distance(
                        o3.core.Tensor(np.ascontiguousarray(pts, "f")), nthreads=1
                    ).numpy()
                    distances.append(ds.min(1))
            old, new = np.asarray(distances) * 1000
            evs.append(
                dict(
                    side=side,
                    begin=first,
                    end=last,
                    object=e.get("object", e.get("link", "cloth")),
                    before_p95_mm=float(np.percentile(old, 95)),
                    after_p95_mm=float(np.percentile(new, 95)),
                    gap_increase_p95_mm=float(np.percentile(new - old, 95)),
                    worse_over_6mm_frames=int((new - old > 6).sum()),
                )
            )
        except (KeyError, ValueError, RuntimeError, IndexError) as err:
            failed.append(dict(side=side, begin=first, end=last, reason=str(err)))
    # Keep a stricter grasp-preservation check for the registered neck/handle fits.
    drift = max(v["hold_p95_mm"] for v in report["landmarks"].values())
    peak = max(v["hold_max_mm"] for v in report["landmarks"].values())
    reasons = []
    if not report["limits_ok"]:
        reasons.append("joint envelope")
    if any(
        v["world_step_deg"] > 7 or v["world_half_second_deg"] > 72
        for v in wrist.values()
    ):
        reasons.append("world wrist motion")
    if eye > 0.15:
        reasons.append("eye registration")
    if failed:
        reasons.append("contact mesh unavailable")
    if drift > 9 or peak > 25:
        reasons.append("contact landmark displacement")
    if any(v["gap_increase_p95_mm"] > 4 or v["after_p95_mm"] > 10 for v in evs):
        reasons.append("contact gap")
    result = dict(
        metric_revision=2,
        key=key,
        frames=n,
        worker=report["sha256"],
        eye_shift_mm=eye,
        world_wrist=wrist,
        contacts=evs,
        missing=failed,
        contact_p95_mm=drift,
        contact_peak_mm=peak,
        reasons=reasons,
    )
    write(out / "verify.json", result)
    print(key, reasons, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("key")
    a = p.parse_args()
    run_check(a.run, a.root, a.key)
