"""Rasterize the actual skinned Worker and the animated mechanism in the calibrated camera."""

import ctypes, sys
from probe import run, k
from joints import read, write
import numpy as np
from pxr import Usd, UsdGeom, UsdSkel
from scipy.ndimage import label

sys.path.insert(0, str(run / "a1-microwave"))
from worker_skin import bind_worker


def triangles(mesh):
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    start = np.cumsum(np.r_[0, counts[:-1]])
    faces = []
    for j in range(1, max(counts) - 1):
        b = start[counts > j + 1]
        faces.append(np.stack([idx[b], idx[b + j], idx[b + j + 1]], 1))
    t = np.concatenate(faces)
    return np.ascontiguousarray(
        t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 2] != t[:, 0])],
        dtype="i4",
    )


def measure(tag):
    dest = run / "a1-microwave/final" / k
    src = (
        (run / ("a1-joint-replan/review" if tag == "before" else "a1-microwave/review"))
        / "tasks"
        / k
    )
    m = read(src / "input.json")
    data = dict(np.load(m["worker"]))
    z = np.load(src / "extrinsics.npz")
    stage = Usd.Stage.Open(m["stage"])
    stage.SetEditTarget(stage.GetSessionLayer())
    pose = bind_worker(
        run,
        stage,
        data,
        right_sleeve=m.get("ego_mesh") == "right_sleeve",
        sleeve_start=m.get("sleeve_start", 0.25),
    )
    bind = Usd.Stage.Open(
        str(
            run
            / "human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd"
        )
    )
    sk = UsdSkel.Skeleton(bind.GetPrimAtPath("/Worker/Worker"))
    cache = UsdSkel.Cache()
    cache.Populate(
        UsdSkel.Root(bind.GetPrimAtPath("/Worker")), Usd.PrimDefaultPredicate
    )
    worker = []
    scene = []
    for pr in Usd.PrimRange(stage.GetPrimAtPath("/World/Worker")):
        if not pr.IsA(UsdGeom.Mesh):
            continue
        me = UsdGeom.Mesh(pr)
        if me.ComputeVisibility() == "invisible":
            continue
        tr = triangles(me)
        old = bind.GetPrimAtPath(str(pr.GetPath()).removeprefix("/World"))
        skin = cache.GetSkinningQuery(old)
        ji, jw = skin.ComputeJointInfluences()
        n = skin.GetNumInfluencesPerComponent()
        wt = np.asarray(jw).reshape(-1, n)
        ii = np.asarray(ji).reshape(wt.shape)
        names = [
            str(j).split("/")[-1]
            for j in (skin.GetJointOrder() or sk.GetJointsAttr().Get())
        ]
        bone = np.array(
            [
                (
                    1
                    if name.startswith("R_")
                    and any(
                        s in name
                        for s in ("Hand", "Index", "Thumb", "Mid", "Ring", "Pinky")
                    )
                    else 2 if name.startswith("R_") else 3
                )
                for name in names
            ]
        )[ii]
        labels = (
            np.stack([((bone == i) * wt).sum(1)[tr].sum(1) for i in [1, 2, 3]], axis=1)
            .argmax(1)
            .astype("u1")
            + 1
        )
        worker.append(
            (me, tr, labels, np.asarray(me.ComputeLocalToWorldTransform(0)).T)
        )
    for pr in Usd.PrimRange(
        stage.GetPrimAtPath("/World/Mechanism"), Usd.TraverseInstanceProxies()
    ):
        if not pr.IsA(UsdGeom.Mesh):
            continue
        me = UsdGeom.Mesh(pr)
        if me.ComputeVisibility(0) == "invisible" or me.ComputePurpose() in (
            "guide",
            "proxy",
        ):
            continue
        tr = triangles(me)
        tagid = 5 if "/contact_link/" in str(pr.GetPath()) else 4
        scene.append(
            (me, tr, np.full(len(tr), tagid, "u1"), np.array(me.GetPointsAttr().Get(0)))
        )
    lib = ctypes.CDLL(str(run / "a1-fold-release/visibility.so"))
    ptr = np.ctypeslib.ndpointer
    lib.draw.argtypes = [
        ptr(s, flags="C_CONTIGUOUS") if s else ctypes.c_int
        for s in (
            "float64",
            "int32",
            "uint8",
            None,
            "float64",
            "float32",
            "uint8",
            "float32",
        )
    ]
    lib.draw.restype = None
    depth = np.zeros((360, 640), "f")
    ids = depth.astype("u1")
    hand = depth.copy()
    rows = []
    for i, (T, K) in enumerate(zip(z["T_camera_cv_from_world"], z["K_fx_fy_cx_cy"])):
        depth.fill(0)
        ids.fill(0)
        hand.fill(0)
        pose(i)

        def draw(v, f, labels, M):
            c = T @ M
            p = np.ascontiguousarray(v @ c[:3, :3].T + c[:3, 3], dtype="d")
            lib.draw(
                p,
                f,
                labels,
                len(f),
                np.ascontiguousarray(K, dtype="d"),
                depth,
                ids,
                hand,
            )

        for me, f, labels, vertices in scene:
            draw(vertices, f, labels, np.asarray(me.ComputeLocalToWorldTransform(i)).T)
        door = ids == 5
        for me, f, labels, M in worker:
            draw(np.asarray(me.GetPointsAttr().Get()), f, labels, M)
        components, count = label((ids == 1) | (ids == 2), structure=np.ones((3, 3)))
        edges = np.unique(
            np.r_[components[0], components[-1], components[:, 0], components[:, -1]]
        )
        connected = np.isin(components[ids == 1], edges[edges != 0]).sum()
        rows.append(
            [
                np.sum(ids == 1),
                np.sum(ids == 2),
                np.sum(door),
                np.sum(door & (ids == 2)),
                np.sum(ids == 5),
                connected,
            ]
        )
    arr = np.asarray(rows)
    np.savez_compressed(
        dest / (tag + "-visibility.npz"),
        pixels=arr,
        columns=[
            "right_hand",
            "right_sleeve",
            "door_without_worker",
            "sleeve_over_door",
            "door_visible",
            "hand_connected_to_frame_edge",
        ],
    )
    hold = np.r_[171:338, 550:757]
    q = dict(
        frames=len(arr),
        disconnected_right_hand_frames=int((arr[:, 5] == 0).sum()),
        min_right_hand_pixels=int(arr[:, 0].min()),
        min_held_right_hand_pixels=int(arr[hold, 0].min()),
        max_sleeve_fraction=float(arr[:, 1].max() / depth.size),
        max_sleeve_over_door_fraction=float(
            (arr[:, 3] / np.maximum(1, arr[:, 2])).max()
        ),
        min_visible_door_pixels=int(arr[:, 4].min()),
        hand_or_door_invisible=int(((arr[:, 4] == 0) | (arr[:, 0] == 0)).sum()),
    )
    write(dest / (tag + "-view.json"), q)
    print(tag, q)


if __name__ == "__main__":
    measure(sys.argv[1])
