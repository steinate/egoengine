"""Verify digit topology and that visible hand regions connect back to the edge through the native sleeve."""

from surface import *
from scipy.ndimage import label


def inspect(k, mode, sleeve_start=None, directory=None):
    dr = WORK / k if directory is None else directory
    d = np.load(dr / "worker.npz")
    old = make_model(k, d, mesh_mode="source")
    m = make_model(
        k,
        d,
        mesh_mode=mode,
        sleeve_start=None if sleeve_start is None else float(sleeve_start),
    )
    L, f, s, typ, tab, top, z, vs, vk, bone = m
    # Equality of all triangle vertices in world space at frame zero, independent of USD reindexing.
    g = Rig(RUN).fk(d["local"], d["world_transform"])

    def fingertip_faces(m):
        L, f, s, typ = m[:4]
        v = L @ g[0, :, :3, :].transpose(0, 2, 1).reshape(-1, 3)
        return {row.tobytes() for row in np.round(v[f[typ == 0]] * 1e6).astype("i4")}

    old_faces = fingertip_faces(old)
    new_faces = fingertip_faces(m)
    lib = ctypes.CDLL(str(WORK / "raster.so"))
    fp = np.ctypeslib.ndpointer
    lib.draw.argtypes = [
        fp("f8"),
        fp("i4"),
        fp("u1"),
        ctypes.c_int,
        fp("f8"),
        fp("f4"),
        fp("u1"),
        fp("f4"),
    ]
    rows = []
    depth = np.zeros((360, 640), "f4")
    ids = depth.astype("u1")
    hands = depth.copy()
    tags = np.where(typ == 0, 1, 2).astype("u1")
    for i, G in enumerate(g):
        C = z["T_camera_cv_from_world"][i]
        K = z["K_fx_fy_cx_cy"][i]
        v = L @ G[:, :3, :].transpose(0, 2, 1).reshape(-1, 3)
        cv = np.ascontiguousarray(v @ C[:3, :3].T + C[:3, 3])
        vv = cv[f]
        nor = np.cross(vv[:, 1] - vv[:, 0], vv[:, 2] - vv[:, 0])
        face = np.einsum("ij,ij->i", nor, -vv[:, 0]) > 0
        depth.fill(0)
        ids.fill(0)
        hands.fill(0)
        lib.draw(
            cv,
            f[face],
            tags[face],
            int(face.sum()),
            np.ascontiguousarray(K, dtype="d"),
            depth,
            ids,
            hands,
        )
        comp, _ = label(ids > 0, structure=np.ones((3, 3)))
        edge = np.unique(np.r_[comp[0], comp[-1], comp[:, 0], comp[:, -1]])
        floating = (ids == 1) & ~np.isin(comp, edge)
        rows.append([int((ids == 1).sum()), int(floating.sum())])
    a = np.array(rows)
    q = dict(
        missing_native_hand_faces=len(old_faces - new_faces),
        source_hand_faces=len(old_faces),
        frames=len(a),
        worst_disconnected_hand_pixels=int(a[:, 1].max()),
        frames_with_over_12_disconnected_pixels=int((a[:, 1] > 12).sum()),
        worst_frame=int(a[:, 1].argmax()),
    )
    write(
        dr
        / (
            "silhouette-"
            + mode
            + (("-" + sleeve_start) if sleeve_start else "")
            + ".json"
        ),
        q,
    )
    print(k, mode, q, flush=True)


if __name__ == "__main__":
    inspect(*sys.argv[1:])
