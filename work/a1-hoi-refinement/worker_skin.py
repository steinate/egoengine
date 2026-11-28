from pathlib import Path
import numpy as np
from pxr import Usd, UsdGeom, UsdSkel
from scene_contacts import HERE, RUN


def load_skin(h, side, dense=False):
    path = HERE / ("native-skin-" + side + ("-validation" if dense else "") + ".npz")
    if path.exists():
        return dict(np.load(path))
    st = Usd.Stage.Open(
        str(
            RUN
            / "human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd"
        )
    )
    skeleton = UsdSkel.Skeleton(st.GetPrimAtPath("/Worker/Worker"))
    body = st.GetPrimAtPath("/Worker/CC_Base_Body/CC_Base_Body/CC_Base_Body")
    cache = UsdSkel.Cache()
    cache.Populate(UsdSkel.Root(st.GetPrimAtPath("/Worker")), Usd.PrimDefaultPredicate)
    skin = cache.GetSkinningQuery(body)
    ji, jw = skin.ComputeJointInfluences()
    weights = np.asarray(jw).reshape(-1, skin.GetNumInfluencesPerComponent())
    ids = np.asarray(ji).reshape(weights.shape)
    order = skin.GetJointOrder() or skeleton.GetJointsAttr().Get()
    orders = [str(j) for j in skeleton.GetJointsAttr().Get()]
    ids = np.array([orders.index(str(j)) for j in order])[ids]
    bind = np.asarray(skeleton.GetBindTransformsAttr().Get()).transpose(0, 2, 1)
    raw = np.array(UsdGeom.Mesh(body).GetPointsAttr().Get())
    geom = np.array(skin.GetGeomBindTransform()).T
    points = raw @ geom[:3, :3].T + geom[:3, 3]
    inv = np.linalg.inv(bind)
    offsets = (
        (
            inv[ids, :, :3]
            @ np.broadcast_to(points[:, None, :, None], (*ids.shape, 3, 1))
        )[:, :, :, 0]
        + inv[ids, :, 3]
    )[:, :, :3] * 0.01
    dominant = ids[np.arange(len(ids)), weights.argmax(1)]
    picked = []
    tips = []
    rng = np.random.default_rng(1901 if dense else 42)
    for bone in ["Forearm", "Hand"] + [
        f + str(n) for f in h.fingers for n in (1, 2, 3)
    ]:
        j = h.idx(side + "_" + bone)
        where = np.flatnonzero(dominant == j)
        if bone == "Forearm":
            groups = [
                i
                for i, name in enumerate(h.short)
                if name.startswith(side + "_Forearm")
            ]
            where = np.flatnonzero(np.isin(dominant, groups))
        if not len(where):
            raise RuntimeError("Empty skin group " + bone)
        count = 48 if bone in ("Forearm", "Hand") else 12
        chosen = (
            where if dense else rng.choice(where, min(count, len(where)), replace=False)
        )
        if bone.endswith("3"):
            vec = points[where] @ inv[j, :3, :3].T + inv[j, :3, 3]
            end = vec[:, 1] - 0.30 * (1 if side == "R" else -1) * vec[:, 0]
            cand = where[np.argsort(end)[-max(3, len(where) // 8) :]]
            flat = points[cand].mean(0)
            pad = cand[np.linalg.norm(points[cand] - flat, axis=1).argmin()]
            tips.append(len(picked))
            picked.append(int(pad))
        picked.extend(chosen.tolist())
    result = dict(
        ids=ids[picked],
        offset=offsets[picked],
        weight=weights[picked],
        tips=np.array(tips),
    )
    np.savez_compressed(path, **result)
    return result
