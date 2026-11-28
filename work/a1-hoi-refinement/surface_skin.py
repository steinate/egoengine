"""Native skin and jacket cuffs used in the same Worker USD as the renderer."""

from worker_skin import load_skin
from scene_contacts import HERE, RUN
import numpy as np
from pxr import Usd, UsdGeom, UsdSkel


def sleeve(h, side):
    path = HERE / f"jacket-surface-{side}.npz"
    if path.exists():
        return dict(np.load(path))
    stage = Usd.Stage.Open(
        str(
            RUN
            / "human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd"
        )
    )
    skeleton = UsdSkel.Skeleton(stage.GetPrimAtPath("/Worker/Worker"))
    mesh = stage.GetPrimAtPath("/Worker/Field_Jacket/Field_Jacket/Field_Jacket")
    cache = UsdSkel.Cache()
    cache.Populate(
        UsdSkel.Root(stage.GetPrimAtPath("/Worker")), Usd.PrimDefaultPredicate
    )
    binding = cache.GetSkinningQuery(mesh)
    ji, jw = binding.ComputeJointInfluences()
    weights = np.array(jw).reshape(-1, binding.GetNumInfluencesPerComponent())
    order = list(skeleton.GetJointsAttr().Get())
    ids = np.array([order.index(x) for x in binding.GetJointOrder() or order])[
        np.array(ji).reshape(weights.shape)
    ]
    dom = ids[np.arange(len(ids)), weights.argmax(1)]
    keep = np.array(
        [
            h.short[i].startswith(
                (side + "_Forearm", side + "_Hand", side + "_Upperarm")
            )
            for i in dom
        ]
    )
    ids = ids[keep]
    weights = weights[keep]
    bind = np.asarray(binding.GetGeomBindTransform()).T
    v = (
        np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get())[keep] @ bind[:3, :3].T
        + bind[:3, 3]
    )
    inv = np.linalg.inv(
        np.asarray(skeleton.GetBindTransformsAttr().Get()).transpose(0, 2, 1)
    )
    off = (inv[ids, :, :3] @ v[:, None, :, None])[..., 0] + inv[ids, :, 3]
    result = dict(ids=ids, weight=weights, offset=off[:, :, :3] * 0.01)
    np.savez_compressed(path, **result)
    return result


def surface_skin(h, side, dense):
    skin = load_skin(h, side, True)
    coat = sleeve(h, side)
    rng = np.random.default_rng(227)
    parts = []
    dom = skin["ids"][np.arange(len(skin["ids"])), skin["weight"].argmax(1)]
    ids = list(skin["tips"])
    for j in np.unique(dom):
        ix = np.flatnonzero(dom == j)
        ids.extend(ix if dense else rng.choice(ix, min(27, len(ix)), replace=False))
    ids = np.array(ids)
    coatids = np.arange(len(coat["ids"]))
    if not dense:
        coatids = rng.choice(coatids, min(220, len(coatids)), replace=False)
    for name in ["ids", "weight", "offset"]:
        a, b = skin[name][ids], coat[name][coatids]
        width = max(a.shape[1], b.shape[1])
        zeros = [(0, 0)] * a.ndim

        def pad(x):
            pads = zeros.copy()
            pads[1] = (0, width - x.shape[1])
            return np.pad(x, pads)

        parts.append((name, np.concatenate([pad(a), pad(b)])))
    return (
        dict(parts, tips=np.arange(5)),
        np.r_[dom[ids], np.full(len(coatids), -1)],
        len(ids),
    )
