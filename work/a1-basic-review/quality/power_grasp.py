"""Sample multi-finger wrap grasps of the cup barrel and test the complete acquisition path."""

from cup_search import *
from scene_contacts import surface
from fit import object_data
from solve_hoi import sdf
from scipy.spatial import cKDTree
import torch.nn.functional as F


def plan():
    h = Human()
    dr = HERE / KEY
    out = dr / "wrap"
    out.mkdir(exist_ok=True)
    seed = dict(np.load(dr / "worker.npz"))
    z = dict(np.load(RUN / "a1-hoi-refinement/three-task/cup-feedback/probe.npz"))
    ztime = z["T"]
    b = int(z["b"])
    e = int(z["e"])
    center = np.array([0.0, 0.012, -0.020])
    K = 48
    shapes = object_data(KEY)
    field, lo, hi, _ = shapes["oo3d_object1"]
    arr = np.repeat(seed["local"][b : b + 1], K, axis=0)
    a = ArmSkin(h, "L", arr, seed["world_transform"], True)
    qs = a.params()
    ref = read(RUN / "a1-worker-contact/cup/ranked.json")[0]
    rng = np.random.default_rng(95)
    seeds = [ref[j % len(ref)] for j in range(K)]
    radius = 0.0375
    nom = []
    nt = []
    tri = np.load(dr / "objects/oo3d_object1/tri.npz")["tri"]
    surf, norm = surface(tri, 150000)
    tree = cKDTree(surf)
    for i in range(K):
        az = (i % 12) * np.pi / 6
        sgn = [1, -1][i // 12 % 2]
        heightoff = (i // 24) * 0.012
        angs = az + sgn * np.radians([-77, 74, 83, 86, 78])
        height = np.array([0.018, 0.036, 0.018, 0.001, -0.015]) + heightoff
        normals = np.stack([np.cos(angs), angs * 0, np.sin(angs)], 1)
        pts = center + normals * radius
        pts[:, 1] = height
        candidates = tree.query(pts, k=400)[1]
        chose = np.argmin(
            np.linalg.norm(surf[candidates] - pts[:, None], axis=-1)
            + 0.016 * (1 - (norm[candidates] * normals[:, None]).sum(2)),
            axis=1,
        )
        ii = candidates[np.arange(5), chose]
        nom.append(surf[ii])
        nt.append(norm[ii])
    target = tensor(nom)
    normals = tensor(nt)
    orig = tensor(np.stack([v["H"] for v in seeds]))
    coords = tensor(np.stack([v["q"] for v in seeds])).requires_grad_()
    extra = torch.zeros((K, 3), device="cuda", requires_grad=True)
    shift = torch.zeros((K, 3), device="cuda", requires_grad=True)
    # Finger pads are distal Worker skin vertices. Include all segments in collision loss.
    idx = np.unique(
        np.r_[np.arange(5), rng.choice(np.arange(5, a.count), 370, replace=False)]
    )
    cf = a.coeff[:, idx]
    widx = a.ids[a.js[3]]
    opt = torch.optim.Adam(
        [dict(params=[coords, extra], lr=0.028), dict(params=[shift], lr=0.002)]
    )
    idmat = tensor(np.repeat(np.eye(4)[None], K, axis=0))
    shape = (field, lo, hi, idmat)
    for it in range(430):
        if it == 290:
            for pg in opt.param_groups:
                pg["lr"] *= 0.4
        pp = project_params(torch.cat([qs[:, :9], coords], 1))
        v, g = a.vertices(q=pp, coef=cf)
        wrist = g[:, widx]
        p = (v - wrist[:, None, :3, 3]) @ wrist[:, :3, :3]
        rot = rotation(extra) @ orig[:, :3, :3]
        xyz = orig[:, :3, 3] + shift
        pts = p @ rot.transpose(-2, -1) + xyz[:, None]
        dest = target - 0.0010 * normals
        dist = sdf(pts, shape)
        # RMS tip match, collision over all phalanges, and a soft pull toward native stored grasps.
        score = (pts[:, :5] - dest).square().sum(2).mean(1) * 45
        score += 100 * F.relu(-0.0010 - dist).amax(1).square() + 15 * F.relu(
            -0.001 - dist
        ).square().mean(1)
        score += 0.00012 * (
            coords - tensor(np.stack([r["q"] for r in seeds]))
        ).square().mean(1)
        loss = score.sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            coords.copy_(project_params(torch.cat([qs[:, :9], coords], 1))[:, 9:])
    rank = score.detach().cpu().numpy().argsort()
    x = xyz.detach().cpu().numpy()
    rot = rot.detach().cpu().numpy()
    f = coords.detach().cpu().numpy()
    manifest = []
    for j in rank[:16]:
        H = np.eye(4)
        H[:3, :3] = rot[j]
        H[:3, 3] = x[j]
        fullarm = ArmSkin(h, "L", seed["local"], seed["world_transform"], False)
        wrist, digits = curves(h, seed, ztime, b, e, H, f[j], "wrap")
        # Final acquisition: open on the palm side, close around the barrel after arriving.
        # Subsequent transport follows the original rigid body pose.
        local = seed["local"].copy()
        q = fullarm.params()
        q[:, 9:] = tensor(digits)
        local[:, fullarm.js[4:], :3, :3] = (
            fullarm.rotations(project_params(q))[:, 4:].cpu().numpy()
        )
        export_probe(
            z,
            h,
            dict(local=local, world_transform=seed["world_transform"]),
            wrist,
            out / f"{j:03d}.npz",
        )
        manifest.append(
            dict(
                i=int(j), H=H.tolist(), q=f[j].tolist(), score=float(score[j].detach())
            )
        )
    write(out / "manifest.json", manifest)


if __name__ == "__main__":
    plan()
