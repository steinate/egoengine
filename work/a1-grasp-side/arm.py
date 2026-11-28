"""Bounded native FK/IK, reused from the all-task Worker replanner."""
from targets import *
from joints import exp,logrot
from replan import euler,axis,D,limit_vector
from polish import restore,shoulder_r
from scipy.ndimage import gaussian_filter1d
def fit(r,l,world,side,target,hint):
    n=len(l);js=[r.idx(side+'_'+s) for s in ('Clavicle','Upperarm','Forearm','Hand')]
    c,u,f,j=js;R0=r.rest[js,:3,:3];bone=r.rest[f,:3,3];bone=bone/np.linalg.norm(bone)
    P=r.fk(l,world)[:,r.parents[c]];seed=l.copy()
    def extract(L):
        R = R0.swapaxes(1, 2)[None] @ L[:, js, :3, :3]
        return np.c_[
            euler(R[:, 0], "XZY")[:, :2],
            logrot(R[:, 1]),
            euler(R[:, 2], "XYZ")[:, :2],
            euler(R[:, 3], "YXZ"),
        ]

    def rots(q):
        return [
            axis(0, q[:, 0]) @ axis(2, q[:, 1]),
            exp(q[:, 2:5]),
            axis(0, q[:, 5]) @ axis(1, q[:, 6]),
            axis(1, q[:, 7]) @ axis(0, q[:, 8]) @ axis(2, q[:, 9]),
        ]

    def fk(q):
        rot = P[:, :3, :3]
        xyz = P[:, :3, 3]
        for index, (k, mat) in enumerate(zip(js, rots(q))):
            xyz = xyz + (rot @ l[:, k, :3, 3, None])[..., 0]
            rot = rot @ R0[index] @ mat
        return xyz, rot

    def vector(q):
        xyz, rot = fk(q)
        return np.c_[xyz, rot.reshape(n, 9) * 0.13]

    target_vec = np.c_[target[:, :3, 3], target[:, :3, :3].reshape(n, 9) * 0.13]
    qold = extract(seed)

    def bound(q):
        q = np.clip(
            q,
            D * np.array([-10, -24, -155, -155, -155, 3, -81, -45, -21, -41]),
            D * np.array([38, 24, 155, 155, 155, 143, 81, 45, 21, 41]),
        )
        q[:, :2] = limit_vector(q[:, :2], 42.95 * D)
        q[:, 2:5] = logrot(shoulder_r(None, limit_vector(q[:, 2:5], 154.9 * D), bone))
        return q

    ident = np.eye(10)

    def iterate(q, rounds):
        for i in range(rounds):
            cur = vector(q)
            err = target_vec - cur
            J = np.stack(
                [(vector(q + ident[k] * 0.0002) - cur) / 0.0002 for k in range(10)],
                axis=2,
            )
            jt = J.swapaxes(1, 2)
            lam = 0.00022 if i < rounds * 0.65 else 0.00007
            adj = np.linalg.solve(
                jt @ J + lam * ident,
                (jt @ err[:, :, None]) + (0.00000025 * (qold - q))[:, :, None],
            )[:, :, 0]
            q = bound(q + np.clip(adj, -0.13, 0.13) * 0.78)
        return q

    seeds = [qold, extract(hint)]
    for a in (-55, 55):
        q = qold.copy()
        q[:, 6] += a * D
        q[:, 7] -= a * D
        seeds.append(q)
    options = np.stack([iterate(bound(q), 55) for q in seeds], axis=1)
    cost = np.stack(
        [np.sum((vector(q) - target_vec) ** 2, axis=1) for q in options.swapaxes(0, 1)],
        axis=1,
    )
    # Select a continuous branch, penalising changes in posture between candidates.
    back = np.zeros((n, len(seeds)), int)
    v = cost[0]
    for i in range(1, n):
        delta = options[i - 1, :, None, :] - options[i, None, :, :]
        mat = v[:, None] + 0.0009 * (delta**2).sum(2)
        back[i] = mat.argmin(0)
        v = cost[i] + mat.min(0)
    idx = np.empty(n, int)
    idx[-1] = v.argmin()
    for i in range(n - 1, 0, -1):
        idx[i - 1] = back[i, idx[i]]
    q = options[np.arange(n), idx]
    q = iterate(bound(gaussian_filter1d(q, 1.8, axis=0, mode="nearest")), 38)
    for k, mat, rest in zip(js, rots(q), R0):
        l[:, k, :3, :3] = rest @ mat
    restore(r, l, side, set(js))
    return l
