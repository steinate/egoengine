import sys
from joints import *
from contact import *
from replan import euler, D

run = Path(sys.argv[1])
root = run / "a1-joint-replan"
rig = Rig(run)
for key in sys.argv[2:]:
    m = read(run / "a1-recorded-camera/tasks" / key / "input.json")
    a = np.load(m["worker"])
    b = np.load(root / "final" / key / "worker.npz")
    for side in "LR":
        ma = phases(m, side, len(a["local"]))
        g, h = [rig.fk(v["local"], v["world_transform"]) for v in (a, b)]
        if not ma.any():
            continue
        j = rig.idx(side + "_Hand")
        target = skin_points(run, side, g)
        err = np.linalg.norm(target - skin_points(run, side, h), axis=-1) * 1000 * ma
        t, k = np.unravel_index(err.argmax(), err.shape)
        rr = g[:, j, :3, :3]
        old = geo(rr[1:] @ rr[:-1].swapaxes(1, 2))
        arr = geo(rr[15:] @ rr[:-15].swapaxes(1, 2))
        j2 = rig.idx(side + "_Forearm")
        print(
            key,
            side,
            "old global",
            round(old.max(), 1),
            round(arr.max(), 1),
            "worst pad",
            t,
            k,
            round(err.max(), 1),
            "disp orig max",
            round(np.linalg.norm(np.diff(target, axis=0), axis=2).max() * 1000, 1),
            "bend & roll",
            np.round(
                euler(rig.rest[j2, :3, :3].T @ a["local"][t : t + 1, j2, :3, :3], "XYZ")
                / D
            ),
            "wrist",
            np.round(
                euler(rig.rest[j, :3, :3].T @ a["local"][t : t + 1, j, :3, :3], "YXZ")
                / D
            ),
        )
