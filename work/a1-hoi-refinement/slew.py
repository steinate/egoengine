"""Replace isolated excessive native angular steps with endpoint-preserving short arcs."""

from solve_hoi import *
from scipy.spatial.transform import Slerp
from validate import validate
from interaction import inspect
import sys


def limit(key, version):
    src = HERE / (key + "-" + version)
    out = HERE / (key + "-smooth")
    out.mkdir(exist_ok=True)
    d = dict(np.load(src / "worker.npz"))
    x = d["local"]
    h = Human()
    ret = json.load(open(src / "retarget.json"))
    for s in set(c["side"][0].upper() for c in ret["contacts"]):
        arm = [h.idx(s + "_" + n) for n in ("Clavicle", "Upperarm", "Forearm", "Hand")]

        def rates():
            r = np.stack(
                [
                    np.rad2deg((a[1:] * a[:-1].inv()).magnitude())
                    for j in arm
                    for a in [Rotation.from_matrix(x[:, j, :3, :3])]
                ],
                1,
            )
            return r.max(1)

        for it in range(45):
            speeds = rates()
            t = int(speeds.argmax())
            N = len(x)
            if speeds[t] < 10:
                break
            for n in range(2, 40):
                b = max(0, t - n)
                e = min(N - 1, t + n + 1)
                if (
                    max(
                        np.rad2deg(
                            (
                                Rotation.from_matrix(x[b, j, :3, :3]).inv()
                                * Rotation.from_matrix(x[e, j, :3, :3])
                            ).magnitude()
                        )
                        for j in arm
                    )
                    / (e - b)
                    < 7
                ):
                    break
            f = np.arange(b, e + 1)
            for j in arm:
                rot = Rotation.from_matrix(x[[b, e], j, :3, :3])
                x[f, j, :3, :3] = Slerp([b, e], rot)(f).as_matrix()
        print("peak arm step", float(rates().max()), flush=True)
    np.savez_compressed(out / "worker.npz", **d)
    (out / "retarget.json").write_text(json.dumps(ret, indent=2))
    validate(key, out.name)
    inspect(key, out.name)


if __name__ == "__main__":
    limit(*sys.argv[1:])
