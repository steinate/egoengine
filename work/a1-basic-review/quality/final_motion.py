from stabilize import *
from contacts import verify

if __name__ == "__main__":
    h = Human()
    key = "organize_the_alarm_clocks"
    dr = HERE / key
    data = dict(np.load(dr / "worker.npz"))
    a = ArmSkin(h, "L", data["local"], data["world_transform"], True)
    q = project_params(a.params()).cpu().numpy()
    q = smoothed(h, a, q)
    data["local"][:, a.js, :3, :3] = a.rotations(tensor(q)).cpu().numpy()
    src = dr / "worker.npz"
    bak = dr / "pre-final-smooth.npz"
    if not bak.exists():
        os.link(src, bak)
    tmp = dr / "smooth.npz"
    np.savez_compressed(tmp, **data)
    tmp.replace(src)
    audit(h, key, True)
    verify(h, key)
