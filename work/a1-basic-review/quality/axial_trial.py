"""Screen existing shaft-grasp priors against the complete original clip and measured support."""

from cup_search import *
from realize_grasp import realize


def run(lib, mode):
    h = Human()
    key = {
        "flower": "insert_the_flower_in_vase_left_arm",
        "pen": "insert_the_markpen_in_penholder_left_arm",
    }[lib]
    base = HERE / "support-retest" / key if lib == "flower" else HERE / key
    fpath = (
        HERE / "support-fit" / key if lib == "flower" else LAYOUT / key
    ) / "fit.json"
    out = base / "axial"
    out.mkdir(exist_ok=True)
    z = dict(np.load(base / "physics/probe.npz"))
    seed = dict(np.load(base / "worker.npz"))
    b, e = int(z["b"]), int(z["e"])
    options = read(RUN / "a1-worker-contact" / lib / "axial.json")[0]
    if mode == "ideal":
        options = list(enumerate(options))
    else:
        rows = read(out / "dynamic-full.json")
        ids = [
            int(r["id"])
            for r in sorted(
                rows,
                key=lambda r: max(
                    r["max_carry_error_mm"] / 25, r["max_carry_rotation_deg"] / 20
                )
                + (1 - r["contact_fraction"]) * 3,
            )[:3]
        ]
        options = [(i, options[i]) for i in ids]
        out = base / "axial-actual"
        out.mkdir(exist_ok=True)
    for i, r in options:
        W, f = curves(
            h, seed, z["T"], b, e, np.array(r["H"]), np.array(r["q"]), "shaft"
        )
        if mode == "ideal":
            a = ArmSkin(h, "L", seed["local"], seed["world_transform"], False)
            q = a.params()
            q[:, 9:] = tensor(f)
            d = dict(seed)
            d["local"] = seed["local"].copy()
            d["local"][:, a.js[4:], :3, :3] = (
                a.rotations(project_params(q))[:, 4:].cpu().numpy()
            )
            export_probe(z, h, d, W, out / f"{i:03d}.npz")
        else:
            d, summary = realize(h, seed, W, f, scene_fit=read(fpath), hold=slice(b, e))
            wd = out / "workers"
            wd.mkdir(exist_ok=True)
            np.savez_compressed(wd / f"{i:03d}.npz", **d)
            write(wd / f"{i:03d}.json", summary)
            export_probe(z, h, d, None, out / f"{i:03d}.npz")


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
