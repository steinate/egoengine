"""Export the existing stem and pen collision assets with the *current* bounded Worker animation."""

from cup_search import export_probe
from quality import *
from fit import events, interval


def run(h, key, name):
    dr = HERE / key
    fit = read(LAYOUT / key / "fit.json")
    lib = RUN / "a1-worker-contact" / name
    target = events(fit, "L")[0]["object"]
    fixture = next(k.name for k in (dr / "objects").iterdir() if k.name != target)
    raw = np.load(lib / (target + ".mesh.npz"))
    T = np.load(dr / "objects" / target / "field.npz")["T"]
    assert np.allclose(T, raw["T"], atol=0.0002)
    fixT = np.load(lib / (fixture + ".mesh.npz"))["T"]
    assert np.max(abs(fixT - fixT[0])) < 0.002
    b, e = interval(events(fit, "L")[0])
    z = dict(
        T=T,
        mass=float(raw["mass"]),
        b=b,
        e=e,
        table=fit["table_corners"][0][2],
        table_corners=fit["table_corners"],
        rack_T=fixT[0],
    )
    for prefix, n in [("obj", target), ("rack", fixture)]:
        for i, v in enumerate(np.load(lib / (n + ".hulls.npz")).values()):
            z[prefix + "_" + str(i)] = v
    out = dr / "physics"
    out.mkdir(exist_ok=True)
    export_probe(z, h, dict(np.load(dr / "worker.npz")), None, out / "probe.npz")


if __name__ == "__main__":
    h = Human()
    for k, name in [
        ("insert_the_flower_in_vase_left_arm", "flower"),
        ("insert_the_markpen_in_penholder_left_arm", "pen"),
    ]:
        run(h, k, name)
