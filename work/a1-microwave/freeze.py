from probe import run, k
from joints import read, write
import hashlib, sys
import numpy as np

sys.path.insert(0, str(run / "a1-slim"))
from resolve import apply, array_sha

out = run / "a1-microwave/final" / k
original = read(run / "a1-recorded-camera/tasks" / k / "input.json")
with np.load(original["worker"]) as src, np.load(out / "worker.npz") as d:
    ids = np.flatnonzero((src["local"] != d["local"]).any(axis=(0, 2, 3)))
    params = out / "ik-parameters.npz"
    np.savez_compressed(params, joint_indices=ids, fitted_transforms=d["local"][:, ids])
    with np.load(params) as z:
        rebuilt = apply(src, z)
    for name in d:
        np.testing.assert_array_equal(d[name], rebuilt[name])
    write(
        out / "fitted.json",
        dict(
            file=params.name,
            sha256=hashlib.sha256(params.read_bytes()).hexdigest(),
            result_arrays={n: array_sha(d[n]) for n in d},
            native_joint_indices=ids.tolist(),
        ),
    )
