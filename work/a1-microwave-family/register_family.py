"""Atomically select the accepted per-task IK and verify the deployed inputs for each registered camera."""

from pathlib import Path
import hashlib, json, os, subprocess, shutil


def install(source, destination, link=False):
    temp = destination.with_name(destination.name + ".family-tmp")
    temp.unlink(missing_ok=True)
    if link:
        temp.symlink_to(source)
    else:
        shutil.copyfile(source, temp)
    os.replace(temp, destination)


def register():
    run = Path.cwd()
    root = run / "a1-microwave-family"
    reg = run / "a1-slim/published"
    cfgs = sorted((root / "configs").glob("*.json"))
    assert len(cfgs) == 17

    def check(p, val):
        assert hashlib.sha256(p.read_bytes()).hexdigest() == val, (p, val)

    for f in cfgs:
        c = json.loads(f.read_text())
        k = c["key"]
        entry = reg / k
        raw = root / "final" / k
        ok = c["solver_evidence"]["door_audit"]["status"] == "修正并通过"
        src = raw if ok else entry
        check(src / "worker.npz", c["motion"]["sha256"])
        check(src / "ik-parameters.npz", c["fitted_parameters"]["sha256"])
        for v, view in c["views"].items():
            check(entry / "views" / v / "extrinsics.npz", view["camera_sha256"])
        if ok:
            install(f, raw / "config.json")
            for name in (
                "worker.npz",
                "ik-parameters.npz",
                "lineage.json",
                "recipe.json",
            ):
                install(raw / name, entry / name, True)
        install(f, entry / "config.json")
        for v in c["views"]:
            subprocess.run(
                [
                    "python3",
                    str(reg / "replay.py"),
                    k,
                    "--run",
                    str(run),
                    "--view",
                    v,
                    "--out",
                    str(root / "replay-proof"),
                    "--check-only",
                ],
                check=True,
            )
    dr = reg / "code/a1-microwave-family"
    if not dr.exists():
        dr.symlink_to(root)


if __name__ == "__main__":
    register()
