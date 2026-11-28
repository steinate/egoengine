"""Publish the verified archive's immutable motions, coefficients, camera receipts, and per-task configuration."""

from pathlib import Path
import os, shutil, json, hashlib, subprocess, sys

run = Path.cwd()
root = run / "a1-idle-review"
reg = run / "a1-slim/published"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def install(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".idle.tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def main():
    jobs = []
    for cfgp in sorted((root / "registered").glob("*/config.json")):
        k = cfgp.parent.name
        c = read(cfgp)
        old = reg / k / "config.json"
        prior = read(old)
        source = root / "accepted" / k
        if not source.exists():
            source = root / "final" / k
        if (root / "edge/accepted" / k).exists():
            source = root / "edge/accepted" / k
        assert prior["motion"]["sha256"] in (
            c["idle_arm_solution"]["previous_worker"],
            c["motion"]["sha256"],
        )
        assert (
            sha(source / "worker.npz") == c["motion"]["sha256"]
            and sha(cfgp.parent / "ik-parameters.npz") == c["fitted_parameters"]["sha256"]
        )
        assert sha(reg / k / "pre-ik-worker.npz") == c["source_sha256"]
        review = (
            source.parent.parent / "stage2" if source.parent.name == "accepted" else root
        ) / "review"
        for view, record in c["views"].items():
            dr = review / view / k
            r = read(dr / "render.json")
            assert (
                r["output_sha256"] == record["video_sha256"] == sha(dr / "pair.mp4")
                and sha(dr / "extrinsics.npz") == record["camera_sha256"]
            )
        jobs.append((k, cfgp, source, review))
    assert len(jobs) == 90
    for f in ("render.py", "worker_skin.py", "guard.py", "front_skin.py"):
        install(root / f, reg / "code/a1-idle-review" / f)
    install(root / "published-replay.py", reg / "replay.py")
    for k, p, s, review in jobs:
        target = reg / k
        backup = root / "prior-registry" / k
        if not backup.exists():
            backup.mkdir(parents=True)
            for name in ("worker.npz", "config.json", "ik-parameters.npz"):
                shutil.copyfile(target / name, backup / name)
        install(s / "worker.npz", target / "worker.npz")
        install(p.parent / "ik-parameters.npz", target / "ik-parameters.npz")
        install(s / "idle.json", target / "idle.json")
        for v in read(p)["views"]:
            for name in ("input.json", "render.json"):
                install(review / v / k / name, target / "views" / v / name)
        install(p, target / "config.json")
        subprocess.run(
            [
                sys.executable,
                reg / "replay.py",
                k,
                "--run",
                run,
                "--out",
                root / "check-only",
                "--check-only",
            ],
            check=True,
        )
    print("Registered 90 tasks", flush=True)


if __name__ == "__main__":
    main()
