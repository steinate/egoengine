"""Check all four persisted checkpoints and their original scene inputs before changing the replay registry."""

from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def install(p, q):
    tmp = q.with_name(q.name + ".posture-ready")
    shutil.copyfile(p, tmp)
    os.replace(tmp, q)


def symlink(p, q):
    tmp = q.with_name(q.name + ".posture-link")
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(p)
    os.replace(tmp, q)


def main():
    run = Path.cwd()
    work = run / "a1-sort-posture"
    reg = run / "a1-slim/published"
    jobs = []
    for dr in sorted(work.glob("sort_the_rubbish*")):
        if not dr.is_dir():
            continue
        k = dr.name
        cfg = json.loads((dr / "config.json").read_text())
        v = cfg["views"]["tasks"]
        rec = work / "review/tasks" / k
        assert (
            cfg["key"] == k
            and cfg["motion"]["sha256"] == sha(dr / "worker.npz")
            and cfg["fitted_parameters"]["sha256"] == sha(dr / "ik-parameters.npz")
        )
        assert (
            sha(rec / "pair.mp4") == v["video_sha256"]
            and sha(reg / k / "views/tasks/extrinsics.npz") == v["camera_sha256"]
        )
        assert (
            sha(Path(v["input"]["stage"])) == v["stage_sha256"]
            and sha(Path(v["input"]["robot"])) == v["robot_sha256"]
        )
        assert all(
            sha(Path(item["path"])) == item["sha256"] for item in cfg["scene_inputs"]
        )
        assert sha(reg / k / "worker.npz") in (
            cfg["motion"]["sha256"],
            cfg["solver_evidence"]["posture"]["source_worker"],
        )
        jobs.append((k, dr))
    assert len(jobs) == 4
    install(work / "published-replay.py", reg / "replay.py")
    if not (reg / "code/a1-sort-posture").exists():
        (reg / "code/a1-sort-posture").symlink_to(work)
    for k, dr in jobs:
        for name in ("worker.npz", "ik-parameters.npz"):
            symlink(dr / name, reg / k / name)
        install(dr / "config.json", reg / k / "config.json")
        subprocess.run(
            [
                sys.executable,
                reg / "replay.py",
                k,
                "--run",
                run,
                "--out",
                dr / "recheck",
                "--check-only",
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
