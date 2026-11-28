"""Save validated motion and calibrated inputs in the persistent server workspace, then switch the registry."""

from pathlib import Path
import hashlib, json, os, shutil, sys, subprocess

run = Path.cwd()
scratch = Path(os.environ["A1_SORT_WORK"])
store = run / "a1-sort-grasps"
reg = run / "a1-slim/published"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def put(p, q):
    q.parent.mkdir(exist_ok=True, parents=True)
    if q.is_file() and sha(p) == sha(q):
        return
    temp = q.with_name(q.name + ".sort-new")
    shutil.copyfile(p, temp)
    if sha(p) != sha(temp):
        raise ValueError(str(q))
    temp.replace(q)


def link(p, q):
    temp = q.with_name(q.name + ".sort-link")
    temp.unlink(missing_ok=True)
    temp.symlink_to(p)
    temp.replace(q)


for config in sorted((scratch / "registration").glob("*.json")):
    c = json.loads(config.read_text())
    k = c["key"]
    approved = c["solver_evidence"]["sort_grasp_review"]["published"]
    src = scratch / "final" / k
    if approved:
        dest = store / "accepted" / k
        for n in (
            "worker.npz",
            "ik-parameters.npz",
            "recipe.json",
            "check.json",
            "verify.json",
            "audit.json",
            "clearance.json",
            "fitted.json",
            "axes.json",
            "shoulders.json",
            "opposition.json",
            "recorded-framing.json",
            "motion-metrics.json",
            "source-files.json",
        ):
            put(src / n, dest / n)
        assert sha(dest / "worker.npz") == c["motion"]["sha256"]
        view = c["views"]["tasks"]
        video = scratch / "review/tasks" / k
        assert sha(video / "pair.mp4") == view["video_sha256"]
        for n in ("render.json", "pair.mp4", "extrinsics.npz"):
            put(video / n, dest / "view" / n)
        (dest / "view" / "input.json").write_text(json.dumps(view["input"]))
        put(config, dest / "config.json")
        # Verify the staged inputs before switching either registry link.
        cam = reg / k / "views/tasks/extrinsics.npz"
        assert sha(cam) == view["camera_sha256"]
        assert sha(Path(view["input"]["stage"])) == view["stage_sha256"]
        assert sha(Path(view["input"]["robot"])) == view["robot_sha256"]
        for item in c["scene_inputs"]:
            assert sha(Path(item["path"])) == item["sha256"]
        put(config, reg / k / "config.sort-ready")
        link(dest / "worker.npz", reg / k / "worker.npz")
        link(dest / "ik-parameters.npz", reg / k / "ik-parameters.npz")
        (reg / k / "config.sort-ready").replace(reg / k / "config.json")
    else:
        put(config, reg / k / "config.json")
    subprocess.run(
        [
            sys.executable,
            str(reg / "replay.py"),
            k,
            "--run",
            str(run),
            "--out",
            str(scratch / "check"),
            "--check-only",
        ],
        check=True,
    )

code_link = reg / "code/a1-sort-grasps"
if not code_link.exists():
    code_link.symlink_to(store)
