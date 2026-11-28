"""Stage verified solver revisions separately so in-flight encoders retain immutable inputs."""

from solve import *
from inspect_pose import inspect


def stage(k):
    rev = root / "relaxed" / k
    if not (rev / "idle.json").exists() or not read(rev / "idle.json")["accepted"]:
        rev = root / "trial" / k
    src = root / "final" / k
    if not (rev / "worker.npz").is_file():
        return
    cfg = read(reg / k / "config.json")
    qa = read(rev / "idle.json")
    assert qa["accepted"]
    dest = root / "accepted" / k
    if dest.exists():
        return
    tmp = dest.with_name("." + k)
    shutil.copytree(rev, tmp)
    tmp.rename(dest)
    pose = dest / "worker.npz"
    digest = sha(pose)
    for v, view in cfg["views"].items():
        out = root / "stage2/review" / v / k
        out.mkdir(parents=True, exist_ok=True)
        m = dict(view["input"], worker=str(pose), worker_sha256=digest, idle_release_renderer=True)
        shutil.copyfile(reg / k / "views" / v / "extrinsics.npz", out / "extrinsics.npz")
        write(out / "input.json", m)
    print("staged", k, flush=True)


if __name__ == "__main__":
    (root / "accepted").mkdir(exist_ok=True)
    for dr in (root / "trial").iterdir():
        stage(dr.name)
