"""Resume short, content-verified reads over a sometimes interrupted SSH jump."""

from pathlib import Path
import subprocess, json, hashlib, sys, tarfile, time, re
from concurrent.futures import ThreadPoolExecutor

PARENT = Path.home() / "Downloads/InternData-A1-按发布任务配对"
OLD = PARENT / "关节机构操作"
DEST = PARENT / "关节机构操作-HOI精修"
REMOTE = "/mnt/data/pengjiaqi/egoengine-workspace/run/a1-hoi-refinement"
SSH = [
    "ssh",
    "-T",
    "-o",
    "ControlMaster=auto",
    "-o",
    "ControlPath=/tmp/steinate-hoi-egodata.sock",
    "-o",
    "ControlPersist=90",
    "-o",
    "ConnectTimeout=8",
    "-o",
    "ServerAliveInterval=7",
    "-o",
    "ServerAliveCountMax=2",
    "ego-data",
]


def get(cmd, size=None):
    for attempt in range(10):
        try:
            d = subprocess.check_output(SSH + cmd, timeout=40)
            if size is not None and len(d) != size:
                raise OSError("incomplete chunk " + str(len(d)))
            return d
        except (OSError, subprocess.SubprocessError):
            if attempt == 9:
                raise
            time.sleep(1.5)


def fetch(state):
    k, v = state["key"], state["v"]
    assert re.fullmatch(r"[a-z0-9_]+", k) and re.fullmatch(r"[a-z-]+", v)
    meta = DEST / "核验" / k
    meta.mkdir(exist_ok=True, parents=True)
    mp = DEST / "视频" / (k + ".mp4")
    check = meta / "media-check.json"
    if (
        check.exists()
        and (meta / "choice.json").exists()
        and json.load(open(meta / "choice.json"))["variant"] == v
        and json.load(open(check)).get("sha256") == state.get("video_sha")
        and json.load(open(meta / "render.json"))["worker_sha256"]
        == state.get("worker_sha")
        and mp.exists()
    ):
        return
    cache = DEST / "核验" / ".transfer"
    cache.mkdir(exist_ok=True)
    part = cache / (state["sha"] + ".tar")
    n = state["size"]
    block = 131072
    with part.open("ab") as fout:
        while fout.tell() < n:
            i = fout.tell()
            num = min(block * 3, n - i)
            assert i % block == 0
            chunk = get(
                [
                    "dd",
                    "if=" + REMOTE + "/" + k + "-" + v + "/deliverable.tar",
                    "bs=" + str(block),
                    "skip=" + str(i // block),
                    "count=3",
                    "status=none",
                ],
                num,
            )
            fout.write(chunk)
            fout.flush()
    if hashlib.sha256(part.read_bytes()).hexdigest() != state["sha"]:
        part.unlink()
        raise OSError("archive checksum mismatch " + k)
    with tarfile.open(part) as archive:
        choice = archive.extractfile("choice.json").read()
        assert json.loads(choice)["variant"] == v
        for member in archive.getmembers():
            assert member.isfile() and "/" not in member.name
            if member.name != "choice.json":
                target = (
                    mp.with_suffix(".partial")
                    if member.name == "ego.mp4"
                    else meta / member.name
                )
                target.write_bytes(archive.extractfile(member).read())
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-count_frames",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,r_frame_rate,nb_read_frames",
                "-of",
                "json",
                str(mp.with_suffix(".partial")),
            ]
        )
    )["streams"][0]
    r = json.load(open(meta / "render.json"))
    assert (
        int(probe["nb_read_frames"]) == r["frames"]
        and r["max_object_matrix_error"] == 0
        and probe["r_frame_rate"] == "30/1"
    )
    mp.with_suffix(".partial").replace(mp)
    (meta / "choice.json").write_bytes(choice)
    check.write_text(
        json.dumps(
            dict(
                **probe,
                sha256=hashlib.sha256(mp.read_bytes()).hexdigest(),
                archive_sha256=state["sha"]
            ),
            indent=2,
        )
    )
    part.unlink()
    print("verified", k, r["frames"], flush=True)


def collect():
    (DEST / "视频").mkdir(exist_ok=True, parents=True)
    states = json.loads(get(["python3", REMOTE + "/export_selection.py"]))
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch, states))
    print("READY", len(states), flush=True)


if __name__ == "__main__":
    collect()
