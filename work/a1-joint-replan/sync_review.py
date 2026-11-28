"""Download finished motion and matching render receipts into a separate local release."""

import json, shlex, subprocess, sys, tarfile, time
from pathlib import Path

ROOT = Path.home() / "Documents/Codex/artifacts/a1-joint-replan"
REMOTE = "/mnt/data/pengjiaqi/egoengine-workspace/run/a1-joint-replan"
SEND = r"""
import json,sys,tarfile
from pathlib import Path
from hashlib import sha256
import zlib
base=Path(sys.argv[1]);have=json.load(sys.stdin)
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as tar:
 for check in sorted((base/'final').glob('*/check.json')):
    key=check.parent.name
    if zlib.crc32(key.encode())%int(sys.argv[3])!=int(sys.argv[2]):continue
    files=[check,check.with_name('worker.npz')]
    files.extend(p for p in (check.with_name('verify.json'),check.with_name('skin-check.json')) if p.is_file())
    for dr in (base/'review').glob('*/'+key):
        completed=dr/'render.json'
        if completed.exists() and json.loads(completed.read_text())['inputs'][0]==json.loads(check.read_text())['sha256']:
            files.extend(dr/n for n in ('input.json','extrinsics.npz','pair.mp4','render.json'))
    for p in files:
        rel=str(p.relative_to(base));stamp=p.stat().st_mtime_ns
        if have.get(rel)==stamp:continue
        data=tar.gettarinfo(str(p),arcname=rel);data.pax_headers['tick']=str(stamp)
        with p.open('rb') as f:tar.addfile(data,f)
"""


def sync():
    ROOT.mkdir(parents=True, exist_ok=True)
    p = ROOT / ("download-log-" + lane + ".json")
    have = json.loads(p.read_text()) if p.exists() else {}
    with subprocess.Popen(
        [
            "ssh",
            "-o",
            "ConnectTimeout=15",
            "aliyun",
            "python3 -c "
            + shlex.quote(SEND)
            + " "
            + shlex.quote(REMOTE)
            + " "
            + lane
            + " "
            + lanes,
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as pr:
        pr.stdin.write(json.dumps(have).encode())
        pr.stdin.close()
        try:
            with tarfile.open(mode="r|", fileobj=pr.stdout) as tar:
                for m in tar:
                    if (
                        not m.isfile()
                        or ".." in Path(m.name).parts
                        or Path(m.name).is_absolute()
                    ):
                        raise ValueError(m.name)
                    dest = ROOT / m.name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dest.with_suffix(".incoming")
                    with tmp.open("wb") as f:
                        src = tar.extractfile(m)
                        while block := src.read(1024 * 1024):
                            f.write(block)
                    if tmp.stat().st_size != m.size:
                        raise IOError(dest)
                    tmp.replace(dest)
                    have[m.name] = int(m.pax_headers["tick"])
        finally:
            p.with_suffix(".tmp").write_text(json.dumps(have))
            p.with_suffix(".tmp").replace(p)
        if pr.wait():
            raise RuntimeError("SSH transfer interrupted")
    print(
        "Downloaded",
        len(list(ROOT.glob("final/*/check.json"))),
        "trajectories and",
        len(list(ROOT.glob("review/*/*/render.json"))),
        "clips",
        flush=True,
    )


if __name__ == "__main__":
    lane = sys.argv[1]
    lanes = sys.argv[2]
    assert lane.isdigit() and lanes.isdigit()
    if "--loop" not in sys.argv:
        sync()
    else:
        while True:
            try:
                sync()
            except (OSError, RuntimeError, tarfile.TarError) as err:
                print(str(err), flush=True)
            time.sleep(25)
