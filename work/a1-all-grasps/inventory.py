"""Resolve the exact Worker recording shown in the offline review page."""
import hashlib
import json
import mmap
from pathlib import Path

downloads = Path.home() / "Downloads"
store = Path.home() / "Documents/Codex/artifacts/a1-all-grasps"
store.mkdir(exist_ok=True)

def entries(page, tag):
    with (downloads / page).open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        marker = f'id="{tag}">'.encode()
        pos = data.find(marker)
        assert pos >= 0
        pos += len(marker)
        return json.loads(data[pos:data.find(b"</script>", pos)])

source = "InternData-A1-三视角同步审阅.html"
share = entries("InternData-A1-90项操作对照-分享版.html", "data")
base = {r["key"]: r for r in entries(source, "data")}
refits = entries(source, "refits")
pours = store.parent / "a1-pour-wrap-review"
selection = json.loads((pours / "selected.json").read_text())
run = "/mnt/data/pengjiaqi/egoengine-workspace/run"
out = {}
for item in share:
    key = item["key"]
    view = item["recorded_view"]
    cfg = refits[key].get("config") or base[key]["config"]
    meta = cfg["views"][view]["input"].copy()
    if key in selection:
        d = pours / str(selection[key]) / key / "smooth" / key
        solved = json.loads((d / "config.json").read_text())
        windows = solved["interaction_windows"]
        meta = json.loads((d / view / "input.json").read_text())
        meta["worker"] = meta["worker"].replace("/dev/shm/a1-eleven-stage/run", run)
        sha = hashlib.sha256((d / "worker.npz").read_bytes()).hexdigest()
    else:
        sha = cfg["motion"]["sha256"]
        windows = cfg["interaction_windows"]
    assert sha == meta["worker_sha256"]
    out[key] = dict(name=item["name"], grip=item["grip"], view=view, input=meta, frames=item["frames"], windows=windows, sha=sha, episode=item["episode"])
assert len(out) == 90
(store / "inventory.json").write_text(json.dumps(out, ensure_ascii=False))
