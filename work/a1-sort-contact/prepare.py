"""Stage the final animation with exactly the previous six rigid tracks and recorded head view."""
import hashlib, json, shutil
from pathlib import Path
root=Path.cwd()
key="sort_the_rubbish_2l2r"
out=root/"a1-sort-contact/finalized"
old=root/"a1-sort-grasps/accepted"/key/"view"
view=out/"review/tasks"/key
view.mkdir(exist_ok=True,parents=True)
m=json.loads((old/"input.json").read_text())
worker=out/"worker.npz"
m.update(worker=str(worker),worker_sha256=hashlib.sha256(worker.read_bytes()).hexdigest())
(view/"input.json").write_text(json.dumps(m,indent=1))
shutil.copyfile(old/"extrinsics.npz",view/"extrinsics.npz")
dest=out/"final"/key
dest.mkdir(exist_ok=True,parents=True)
for target,source in [(out/p,root/"a1-sort-grasps"/p) for p in ("seed","profiles")]+[(dest/p,out/p) for p in ("worker.npz","recipe.json")]:
    if not target.exists():target.symlink_to(source)
