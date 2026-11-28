"""Verify this task's assets and switch the persistent alias to the reviewed checkpoint."""
import hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
r=Path.cwd();k="sort_the_rubbish_2l2r";dest=r/"a1-sort-contact/finalized"
reg=r/"a1-slim/published"; p=reg/k
cfg=json.loads((dest/"config.json").read_text())
def sha(f):
    h=hashlib.sha256()
    with f.open("rb") as stream:
        for block in iter(lambda:stream.read(1<<20), b""):h.update(block)
    return h.hexdigest()
def swap_link(file,target):
    temp=file.with_suffix(".contact-ready")
    temp.unlink(missing_ok=True);temp.symlink_to(target);os.replace(temp,file)
view=cfg["views"]["tasks"]
assert cfg["key"]==k
assert sha(dest/"worker.npz")==cfg["motion"]["sha256"]
assert sha(dest/"final"/k/"ik-parameters.npz")==cfg["fitted_parameters"]["sha256"]
assert sha(dest/"review/tasks"/k/"pair.mp4")==view["video_sha256"]
assert sha(p/"views/tasks/extrinsics.npz")==view["camera_sha256"]
for attr,field in (("robot","robot_sha256"),("stage","stage_sha256")):
    assert sha(Path(view["input"][attr]))==view[field]
for item in cfg["scene_inputs"]:
    assert sha(Path(item["path"]))==item["sha256"]
current=json.loads((p/"config.json").read_text())
assert current["motion"]["sha256"] in {cfg["motion"]["sha256"],next(c["worker_sha256"] for c in cfg["checkpoints"] if c["stage"]=="a1-sort-grasps/accepted/"+k)}
swap_link(p/"worker.npz",dest/"worker.npz")
swap_link(p/"ik-parameters.npz",dest/"final"/k/"ik-parameters.npz")
temp=p/"config.contact-ready";shutil.copyfile(dest/"config.json",temp);os.replace(temp,p/"config.json")
if not (reg/"code/a1-sort-contact").exists(): (reg/"code/a1-sort-contact").symlink_to(r/"a1-sort-contact")
subprocess.run([sys.executable,reg/"replay.py",k,"--run",r,"--out",dest/"recheck","--check-only"],check=True)
