"""Verify that all 90 archived IK parameter sets reconstruct the deployed native Worker arrays."""
from pathlib import Path
import hashlib, json, os, sys
import numpy as np
run=Path.cwd()
root=run/"a1-front-review"
reg=run/"a1-slim/published"
sys.path.insert(0,str(reg))
from resolve import apply,array_sha

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    common={}
    for rel in ("human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd", "task-pairs/hang_cup/seed-43-explicit/human/skin-cache/visual-template.usdc","task-pairs/hang_cup/seed-43-explicit/human/skin-cache/manifest.json","human41/output/worker-mocap-prior.npz"):
        common[rel]=sha(run/rel)
    (root/"character-inputs.json").write_text(json.dumps(common,indent=1))
    expected=json.loads((root/"expected.json").read_text())
    errors=[]
    for k, digest in expected.items():
        try:
            task=reg/k
            cfg=json.loads((task/"config.json").read_text())
            source=Path(cfg["source_motion"])
            if not source.exists() or sha(source)!=cfg["source_sha256"]:
                record=json.loads((run/"a1-recorded-camera/tasks"/k/"input.json").read_text())
                source=Path(record["worker"])
            assert sha(source)==cfg["source_sha256"],"wrong pre-IK seed"
            assert sha(task/"ik-parameters.npz")==cfg["fitted_parameters"]["sha256"]
            assert sha(task/"worker.npz")==digest
            with np.load(source) as seed,np.load(task/"ik-parameters.npz") as values,np.load(task/"worker.npz") as stored:
                solved=apply(seed,values)
                assert set(solved)==set(stored) and all(np.array_equal(solved[n],stored[n]) for n in solved),"solver mismatch"
                assert {name:array_sha(x) for name,x in solved.items()}==cfg["fitted_parameters"]["result_arrays"]
            asset=root/"seeds"/k/"pre-ik-worker.npz";asset.parent.mkdir(exist_ok=True,parents=True)
            if not asset.exists(): asset.symlink_to(source)
            assert sha(asset)==cfg["source_sha256"]
        except Exception as e: errors.append([k,str(e)])
    print("Verified",len(expected)-len(errors),"exact motion reconstructions; errors",errors,flush=True)
    if errors: raise SystemExit(1)
if __name__=="__main__": main()
