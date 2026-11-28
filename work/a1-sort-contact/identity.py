"""Measure both Worker hands against every pickable item on its own recorded transform."""
from pathlib import Path
import sys
import numpy as np
import open3d as o3

run = Path.cwd()
sys.path.insert(0, str(run / "a1-sort-grasps"))
from extract_mesh import Rig, skin_points
from grip import Surface

def trace(worker, out):
    k = "sort_the_rubbish_2l2r"
    rig = Rig(run)
    d = np.load(worker)
    g = rig.fk(d["local"], d["world_transform"])
    tracks = {}
    for path in sorted((run / "a1-sort-grasps/profiles" / k).glob("*.npz")):
        model = np.load(path)
        surface = Surface(model["tri"])
        T = np.linalg.inv(model["T"])
        tracks[path.stem] = surface, T
    results = {}
    for s in "RL":
        dom = np.load(run / "a1-joint-replan" / ("skin-" + s + ".npz"))["dom"]
        pads = [dom == rig.idx(s + "_" + f + "3") for f in ["Thumb","Index","Mid","Ring","Pinky"]]
        for i in range(0,len(g),20):
            rr = slice(i, min(i+20,len(g)))
            verts = skin_points(run,s,g[rr],slice(None))
            for name,(surf,T) in tracks.items():
                p = verts @ T[rr,:3,:3].transpose(0,2,1) + T[rr,None,:3,3]
                key = s + "_" + name
                # Exact distance for nearby contact; AABB lower bound only for distant pairs.
                ll,hh=surf.vertices.min(0),surf.vertices.max(0)
                lower=np.linalg.norm(np.maximum(0,np.maximum(ll-p,p-hh)),axis=-1)
                gap=lower.copy()
                near=lower<0.06
                if near.any():
                    gap[near]=surf.scene.compute_distance(o3.core.Tensor(p[near].astype("f")),nthreads=2).numpy()
                depth=np.maximum(0,-surf.sdf(p).min(1))
                row=np.column_stack([depth,gap.min(1)]+[gap[:,mask].min(1) for mask in pads])*1000
                results.setdefault(key,[]).append(row)
    np.savez_compressed(out,**{k:np.concatenate(v) for k,v in results.items()})

if __name__=="__main__":
    trace(*sys.argv[1:])
