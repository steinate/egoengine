"""Retain the bottle's recorded incidental roll by touching it at the onset of that roll."""
from pathlib import Path
import sys, hashlib
import numpy as np
from scipy.ndimage import gaussian_filter1d
from repair import run, Rig, smooth, read, write, skin_points, Surface, exp, logrot
from joint_axes import evaluate
from joints import measure
from shoulder import humeral

def add_contact():
    k="sort_the_rubbish_2l2r"
    root=run/"a1-sort-contact";base=run/"a1-sort-grasps/accepted"/k
    d=dict(np.load(root/"resolved/worker.npz")); local=d["local"]
    prior=np.load(base/"worker.npz")
    m=np.load(run/"a1-sort-grasps/profiles"/k/"pick_object_right2.npz")
    T=m["T"];center=T[:,:3,:3]@m["center"]+T[:,:3,3]
    # Measured onset following the stationary interval after the can's release.
    velocity=np.linalg.norm(np.diff(center,axis=0),axis=1)
    onset=next(f for f in range(350,430) if velocity[f]>.00040 and velocity[f+1]>.00040)
    h=Rig(run);world=d["world_transform"];j=h.idx("R_Upperarm")
    surf=Surface(m["tri"])
    dom=np.load(run/"a1-joint-replan/skin-R.npz")["dom"]
    distal=np.array([h.names[v].endswith(("Thumb3","Index3","Mid3","Ring3","Pinky3")) for v in dom])
    fr=np.arange(onset-30,onset+33);inv=np.linalg.inv(T[fr])
    gg=h.fk(local[fr],world); parent=gg[:,h.parents[j],:3,:3]
    piv=gg[:,j,:3,3]; pts=skin_points(run,"R",gg,slice(None))
    dest=prior["local"][fr,j,:3,:3]
    angle=logrot(parent@dest@local[fr,j,:3,:3].swapaxes(1,2)@parent.swapaxes(1,2))
    trial=[]
    for beta in np.linspace(0,1.05,56):
        rot=exp(angle*beta)
        p=(pts-piv[:,None])@rot.swapaxes(1,2)+piv[:,None]
        p=p@inv[:,:3,:3].swapaxes(1,2)+inv[:,None,:3,3]
        sdf=surf.sdf(p)*1000
        trial.append(np.stack([sdf.min(1),sdf[:,distal].min(1)],1))
    aa=np.linspace(0,1.05,56);trial=np.array(trial)
    # Enter from the exterior, make a brief unilateral push, then let the bottle roll.
    # The first zero crossing belongs to the visible outside wall.
    candidates=[]
    tm=np.load(base/"view/extrinsics.npz")["timestamp_s"]
    for off in (-.4,0.,.5,1.):
        alpha=[]
        for n,f in enumerate(fr):
            clearance=trial[:,n,1]
            idx=np.where(clearance<=off)[0]
            if len(idx) and idx[0]>0:
                v=idx[0]; bl=aa[v-1]+(aa[v]-aa[v-1])*(clearance[v-1]-off)/max(1e-6,clearance[v-1]-clearance[v])
            else:bl=aa[np.argmin(abs(clearance-off))]
            alpha.append(bl)
        a=gaussian_filter1d(alpha,1)*smooth((fr-fr[0])/26)*smooth((fr[-1]-fr)/26)
        rot=exp(a[:,None]*angle); cur=local.copy()
        cur[fr,j,:3,:3]=parent.swapaxes(1,2)@rot@parent@cur[fr,j,:3,:3]
        p=skin_points(run,"R",h.fk(cur[fr],world),slice(None))
        rel=p@inv[:,:3,:3].swapaxes(1,2)+inv[:,None,:3,3]
        sdf=surf.sdf(rel)*1000
        gap=np.abs(sdf[:,distal]).min(1)
        maxpen=max(0.,-sdf.min()); touch=gap[(fr>=onset)&(fr<=onset+4)].max()
        score=max(0.,maxpen-2.7)*200+touch
        candidates.append((score,maxpen,touch,off,cur,a))
    _,depth,touch,off,cur,a=min(candidates,key=lambda q:q[0])
    excess=(measure(h,cur,tm)[0]-h.cap).max()
    axes=max(v["max_excess_deg"] for v in evaluate(h,cur).values())
    print("incidental roll",onset,"gap",touch,"depth",depth,"limits",excess,axes,flush=True)
    assert touch<3.5 and depth<3 and excess<.07 and axes<=.1,(touch,depth,excess,axes)
    out=root/"finalized";out.mkdir(exist_ok=True)
    d["local"]=cur;np.savez_compressed(out/"worker.npz",**d)
    rec=read(root/"resolved/recipe.json")
    rec.update(incidental_bottle_roll=dict(onset_frame=onset,track="pick_object_right2",surface_offset_mm=off,first_frame=int(fr[0]),envelope=a.tolist()),motion_sha256=hashlib.sha256((out/"worker.npz").read_bytes()).hexdigest())
    write(out/"recipe.json",rec)
if __name__=="__main__":
    add_contact()
