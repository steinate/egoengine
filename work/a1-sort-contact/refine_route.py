"""Time the last centimetres of approach and swivel the elbow without moving the held can."""
from pathlib import Path
import sys, os, hashlib
import numpy as np
from repair import smooth, run, Rig, read, write, skin_points, Surface, exp, logrot, geo, measure
from joint_axes import evaluate
from shoulder import humeral

def refine():
    key="sort_the_rubbish_2l2r"
    root=run/"a1-sort-contact"
    base=run/"a1-sort-grasps/accepted"/key
    d=dict(np.load(root/"worker.npz")); orig=np.load(base/"worker.npz")["local"]
    h=Rig(run); local=d["local"]; world=d["world_transform"]
    j=h.idx("R_Upperarm"); hand=h.idx("R_Hand"); ids=[i for i,n in enumerate(h.names) if n.startswith("R_")]
    rigtime=np.load(base/"view/extrinsics.npz")["timestamp_s"]
    recipe=read(root/"recipe.json")
    def field(name):
        m=np.load(run/"a1-sort-grasps/profiles"/key/(name+".npz"))
        return Surface(m["tri"]),np.linalg.inv(m["T"])
    can,ci=field("pick_object_right");bottle,bi=field("pick_object_right2")
    dom=np.load(run/"a1-joint-replan/skin-R.npz")["dom"]
    fingers=[dom==h.idx("R_"+s+"3") for s in ("Thumb","Index","Mid","Ring","Pinky")]
    def metrics(loc):
        ax=max(v["max_excess_deg"] for v in evaluate(h,loc).values())
        return max(0.,np.max(measure(h,loc,rigtime)[0]-h.cap),ax-.085,abs(humeral(h,loc,"R")).max()-90)
    ix=np.arange(70,100)
    g=h.fk(orig,world); parent=g[ix,h.parents[j],:3,:3]
    shift=np.deg2rad(recipe["contact_routing"][0]["world_rotvec_deg"])
    trials=[]
    for lead in (0,1,2,3,4,5):
        cur=local.copy()
        sample=np.minimum(100,ix+np.rint(lead*smooth((ix-70)/20)).astype(int))
        cur[ix[:,None],ids,:3,:3]=orig[sample[:,None],ids,:3,:3]
        sw=smooth((92-ix)/48)
        cur[ix,j,:3,:3]=parent.swapaxes(1,2)@exp(sw[:,None]*shift)@parent@cur[ix,j,:3,:3]
        pts=skin_points(run,"R",h.fk(cur[ix],world),slice(None))
        rel=pts@ci[ix,:3,:3].transpose(0,2,1)+ci[ix,None,:3,3]
        sd=can.sdf(rel)*1000
        ds=np.stack([np.abs(sd[:,f]).min(1) for f in fingers],1)
        contact=(ds[:,0]<3.5)&((ds[:,1:]<3.5).sum(1)>=2)
        stable=np.cumprod(contact[::-1]).sum()
        excess=metrics(cur)
        cost=1e5*excess**2+100*max(0,-sd.min()-2.75)**2-stable+.03*lead
        trials.append((cost,lead,int(stable),float(-sd.min()),excess,cur))
    _,lead,stable,pen,excess,local=min(trials,key=lambda x:x[0])
    if excess>.02 or pen>3:raise ValueError(("approach",lead,stable,pen,excess))
    print("early",lead,stable,pen,flush=True)
    # A shoulder-to-wrist swivel preserves fingertip poses on the can. This clears
    # the elbow/forearm from the neighboring bottle during transport.
    ii=np.arange(161,209);g=h.fk(local,world)
    axis=g[ii,hand,:3,3]-g[ii,j,:3,3];axis/=np.linalg.norm(axis,axis=1)[:,None]
    pg=g[ii,h.parents[j],:3,:3]; hg=g[ii,h.parents[hand],:3,:3]
    w=smooth((ii-161)/17)*smooth((208-ii)/18)
    trials=[]
    for ang in (0,3,-3,6,-6,9,-9,12,-12,15,-15):
        A=exp(axis*(w*np.deg2rad(ang))[:,None])
        cur=local.copy()
        cur[ii,j,:3,:3]=pg.swapaxes(1,2)@A@pg@local[ii,j,:3,:3]
        cur[ii,hand,:3,:3]=hg.swapaxes(1,2)@A.swapaxes(1,2)@hg@local[ii,hand,:3,:3]
        gg=h.fk(cur[ii],world)
        assert np.max(abs(gg[:,hand]-g[ii,hand]))<3e-6
        pts=skin_points(run,"R",gg,slice(None))
        rel=pts@bi[ii,:3,:3].transpose(0,2,1)+bi[ii,None,:3,3]
        clearance=float(1000*bottle.sdf(rel).min());excess=metrics(cur)
        step=geo(gg[1:,hand,:3,:3]@gg[:-1,hand,:3,:3].swapaxes(1,2)).max()
        cost=1000*max(0.,4-clearance)**2+1e6*excess**2+abs(ang)*.005
        trials.append((cost,ang,clearance,excess,cur))
    _,angle,clear,excess,local=min(trials,key=lambda x:x[0])
    print("swivel",angle,clear,excess,flush=True)
    if excess>.02:raise ValueError(("swivel",angle,clear,excess))
    dest=root/"resolved";dest.mkdir(exist_ok=True)
    d["local"]=local;np.savez_compressed(dest/"worker.npz",**d)
    recipe.update(early_sampling_lead=lead,precontact_stable_frames=stable,forearm_swivel_deg=angle,
                  motion_sha256=hashlib.sha256((dest/"worker.npz").read_bytes()).hexdigest())
    recipe.pop("closure_lock_start",None)
    write(dest/"recipe.json",recipe)
if __name__=="__main__":
    refine()
