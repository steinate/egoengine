"""Route the right arm clear of both adjacent items; anchor closure before can motion."""
from pathlib import Path
import hashlib, sys
import numpy as np

run=Path.cwd()
sys.path.insert(0,str(run/"a1-sort-grasps"))
from extract_mesh import Rig, read, write, skin_points
from grip import Surface
from joints import exp, logrot, geo, measure
from shoulder import humeral

def smooth(x):
    x=np.clip(x,0,1)
    return x**3*(10+x*(-15+6*x))

def run_fit():
    k="sort_the_rubbish_2l2r"
    old=run/"a1-sort-grasps/accepted"/k
    store=run/"a1-sort-contact"
    d=dict(np.load(old/"worker.npz"))
    rig=Rig(run)
    src=d["local"]; local=src.copy(); g=rig.fk(src,d["world_transform"])
    data={}
    for key in ("pick_object_right","pick_object_right2"):
        m=np.load(run/"a1-sort-grasps/profiles"/k/(key+".npz"))
        data[key]=Surface(m["tri"]),np.linalg.inv(m["T"])
    arm=rig.idx("R_Upperarm");parent=g[:,rig.parents[arm],:3,:3]
    times=np.load(old/"view/extrinsics.npz")["timestamp_s"]
    recipe=read(old/"recipe.json")
    first,second=sorted((e for e in recipe["events"] if e["side"]=="R"),key=lambda e:e["start"])
    b,z,bb=first["start"],first["end_exclusive"],second["start"]
    assert first["asset"].split("/")[-2]=="bottle_2" and second["asset"].split("/")[-2]=="bottle_7"
    # Same locked can grip from just before the initial recorded displacement.
    hand_ids=[i for i,n in enumerate(rig.names) if n.startswith('R_')]
    ix=np.arange(b-25,b)
    w=smooth((ix-ix[0])/19)
    L=local[ix[:,None],hand_ids,:3,:3]
    local[ix[:,None],hand_ids,:3,:3]=L@exp(logrot(L.swapaxes(-1,-2)@src[b,hand_ids,:3,:3])*w[:,None,None])
    g=rig.fk(local,d["world_transform"])
    # Rigidly rotating the upper arm moves all of its descendants together.
    # Evaluate candidate clearance using the full FK for finalists (including twist-bone weights).
    selections=[]
    for start,end,label in [(0,b-5,"approach_can"),(z,bb-3,"return_then_approach_bottle")]:
        ii=np.arange(start,end); mode=label=="approach_can"
        w=smooth((b-8-ii)/48) if mode else smooth((ii-z)/22)*smooth((bb-9-ii)/44)
        samples=ii[::3]; sw=w[::3]
        subs=np.arange(0,len(np.load(run/"a1-joint-replan/skin-R.npz")["dom"]),4)
        base=skin_points(run,"R",g[samples],subs); piv=g[samples,arm,:3,3]
        # During final approach, relax clearance only against the intended item.
        def severity(p,frames):
            loss=0.
            for name,(surf,T) in data.items():
                tq=T[frames]; rel=p@tq[:,:3,:3].transpose(0,2,1)+tq[:,None,:3,3]
                sdf=surf.sdf(rel).min(1)*1000
                if mode and name==first["object"]:
                    margin=14*smooth((b-13-frames)/23)-2.7
                elif not mode and name==first["object"]:
                    margin=10*smooth((frames-z-2)/10)-2.7
                elif not mode and name==second["object"]:
                    margin=14*smooth((bb-10-frames)/20)-2.7
                else:
                    margin=9.
                excess=np.maximum(0,margin-sdf)
                loss+=excess.max()**2+excess.mean()**2
            return loss
        opts=[]
        for ax in (6,12,19,26):
            for ay in (-9,0,9):
                for az in (-22,-12,0,12):
                    vec=np.deg2rad([ax,ay,az]); R=exp(sw[:,None]*vec)
                    p=(base-piv[:,None])@R.swapaxes(-1,-2)+piv[:,None]
                    opts.append((severity(p,samples)+0.06*np.dot(vec,vec),list(vec)))
        trials=[]
        for score,vec in sorted(opts)[:12]:
            R=exp(w[:,None]*vec)
            cur=local.copy()
            cur[ii,arm,:3,:3]=parent[ii].swapaxes(-1,-2)@R@parent[ii]@local[ii,arm,:3,:3]
            gg=rig.fk(cur,d["world_transform"])
            err=0.
            for ix in np.array_split(ii,8):
                err=max(err,severity(skin_points(run,"R",gg[ix],slice(None)),ix))
            q=measure(rig,cur,times)[0]
            lim=max(0.,(q-rig.cap).max(),abs(humeral(rig,cur,"R")).max()-90.)
            wrist=gg[:,rig.idx("R_Hand"),:3,:3]
            step=geo(wrist[:-1].swapaxes(-1,-2)@wrist[1:]).max()
            trials.append((err+100*lim**2+50*max(0.,step-7)**2+.06*np.dot(vec,vec),vec,err,lim))
        score,vec,err,lim=min(trials);print(label,np.rad2deg(vec),err,lim,flush=True)
        R=exp(w[:,None]*vec)
        local[ii,arm,:3,:3]=parent[ii].swapaxes(-1,-2)@R@parent[ii]@local[ii,arm,:3,:3]
        selections.append(dict(phase=label,start=start,end_exclusive=end,world_rotvec_deg=np.rad2deg(vec).tolist()))
    d["local"]=local
    np.savez_compressed(store/"worker.npz",**d)
    recipe.update(contact_routing=selections,closure_lock_start=b-6,motion_sha256=hashlib.sha256((store/"worker.npz").read_bytes()).hexdigest())
    write(store/"recipe.json",recipe)
if __name__=="__main__":
    run_fit()
