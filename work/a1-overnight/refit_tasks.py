"""Attempt new bounded articulations from each scene's best screened parent and retain the exact recipe."""
from pathlib import Path
import sys
import json
import traceback
from concurrent.futures import ProcessPoolExecutor
from inspect_motion import HERE,plan,evaluate
# The opt-in fit module is installed next to this file, alongside the matching upstream on the search path.
from fit_overnight import *
from patchaudit import assess
from accept import check
from scipy.spatial.distance import cdist

variant='overnight_surface'
ledger=read(HERE/'ledger.json')

class Policy:
    def __init__(self,k):
        self.events=plan[k]['events']
    def anchors(self,j,P,sk,tree,M,mode):
        grip=self.events[j]['grip']
        near,normal,mask=model_target(P,sk,tree,M,mode)
        if mode=='cloth pinch':
            # Two faces of one material neighbourhood. The middle finger supports
            # beside the index rather than occupying the same surface point.
            return near,normal,mask
        tips=np.stack([P[ix].mean(0) for ix in sk.tip])
        if mode=='push':return near,normal,np.array([0,1,1,1,0])
        wide=any(v in grip for v in ['圆柱','方形','握把','旋钮'])
        thin=any(v in grip for v in ['细杆','薄边'])
        # Find separate, physically existing surface patches on the four-finger side.
        # Span is constrained by the Worker's palm, not by the robot jaw width.
        direction=unit(tips[-1]-tips[1])
        if np.linalg.norm(direction)<.5:return near,normal,mask
        spacing=12. if wide else 9.
        for d in range(2,5):
            if not wide and (not thin or d>2):continue
            guide=near[1]+(d-1)*spacing*direction
            probes=np.vstack([guide+normal[1]*5+dirs*rr for rr in [3,8,15,26]])
            local=probes*.001@M[:3,:3].T+M[:3,3]
            r=tree.compute_closest_points(tensor(local),nthreads=1)
            points=r['points'].numpy();norm=r['primitive_normals'].numpy()
            norm*=np.where(((local-points)*norm).sum(1,keepdims=True)>=0,1,-1)
            pw=(points-M[:3,3])@M[:3,:3]*1000;nw=norm@M[:3,:3]
            ax=pw-near[0];width=np.linalg.norm(ax,axis=1);ax=unit(ax)
            feasible=(nw@normal[1]>.5)&(width>1.8)&(width<97)&(nw@normal[0]<-.35)&((ax*nw).sum(1)>.1)&(ax@normal[0]<-.1)&((pw-near[d-1])@direction>5)
            if feasible.any():
                cost=np.linalg.norm(pw-guide,axis=1)+.25*np.linalg.norm(pw-tips[d],axis=1)
                i=np.argmin(np.where(feasible,cost,np.inf))
                near[d],normal[d],mask[d]=pw[i],nw[i],1
        return near,normal,mask
    def temporal_and_order(self,P,pads,translation,frames,q,shift):
        axis0=translation[:,12]-translation[:,3]
        axis0=F.normalize(axis0,dim=-1)
        pts=torch.stack([P[:,idx].mean(1) for idx in pads[1:]],dim=1)
        gap=(pts.diff(dim=1)*axis0[:,None]).sum(-1)
        dt=ten(np.diff(frames))[:,None]
        dq=q.diff(dim=0)/dt;ds=shift.diff(dim=0)/dt
        return 3.2*(6.-gap).relu().square().mean()+95*dq.diff(dim=0).square().mean()+1.4*ds.diff(dim=0).square().mean()

def counts(x):
    return sum(b-a+1 for a,b in x)

def run_task(k):
    try:
        meta=plan[k]
        assert not meta['freeze']
        if meta['variant']=='registered_drawer':return
        original=evaluate(k,meta['variant'])
        source=meta['variant']
        basequal=ledger[k]['best_geometry_variant']
        if source=='before' and basequal!='before':source=basequal
        use=Path(specs[k]['input']['worker']) if source=='before' else folder/('candidate' if source=='after' else source)/k/'worker.npz'
        out=folder/variant/k;out.mkdir(parents=True,exist_ok=True)
        if not (out/'worker.npz').exists():
            z=dict(np.load(use));x=z['local'].copy();g=fk(x,prior['parents'],z['world_transform'])
            ev=read(folder/source/(k+'.json'))
            cfg={}
            for s in 'LR':
                cfg[s]=solve_side(k,s,x,z,g,specs[k],ev,Policy(k))
            np.savez_compressed(out/'worker.npz',**dict(z,local=x))
            config=dict(key=k,source=specs[k],parent=source,parent_sha256=sha(use),worker_sha256=sha(out/'worker.npz'),event_policy=meta['events'],solver_sha256=sha(__file__),bounded_solver_sha256=sha(HERE/'fit_overnight.py'),sides=cfg)
            (out/'config.json').write_text(json.dumps(config,ensure_ascii=False))
        evaluate(k,variant);assess((variant,k))
        print('fitted',k,check(k,variant),flush=True)
    except Exception:
        (HERE/(k+'.fit-error')).write_text(traceback.format_exc());print('failed',k,flush=True)
if __name__=='__main__':
    keys=[k for k,r in plan.items() if not r['freeze'] and r['variant']!='registered_drawer']
    keys.sort(key=lambda k: (not bool(ledger[k]['unresolved']),k.startswith('fold')))
    for k in keys:run_task(k)
