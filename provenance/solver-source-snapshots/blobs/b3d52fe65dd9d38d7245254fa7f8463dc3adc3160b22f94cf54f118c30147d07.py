"""Remove upstream clavicle and trunk jumps while keeping the loaded hands near their previous contacts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from finalize import *
def motion(g,x):
    m={}
    for s in 'LR':
        j=jids(s)
        t=np.linalg.norm(np.diff(g[:,j[2],:3,3],axis=0),axis=1)*1000;a=np.linalg.norm(np.diff(g[:,j[2],:3,3],n=2,axis=0),axis=1)*1000
        m[s]=dict(wrist_speed_peak_mm_frame=round(float(t.max()),2),wrist_accel_peak_mm_frame2=round(float(a.max()),2))
    return m
def run_one(k):
    p=dest/k;row=read(p/'task.json');normalize_events(row);c=read(p/'analysis.json');z=dict(np.load(p/'worker.npz'));x=z['local'];world=z['world_transform'];n=len(x);f=np.arange(n);g=fk(x,parents,world);m=motion(g,x)
    for s in 'LR':c['after'][s].update(m[s])
    flagged=any(v['joints']['肘横移']['max']>8 or v['wrist_speed_peak_mm_frame']>42 or v['wrist_accel_peak_mm_frame2']>14 for v in c['after'].values())
    if flagged:
        y=x.copy();core=[int(i) for i,nm in enumerate(names) if nm in ('RL_BoneRoot','Hip','Pelvis','Waist','Spine01','Spine02','R_Clavicle','L_Clavicle') or parents[i]<0];root=int(np.flatnonzero(parents<0)[0]);fs=sources(row)
        for sig in (2,3,5,8,12,19,27,38,55):
            y=x.copy()
            for j in core:
                y[:,j,:3,3]=smooth(x[:,j,:3,3],sig,axis=0,mode='nearest')
                y[:,j,:3,:3]=signsafe(x[:,j,:3,:3],sig)
            for s in 'LR':
                u,e,w=jids(s)
                y[:,u,:3,:3]=signsafe(x[:,u,:3,:3],sig)
                # Filter hinge flexion and axial rotation individually to preserve native bounds.
                ax=unit(rest[w,:3,3]);roll=neutral_forearm(g,(u,e,w),s)
                neutral=x[:,e,:3,:3]@axisrot(ax,-np.deg2rad(roll))
                y[:,e,:3,:3]=signsafe(neutral,min(sig,8.))@axisrot(ax,np.deg2rad(smooth(roll,min(sig,8.),mode='nearest')))
            gg=fk(y,parents,world);mx=np.zeros((n,3));ws=np.zeros(n)
            for s in 'LR':
                weight=np.zeros(n)
                for j,ev in active_events(row,s):
                    weight=np.maximum(weight,ease((f-ev['start']+12)/12)*ease((ev['end_exclusive']+11-f)/12))
                mx+=(pads(g,s)-pads(gg,s)).mean(1)*weight[:,None];ws+=weight
            y[:,root,:3,3]+=smooth(mx/np.maximum(1,ws[:,None]),max(3,sig),axis=0,mode='nearest')@world[:3,:3]
            G=fk(y,parents,world);metrics=motion(G,y);after={}
            for s in 'LR':
                q,bad=limits(y,G,s);after[s]=dict(c['after'][s],joints=q,bad=int(bad.sum()),**{a:b for a,b in metrics[s].items() if a not in c['after'][s]});after[s].update(metrics[s])
            if all(not t['bad'] and t['joints']['肘横移']['max']<=8 and t['wrist_speed_peak_mm_frame']<=42 and t['wrist_accel_peak_mm_frame2']<=14 for t in after.values()):break
        for s in 'LR':
            after[s]['cross']=int((hits_all(G,skins[s])>0).sum());after[s]['peak_steps']={names[j]:round(peakrot(y[:,j,:3,:3]),2) for j in [*jids(s),*finger_bones(s).ravel()]}
        assert not any(t['cross'] or t['bad'] for t in after.values())
        np.savez_compressed(p/'worker.npz',**dict(z,local=y))
        orig=np.load(p/'source.npz');c.update(contacts=contacts(row,G,fk(orig['local'],parents,world),fs),girdle_smoothing_frames=sig,after=after,worker_sha256=hashlib.sha256((p/'worker.npz').read_bytes()).hexdigest())
    (p/'analysis.json').write_text(json.dumps(c,ensure_ascii=False));return k,flagged
if __name__=='__main__':
    with ProcessPoolExecutor(5) as pool:
        for k,flag in pool.map(run_one,sys.argv[1:] or [r['key'] for r in read(dest/'index.json')]):
            if flag:print(k,flush=True)
