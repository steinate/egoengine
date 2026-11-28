"""Carry a checked rigid grasp in object coordinates with native elbow hinge and fixed bone lengths."""
from audit import Skin, fk, field_data, hits, audit
from scipy.spatial.transform import Rotation
import numpy as np, json, hashlib, argparse
from pathlib import Path

def normal(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-10)

def frame(x,y):
    u=normal(x);z=normal(np.cross(u,y))
    return np.stack((u,np.cross(z,u),z),axis=-1)

def mix(a,b,w):
    rel=np.swapaxes(a,-1,-2)@b
    rot=Rotation.from_matrix(rel.reshape(-1,3,3)).as_rotvec().reshape(*rel.shape[:-2],3)
    return a@Rotation.from_rotvec((rot*w).reshape(-1,3)).as_matrix().reshape(rel.shape)

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def transport(row,sk,old,candidate,h,T,sdf):
    side=row['side']; ids=[sk.names.index(side+'_'+v) for v in ('Upperarm','Forearm','Hand')];u,j,w=ids
    parents=h['parents'];rest=h['rest']
    local=old['local'];g=fk(local,parents,old['world_transform']);gc=fk(candidate,parents,old['world_transform'])
    b,e=row['start'],row['stop'];fi=np.arange(b,e)
    wt=(np.linalg.inv(T[fi])@g[fi,w])
    refs=[]
    for f in fi:
        pts=sk.points(gc[f]);dist=sdf((pts-T[f,:3,3]*1000)@T[f,:3,:3])
        if hits(pts[sk.faces[1]],pts[sk.faces[2]]):continue
        gaps=np.array([np.abs(dist[ix]).min() for ix in sk.tip])
        rw=np.linalg.inv(T[f])@gc[f,w]
        displacement=np.percentile(np.linalg.norm(wt[:,:3,3]-rw[:3,3],axis=1),90)*1000
        relative=wt[:,:3,:3].transpose(0,2,1)@rw[:3,:3]
        rot=np.percentile(Rotation.from_matrix(relative).magnitude(),90)
        score=(max(0,-dist.min())*2.5+gaps[:2].max()*1.8+gaps[2]*.7+
               displacement*.022+rot*.8)
        refs.append((score,f))
    if not refs:raise ValueError('no non-intersecting reference')
    # Try several contact poses if one approaches the reach or wrist limit.
    options=[]
    for _,donor in sorted(refs)[:25:3]:
        target=T[fi]@(np.linalg.inv(T[donor])@gc[donor,w])
        u0=g[fi,u,:3,3];p=target[:,:3,3]-u0;direction=normal(p)
        l1=np.linalg.norm(local[fi,j,:3,3],axis=1);l2=np.linalg.norm(local[fi,w,:3,3],axis=1)
        raw=np.linalg.norm(p,axis=1);reach=np.clip(raw,abs(l1-l2)+.0001,l1+l2-.0005)
        along=(l1*l1-l2*l2+reach**2)/(2*reach)
        rad=np.sqrt(np.maximum(l1*l1-along**2,0))
        # Determine the anatomical X-axis elbow angle from link length.
        a=normal(local[fi,j,:3,3]);end=normal(local[fi,w,:3,3])
        R=rest[j,:3,:3];r=a@R
        c=r[:,1]*end[:,1]+r[:,2]*end[:,2]
        s=-r[:,1]*end[:,2]+r[:,2]*end[:,1]
        ang=np.arctan2(s,c)+np.arccos(np.clip(((reach**2-l1*l1-l2*l2)/(2*l1*l2)-r[:,0]*end[:,0])/np.hypot(c,s),-1,1))
        elbow_local=R@Rotation.from_rotvec(ang[:,None]*[1,0,0]).as_matrix()
        baseframe=frame(local[fi,j,:3,3],(elbow_local@local[fi,w,:3,3,None])[...,0])
        rawpole=g[fi,j,:3,3]-u0;pole=normal(rawpole-direction*np.sum(rawpole*direction,axis=1)[:,None])
        angles=np.deg2rad(np.arange(-65,66,5))
        wristlo=np.array([-1.65,-.4,-.85]);wristhi=np.array([1.65,.4,.85])
        arms=[];wrists=[];costs=[]
        for angle in angles:
            tp=pole*np.cos(angle)+np.cross(direction,pole)*np.sin(angle)
            ab=direction*along[:,None]+tp*rad[:,None];bc=direction*reach[:,None]-ab
            upper=frame(ab,bc)@baseframe.transpose(0,2,1)
            wrist=(upper@elbow_local).transpose(0,2,1)@target[:,:3,:3]
            q=Rotation.from_matrix(rest[w,:3,:3].T@wrist).as_euler('YXZ')
            limit=(np.maximum(wristlo-q,0)+np.maximum(q-wristhi,0))
            cost=60*(limit**2).sum(1)+.35*angle**2+.03*(q**2).sum(1)
            arms.append(g[fi,parents[u],:3,:3].transpose(0,2,1)@upper);wrists.append(wrist);costs.append(cost)
        costs=np.stack(costs,1)
        # Continuous elbow branch selection through the entire carry.
        penalty=12*(angles[:,None]-angles)**2; dp=costs[0];prev=[]
        for cost in costs[1:]:
            cand=dp[:,None]+penalty;bp=cand.argmin(0);prev.append(bp);dp=cand[bp,np.arange(len(bp))]+cost
        ix=[dp.argmin()]
        for bp in reversed(prev):ix.append(bp[ix[-1]])
        ix=np.array(ix[::-1]);rng=np.arange(len(fi))
        arms=np.stack(arms,1)[rng,ix];wrists=np.stack(wrists,1)[rng,ix]
        score=next(v for v,i in refs if i==donor)+np.percentile(costs[rng,ix],95)*3+((raw-reach).max()*1000)*2
        options.append((score,donor,arms,elbow_local,wrists,raw-reach))
    _,donor,upper,elbow,wrist,excess=min(options,key=lambda v:v[0])
    fingers=[sk.names.index(side+'_'+d+str(k)) for d in ('Thumb','Index','Mid','Ring','Pinky') for k in (1,2,3)]
    joints=ids+fingers
    fixed=np.broadcast_to(candidate[donor,fingers,:3,:3],(len(fi),len(fingers),3,3))
    rr=np.concatenate([np.stack((upper,elbow,wrist),1),fixed],1)
    source=local[fi[:,None],joints,:3,:3].copy()
    local[fi[:,None],joints,:3,:3]=rr
    for endpoint,after in [(0,False),(-1,True)]:
        idx=np.arange(e,min(len(local),e+22)) if after else np.arange(max(0,b-22),b)
        gain=1-(idx-e+1)/23 if after else 1-(b-idx)/23
        gain=gain.clip(0,1);gain=gain**3*(10-15*gain+6*gain**2)
        src=local[idx[:,None],joints,:3,:3]
        offset=source[endpoint].transpose(0,2,1)@rr[endpoint]
        local[idx[:,None],joints,:3,:3]=mix(src,src@offset,gain[:,None,None])
    return {'anchor_frame':int(donor),'reach_shortfall_mm':round(1000*max(0,float(excess.max())),2)}

def run(cache,release,prior,k):
    before=cache/'fits'/k;out=cache/'locked'/k;out.mkdir(parents=True,exist_ok=True)
    report=json.loads((before/'config.json').read_text())
    original=release/k/'worker.npz';assert sha(original)==report['original_worker']
    original_data=dict(np.load(original));candidate=np.load(before/'worker.npz')['local']
    h=np.load(prior)
    for ev in report['events']:
        row=ev['source'];side=row['side'];obj=row['object'];field=cache/'a1-hoi-quality'/k/'objects'/obj/'field.npz'
        sk=Skin(cache/'a1-slender-grip'/('skin-'+side+'.npz'),h,side);T,sdf=field_data(field)
        ev['transport']=transport(row,sk,original_data,candidate,h,T,sdf)
    for ev in report['events']:
        row=ev['source'];side=row['side'];field=cache/'a1-hoi-quality'/k/'objects'/row['object']/'field.npz'
        sk=Skin(cache/'a1-slender-grip'/('skin-'+side+'.npz'),h,side)
        g=fk(original_data['local'],h['parents'],original_data['world_transform'])
        ev['after']=audit(g,sk,field,row['start'],row['stop'],1)
        print(k,side,row['object'],ev['transport'],ev['after'],flush=True)
    np.savez_compressed(out/'worker.npz',**original_data)
    report.update(worker=sha(out/'worker.npz'),transport_solver=sha(Path(__file__)))
    (out/'config.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    import sys
    root=Path.home()/'Documents/Codex/artifacts'
    for k in sys.argv[1:]:run(root/'a1-slender-grip',root/'a1-camera-release/release/final',root/'a1-renderpeople-sample/prior.npz',k)
