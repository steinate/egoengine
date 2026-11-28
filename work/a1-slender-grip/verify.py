import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from audit import Skin, fk, field_data, audit

def angle(m):
    return np.rad2deg(Rotation.from_matrix(m.reshape(-1,3,3)).magnitude().reshape(m.shape[:-2]))
def measure(k,which,root):
    prior=np.load(root/'a1-renderpeople-sample/prior.npz');cache=root/'a1-slender-grip'
    d=cache/which/k;cfg=json.loads((d/'config.json').read_text())
    w=np.load(d/'worker.npz')
    old=np.load(root/'a1-camera-release/release/final'/k/'worker.npz')
    assert all(np.array_equal(w[key],old[key]) for key in old.files if key!='local')
    assert np.array_equal(w['local'][:,1:,:3,3],old['local'][:,1:,:3,3])
    root_diff=w['local'][:,0,:3,3]-old['local'][:,0,:3,3]
    if 'stance_delta_world_m' in cfg:
        assert np.allclose(root_diff@w['world_transform'][:3,:3].T,cfg['stance_delta_world_m'],atol=1e-6)
    else:assert np.all(root_diff==0)
    g=fk(w['local'],prior['parents'],w['world_transform'])
    for ev in cfg['events']:
        row=ev['source'];s=row['side'];sk=Skin(cache/'a1-slender-grip'/('skin-'+s+'.npz'),prior,s)
        T,sdf=field_data(cache/'a1-hoi-quality'/k/'objects'/row['object']/'field.npz')
        b,e=row['start'],row['stop']
        if which=='final':
            ev['after']=audit(g,sk,cache/'a1-hoi-quality'/k/'objects'/row['object']/'field.npz',b,e,1)
        scores=[];gaps=[];seps=[];paired=[]
        for f in range(b,e):
            pts=(sk.points(g[f])-T[f,:3,3]*1000)@T[f,:3,:3]
            pads=[]
            for ind in sk.tip[:3]:
                sd=sdf(pts[ind]);pads.append(pts[ind[np.abs(sd).argmin()]])
            nearby=[]
            for ind in sk.tip[:3]:
                vv=pts[ind];sd=sdf(vv);sel=np.flatnonzero(abs(sd)<=2)
                nearby.append(vv[sel])
            def opposition(a,b):
                if not len(a) or not len(b): return False
                ga,gb=[np.stack([sdf(c+v)-sdf(c-v) for v in np.eye(3)*.7],1) for c in (a,b)]
                ga/=np.maximum(.0001,np.linalg.norm(ga,axis=1)[:,None]);gb/=np.maximum(.0001,np.linalg.norm(gb,axis=1)[:,None])
                u=b[None]-a[:,None];w=np.linalg.norm(u,axis=2);u/=np.maximum(.01,w[:,:,None])
                ok=(ga@gb.T<-.35)&((u*ga[:,None]).sum(2)<-.2)&((u*gb[None]).sum(2)>.2)&(w>2)&(w<min(75,max(42,1.25*row['pca_extent_mm'][1])))
                return bool(ok.any())
            paired.append(any(opposition(nearby[0],x) for x in nearby[1:]))
            pads=np.array(pads);eps=np.eye(3)*.7
            grad=np.stack([sdf(pads+vec)-sdf(pads-vec) for vec in eps],1)
            grad/=np.maximum(.0001,np.linalg.norm(grad,axis=1)[:,None])
            scores.append(min(grad[1:]@grad[0]))
            seps.append(np.linalg.norm(pads[:1]-pads[1:],axis=1).max())
        i=sk.names.index(s+'_Hand');local=w['local'][:,i,:3,:3];src=old['local'][:,i,:3,:3]
        hold=Rotation.from_matrix(prior['rest'][i,:3,:3].T@local[b:e]).as_euler('YXZ',degrees=True)
        velocities=[angle(R[:-1].transpose(0,2,1)@R[1:]) for R in (local,src)]
        stat=dict(opposed_patch_pct=round(float(np.mean(paired))*100,1),opposed_normals_pct=round(float(np.mean(np.array(scores)<-.2))*100,1),median_surface_separation_mm=round(float(np.median(seps)),2),
                  wrist_native_abs_max_deg=np.abs(hold).max(0).round(1).tolist(),
                  wrist_max_deg_per_frame=[round(float(v[max(0,b-22):e+22].max()),1) for v in velocities])
        ev['verification']=stat;print(k,s,row['object'],stat,flush=True)
    (d/'verified.json').write_text(json.dumps(cfg,indent=2))
    if which=='final':(d/'config.json').write_text(json.dumps(cfg,indent=2))
if __name__=='__main__':
    root=Path.home()/'Documents/Codex/artifacts'
    import sys
    for which in sys.argv[1:] or ['pads']:
        for d in (root/'a1-slender-grip'/which).iterdir():
            if (d/'config.json').is_file():measure(d.name,which,root)
