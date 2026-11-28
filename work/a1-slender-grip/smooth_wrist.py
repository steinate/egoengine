"""Redistribute isolated wrist speed spikes to shoulder and elbow while retaining wrist pose."""
from contact_gaps import *
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
root=Path.home()/'Documents/Codex/artifacts';cache=root/'a1-slender-grip';h=np.load(root/'a1-renderpeople-sample/prior.npz')
p=cache/'final/store_the_toothbrushes_part2';z=dict(np.load(p/'worker.npz'));cfg=json.loads((p/'config.json').read_text())
local=z['local'];g=fk(local,h['parents'],z['world_transform'])
for side in ('L','R'):
 sk=Skin(cache/f'a1-slender-grip/skin-{side}.npz',h,side);arm=[sk.names.index(side+'_'+s) for s in ('Clavicle','Upperarm','Forearm','Hand')];rest=h['rest'][arm,:3,:3]
 q=np.stack([native_params(m,rest) for m in local[:,arm,:3,:3]]);w=q[:,6:]
 speed=np.r_[0,np.linalg.norm(np.diff(w,axis=0),axis=1)];mask=maximum_filter1d((speed>.10).astype(float),17)
 mask=gaussian_filter1d(mask,2)
 targetw=w*(1-mask[:,None])+gaussian_filter1d(w,2.4,axis=0)*mask[:,None]
 for seq in (range(1,len(w)),range(len(w)-2,-1,-1),range(1,len(w))):
    for i in seq:
        prev=i-seq.step;dq=targetw[i]-targetw[prev]
        targetw[i]=targetw[prev]+dq*min(1,.086/max(1e-8,np.linalg.norm(dq)))
 for f in np.flatnonzero(np.linalg.norm(targetw-w,axis=1)>.00001):
    m=local[f,arm].astype(float);q0=q[f];ref=m[:,:3,:3]@native_mats(q0,rest).transpose(0,2,1)
    target=np.linalg.inv(g[f,h['parents'][arm[0]]])@g[f,arm[-1]]
    def residual(qp):
        mat=ref@native_mats(np.r_[qp,targetw[f]],rest);pos=m[0,:3,3].copy();r=mat[0]
        for i in (1,2,3):pos+=r@m[i,:3,3];r=r@mat[i]
        return np.r_[(pos-target[:3,3])*1800,Rot.from_matrix(r.T@target[:3,:3]).as_rotvec()*100,(qp-q0[:6])*2]
    lo=np.array([-.15,-.4,-2.7,-2.7,-2.7,.1]);hi=np.array([.65,.4,2.7,2.7,2.7,2.45])
    qnew=least_squares(residual,q0[:6].clip(lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=25).x
    local[f,arm,:3,:3]=ref@native_mats(np.r_[qnew,targetw[f]],rest)
np.savez_compressed(p/'worker.npz',**z);cfg.update(worker=sha(p/'worker.npz'),wrist_refinement=sha(Path(__file__)));(p/'config.json').write_text(json.dumps(cfg,indent=2))
