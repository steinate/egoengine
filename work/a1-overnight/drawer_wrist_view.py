"""Turn the entire native pushing palm within the drawer face while preserving pad depth."""
from scipy.spatial.transform import Rotation as R
from slider_beam import *
from camera_arm_clearance import setup
from body_path import mesh_model
from grade import limits
from render_queue import render
V='overnight_visible_palm'
K='push_the_storagefurniture_right_arm_top'
def run_fit(k=K):
    parent='overnight_beam_push';src=worker_path(k,parent);z=dict(np.load(src));x=z['local'];G=fk(x,prior['parents'],z['world_transform']);e,Q,field,truth,drift=rig(k);s=e['side'][0].upper();sk=skins[s];a,b=e['start'],e['end_exclusive'];w=names.index(s+'_Hand');W=G[:,w];fore=mesh_model(s,'forearm');cam,_,_=setup(k,G,s);ids=np.stack([q[np.linspace(0,len(q)-1,48,dtype=int)] for q in sk.tip]);old=np.stack([sk.points(g)[ids] for g in G])*.001;pt=old.reshape(len(x),-1,3);pivot=pt.mean(1);fr=np.arange(len(x))
    mix=ease((fr-a+32)/32)*ease((b+26-fr)/27);pivot=pivot[np.clip(fr,a,b-1)];geo=Geometry(run,dict(specs[k]['input'],key=k));tar=target_for(geo,e,z)
    refs=np.unique(np.r_[a,np.linspace(a,b-1,18,dtype=int),b-1]);joint=[names.index(s+'_'+v) for v in ['Clavicle','Upperarm','Forearm','Hand']];best=None
    for az in np.arange(-115,121,10):
        for extra in [-.025,0.,.025]:
            rot=R.from_rotvec(mix[:,None]*Q[:,2]*np.deg2rad(az)).as_matrix();wish=W.copy();wish[:,:3,:3]=rot@W[:,:3,:3];wish[:,:3,3]=pivot+(rot@(W[:,:3,3]-pivot)[...,None])[...,0]+extra*Q[:,0]*mix[:,None]
            y=x.copy();realize(y,G,s,wish);g=fk(y,prior['parents'],z['world_transform']);occl=[];miss=deep=0
            for f in refs:
                skin=sk.points(g[f])*.001;C=cam[f];tips=skin[ids].mean(1);eye=C-tips;dist=np.linalg.norm(eye,axis=-1);eye/=dist[:,None]
                sleeve=fore@g[f,:,:3,:].transpose(0,2,1).reshape(-1,3);v=sleeve[:,None,:]-tips;along=(v*eye).sum(-1);d=np.linalg.norm(v-along[...,None]*eye,axis=-1);d=np.where((along>.009)&(along<dist[None]),d,np.inf)
                occl.append(np.maximum(0,32-1000*d.min(0)).mean())
                sc,M=tar(f);miss+=int(contact(skin*1000,sk,sc,M,'push')[1]<2);deep=max(deep,-1000*sc.compute_signed_distance(tensor(skin@M[:3,:3].T+M[:3,3]),nthreads=1,nsamples=3).numpy().min())
            ang=np.rad2deg(R.from_matrix((prior['rest'][joint,:3,:3].transpose(0,2,1)@y[:,joint,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(-1,4)
            excess=max(0,(ang-[limits(names[i])[0] for i in joint]).max());optical=float(np.mean(occl));score=optical+10*miss+7*max(0,deep-1.5)+5*excess
            if best is not None and score>best[0]+1:continue
            p=np.stack([sk.points(v)[ids] for v in g])*.001@Q;t=pressure(p,field,truth,a,b,.9,True);score+=90*int(not t['passed'])+.25*abs(t['final_mm']-t['reference_mm'])
            if best is None or score<best[0]:best=score,y,dict(turn_deg=int(az),lateral_shift_m=extra,optical_mm=optical,pad_contract=t,sample_depth_mm=float(deep),arm_excess_deg=float(excess),sample_miss=miss)
    _,y,cfg=best;d=folder/V/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=y));out=read(src.with_name('config.json'));out.update(parent=parent,parent_sha=sha(src),worker_sha256=sha(d/'worker.npz'),solver_sha=sha(__file__),view_optimization=cfg);(d/'config.json').write_text(json.dumps(out));evaluate(k,V);assess((V,k));measure(k,V);appliance.audit(k,V);q=summarize(k,V);print('selected',cfg,q['geometry_reasons'],flush=True)
    if not q['geometry_reasons'] and cfg['pad_contract']['passed']:render(k,V)
if __name__=='__main__':run_fit()
