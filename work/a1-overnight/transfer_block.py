"""Reconstruct the screened mirrored grasp on the real Worker arm throughout approach, carry, and release."""
from handle_ik import *
from girdle_reach import protract
from carry_probe import build
from support_test import run_one
from grade import limits
V='overnight_block_transfer';K='stack_the_boxes_left_right'
def fit():
    trial=read(HERE/'block-transfer-input/result.json');bank=read(HERE/'block-transfer-input/poses.json')['poses'];parent=trial['parent'];src=worker_path(K,parent);assert sha(src)==trial['source_worker']
    z=dict(np.load(src));x=z['local'];g=fk(x,prior['parents'],z['world_transform']);j=trial['destination_event'];e=specs[K]['windows'][j];a,b=e['start'],e['end_exclusive'];tri,T=extract(K,j);sk=skins['L'];wr=names.index('L_Hand');W=g[:,wr];js=[names.index('L_'+d+str(i)) for d in DIGITS for i in (1,2,3)];fr=np.arange(len(x));geo=Geometry(run,dict(specs[K]['input'],key=K));tar=target_for(geo,e,z);ch=__import__('body_path');arm0=[names.index('L_'+t) for t in ('Clavicle','Upperarm','Forearm','Hand')]
    candidate=[]
    for t in trial['tests']:
        if not (t['nominal']['passed'] and t['weak']['passed']):continue
        pose=bank[t['pose']];mt=np.eye(4);mt[:3,:3]=pose['wrist_R'];mt[:3,3]=pose['wrist_t'];ref=T@mt;cut=np.clip(fr,a,b-1);delta=np.linalg.solve(W[cut],ref[cut]);blend=ease((fr-a+35)/35)*ease((b+35-fr)/36)
        for h,ee in enumerate(specs[K]['windows']):
            if h!=j and ee['side']==e['side']:blend[ee['start']:ee['end_exclusive']]=0
        desired=W.copy();desired[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(delta[:,:3,:3]).as_rotvec()*blend[:,None]).as_matrix();desired[:,:3,3]+=(W[:,:3,:3]@(delta[:,:3,3]*blend[:,None])[:,:,None])[:,:,0]
        y=x.copy();adj=protract(y,g,'L',desired,prior['parents'],names,fk,z['world_transform']);realize(y,adj,'L',desired);fingers(y,js,np.asarray(pose['finger_R']),blend);gs=fk(y,prior['parents'],z['world_transform']);test=np.unique(np.r_[np.arange(a,b,6),a,b-1]);mc=0;cross=0;deep=0;armerr=np.linalg.norm(gs[test,wr,:3,3]-ref[test,:3,3],axis=1).max()*1000;A=ch.clearance([ch.mesh_model('L','forearm')],gs[test],'L',skip=3).min()
        for f in test:
            P=sk.points(gs[f]);tree,M=tar(f);mc+=int(not contact(P,sk,tree,M,'grasp')[0]);cross+=len(crossings(P,sk,gs[f],'L'));deep=max(deep,-tree.compute_signed_distance(tensor(P*.001@M[:3,:3].T+M[:3,3]),nthreads=1,nsamples=3).numpy().min()*1000)
        angles=np.rad2deg(R.from_matrix((prior['rest'][arm0,:3,:3].transpose(0,2,1)@y[test][:,arm0,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(-1,4);exc=np.maximum(0,angles-[limits(names[i])[0] for i in arm0]).max();score=12*mc+25*cross+10*max(0,deep-2)+2*max(0,-A-7)+5*exc+20*armerr+.1*t['nominal']['max_carry_error_mm']
        candidate.append((score,y,dict(pose=pose,screening=t,geometry_wrist_error_mm=float(armerr),deepest_mm=float(deep),self_intersections=cross,missing_patch=mc,arm_excess_deg=float(exc),jacket_mm=float(A))))
    _,y,cfg=min(candidate,key=lambda r:r[0]);dst=folder/V/K;dst.mkdir(exist_ok=True,parents=True);np.savez_compressed(dst/'worker.npz',**dict(z,local=y));(dst/'config.json').write_text(json.dumps(dict(parent=parent,parent_sha=sha(src),worker_sha256=sha(dst/'worker.npz'),search_sha256=sha(HERE/'block-transfer-input/result.json'),solver_sha=sha(__file__),event=j,recipe=cfg)))
    evaluate(K,V);assess((V,K));run_one((K,V));build(K,V);print(K,cfg['geometry_wrist_error_mm'],cfg['arm_excess_deg'],summarize(K,V)['geometry_reasons'],flush=True)
if __name__=='__main__':fit()
