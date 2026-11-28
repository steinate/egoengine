"""Fit one upright Worker stance jointly with reachable, object-locked grasps for every active arm."""
from body_path import *
from material_grasp import material
from parts import patch,contact_intent,near_target,audit_part
from support_test import run_one as support
from lock import fingers
from grade import limits
from scipy.stats import qmc
V='overnight_material_stance'
def solve(k):
    base=plan[k]['variant'];src=worker_path(k,base);z=dict(np.load(src));x=z['local'];wt=z['world_transform'];fr=np.arange(len(x));G=fk(x,prior['parents'],wt);row=specs[k];geo=Geometry(run,dict(row['input'],key=k));obs=[]
    parents=[base,'overnight_patch','overnight_joint','overnight_balance','overnight_handle_reach','overnight_finger_track','overnight_anatomic_elbow','overnight_load','overnight_compliant_carry','overnight_force_balance','overnight_hook']
    bank={}
    for v in dict.fromkeys(parents):
        p=worker_path(k,v)
        if p.is_file():
            xx=np.load(p)['local'];bank[v]=xx,fk(xx,prior['parents'],wt)
    shoulder0=G[0,names.index('R_Upperarm'),:3,3]-G[0,names.index('L_Upperarm'),:3,3];shoulder0[2]=0;side=unit(shoulder0);forward=np.cross([0.,0.,1.],side);up=np.array([0.,0.,1.]);axes=np.stack([side,forward,up])
    sweep=qmc.Sobol(3,scramble=True,seed=973).random_base2(9)*2-1;shifts=np.r_[np.zeros((1,3)),(sweep*np.array([.23,.22,.19]))@axes];shifts=shifts[np.linalg.norm(shifts,axis=1)<.242]
    for j,e in enumerate(row['windows']):
        s=e['side'][0].upper();a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));sk=skins[s];tar=target_for(geo,e,z);T=material(geo,e,z)
        if T is None:continue
        wr=names.index(s+'_Hand');ix=[names.index(s+'_'+digit+str(l)) for digit in DIGITS for l in (1,2,3)];u0=names.index(s+'_Upperarm');e0=names.index(s+'_Forearm');fs=np.unique(np.linspace(a,b-1,15,dtype=int));sh=G[fs,u0,:3,3];span=np.linalg.norm(sh-G[fs,e0,:3,3],axis=1)+np.linalg.norm(G[fs,e0,:3,3]-G[fs,wr,:3,3],axis=1)
        intent=patch(k,j) if contact_intent(k,e.get('object','')) else None;options=[]
        for v,(xx,gg) in bank.items():
            for f in np.unique(np.linspace(a,b-1,15,dtype=int)):
                P=sk.points(gg[f]);tree,M=tar(f);cross=crossings(P,sk,gg[f],s);good,ct,gap=contact(P,sk,tree,M,response(k,e))
                if cross or not good or (intent is not None and near_target(k,V,j,P,tree,M,sk,intent) is False):continue
                sd=tree.compute_signed_distance(tensor(P*.001@M[:3,:3].T+M[:3,3]),nthreads=1,nsamples=3).numpy();depth=-1000*sd.min()
                if depth>4.5:continue
                rel=np.linalg.inv(T[f])@gg[f,wr];w= T[fs]@rel;reach=np.linalg.norm(w[None,:,:3,3]-sh[None]-shifts[:,None],axis=2);short=1000*np.maximum(0,reach-span[None]+.004)
                pole=unit(w[:,:3,3]-sh);src_axis=unit(G[fs,wr,:3,3]-sh);twist=np.maximum(0,-np.sum(pole*src_axis,axis=1))
                idxp=sk.tip;tc=[float(np.partition(abs(sd[h]),2)[2])*1000 for h in idxp];opposition=0 if response(k,e)=='push' else max(tc[0],min(tc[1:]))
                A=1000*np.linalg.norm(np.diff(w[:,:3,3],n=2,axis=0),axis=1);speedcost=.002*min(50.,np.quantile(A,.95));cost=18*short.max(1)+2.3*short.mean(1)+2*max(0,depth-1.3)+opposition+.025*np.linalg.norm(w[:,:3,3]-G[fs,wr,:3,3],axis=1).max()*1000+3*twist.max()+speedcost-.42*min(ct,5)
                options.append((cost,rel,xx[f,ix,:3,:3].copy(),v,int(f)))
        if not options:print(k,j,'no valid material seed',flush=True);return
        obs.append((j,e,T,options));print(k,j,'material seeds',len(options),flush=True)
    if not obs:return
    minima=np.stack([np.stack([o[0] for o in opt]).min(0) for _,_,_,opt in obs]);score=minima.max(0)+.48*minima.mean(0)+np.linalg.norm(shifts,axis=1)*5
    choices=np.argsort(score);options=[];sample=np.unique(np.r_[np.linspace(0,len(x)-1,min(len(x),61),dtype=int),[e.get('start',e.get('begin')) for j,e,T,o in obs]])
    root=int(np.flatnonzero(prior['parents']<0)[0]);selected=[]
    for si in choices:
        if any(np.linalg.norm(shifts[si]-shifts[other])<.028 for other in selected):continue
        selected.append(si)
        if len(selected)==16:break
    for si in selected:
        delta=shifts[si];y=x.copy();y[:,root,:3,3]+=np.linalg.solve(wt[:3,:3],delta) if wt.ndim==2 else np.linalg.solve(wt[:,:3,:3],np.broadcast_to(delta,(len(x),3))[...,None])[...,0]
        config=[];score0=float(score[si]);inds={}
        for j,e,T,opt in obs:
            a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));s=e['side'][0].upper();wr=names.index(s+'_Hand');arm=[names.index(s+'_'+d) for d in ['Upperarm','Forearm','Hand']];ix=[names.index(s+'_'+d+str(l)) for d in DIGITS for l in (1,2,3)];g=fk(y,prior['parents'],wt);W=g[:,wr];mix=ease((fr-a+27)/27)*ease((b+24-fr)/25)
            for j2,e2,T2,o2 in obs:
                if j2!=j and e2['side']==e['side']:
                    c=e2.get('start',e2.get('begin'));d=e2.get('end_exclusive',e2.get('end'))
                    if d<=a or c>=b:mix[c:d]=0
            seedlist=sorted(opt,key=lambda o:o[0][si]);tried=[];best=None
            for _,ref,frot,v,f in seedlist:
                if tried and any(np.linalg.norm(ref[:3,3]-u[:3,3])<.003 and R.from_matrix(ref[:3,:3].T@u[:3,:3]).magnitude()<.09 for u in tried):continue
                tried.append(ref);goal0=T@ref;choices0=np.clip(fr,a,b-1);d=np.linalg.solve(W[choices0],goal0[choices0]);goal=W.copy();goal[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(d[:,:3,:3]).as_rotvec()*mix[:,None]).as_matrix();goal[:,:3,3]+=(W[:,:3,:3]@(d[:,:3,3]*mix[:,None])[:,:,None])[:,:,0]
                yp=y.copy();realize(yp,g,s,goal);fingers(yp,ix,frot,mix);gg=fk(yp[sample],prior['parents'],wt if wt.ndim==2 else wt[sample]);m=sample[(sample>=a)&(sample<b)]
                error=np.linalg.norm(gg[:,wr,:3,3]-goal[sample,:3,3],axis=1)*1000;miss=error.max()
                dbody=clearance([mesh_model(s,'forearm'),mesh_model(s,'hand')],gg,s,skip=5).min()
                angles=np.rad2deg(R.from_matrix((prior['rest'][arm,:3,:3].transpose(0,2,1)@yp[sample][:,arm,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(-1,3)
                exc=np.maximum(0,angles-[limits(names[n])[0] for n in arm]).max()
                loss=20*miss+3.2*max(0,-dbody-5)+5*exc;obj=(loss,yp,dict(event=j,parent=v,parent_sha256=sha(worker_path(k,v)),source_frame=f,material_wrist=ref.tolist(),geometry_wrist_error_mm=float(miss),jacket_mm=float(dbody),angle_excess_deg=float(exc)))
                if best is None or loss<best[0]:best=obj
                if len(tried)>=4:break
            val,y,rec=best;config.append(rec);score0+=val
        options.append((score0,y,delta,config))
    _,y,delta,config=min(options,key=lambda a:a[0]);out=folder/V/k;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'worker.npz',**dict(z,local=y));(out/'config.json').write_text(json.dumps(dict(parent=base,parent_sha256=sha(src),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__),root_offset_m=delta.tolist(),events=config)))
    evaluate(k,V);assess((V,k));audit_part((k,V));support((k,V));print(k,config,summarize(k,V)['geometry_reasons'],flush=True)
def safe(k):
    try:solve(k)
    except Exception:print(k,traceback.format_exc(),flush=True)
if __name__=='__main__':
    keys=['organize_the_colorful_cups','watering_plants_right_arm','organize_the_glues_language','organize_the_teaboxes_language','store_the_toothbrushes_part1','store_the_toothbrushes_part2','sort_the_table_waste','stack_a_beef_sandwich','arrange_the_tableware','pack_in_objects_part1','flip_the_package_on_conveyor','single_pick_left_arm','recovery_pick_objects_left_arm','sort_the_rubbish_1l2r','sort_the_rubbish_2l1r']
    with ProcessPoolExecutor(5) as p:list(p.map(safe,keys))
