"""Transport the verified edge grip around the visible perimeter, screening actual pad and sleeve occlusion."""
from camera_arm_clearance import setup
from door_pressure import geometry
from qualification import *
from lock import realize,ease,R
from body_path import mesh_model,clearance
from grade import limits
from scipy.spatial import ConvexHull
from render_queue import render
from lid_gravity import check as passive
V='overnight_visible_lid_rim'
def fit(k='open_the_trashcan'):
    parent='overnight_bounded_body';src=worker_path(k,parent);z=dict(np.load(src));x=z['local'];G=fk(x,prior['parents'],z['world_transform'])
    e,truth,S,c,Q,field,width,_=geometry(k);a,b=e['start'],e['end_exclusive'];s=e['side'][0].upper();sk=skins[s];wr=names.index(s+'_Hand');W=G[:,wr];n=len(x);t=(a+b)//2
    m=specs[k]['input'];st=Usd.Stage.Open(m['stage']);key=next(p for p in read(Path(m['original'])/'scene-check.json')['object_matrix_max_abs'] if '/contact_link' in p);pr=st.GetPrimAtPath(key);T0=np.asarray(UsdGeom.Xformable(pr).ComputeLocalToWorldTransform(0)).T;V0=triangles(pr).reshape(-1,3)@T0[:3,:3].T+T0[:3,3];P=(V0-c)@Q;hull=ConvexHull(P[:,[0,2]]);rim=P[hull.vertices][:,[0,2]];mid=rim.mean(0)
    A=np.broadcast_to(np.eye(4),(n,4,4)).copy();A[:,:3,:3]=Q;A[:,:3,3]=c
    Rleaf=R.from_rotvec(np.outer(truth,[0.,0.,1.])).as_matrix();A[:,:3,:3]=Q@Rleaf;A=np.linalg.inv(S)@A
    geo=Geometry(run,dict(m,key=k));tar=target_for(geo,e,z);tree,X=tar(t);native=sk.points(G[t])*.001;df=tree.compute_distance(tensor(native@X[:3,:3].T+X[:3,3]),nthreads=1).numpy()
    contact=np.concatenate([ix[np.argsort(df[ix])[:8]] for ix in sk.tip[:3]]);q=(native[contact].mean(0)-A[t,:3,3])@A[t,:3,:3];p=q[[0,2]]
    def rim_info(pt):
        edges=np.roll(rim,-1,axis=0)-rim;alpha=np.clip(np.sum((pt-rim)*edges,axis=1)/np.maximum(1e-9,(edges*edges).sum(1)),0,1);near=rim+edges*alpha[:,None];i=np.argmin(np.linalg.norm(pt-near,axis=1));direction=unit(np.array([edges[i,1],-edges[i,0]]));direction*=np.sign((near[i]-mid)@direction) or 1.;return near[i],direction
    old,D0=rim_info(p);cam,_,_=setup(k,G,s);fore=mesh_model(s,'forearm');fs=np.unique(np.r_[a,np.linspace(a,b-1,10,dtype=int),b-1]);fr=np.arange(n);mix=ease((fr-a+36)/36)*ease((b+26-fr)/27);mat=np.linalg.inv(A)@W;limj=[names.index(s+'_'+i) for i in ('Upperarm','Forearm','Hand')];records=[]
    for ang in np.arange(-160,170,10):
        line=unit(p-mid);turn=R.from_rotvec(np.array([0.,np.deg2rad(ang),0.])).as_matrix();ray=(turn@np.array([line[0],0,line[1]]))[[0,2]];center=mid+ray*(.5*width);new,D1=rim_info(center);lever=new[0]
        if lever<width*.35:continue
        theta=np.arctan2(D1[0]*D0[1]-D1[1]*D0[0],D0@D1)
        for fudge in np.deg2rad([-18,0,18]):
            for dz in [-.0015,0,.0015]:
                rot=R.from_rotvec(np.array([0.,theta+fudge,0.])).as_matrix();delta=np.array([new[0]-old[0],dz,new[1]-old[1]]);newmat=mat.copy();newmat[:,:3,:3]=rot@mat[:,:3,:3];newmat[:,:3,3]=(mat[:,:3,3]-q)@rot.T+q+delta;ref=A@newmat
                pull=np.clip(fr,a,b-1);dw=np.linalg.solve(W[pull],ref[pull]);wish=W.copy();wish[:,:3,3]+=(W[:,:3,:3]@(dw[:,:3,3]*mix[:,None])[...,None])[...,0];wish[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(dw[:,:3,:3]).as_rotvec()*mix[:,None]).as_matrix()
                y=x.copy();realize(y,G,s,wish);g=fk(y,prior['parents'],z['world_transform']);miss=0;deep=0.;occ=[];clear=clearance([fore],g[fs],s)[0].min()
                for f in fs:
                    skp=sk.points(g[f]);sc,M=tar(f);ok=__import__('inspect_motion').contact(skp,sk,sc,M,'grasp')[0];miss+=int(not ok);local=skp*.001@M[:3,:3].T+M[:3,3];deep=max(deep,-1000*sc.compute_signed_distance(tensor(local),nthreads=1,nsamples=3).numpy().min())
                    tips=np.stack([skp[i].mean(0)*.001 for i in sk.tip[:3]]);sleeve=fore@g[f,:,:3,:].transpose(0,2,1).reshape(-1,3);eye=unit(cam[f]-tips);d=sleeve[:,None]-tips;along=(d*eye).sum(2);lat=np.linalg.norm(d-along[...,None]*eye,axis=2);margin=np.where(along>.008,lat,np.inf).min(0);occ.append(np.maximum(0,.037-margin).mean()*1000)
                angs=np.rad2deg(R.from_matrix((prior['rest'][limj,:3,:3].transpose(0,2,1)@y[:,limj,:3,:3]).reshape(-1,3,3)).magnitude()).reshape(-1,3);over=max(0,(angs-[limits(names[ij])[0] for ij in limj]).max());opt=np.mean(occ)
                rank=16*miss+5*max(0,deep-2)+5*over+max(0,-clear-8)*2+opt
                if len(records)<3 or rank<records[-1][0]:
                    records.append((rank,y,dict(sweep_deg=int(ang),angle_offset_deg=np.rad2deg(fudge),gap_m=dz,ray_penalty_mm=opt,miss=miss,deep_mm=deep,arm_over_deg=over)));records=sorted(records,key=lambda i:i[0])[:3]
    for idx,(_,y,rec) in enumerate(records):
        v=V+str(idx);d=folder/v/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=y));cfg=read(src.with_name('config.json'));cfg.update(parent=parent,parent_sha=sha(src),solver_sha=sha(__file__),worker_sha256=sha(d/'worker.npz'),rim=rec);(d/'config.json').write_text(json.dumps(cfg));evaluate(k,v);assess((v,k));q=summarize(k,v);passive(k,v);result=read(HERE/'lid_gravity'/v/(k+'.json'));print(v,rec,q['geometry_reasons'],flush=True)
        if not q['geometry_reasons'] and result['tests'][0]['passed']:render(k,v);break
if __name__=='__main__':fit()
