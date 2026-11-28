"""Start outside the front of each source drawer and advance the native skin to first contact."""
from qualification import *
from lock import realize,fingers,R,ease
from material_grasp import material
from appliance import shell,audit
from scipy.spatial import cKDTree
from concurrent.futures import ProcessPoolExecutor

V='overnight_front_face'
def frame(x,y):
    x=unit(x);y=unit(y-x*(x@y));return np.stack([x,y,np.cross(x,y)],axis=1)

def fit(k):
    if not k.startswith('push_the_storagefurniture') or plan[k]['variant']=='registered_drawer':return
    v=plan[k]['variant'];src=worker_path(k,v);z=dict(np.load(src));x=z['local'].copy();row=specs[k];geo=Geometry(run,dict(row['input'],key=k))
    e=row['windows'][0];a=e['start'];b=e['end_exclusive'];mid=(a+b)//2;s=e['side'][0].upper();sk=skins[s]
    tree,inv=target_for(geo,e,z)(mid);T=material(geo,e,z);H=T@np.linalg.inv(T[mid]);push=T[b-1,:3,3]-T[a,:3,3]
    if np.linalg.norm(push)<.005:raise ValueError('insufficient drawer displacement')
    push=unit(push);up=np.array([0.,0.,1.]);side=unit(np.cross(push,up));up=unit(np.cross(side,push))
    gs=fk(x,prior['parents'],z['world_transform']);wr=names.index(s+'_Hand');W=gs[:,wr]
    js=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
    cloud=sk.points(gs[mid])*.001;hint=cloud[np.concatenate(sk.tip[1:4])].mean(0)
    dirs=np.broadcast_to(push,(1,3));norm=push@inv[:3,:3].T;body,body_x=shell(k)
    times=np.unique(np.linspace(a,b-1,8).astype(int));cam=np.load(run/'a1-camera-release/published'/k/plan[k]['view']/'extrinsics.npz')
    C=np.broadcast_to(np.linalg.inv(cam['T_world_from_camera_usd']),(len(x),4,4));K=np.broadcast_to(cam['K_fx_fy_cx_cy'],(len(x),4))
    opt=[]
    for blend in (.35,.68,.9,1.):
        xx=x[mid:mid+1].copy();fingers(xx,js,prior['rest'][js,:3,:3],np.array([blend]))
        G=fk(xx,prior['parents'],z['world_transform'])[0];P=(sk.points(G)*.001-W[mid,:3,3])@W[mid,:3,:3]
        if crossings(sk.points(G),sk,G,s):continue
        tips=np.stack([P[ix].mean(0) for ix in sk.tip]);knuckles=(G[np.array(js)[::3],:3,3]-W[mid,:3,3])@W[mid,:3,:3]
        axis=tips[1:4].mean(0)-knuckles[1:4].mean(0);basis=frame(axis,np.cross(axis,knuckles[1]-knuckles[4]))
        chosen=np.concatenate(sk.tip[1:4])
        for theta in np.arange(-120,121,30):
            tan=side*np.sin(np.deg2rad(theta))+up*np.cos(np.deg2rad(theta))
            for sign in (-1,1):
                for angle in (-.23,.12,.42):
                    Q=frame(tan+push*angle,sign*push)@basis.T;P1=P@Q.T
                    for lateral in (-.075,0,.075):
                        for down in (-.078,-.042,0):
                            shift=hint-P1[chosen].mean(0)+side*lateral+up*down-push*.38
                            start=(P1+shift)@inv[:3,:3].T+inv[:3,3]
                            ray=np.concatenate([start,np.broadcast_to(norm,start.shape)],1)
                            hits=tree.cast_rays(tensor(ray),nthreads=1)['t_hit'].numpy()
                            if not np.isfinite(hits[chosen]).any():continue
                            shift+=push*(hits.min()+.00015);p=P1+shift;ml=p@inv[:3,:3].T+inv[:3,3]
                            dist=tree.compute_distance(tensor(ml),nthreads=1).numpy()
                            cnt=sum(np.sum(dist[ix]<.0035)>=3 for ix in sk.tip[1:4])
                            if cnt<2:continue
                            ref=np.eye(4);ref[:3,:3]=Q;ref[:3,3]=shift;mu=H[times]@ref
                            rw=np.linalg.norm(mu[:,:3,3]-W[times,:3,3],axis=1).max()
                            sh=gs[times,names.index(s+'_Upperarm'),:3,3];el=gs[times,names.index(s+'_Forearm'),:3,3]
                            overs=np.maximum(0,np.linalg.norm(mu[:,:3,3]-sh,axis=1)-np.linalg.norm(el-sh,axis=1)-np.linalg.norm(W[times,:3,3]-el,axis=1))
                            wrist_angle=R.from_matrix(W[times,:3,:3].transpose(0,2,1)@mu[:,:3,:3]).magnitude().max()
                            val=16*rw+1.4*wrist_angle+85*overs.max()-.55*cnt
                            opt.append((float(val),ref,xx[0,js,:3,:3].copy(),(blend,theta,sign,angle,lateral,down),p,cnt))
    if not opt:raise ValueError('no opposed approach to the real front face')
    best=None
    for cost,ref,rot,par,p,cnt in sorted(opt,key=lambda x:x[0])[:100]:
        val=cost
        for f in times:
            world=p@H[f,:3,:3].T+H[f,:3,3];bs=world@body_x[f,:3,:3].T+body_x[f,:3,3];ds=body.compute_signed_distance(tensor(bs),nthreads=1,nsamples=3).numpy()
            val+=25*max(0,1.-ds.min()*1000)**2
            u=world@C[f,:3,:3].T+C[f,:3,3];uv=u[:,:2]/np.maximum(.0001,-u[:,2,None])*K[f,:2]*[1,-1]+K[f,2:]
            in_view=(u[:,2]<-.01)&(uv[:,0]>=3)&(uv[:,0]<637)&(uv[:,1]>=3)&(uv[:,1]<357)
            val+=1.5*max(0,2-sum(in_view[idx].sum()>=3 for idx in sk.tip[1:4]))
        if best is None or val<best[0]:best=(val,ref,rot,par,cnt)
    cost,ref,rot,par,cnt=best;n=len(x);f=np.arange(n);goal=H@ref;D=np.linalg.solve(W,goal);D[:a]=D[a];D[b:]=D[b-1];mix=ease((f-a+22)/22)*ease((b+17-f)/18)
    out=W.copy();out[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(D[:,:3,:3]).as_rotvec()*mix[:,None]).as_matrix()
    out[:,:3,3]+=(W[:,:3,:3]@(D[:,:3,3]*mix[:,None])[:,:,None])[:,:,0]
    realize(x,gs,s,out);fingers(x,js,rot,mix)
    d=folder/V/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x))
    (d/'config.json').write_text(json.dumps(dict(key=k,parent=v,source_sha256=sha(src),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),face_direction_world=push.tolist(),contact_frame=ref.tolist(),selected=[float(x) for x in par],score=float(cost),pads_at_reference=int(cnt))))
    evaluate(k,V);assess((V,k));audit(k,V);print(k,summarize(k,V)['geometry_reasons'],flush=True)
def safe(k):
    try:fit(k)
    except Exception:(HERE/(k+'.face-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    with ProcessPoolExecutor(3) as workers:list(workers.map(safe,[k for k in plan if k.startswith('push_the_storagefurniture')]))
