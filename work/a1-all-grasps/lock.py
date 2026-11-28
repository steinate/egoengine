"""Transport a measured hand/object contact onto the same material throughout a hold."""
from review import *
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
from audit import DIGITS
from arms import turn
from scipy.spatial.transform import Rotation as R
import shutil
def ease(t):
    t=t.clip(0,1)
    return t**3*(10-15*t+6*t*t)
def realize(x,g,s,Wnew):
    S,E,W=[names.index(s+'_'+b) for b in ('Upperarm','Forearm','Hand')]
    sh,el,w=[g[:,j,:3,3] for j in (S,E,W)]
    a=unit(w-sh);b=unit(Wnew[:,:3,3]-sh);l=np.linalg.norm(el-sh,axis=1);m=np.linalg.norm(w-el,axis=1)
    d=np.clip(np.linalg.norm(Wnew[:,:3,3]-sh,axis=1),abs(l-m)+1e-6,l+m-1e-6)
    pole=unit(el-sh-a*((el-sh)*a).sum(1,keepdims=True));pole=(turn(a,b)@pole[:,:,None])[:,:,0]
    u=(l*l-m*m+d*d)/(2*d);e=sh+b*u[:,None]+np.sqrt(np.maximum(0,l*l-u*u))[:,None]*pole
    def basis(q,v):
        q=unit(q);n=unit(np.cross(q,v));return np.stack([q,n,np.cross(q,n)],-1)
    dest=sh+b*d[:,None];Q=basis(e-sh,dest-e)@basis(el-sh,w-el).transpose(0,2,1)
    ur=Q@g[:,S,:3,:3];fr=turn((Q@(w-el)[:,:,None])[:,:,0],dest-e)@Q@g[:,E,:3,:3]
    active=(np.max(abs(g[:,W]-Wnew),axis=(1,2))>1.e-7)
    for j,matrix in [(S,g[:,prior['parents'][S],:3,:3].transpose(0,2,1)@ur),(E,ur.transpose(0,2,1)@fr),(W,fr.transpose(0,2,1)@Wnew[:,:3,:3])]:
        x[active,j,:3,:3]=matrix[active]
def fingers(x,indices,ref,weight):
    rotations=x[:,indices,:3,:3];n=len(x);delta=rotations.transpose(0,1,3,2)@ref
    rv=R.from_matrix(delta.reshape(-1,3,3)).as_rotvec().reshape(n,-1,3)
    x[:,indices,:3,:3]=rotations@R.from_rotvec((rv*weight[:,None,None]).reshape(-1,3)).as_matrix().reshape(delta.shape)
def run_one(k):
    row=specs[k];z=dict(np.load(row['input']['worker']));d=folder/'candidate'/k
    if (folder/'locked'/k/'config.json').is_file():return
    if not (d/'config.json').is_file():return
    source=dict(np.load(d/'worker.npz'));x=source['local'].copy();orig=z['local'];parent=prior['parents'];N=len(x);grid=np.arange(N)
    geo=Geometry(run,dict(row['input'],key=k));facts=[];protected={s:np.zeros(N,bool) for s in 'LR'}
    sources=[(x.copy(),fk(x,parent,z['world_transform'])),(orig,fk(orig,parent,z['world_transform']))]
    for index,e in enumerate(row['windows']):
        s=e['side'][0].upper();a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));mode=response(k,e);sk=skins[s];wr=names.index(s+'_Hand');idx=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
        base=target_for(geo,e,z);T=None
        if mode=='cloth pinch':
            st=Usd.Stage.Open(read(Path(row['input']['layout'])/'fit.json')['source']);me=UsdGeom.Mesh(st.GetPrimAtPath('/root/model/triangles'))
            faces=np.asarray(me.GetFaceVertexIndicesAttr().Get()).reshape(-1,3);vert=e['vertex']
            # An actual triangle supplies a co-moving frame for this material patch.
            tri=faces[np.isin(faces,vert).any(1)][0];attr=me.GetPointsAttr();T=np.repeat(np.eye(4)[None],N,0)
            for f in range(a,b):
                P=np.asarray(attr.Get(int(z['source_frame'][f])+1));p,q,r=P[tri];h=unit(q-p);v=unit(np.cross(h,r-p))
                T[f,:3,:3]=np.stack([h,np.cross(v,h),v],1);T[f,:3,3]=P[vert]
        else:
            tree,inv=surface(geo,e)
            if tree is not None:T=np.linalg.inv(inv)
        if T is None:
            facts.append(dict(index=index,error='material frame unavailable'));continue
        best=None
        for f in np.unique(np.linspace(a,b-1,min(38,b-a)).astype(int)):
            tree,M=base(f)
            for src,(sample,gg) in enumerate(sources):
                P=sk.points(gg[f]);v=P*.001@M[:3,:3].T+M[:3,3]
                ct,patch,gap=contact(P,sk,tree,M,mode);cross=crossings(P,sk,gg[f],s)
                inside=0 if mode=='cloth pinch' else max(0,-float(tree.compute_signed_distance(tensor(v),nthreads=1,nsamples=3).numpy().min())*1000)
                # Evaluate whether transporting this material grasp is compatible
                # with the recorded approach and the Worker's arm span.
                rel=np.linalg.inv(T[f])@gg[f,wr];kk=np.arange(a,b,max(1,(b-a)//30));pred=T[kk]@rel
                diff=np.linalg.norm(pred[:,:3,3]-sources[0][1][kk,wr,:3,3],axis=1)*1000
                ang=R.from_matrix(pred[:,:3,:3].transpose(0,2,1)@sources[0][1][kk,wr,:3,:3]).magnitude()
                shoulder=gg[kk,names.index(s+'_Upperarm'),:3,3];elbow=gg[kk,names.index(s+'_Forearm'),:3,3]
                span=np.linalg.norm(elbow-shoulder,axis=1)+np.linalg.norm(gg[kk,wr,:3,3]-elbow,axis=1)
                unreachable=np.maximum(0,np.linalg.norm(pred[:,:3,3]-shoulder,axis=1)-span)*1000
                cost=1e5*len(cross)+3e4*((patch==0) if mode=='push' else (ct==0))+1000*max(0,inside-2)**2+ .8*diff.max()+70*ang.max()+27*unreachable.max()+gap-2*min(2,ct)
                if best is None or cost<best[0]:best=cost,f,src,rel,ct,patch,inside,len(cross),float(diff.max()),float(ang.max())
        cost,f,src,rel,ct,patch,dep,cross,dis,angular=best
        facts.append(dict(index=index,frame=int(f),source=src,opposed=ct,patch=patch,depth_mm=dep,cross=cross,max_shift_mm=dis,max_angle_rad=angular))
        if dis>140 or angular>1.45 or cross or (patch==0 if mode=='push' else ct==0):continue
        sample,gg=sources[src];g=fk(x,parent,z['world_transform']);W=g[:,wr].copy();new=T@rel;delta=np.linalg.inv(W)@new
        delta[:a]=delta[a];delta[b:]=delta[b-1];w=ease((grid-a+23)/23)*ease((b+22-grid)/23)
        w[protected[s]]=0
        orientation=R.from_rotvec(R.from_matrix(delta[:,:3,:3]).as_rotvec()*w[:,None]).as_matrix()
        desired=W.copy();desired[:,:3,:3]=W[:,:3,:3]@orientation
        desired[:,:3,3]+=(W[:,:3,:3]@(delta[:,:3,3]*w[:,None])[:,:,None])[:,:,0]
        realize(x,g,s,desired);fingers(x,idx,sample[f,idx,:3,:3],w);protected[s][a:b]=True
    # Remove residual digit intersections using the smallest smooth relaxation.
    for s in 'LR':
        sk=skins[s];idx=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
        original=x.copy();rest=prior['rest'][idx,:3,:3]
        for step in range(6):
            gs=fk(x,parent,z['world_transform']);bad=np.array([bool(crossings(sk.points(G),sk,G,s)) for G in gs])
            if not bad.any():break
            weights=maximum_filter1d(bad.astype(float),size=7);weights=gaussian_filter1d(weights,1.7,mode='nearest')
            fingers(x,idx,rest,np.maximum(bad.astype(float),weights)*(.12 if step<3 else .35))
    out=folder/'locked'/k;out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'worker.npz',**dict(z,local=x))
    c=read(d/'config.json');c.update(lock_recipe=facts,lock_solver_sha256=sha(__file__),worker_sha256=sha(out/'worker.npz'))
    (out/'config.json').write_text(json.dumps(c,ensure_ascii=False))
    print('locked',k,flush=True)
def safe_lock(k):
    try:run_one(k)
    except Exception:traceback.print_exc()
if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:list(pool.map(safe_lock,args or [k for k in specs if not k.startswith('pour_')]))
