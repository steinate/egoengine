"""Search clean native postures and fit the wrist to exact opposing target faces."""
from lock import *
from scipy.optimize import least_squares
from accept import check
from scipy.spatial import cKDTree
def fit_patch(tree,M,base,sk,mode):
    # Six native wrist DOFs. Exact surface queries are linearized at each
    # iteration; accept only independently retested, non-intersecting grasps.
    sel=np.unique(np.r_[np.arange(0,len(base),4),np.concatenate(sk.tip)])
    px=(base[sel]*.001@M[:3,:3].T+M[:3,3])*1000;center=px.mean(0)
    pads=[np.flatnonzero(np.isin(sel,ii)) for ii in sk.tip]
    def evaluate(q,return_j=False):
        rot=R.from_rotvec(q[3:]/80).as_matrix();v=(px-center)@rot.T+center+q[:3]
        obs=tree.compute_closest_points(tensor(v*.001),nthreads=1);p=obs['points'].numpy()*1000
        normals=obs['primitive_normals'].numpy()
        if mode=='cloth pinch':d=((v-p)*normals).sum(-1)
        else:
            raw=tree.compute_signed_distance(tensor(v*.001),nthreads=1,nsamples=3).numpy()*1000
            direction=unit(v-p);normals=np.where(np.abs(raw[:,None])>.02,direction*np.sign(raw[:,None]),normals);d=raw
        grad=np.concatenate([normals,np.cross(v-center-q[:3],normals)/80],1)
        def closest(ii,n=5):
            ix=ii[np.argsort(abs(d[ii]-1.15))[:n]];return ix
        a0,a1,a2=[closest(ii) for ii in pads[:3]]
        m2=a2 if np.mean(abs(d[a2])) < np.mean(abs(d[a1])) else a1
        if mode=='push':ii=m2
        else:ii=np.r_[a0,m2]
        if mode=='cloth pinch':
            sign=np.sign(np.median(d[a0])) or 1
            target=np.r_[np.repeat(sign*1.15,len(a0)),np.repeat(-sign*1.15,len(m2))]
            ds=d[ii]-target
        else:ds=d[ii]-1.15
        deepest=np.argsort(d)[:22]
        if mode=='cloth pinch':pen=np.zeros(len(deepest));pg=np.zeros_like(grad[deepest])
        else:pen=np.minimum(0,d[deepest]-.25);pg=grad[deepest]*(pen<0)[:,None]
        if return_j:return np.vstack([grad[ii],3.2*pg,.032*np.eye(6)])
        return np.r_[ds,3.2*pen,.032*q]
    lim=np.array([34]*3+[37]*3)
    res=least_squares(evaluate,np.zeros(6),jac=lambda x:evaluate(x,True),bounds=(-lim,lim),max_nfev=28)
    q=res.x;rot=R.from_rotvec(q[3:]/80).as_matrix();basis=M[:3,:3]
    Q=basis.T@rot@basis;origin=(center-M[:3,3]*1000)@basis
    v=(base-origin)@Q.T+origin+q[:3]@basis
    return v,Q,origin,q[:3]@basis

def refine(k):
    row=specs[k]
    if not (folder/'locked'/k/'config.json').exists() or any(not check(k,v) for v in ('before','after','locked')):return
    m=row['input'];z=dict(np.load(m['worker']));d=folder/'locked'/k;x=np.load(d/'worker.npz')['local'].copy()
    n=len(x);fr=np.arange(n);parent=prior['parents'];gg=fk(x,parent,z['world_transform']);ga=Geometry(run,dict(m,key=k));facts=[]
    lock=read(folder/'locked'/(k+'.json'));gates=read(folder/'gates/locked'/(k+'.json'))
    C=read(d/'config.json')
    for j,e in enumerate(row['windows']):
        s=e['side'][0].upper();a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));mode=response(k,e);sk=skins[s];wr=names.index(s+'_Hand')
        idx=[names.index(s+'_'+di+str(i)) for di in DIGITS for i in (1,2,3)]
        entry=next(q for q in lock['events'] if q['index']==j)
        bad=entry['missing_patch' if mode=='push' else 'missing_opposition']
        if not bad and not gates['events'][j]['penetration'] and not any(a<=f<b for f,_ in lock['cross'][s]):continue
        target=target_for(ga,e,z)
        if mode=='cloth pinch':
            st=Usd.Stage.Open(read(Path(m['layout'])/'fit.json')['source']);me=UsdGeom.Mesh(st.GetPrimAtPath('/root/model/triangles'))
            faces=np.asarray(me.GetFaceVertexIndicesAttr().Get()).reshape(-1,3);vert=e['vertex'];tri=faces[np.isin(faces,vert).any(1)][0];attr=me.GetPointsAttr()
            T=np.repeat(np.eye(4)[None],n,axis=0)
            for f in range(a,b):
                P=np.asarray(attr.Get(int(z['source_frame'][f])+1));p,q,r=P[tri];h=unit(q-p);v=unit(np.cross(h,r-p))
                T[f,:3,:3]=np.stack([h,np.cross(v,h),v],1);T[f,:3,3]=P[vert]
        else:
            tree,inv=surface(ga,e)
            if tree is None:continue
            T=np.linalg.inv(inv)
        g=fk(x,parent,z['world_transform']);origx=x.copy();W=g[:,wr];examples=[]
        for f in np.unique(np.linspace(a,b-1,min(b-a,17)).astype(int)):
            tree,M=target(f);base=sk.points(g[f]);ct,pa,gap=contact(base,sk,tree,M,mode)
            dep=0 if mode=='cloth pinch' else max(0,-float(tree.compute_signed_distance(tensor(base*.001@M[:3,:3].T+M[:3,3]),nthreads=1,nsamples=3).numpy().min())*1000)
            examples.append((len(crossings(base,sk,g[f],s))*500+dep*3+gap-ct*4,f))
        best=None
        for _,f in sorted(examples)[:6]:
            tree,M=target(f);base=sk.points(g[f])
            if crossings(base,sk,g[f],s):continue
            for adjusted in [False,True]:
                if adjusted:v,Q,p,off=fit_patch(tree,M,base,sk,mode)
                else:v,Q,p,off=base,np.eye(3),np.zeros(3),np.zeros(3)
                ct,pa,gap=contact(v,sk,tree,M,mode)
                if not (pa if mode=='push' else ct):continue
                deep=0 if mode=='cloth pinch' else max(0,-float(tree.compute_signed_distance(tensor(v*.001@M[:3,:3].T+M[:3,3]),nthreads=1,nsamples=3).numpy().min())*1000)
                wk=W[f].copy();wk[:3,:3]=Q@wk[:3,:3];wk[:3,3]=((wk[:3,3]*1000-p)@Q.T+p+off)*.001
                rel=np.linalg.inv(T[f])@wk;desired=T[a:b]@rel;reacherr=np.linalg.norm(desired[:,:3,3]-W[a:b,:3,3],axis=1)
                cost=50*max(0,deep-1.)**2+2*gap-ct+reacherr.max()*100
                if best is None or cost<best[0]:best=cost,f,rel,deep,gap
        if best is None:continue
        _,f,rel,deep,gap=best
        desired=T@rel;L=np.linalg.inv(W)@desired;L[:a]=L[a];L[b:]=L[b-1]
        weights=ease((fr-a+27)/27)*ease((b+26-fr)/27)
        # A previous or subsequent grasp has priority during its own hold.
        for ei,peer in enumerate(row['windows']):
            if ei==j or peer['side'][0].upper()!=s:continue
            lo=peer.get('start',peer.get('begin'));hi=peer.get('end_exclusive',peer.get('end'))
            weights[(fr>=lo)&(fr<hi)]=0
        new=W.copy();new[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(L[:,:3,:3]).as_rotvec()*weights[:,None]).as_matrix()
        new[:,:3,3]+=(W[:,:3,:3]@(L[:,:3,3]*weights[:,None])[:,:,None])[:,:,0];realize(x,g,s,new)
        fingers(x,idx,origx[f,idx,:3,:3],weights);facts.append(dict(index=j,frame=int(f),material_wrist=rel.tolist(),reference_penetration_mm=deep))
    for s,sk in skins.items():
        idx=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
        for it in range(5):
            gs=fk(x,parent,z['world_transform']);bad=np.array([bool(crossings(sk.points(G),sk,G,s)) for G in gs])
            if not bad.any():break
            sig=maximum_filter1d(bad.astype(float),7);w=np.maximum(bad,gaussian_filter1d(sig,1.5))
            fingers(x,idx,prior['rest'][idx,:3,:3],w*(.24 if it<3 else .6))
    out=folder/'refined'/k;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x))
    C.update(refined_recipe=facts,refinement_solver_sha256=sha(__file__),worker_sha256=sha(out/'worker.npz'));(out/'config.json').write_text(json.dumps(C,ensure_ascii=False))
    print(k,len(facts),flush=True)
def safe_refine(k):
    try:refine(k)
    except Exception:traceback.print_exc()
if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:list(pool.map(safe_refine,args or [k for k in specs if not k.startswith('pour_')]))
