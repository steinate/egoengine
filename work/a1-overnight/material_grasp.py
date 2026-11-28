"""Rank native hand exemplars on moving CAD/cloth surfaces, transport the selected material patch, and blend approach/release."""
from inspect_motion import plan,evaluate,HERE
from lock import *
from patchaudit import assess
from accept import check
from concurrent.futures import ProcessPoolExecutor
from scipy.spatial import ConvexHull
ledger=read(HERE/'ledger.json')
variant='overnight_material'

def path(k,v):
    return Path(specs[k]['input']['worker']) if v=='before' else folder/('candidate' if v=='after' else v)/k/'worker.npz'

def material(geo,e,z):
    if 'vertex' not in e:
        sc,m=surface(geo,e)
        if sc is not None:return np.linalg.inv(m)
        _,t=m
        t=t.copy();linear=t[:,:3,:3]@np.linalg.inv(t[0,:3,:3]);u,sv,vh=np.linalg.svd(linear)
        if np.max(abs(sv-1))>.08:raise ValueError('nonrigid transform outside fitted band')
        t[:,:3,:3]=u@vh
        return t
    usd=Usd.Stage.Open(read(Path(geo.m['layout'])/'fit.json')['source'])
    p=UsdGeom.Mesh(usd.GetPrimAtPath('/root/model/triangles'))
    faces=np.asarray(p.GetFaceVertexIndicesAttr().Get()).reshape(-1,3)
    v=e['vertex'];adj=faces[(faces==v).any(1)]
    i=int(next(j for j in adj.ravel() if j!=v));out=[]
    for f in z['source_frame']:
        xyz=np.asarray(p.GetPointsAttr().Get(int(f)+1));tri=xyz[adj];dirs=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        n=unit(dirs.sum(0));h=unit(xyz[i]-xyz[v]);b=unit(np.cross(n,h));u=unit(np.cross(b,n))
        T=np.eye(4);T[:3,:3]=np.stack([u,b,n],axis=1);T[:3,3]=xyz[v];out.append(T)
    return np.array(out)

def test_pose(p,sk,tree,M,mode,grip):
    num,patch,gap=contact(p,sk,tree,M,mode)
    V=p*.001@M[:3,:3].T+M[:3,3]
    if mode=='cloth pinch':dep=0
    else:dep=max(0.,-tree.compute_signed_distance(tensor(V),nthreads=1,nsamples=3).numpy().min()*1000)
    wanted=3 if any(x in grip for x in ['方形','圆柱','握把','细杆']) else 2
    return (240*int(not (patch if mode=='push' else num))+12*max(0,wanted-patch)**2+35*max(0,dep-1.2)**2+.75*gap*gap)

def fit(k):
    if plan[k]['freeze'] or plan[k]['variant'] in ('registered_drawer','outward_push'):return
    vbase=ledger[k]['best_geometry_variant'] if plan[k]['variant']=='before' else plan[k]['variant']
    src=path(k,vbase);row=specs[k];z=dict(np.load(src));x=z['local'].copy();geo=Geometry(run,dict(row['input'],key=k))
    n=len(x);fr=np.arange(n);world=z['world_transform'];out=folder/variant/k;out.mkdir(exist_ok=True,parents=True)
    if not (out/'config.json').is_file():
        bank={}
        for v in dict.fromkeys([vbase,plan[k]['variant'],'locked','refined','templates','cloth_edge','overnight_surface','sequence']):
            f=path(k,v)
            if f.exists():
                xx=np.load(f)['local'];bank[v]=(xx,fk(xx,prior['parents'],world))
        recipe=[];corn=tables[k].get('corners');eq=ConvexHull(np.array(corn)[:,:2]).equations if corn else None
        for j,e in enumerate(row['windows']):
            s=e['side'][0].upper();wr=names.index(s+'_Hand');sk=skins[s];a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'))
            js=[names.index(s+'_'+d+str(l)) for d in DIGITS for l in (1,2,3)]
            target=target_for(geo,e,z);T=material(geo,e,z);ref=(a+b)//2;tree,M=target(ref);G=fk(x,prior['parents'],world);W=G[:,wr];mode=response(k,e);grip=plan[k]['events'][j]['grip'];opts=[]
            sample=np.unique(np.linspace(a,b-1,min(7,b-a)).astype(int))
            app=np.unique(np.linspace(a,b-1,min(13,b-a)).astype(int))
            sh=names.index(s+'_Upperarm');el=names.index(s+'_Forearm');reach=np.linalg.norm(G[:,el,:3,3]-G[:,sh,:3,3],axis=1)+np.linalg.norm(W[:,:3,3]-G[:,el,:3,3],axis=1)
            for donor,(xx,g) in bank.items():
                for f in sample:
                    g0=g[f];original=sk.points(g0);tm=np.linalg.solve(T[f],g0[wr]);relpts=(original*.001-g0[wr,:3,3])@g0[wr,:3,:3]
                    if crossings(original,sk,g0,s):continue
                    roots=[names.index(s+'_'+d+'1') for d in DIGITS[1:]]
                    direction=unit(g0[roots[-1],:3,3]-g0[roots[0],:3,3]);tips=np.stack([original[ip].mean(0) for ip in sk.tip[1:]])
                    order=np.min(np.diff(tips,axis=0)@direction)
                    for delta in (np.zeros(3),*[u*v for u in np.r_[np.eye(3),-np.eye(3)] for v in (.002,.005)]):
                        loc=tm.copy();loc[:3,3]+=delta;W1=T[ref]@loc;vertices=(relpts@W1[:3,:3].T+W1[:3,3])*1000
                        cost=test_pose(vertices,sk,tree,M,mode,grip)+4*max(0,4-order)**2
                        wrists=T[app]@loc;over=np.maximum(0,np.linalg.norm(wrists[:,:3,3]-G[app,sh,:3,3],axis=1)-reach[app])*1000
                        cost+=2.8*over.max()**2+.0005*np.max(np.linalg.norm((wrists[:,:3,3]-W[app,:3,3])*1000,axis=1))**2
                        if eq is not None:
                            vtx=relpts[None]@wrists[:,:3,:3].transpose(0,2,1)+wrists[:,None,:3,3]
                            depth=np.minimum(-(vtx[:,:,:2]@eq[:,:2].T+eq[:,2]).max(2),np.median(np.asarray(corn)[:,2])-vtx[:,:,2])
                            cost+=35*max(0,1000*depth.max()-1.5)**2
                        opts.append((cost,donor,int(f),loc,xx[f,js,:3,:3]))
            if not opts:continue
            cost,donor,f,loc,rot=min(opts,key=lambda v:v[0])
            desired=T@loc;D=np.linalg.solve(W,desired);D[:a]=D[a];D[b:]=D[b-1]
            weight=ease((fr-a+28)/28)*ease((b+25-fr)/26)
            for ix,other in enumerate(row['windows']):
                if ix==j or other['side'][0].upper()!=s:continue
                a0=other.get('start',other.get('begin'));b0=other.get('end_exclusive',other.get('end'))
                if a0<b and a<b0:
                    # Overlapping holds on the same object should use one continuous wrist path.
                    if e.get('object')==other.get('object') and a0<=a and b0>=b:weight[:]=0
                else:weight[a0:b0]=0
            new=W.copy();new[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(D[:,:3,:3]).as_rotvec()*weight[:,None]).as_matrix()
            new[:,:3,3]+=(W[:,:3,:3]@(D[:,:3,3]*weight[:,None])[:,:,None])[:,:,0];realize(x,G,s,new);fingers(x,js,rot,weight)
            recipe.append(dict(event=j,donor=donor,frame=f,material_wrist=loc.tolist(),score=float(cost),donor_sha256=sha(path(k,donor))))
        np.savez_compressed(out/'worker.npz',**dict(z,local=x))
        (out/'config.json').write_text(json.dumps(dict(source=row,material_events=recipe,parent=vbase,event_policy=plan[k]['events'],source_sha256=sha(src),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__)),ensure_ascii=False))
    evaluate(k,variant);assess((variant,k));print(k,check(k,variant),flush=True)
def safe(k):
    try:fit(k)
    except Exception:(HERE/(k+'.material-error')).write_text(traceback.format_exc());print('failed',k,flush=True)
if __name__=='__main__':
    keys=[k for k,r in plan.items() if not r['freeze']]
    keys.sort(key=lambda k:not bool(ledger[k]['unresolved']))
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe,keys))
