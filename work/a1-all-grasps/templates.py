"""Register native Worker grasp templates to opposed CAD patches in the recorded contact neighborhood."""
from trajectory import *
sys.path.insert(0,str(folder))
from refine import fit_patch
from functools import lru_cache
from scipy.spatial.distance import cdist
from audit import DIGITS
from scipy.spatial import cKDTree
@lru_cache(None)
def library(side):
    choices=[('pour_water',''),('pour_Baijiu',''),('pour_redwine',''),('insert_the_flower_in_vase',''),('hang_the_cup_on_rack',''),('open_the_microwave',''),('rotate_the_left_hearth','_clockwise')]
    lib=[];sk=skins[side];wr=names.index(side+'_Hand');js=[names.index(side+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
    for stem,suffix in choices:
        k=stem+('_left_arm' if side=='L' else '_right_arm')+suffix
        if k not in specs:continue
        row=specs[k];src=Path(row['input']['worker']) if k.startswith('pour_') else folder/'locked'/k/'worker.npz'
        zz=np.load(src);e=row['windows'][0];a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));f=(a+b)//2;local=zz['local'][f]
        G=fk(local[None],prior['parents'],zz['world_transform'])[0];p=sk.points(G)
        if crossings(p,sk,G,side):continue
        wrist=G[wr];p=(p-wrist[:3,3]*1000)@wrist[:3,:3]
        lib.append((k,p,local[js,:3,:3].copy()))
    return lib

def patch_candidates(tree,M,P,sk,mode):
    tips=np.stack([P[t].mean(0) for t in sk.tip]);mid=(tips[0]+tips[1])/2
    directions=unit(np.random.default_rng(24).normal(size=(90,3)))
    pp=np.concatenate([mid[None],tips,*(mid+directions*d for d in [9,22,43,68])])
    v=pp*.001@M[:3,:3].T+M[:3,3];q=tree.compute_closest_points(tensor(v),nthreads=1);p=q['points'].numpy();n=q['primitive_normals'].numpy()
    n*=np.where(((v-p)*n).sum(1,keepdims=True)<0,-1,1)
    p=(p-M[:3,3])@M[:3,:3]*1000;n=n@M[:3,:3]
    u=p[None]-p[:,None];length=np.linalg.norm(u,axis=2);u/=np.maximum(.00001,length[:,:,None])
    yes=(length>1.5)&(length<90)&(n@n.T<-.40)&((u*n[:,None]).sum(2)<-.22)&((u*n[None]).sum(2)>.22)
    if mode=='push':
        return [(p[i],p[i]+15*n[i],n[i],-n[i]) for i in np.argsort(np.linalg.norm(p-tips[1],axis=1))[::8][:12]]
    if mode=='cloth pinch':
        ii=np.argsort(np.linalg.norm(p-mid,axis=1))[::6][:12];return [(p[i],p[i],n[i],-n[i]) for i in ii]
    i,j=np.where(yes)
    if len(i)==0:return []
    dist=np.linalg.norm(p[i]-tips[0],axis=1)+np.linalg.norm(p[j]-tips[1],axis=1)+.32*np.linalg.norm((p[i]+p[j])/2-mid,axis=1)
    used=set();out=[]
    for u in dist.argsort():
        key=tuple(np.rint(np.r_[p[i[u]],p[j[u]]]/8).astype(int))
        if key in used:continue
        out.append((p[i[u]],p[j[u]],n[i[u]],n[j[u]]));used.add(key)
        if len(out)>=22:break
    return out

def build_one(k):
    output=os.environ.get('GRIP_TEMPLATE_OUTPUT','templates')
    extra=('templates','axial','recombined','bridge','clavicle','endpoints','reach') if output!='templates' else ()
    variants=[v for v in (('before','after','locked','refined','polished','finalfit','trajectory','sequence')+extra) if (folder/'gates'/v/(k+'.json')).exists() and (folder/v/(k+'.json')).exists()]
    if any(not check(k,v) for v in variants):return
    v=min((q for q in variants if q!='before'),key=lambda q:rate(k,q));base=folder/('candidate' if v=='after' else v)/k;row=specs[k];z=dict(np.load(base/'worker.npz'))
    x=z['local'].copy();cfg=read(base/'config.json');N=len(x);fr=np.arange(N);geo=Geometry(run,dict(row['input'],key=k));report=read(folder/v/(k+'.json'));gate=read(folder/'gates'/v/(k+'.json'));recipe=[]
    for index,e in enumerate(row['windows']):
        mode=response(k,e);s=e['side'][0].upper();sk=skins[s];wr=names.index(s+'_Hand');js=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
        ev=next(ev for ev in report['events'] if ev['index']==index);a=ev['start'];b=ev['end'];f=(a+b)//2
        failures=getbad(ev);over=gate['events'][index]['penetration'];badtable=any(h>=a and l<b for l,h in gate['table'].get(s,[]))
        if not failures and not badtable and not any(h>=a for l,h in over):continue
        if mode=='cloth pinch':continue # A rigid material transport is inappropriate for a changing cloth normal.
        sc,inv=surface(geo,e)
        if sc is None and output=='affinefit':
            tri,T0=inv;T0=T0.copy();initial=T0[0,:3,:3].copy();points=tri.reshape(-1,3)@initial.T
            lin=T0[:,:3,:3]@np.linalg.inv(initial);u,sv,vh=np.linalg.svd(lin)
            if abs(sv-1).max()>.04:continue
            T0[:,:3,:3]=u@vh;sc=objtree(points,np.arange(len(points)).reshape(-1,3));inv=np.linalg.inv(T0)
        if sc is None:continue
        T=np.linalg.inv(inv);M=inv[f];g=fk(x,prior['parents'],z['world_transform']);W=g[:,wr].copy();P=sk.points(g[f]);cand=patch_candidates(sc,M,P,sk,mode)
        if not cand:continue
        small=np.unique(np.r_[np.arange(0,len(P),12),np.concatenate([t[::4] for t in sk.tip])]);pix=[np.flatnonzero(np.isin(small,t)) for t in sk.tip]
        options=[];corn=tables[k].get('corners');eq=ConvexHull(np.array(corn)[:,:2]).equations if corn else None
        for exemplar,local,rot in library(s):
            world=local@W[f,:3,:3].T;stacks=[];params=[]
            for p,q,na,nb in cand:
                thumb=world[sk.tip[0]];digit=world[sk.tip[1]];da=thumb.mean(0);db=digit.mean(0);ax=unit(db-da);axis0=unit(q+1.2*nb-p-1.2*na)
                if mode=='push':axis0=ax
                Q0=turn(ax,axis0)
                for roll in (0,-32,32,-65,65):
                    RR=R.from_rotvec(axis0*np.deg2rad(roll)).as_matrix()@Q0
                    # Match the near skin of each contact pad, not its bone center.
                    aa=thumb@RR.T;bb=digit@RR.T
                    ac=aa[np.argsort(aa@na)[:5]].mean(0);bc=bb[np.argsort(bb@nb)[:5]].mean(0)
                    shift=(p+1.2*na+q+1.2*nb-ac-bc)/2 if mode!='push' else p+1.2*na-bc
                    pos=world[small]@RR.T+shift;stacks.append(pos);params.append((exemplar,RR,shift,rot))
            if not stacks:continue
            V=np.stack(stacks);obj=V*.001@M[:3,:3].T+M[:3,3]
            r=sc.compute_closest_points(tensor(obj.reshape(-1,3)),nthreads=1);pt=r['points'].numpy().reshape(V.shape);ds=np.linalg.norm(obj-pt,axis=2)*1000
            norms=r['primitive_normals'].numpy().reshape(V.shape);norms*=np.where(((obj-pt)*norms).sum(2,keepdims=True)<0,-1,1);ii=np.arange(len(V))
            normals=[];gaps=[]
            for ids in pix:
                kk=ids[ds[:,ids].argmin(1)];normals.append(norms[ii,kk]);gaps.append(np.partition(ds[:,ids],min(2,len(ids)-1),axis=1)[:,min(2,len(ids)-1)])
            nn=np.stack(normals,1);gap=np.stack(gaps,1);dot=(nn[:,:1]*nn[:,1:]).sum(2)
            metric=(gap[:,0]**2+np.min(gap[:,1:]**2+120*np.maximum(0,dot+.5)**2,axis=1)) if mode!='push' else gap.min(1)**2
            sd=sc.compute_signed_distance(tensor(obj.reshape(-1,3)),nthreads=1,nsamples=3).numpy().reshape(ds.shape);metric+=40*np.maximum(0,-sd.min(1)*1000-1)**2
            if eq is not None:
                inside=-(V[:,:,:2]*.001@eq[:,:2].T+eq[:,2]).max(2)*1000
                metric+=30*np.maximum(0,np.minimum(inside,np.median(np.array(corn)[:,2])*1000-V[:,:,2]).max(1)-1)**2
            for i,(_,RR,shift,rot) in enumerate(params):
                metric[i]+=.35*(np.linalg.norm(shift-W[f,:3,3]*1000)/10)**2+6*R.from_matrix(RR).magnitude()**2
            for i in metric.argsort()[:3]:options.append((float(metric[i]),*params[i],local))
        if not options:continue
        best=None
        for initial,ex,RR,shift,rot,local in sorted(options,key=lambda x:x[0])[:9]:
            points=local@W[f,:3,:3].T@RR.T+shift
            for polished in (False,True):
                if polished:pp,Q,org,off=fit_patch(sc,M,points,sk,mode)
                else:pp,Q,org,off=points,np.eye(3),np.zeros(3),np.zeros(3)
                ct,pa,gap=contact(pp,sk,sc,M,mode)
                if (not pa if mode=='push' else not ct):continue
                sd=sc.compute_signed_distance(tensor(pp*.001@M[:3,:3].T+M[:3,3]),nthreads=1,nsamples=3).numpy()
                wk=W[f].copy();wk[:3,:3]=Q@RR@W[f,:3,:3];wk[:3,3]=((shift-org)@Q.T+org+off)*.001
                rel=M@wk;desired=T[a:b]@rel;dis=np.linalg.norm(desired[:,:3,3]-W[a:b,:3,3],axis=1)
                angle=R.from_matrix(desired[:,:3,:3].transpose(0,2,1)@W[a:b,:3,:3]).magnitude()
                # Penalize working-range and table violations over the whole hold.
                kk=np.linspace(a,b-1,min(b-a,28)).astype(int);step=T[kk]@M;vm=pp[None]*.001@step[:,:3,:3].transpose(0,2,1)+step[:,None,:3,3]
                table=0 if eq is None else max(0,np.minimum(-(vm[:,:,:2]@eq[:,:2].T+eq[:,2]).max(2),np.median(np.array(corn)[:,2])-vm[:,:,2]).max()*1000)
                cost=.025*initial+8*max(0,-sd.min()*1000-1)**2+5*max(0,table-2)**2+20*dis.max()+10*angle.max()+gap
                if best is None or cost<best[0]:best=cost,ex,rel,rot,table
        if best is None:continue
        cost,ex,rel,rot,table=best;desired=T@rel;D=np.linalg.inv(W)@desired;D[:a]=D[a];D[b:]=D[b-1];weight=ease((fr-a+28)/28)*ease((b+27-fr)/28)
        for j,peer in enumerate(row['windows']):
            if j!=index and peer['side'][0].upper()==s:weight[peer.get('start',peer.get('begin')):peer.get('end_exclusive',peer.get('end'))]=0
        new=W.copy();new[:,:3,:3]=W[:,:3,:3]@R.from_rotvec(R.from_matrix(D[:,:3,:3]).as_rotvec()*weight[:,None]).as_matrix()
        new[:,:3,3]+=(W[:,:3,:3]@(D[:,:3,3]*weight[:,None])[:,:,None])[:,:,0]
        realize(x,g,s,new);fingers(x,js,rot,weight);recipe.append(dict(index=index,template=ex,material_wrist=rel.tolist(),table_peak_mm=table))
    out=folder/output/k;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x))
    cfg.update(template_grips=recipe,template_parent=v,template_code_sha256=sha(__file__),worker_sha256=sha(out/'worker.npz'));(out/'config.json').write_text(json.dumps(cfg,ensure_ascii=False));print(k,len(recipe),flush=True)
def safe_template(k):
    try:build_one(k)
    except Exception:traceback.print_exc()
if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:list(pool.map(safe_template,args or [k for k in specs if not k.startswith('pour_')]))
