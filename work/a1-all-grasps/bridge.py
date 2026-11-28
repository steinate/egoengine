"""Bridge short unsupported intervals in material coordinates and clear the idle hand."""
from trajectory import *
from scipy.spatial.transform import Slerp

def solve(k):
    output=os.environ.get('GRIP_BRIDGE_OUTPUT','bridge')
    extra=('bridge','clavicle','cloth_edge') if output!='bridge' else ()
    variants=[v for v in (('locked','after','refined','polished','finalfit','trajectory','sequence','templates','axial','recombined')+extra) if (folder/v/(k+'.json')).is_file() and (folder/'gates'/v/(k+'.json')).is_file()]
    if not variants or any(not check(k,v) for v in ['before',*variants]):return
    def rank(v):
        c=read(folder/v/(k+'.json'));g=read(folder/'gates'/v/(k+'.json'))
        return (any(c['cross'].values()),len(check(k,v)),sum(len(getbad(e)) for e in c['events'])+sum(count(t) for t in g['table'].values())+sum(count(e['penetration']) for e in g['events'])+g['joints']['frames'])
    v=min(variants,key=rank);row=specs[k];base=folder/('candidate' if v=='after' else v)/k;z=dict(np.load(base/'worker.npz'));x=z['local'].copy()
    report=read(folder/v/(k+'.json'));gt=read(folder/'gates'/v/(k+'.json'));geo=Geometry(run,dict(row['input'],key=k));recipe=[]
    for side,sk in skins.items():
        wrist=names.index(side+'_Hand');js=[names.index(side+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)]
        active=np.zeros(len(x),bool)
        for ev in report['events']:
            if ev['side']!=side:continue
            a,b=ev['start'],ev['end'];e=row['windows'][ev['index']];active[a:b]=True
            if 'vertex' in e:continue
            sc,inv=surface(geo,e)
            if sc is None:continue
            g=fk(x,prior['parents'],z['world_transform']);W=g[:,wrist].copy();rel=inv@W;T=np.linalg.inv(inv)
            bad=np.zeros(len(x),bool);bad[getbad(ev)]=True
            for lo,hi in gt['events'][ev['index']]['penetration']:bad[max(a,lo):min(b,hi+1)]=True
            good=np.flatnonzero(~bad & (np.arange(len(x))>=a)&(np.arange(len(x))<b))
            if not len(good):continue
            for lo,hi in spans(bad):
                if hi-lo>=75:continue
                left=good[good<lo];right=good[good>hi]
                if not len(left) and not len(right):continue
                u=int(left[-1] if len(left) else right[0]);w=int(right[0] if len(right) else left[-1])
                f=np.arange(lo,hi+1);qq=ease((f-u)/max(w-u,1)) if u!=w else np.zeros(len(f))
                globalrel=np.repeat(rel[u][None],len(f),0);globalrel[:,:3,3]+=qq[:,None]*(rel[w,:3,3]-rel[u,:3,3]);globalrel[:,:3,:3]=rel[u,:3,:3]@R.from_rotvec(qq[:,None]*R.from_matrix(rel[u,:3,:3].T@rel[w,:3,:3]).as_rotvec()).as_matrix()
                W[f]=T[f]@globalrel
                rot0=x[u,js,:3,:3];rot1=x[w,js,:3,:3];rv=R.from_matrix(rot0.transpose(0,2,1)@rot1).as_rotvec()
                x[f[:,None],js,:3,:3]=rot0@R.from_rotvec((qq[:,None,None]*rv).reshape(-1,3)).as_matrix().reshape(len(f),len(js),3,3)
                recipe.append([side,ev['index'],lo,hi,u,w])
            realize(x,g,side,W)
        corners=tables[k].get('corners')
        if corners and gt['table'].get(side):
            g=fk(x,prior['parents'],z['world_transform']);W=g[:,wrist].copy();cs=np.array(corners);eq=ConvexHull(cs[:,:2]).equations
            depth=[]
            for gg in g:
                pts=sk.points(gg)*.001
                depth.append(max(0,np.minimum(-(pts[:,:2]@eq[:,:2].T+eq[:,2]).max(1),np.median(cs[:,2])-pts[:,2]).max()+.002))
            shift=gaussian_filter1d(maximum_filter1d(np.asarray(depth),7),1.25)*(1-maximum_filter1d(active.astype(float),9))
            W[:,2,3]+=shift;realize(x,g,side,W)
        for j in [names.index(side+'_'+q) for q in ('Clavicle','Upperarm','Forearm','Hand')]+js:
            rest=prior['rest'][j,:3,:3];rv=R.from_matrix(rest.T@x[:,j,:3,:3]).as_rotvec();len0=np.linalg.norm(rv,axis=1);cap=np.deg2rad(limits(names[j])[0]-.12)
            x[:,j,:3,:3]=rest@R.from_rotvec(rv*np.minimum(1.,cap/np.maximum(1.e-10,len0))[:,None]).as_matrix()
    o=folder/output/k;o.mkdir(parents=True,exist_ok=True);np.savez_compressed(o/'worker.npz',**dict(z,local=x));cfg=dict(parent=v,source=sha(base/'worker.npz'),material_intervals=recipe,worker_sha256=sha(o/'worker.npz'),solver_sha256=sha(__file__))
    (o/'config.json').write_text(json.dumps(cfg));print(k,len(recipe),flush=True)
def safe(k):
    try:solve(k)
    except Exception:traceback.print_exc()
if __name__=='__main__':
    from gate import spans
    with ProcessPoolExecutor(6) as p:list(p.map(safe,args or list(specs)))
