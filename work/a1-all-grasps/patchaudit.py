"""Check every coherent fingertip contact patch when a single witness is ambiguous."""
from review import *
def patches(P,sk,sc,M,cloth):
    ids=np.concatenate(sk.tip);p=P[ids]*.001@M[:3,:3].T+M[:3,3]
    result=sc.compute_closest_points(tensor(p),nthreads=1);q=result['points'].numpy();nr=result['primitive_normals'].numpy()
    diff=p-q;dist=np.linalg.norm(diff,axis=1);nr*=np.where((diff*nr).sum(1,keepdims=True)<0,-1,1)
    near=(dist<=.0035)&(dist>.00005)
    if not cloth and near.any():near[near]=sc.compute_signed_distance(tensor(p[near]),nthreads=1,nsamples=3).numpy()>=-.00075
    result=[];begin=0
    for t in sk.tip:
        end=begin+len(t);keep=np.flatnonzero(near[begin:end])+begin;begin=end
        if len(keep)<3:result.append([]);continue
        v=q[keep];n=nr[keep];dd=np.linalg.norm(v[:,None]-v[None],axis=2);adj=(dd<=.012)&(n@n.T>.7)
        # Each witness needs two more members on that face and a nonzero patch span.
        use=(adj.sum(1)>=3)&((dd*adj).max(1)>.0015)
        result.append(keep[use])
    if not len(result[0]):return False
    ia=result[0]
    for ib in result[1:]:
        if not len(ib):continue
        ab=q[ib][None]-q[ia][:,None];length=np.linalg.norm(ab,axis=2)
        u=ab/np.maximum(1.e-9,length[:,:,None]);cos=nr[ia]@nr[ib].T
        if cloth:
            if ((cos<-.5)&(length<.018)&(((p[ia][:,None]-p[ib][None])*nr[ia][:,None]).sum(2)>.0007)).any():return True
        elif ((cos<-.30)&(length>.002)&(length<.10)&((u*nr[ia][:,None]).sum(2)<-.1)&((u*nr[ib][None]).sum(2)>.1)).any():return True
    return False
def assess(job):
    v,k=job;p=folder/v/(k+'.json')
    if not p.exists():return
    c=read(p)
    if c.get('multi_patch_checked'):return
    r=specs[k];src=Path(r['input']['worker']) if v=='before' else folder/('candidate' if v=='after' else v)/k/'worker.npz'
    assert sha(src)==c['sha256'];z=np.load(src);g=fk(z['local'],prior['parents'],z['world_transform']);geo=Geometry(run,dict(r['input'],key=k))
    for ev in c['events']:
        missing=ev.get('missing_opposition',[])
        if not missing or ev['action']=='push':continue
        e=r['windows'][ev['index']];target=target_for(geo,e,z);sk=skins[ev['side']];keep=[]
        for f in missing:
            sc,M=target(f)
            if not patches(sk.points(g[f]),sk,sc,M,ev['action']=='cloth pinch'):keep.append(f)
        ev['single_witness_misses']=len(missing);ev['missing_opposition']=keep
    c['multi_patch_checked']=True
    tmp=p.with_suffix('.review-temp');tmp.write_text(json.dumps(c,separators=(',',':')));tmp.replace(p)
def safe(job):
    try:assess(job)
    except Exception:traceback.print_exc()
if __name__=='__main__':
    versions=args or ['before','locked','after','refined','polished','finalfit','trajectory','anchor']
    with ProcessPoolExecutor(8) as pool:list(pool.map(safe,[(v,k) for k in specs for v in versions]))
