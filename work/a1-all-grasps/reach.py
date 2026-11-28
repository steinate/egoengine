"""Engage the collarbone for recorded lifts that extend beyond the resting arm span."""
from bridge import *
from gate import spans
def solve_reach(k):
    row=specs[k];variants=[v for v in ('axial','clavicle','bridge','endpoints','trajectory','sequence','recombined','refined','locked') if (folder/v/(k+'.json')).is_file() and (folder/'gates'/v/(k+'.json')).is_file()]
    if not variants or any(not check(k,v) for v in ['before',*variants]):return
    def rank(v):
        c=read(folder/v/(k+'.json'));g=read(folder/'gates'/v/(k+'.json'));return (any(c['cross'].values()),len(check(k,v)),sum(len(getbad(e)) for e in c['events'])+sum(count(e['penetration']) for e in g['events'])+.8*sum(count(t) for t in g['table'].values())+g['joints']['frames'])
    v=min(variants,key=rank);c=read(folder/v/(k+'.json'));z=dict(np.load(folder/v/k/'worker.npz'));x=z['local'].copy();geo=Geometry(run,dict(row['input'],key=k));rec=[]
    for ev in c['events']:
        bad=getbad(ev);e=row['windows'][ev['index']];a,b=ev['start'],ev['end'];s=ev['side']
        if not bad or 'vertex' in e:continue
        sc,inv=surface(geo,e)
        if sc is None:continue
        g=fk(x,prior['parents'],z['world_transform']);cl,sh,el,w=[names.index(s+'_'+tag) for tag in ('Clavicle','Upperarm','Forearm','Hand')];js=[names.index(s+'_'+d+str(i)) for d in DIGITS for i in (1,2,3)];W=g[:,w].copy();rel=inv@W;fr=np.arange(len(W))
        good=np.setdiff1d(np.arange(a,b),bad)
        if not len(good):continue
        for lo,hi in spans(np.isin(fr,bad)):
            l=good[good<lo];r=good[good>hi];i=int(l[-1] if len(l) else r[0]);j=int(r[0] if len(r) else l[-1]);ix=np.arange(lo,hi+1)
            t=ease((ix-i)/max(j-i,1)) if j!=i else np.zeros(len(ix))
            dst=np.repeat(rel[i][None],len(ix),0);dst[:,:3,:3]=rel[i,:3,:3]@R.from_rotvec(R.from_matrix(rel[i,:3,:3].T@rel[j,:3,:3]).as_rotvec()*t[:,None]).as_matrix();dst[:,:3,3]+=(rel[j,:3,3]-rel[i,:3,3])*t[:,None];W[ix]=np.linalg.inv(inv[ix])@dst
            rr=x[i,js,:3,:3];rr1=x[j,js,:3,:3];x[ix[:,None],js,:3,:3]=rr@R.from_rotvec((R.from_matrix(rr.transpose(0,2,1)@rr1).as_rotvec()*t[:,None,None]).reshape(-1,3)).as_matrix().reshape(len(ix),len(js),3,3)
        F,S,E,O=[g[:,b0,:3,3] for b0 in [cl,sh,el,w]];span=np.linalg.norm(E-S,axis=1)+np.linalg.norm(O-E,axis=1);tar=W[:,:3,3]
        # Use the smallest measured collarbone protraction that puts the wrist in range.
        u=S-F;t=tar-F;axis=unit(np.cross(u,t));aa=np.arccos(np.clip((unit(u)*unit(t)).sum(1),-1,1));maxangle=np.minimum(aa,np.deg2rad(28))
        angles=np.zeros(len(W));need=np.linalg.norm(tar-S,axis=1)>span-.001
        for alpha in np.arange(1,61)/60:
            rot=R.from_rotvec(axis*(alpha*maxangle)[:,None]).as_matrix();newS=F+(rot@u[:,:,None])[:,:,0];angles[need]=alpha*maxangle[need];need&=np.linalg.norm(tar-newS,axis=1)>span-.001
        ang=np.maximum(angles,gaussian_filter1d(maximum_filter1d(angles,5),1));Q=R.from_rotvec(axis*ang[:,None]).as_matrix();x[:,cl,:3,:3]=g[:,prior['parents'][cl],:3,:3].transpose(0,2,1)@Q@g[:,cl,:3,:3]
        g2=fk(x,prior['parents'],z['world_transform']);realize(x,g2,s,W);rec.append(dict(event=ev['index'],deg=np.rad2deg(ang).tolist(),intervals=spans(np.isin(fr,bad))))
    out=folder/'reach'/k;out.mkdir(parents=True,exist_ok=True);np.savez_compressed(out/'worker.npz',**dict(z,local=x));(out/'config.json').write_text(json.dumps(dict(parent=v,events=rec,source_sha256=sha(folder/v/k/'worker.npz'),worker_sha256=sha(out/'worker.npz'),solver_sha256=sha(__file__))));print(k,flush=True)
def safe_reach(k):
    try:solve_reach(k)
    except Exception:traceback.print_exc()
if __name__=='__main__':
    with ProcessPoolExecutor(6) as pool:list(pool.map(safe_reach,args or list(specs)))
