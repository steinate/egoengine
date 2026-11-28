"""Route approach and withdrawal around the source cup and rack, preserving the exact loaded contact sequence."""
from qualification import *
from whole_scene import inspect
from parts import audit_part
from lock import realize,R,ease
from scipy.ndimage import maximum_filter1d,gaussian_filter1d
V='overnight_exterior'
def solve(k,parent):
    row=specs[k];e=row['windows'][0];s=e['side'][0].upper();sk=skins[s];z=dict(np.load(worker_path(k,parent)));x=z['local'].copy();n=len(x);g=fk(x,prior['parents'],z['world_transform'])
    meta=read(HERE/'scene'/parent/(k+'.json'));bad=np.zeros(n,bool)
    for art in meta['parts']:
        if art['side']==s:
            for l,h in art['over4']:bad[l:h+1]=True
    a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));held=np.zeros(n,bool);held[a:b]=True
    bad[held]=False
    if not bad.any():return
    geo=Geometry(run,dict(row['input'],key=k));m=[target_for(geo,ee,z) for ee in [e,dict(e,object='oo3d_object2')]]
    nearby=np.flatnonzero(maximum_filter1d(bad.astype(int),55)&~held)
    directions=unit(np.r_[np.eye(3),-np.eye(3),np.random.default_rng(188).normal(size=(20,3))]);candidates=np.concatenate([np.zeros((1,3)),*(d*directions for d in (.002,.005,.009,.014,.020,.032,.046))])
    W=g[:,names.index(s+'_Hand')];D=np.linalg.norm((candidates[:,None]-candidates[None])*1000,axis=2)**2
    costs=np.zeros((n,len(candidates)));costs[:,1:]=1e10;ids=np.unique(np.r_[np.arange(0,len(sk.coef),5),np.concatenate([i[::2] for i in sk.tip])])
    for f in nearby:
        P=sk.points(g[f])[ids]*.001;pp=P[None]+candidates[:,None];scores=.014*np.sum((candidates*1000)**2,axis=1)
        for target in m:
            tree,M=target(f);pts=pp@M[:3,:3].T+M[:3,3];dist=tree.compute_signed_distance(tensor(pts.reshape(-1,3)),nthreads=2,nsamples=3).numpy().reshape(pp.shape[:2]);deep=np.maximum(0, .0007-dist.min(1))*1000
            scores+=45*deep**2
        costs[f]=scores
    prev=costs[0];links=[]
    for rowcost in costs[1:]:
        score=prev[:,None]+1.1*D;ix=score.argmin(0);prev=score[ix,np.arange(len(ix))]+rowcost;links.append(ix)
    path=[prev.argmin()]
    for ix in links[::-1]:path.append(ix[path[-1]])
    offs=candidates[path[::-1]];smooth=gaussian_filter1d(offs,1.5,axis=0)
    # Match exactly zero displacement and slope before a fixed grip and after release.
    bound=np.minimum(ease((a-np.arange(n))/4)+ease((np.arange(n)-b+1)/4),1.);smooth*=bound[:,None]
    dest=W.copy();dest[:,:3,3]+=smooth;realize(x,g,s,dest)
    d=folder/V/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x));(d/'config.json').write_text(json.dumps(dict(key=k,parent=parent,parent_sha256=sha(worker_path(k,parent)),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),unloaded_offset_m=smooth.round(8).tolist())))
    evaluate(k,V);assess((V,k));audit_part((k,V));inspect(k,V);q=summarize(k,V);print(k,q['geometry_reasons'],q['world_accel_p99'],flush=True)
if __name__=='__main__':
    solve('hang_the_cup_on_rack_right_arm','overnight_handle_reach')
