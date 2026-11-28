"""Route unloaded palms around the registered cabinet and its moving panel with fixed contact endpoints."""
from qualification import *
from appliance import shell,audit
from body_path import realize,ease
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.spatial import ConvexHull
V='overnight_door_escape'
def solve(k):
    if plan[k]['freeze'] or plan[k]['variant'] in ('registered_drawer','outward_push'):return
    row=specs[k];evs=row['windows']
    if not ('microwave' in k or 'storagefurniture' in k):return
    body,M=shell(k);opts=[]
    for f in (HERE/'scores').glob('*/'+k+'.json'):
        q=read(f);v=q['variant']
        if v==V or not q.get('gate'):continue
        conflicts=[flag for flag in q['geometry_reasons'] if flag not in ('穿过目标表面','穿过桌面')]
        if conflicts:continue
        laps=q['gate']['events'];touch=0;out=0
        for e,r in zip(evs,laps):
            a,b=e.get('start',e.get('begin')),e.get('end_exclusive',e.get('end'))
            for i,j in r['penetration']:
                touch+=max(0,min(b,j+1)-max(a,i));out+=j-i+1
        if touch>15:continue
        srcq=HERE/'appliance'/v/(k+'.json');stats=read(srcq) if srcq.exists() else {}
        issue=out+sum(sum(j-i+1 for i,j in side['hand_shell']) for side in stats.get('sides',{}).values())+sum(int(e.get('peak_mm',0)>8) for e in laps)
        if issue==0:continue
        opts.append((touch*100+.06*issue+max(q['world_accel_p99'].values()),v))
    if not opts:return
    _,parent=min(opts);src=worker_path(k,parent);z=dict(np.load(src));x=z['local'].copy();gg=fk(x,prior['parents'],z['world_transform']);n=len(gg);geo=Geometry(run,dict(row['input'],key=k));cfg={}
    corners=np.asarray(tables[k]['corners']);eq=ConvexHull(corners[:,:2]).equations;top=float(np.median(corners[:,2]));rng=np.random.default_rng(431)
    dirs=unit(np.r_[np.eye(3),-np.eye(3),rng.normal(size=(28,3))]);off=np.concatenate([np.zeros((1,3)),*(dirs*t for t in (.008,.018,.032,.053,.08,.115,.15))])
    dist=np.linalg.norm((off[:,None]-off[None])*1000,axis=2)**2
    for s in 'LR':
        events=[e for e in evs if e['side'][0].upper()==s]
        if not events:continue
        sk=skins[s];w=names.index(s+'_Hand');W=gg[:,w];held=np.zeros(n,bool);targets=[target_for(geo,e,z) for e in events]
        for e in events:held[e.get('start',e.get('begin')):e.get('end_exclusive',e.get('end'))]=True
        ids=np.unique(np.r_[np.arange(len(sk.coef))[::10],np.concatenate([d[::7] for d in sk.tip])]);P=np.stack([sk.points(G)[ids]*.001 for G in gg])
        def losses(f,shift):
            pts=P[f][None]+shift[:,None];loss=np.zeros(len(shift))
            for sc,xf in [(body,M[f])]+[t(f) for t in targets]:
                vv=pts@xf[:3,:3].T+xf[:3,3];sd=sc.compute_signed_distance(tensor(vv.reshape(-1,3)),nthreads=2,nsamples=3).numpy().reshape(vv.shape[:2])
                loss+=np.maximum(0,1.-sd.min(1)*1000)**2
            interior=(pts[...,:2]@eq[:,:2].T+eq[:,2]).max(-1);under=np.minimum(-interior,top-pts[...,2]).max(1)*1000
            return loss+np.maximum(0,under+.6)**2
        fr=np.arange(n);cost0=np.array([0 if held[t] else losses(t,off[:1])[0] for t in fr]);active=maximum_filter1d((cost0>4).astype(int),37).astype(bool)&~held
        if not active.any():continue
        C=np.full((n,len(off)),1e10);C[:,0]=0
        for t in np.flatnonzero(active):C[t]=losses(t,off)*28+.012*np.sum((off*1000)**2,axis=1)
        prev=C[0];path=[]
        for cc in C[1:]:
            val=prev[:,None]+.9*dist;ix=val.argmin(0);prev=val[ix,np.arange(len(ix))]+cc;path.append(ix)
        chosen=[prev.argmin()]
        for i in path[::-1]:chosen.append(i[chosen[-1]])
        displ=gaussian_filter1d(off[chosen[::-1]],1.3,axis=0)
        for e in events:
            a,b=e.get('start',e.get('begin')),e.get('end_exclusive',e.get('end'))
            displ*=(ease((a-fr)/4)+ease((fr-b+1)/4))[:,None]
        dest=W.copy();dest[:,:3,3]+=displ;realize(x,gg,s,dest);cfg[s]=displ.round(8).tolist()
    if not cfg:return
    d=folder/V/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x))
    rec=dict(parent=parent,parent_sha256=sha(src),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),unloaded_wrist_offsets_m=cfg)
    if parent=='overnight_drawer_press':rec['fit']=read(src.with_name('config.json'))['fit']
    (d/'config.json').write_text(json.dumps(rec));evaluate(k,V);assess((V,k));audit(k,V);q=summarize(k,V);print(k,parent,q['geometry_reasons'],q['world_accel_p99'],flush=True)
def safe(k):
    try:solve(k)
    except Exception:(HERE/(k+'.escape-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe,plan))
