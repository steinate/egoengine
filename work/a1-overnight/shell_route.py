"""Repair short deep crossings of the fixed appliance on the unloaded approach or the retreat."""
from qualification import *
from appliance import shell,audit
from body_path import realize,ease,mesh_model
from scipy.ndimage import gaussian_filter1d
V='overnight_shell_route'
def solve(k):
    versions=[]
    for f in (HERE/'appliance').glob('*/'+k+'.json'):
        test=read(f);v=test['variant'];qp=HERE/'scores'/v/(k+'.json')
        if not qp.exists() or v==V:continue
        q=read(qp);flags=[r for r in q['geometry_reasons'] if r not in ('穿过目标表面','穿过桌面')]
        if flags or not any(t['hand_peak_mm']>7 or t['forearm_inside_peak_mm']>12 for t in test['sides'].values()):continue
        versions.append((q['miss']+max(q['world_accel_p99'].values())+sum(sum(j-i+1 for i,j in t['hand_shell']) for t in test['sides'].values()),v))
    if not versions:return
    _,v=min(versions);audit(k,v);evidence=read(HERE/'appliance'/v/(k+'.json'));src=worker_path(k,v);z=dict(np.load(src));x=z['local'].copy();G=fk(x,prior['parents'],z['world_transform']);n=len(G)
    body,M=shell(k);obj=Geometry(run,dict(specs[k]['input'],key=k));config={}
    for s,metrics in evidence['sides'].items():
        frames=np.unique(np.r_[np.asarray(metrics['hand_deep_frames'],dtype=int),np.asarray(metrics['forearm_deep_frames'],dtype=int)])
        if not len(frames):continue
        sk=skins[s];w=names.index(s+'_Hand');P=np.stack([sk.points(g)*.001 for g in G]);wm=G[:,w];held=np.zeros(n,bool);tar=[]
        for e in specs[k]['windows']:
            if e['side'][0].upper()!=s:continue
            a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));held[a:b]=True;tar.append(target_for(obj,e,z))
        free=frames[~held[frames]]
        if not len(free):continue
        rng=np.random.default_rng(43);dirs=unit(np.r_[np.eye(3),-np.eye(3),rng.normal(size=(48,3))]);candidate=np.vstack([np.zeros((1,3))]+[dirs*r for r in (.005,.012,.022,.040,.065,.09,.125)])
        corner=np.asarray(tables[k]['corners']);top=np.median(corner[:,2])
        off=np.zeros((n,3));samples=np.arange(len(P[0]))[::5]
        for t in free:
            cloud=P[t][samples];scores=np.sum(candidate**2,axis=1)*1e4
            for sc,xf in [(body,M[t])]+[f(t) for f in tar]:
                probes=cloud[None,:,:]+candidate[:,None,:];pp=probes@xf[:3,:3].T+xf[:3,3];ds=sc.compute_signed_distance(tensor(pp.reshape(-1,3)),nthreads=2,nsamples=3).numpy().reshape(pp.shape[:2]);scores+=np.maximum(0,.0015-ds.min(1))**2*1e7
            # Table footprint is tested afterwards by the unchanged full mesh gate.
            off[t]=candidate[np.argmin(scores)]
        fr=np.arange(n)
        for begin,end in spans(np.isin(fr,free)):
            center=np.arange(begin,end+1);L=np.arange(max(0,begin-8),min(n,end+9))
            delta=gaussian_filter1d(off[center],.8,axis=0,mode='nearest')
            A=np.column_stack([np.interp(L,center,delta[:,j]) for j in range(3)])
            weight=ease((L-begin+9)/9)*ease((end+9-L)/9);off[L]=A*weight[:,None]
        for begin,end in spans(held):off*=(ease((begin-fr)/4)+ease((fr-end)/4))[:,None]
        dest=wm.copy();dest[:,:3,3]+=off;realize(x,G,s,dest);config[s]=dict(failing_frames=frames.tolist(),unloaded=free.tolist(),offset_m=off.round(8).tolist())
    if not config:return
    d=folder/V/k;d.mkdir(exist_ok=True,parents=True);np.savez_compressed(d/'worker.npz',**dict(z,local=x));(d/'config.json').write_text(json.dumps(dict(parent=v,parent_sha256=sha(src),worker_sha256=sha(d/'worker.npz'),solver_sha256=sha(__file__),clearance=config)))
    evaluate(k,V);audit(k,V);print(k,summarize(k,V)['geometry_reasons'],read(HERE/'appliance'/V/(k+'.json'))['sides'],flush=True)
def safe(k):
    try:solve(k)
    except Exception:(HERE/(k+'.shellroute-error')).write_text(traceback.format_exc())
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(safe,[k for k in plan if 'microwave' in k and not plan[k]['freeze'] and plan[k]['variant']!='outward_push']))
