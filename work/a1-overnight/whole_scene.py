"""Check the native skin against the held cup and the second, stationary rack even outside the annotated hold."""
from qualification import *
from concurrent.futures import ProcessPoolExecutor
def inspect(k,v):
    dest=HERE/'scene'/v/(k+'.json');p=worker_path(k,v)
    if not p.exists():return
    if dest.exists() and read(dest)['worker']==sha(p):return
    row=specs[k];z=dict(np.load(p));gs=fk(z['local'],prior['parents'],z['world_transform']);geo=Geometry(run,dict(row['input'],key=k));e=row['windows'][0];n=len(gs);facts=[]
    objects=[e]
    if k.startswith('hang_the_cup'):objects+=[dict(e,object='oo3d_object2')]
    for ee in objects:
        if not ee.get('object'):continue
        target=target_for(geo,ee,z)
        for s in 'LR':
            sk=skins[s];fs=np.load(run/'a1-slender-grip'/('skin-'+s+'.npz'))['tri'];edges=np.unique(np.sort(fs[:,[0,1,1,2,2,0]].reshape(-1,2),1),axis=0);trace=[]
            for f,g in enumerate(gs):
                tree,M=target(f);pts=sk.points(g)*.001@M[:3,:3].T+M[:3,3];ds=tree.compute_distance(tensor(pts),nthreads=1).numpy();depth=0.
                if ds.min()<.018:
                    ed=edges[ds[edges].min(1)<.024]
                    if len(ed) and raycross(tree,pts,ed)>=3:depth=max(0.,float(-tree.compute_signed_distance(tensor(pts),nthreads=1,nsamples=3).numpy().min())*1000)
                trace.append(depth)
            mask=np.array(trace)>=4.;facts.append(dict(side=s,object=ee['object'],max_mm=round(max(trace),2),over4=spans(mask),sustained=spans(mask,3)))
    dest.parent.mkdir(exist_ok=True,parents=True);dest.write_text(json.dumps(dict(key=k,variant=v,worker=sha(p),parts=facts)));print(k,v,[(r['side'],r['object'],r['max_mm'],r['sustained']) for r in facts],flush=True)
def safe(job):
    try:inspect(*job)
    except Exception:traceback.print_exc()
if __name__=='__main__':
    jobs=[(k,v) for k in ('hang_the_cup_on_rack_right_arm','hang_the_cup_on_rack_left_arm') for v in (plan[k]['variant'],'overnight_patch','overnight_trim','overnight_handle_reach','overnight_handle_polish','overnight_exterior')]
    with ProcessPoolExecutor(4) as pool:list(pool.map(safe,jobs))
