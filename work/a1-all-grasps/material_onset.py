"""Recover rigid material motion from raw USD fallback meshes for independent onset checking."""
from gate import *
def examine(key):
    row=specs[key];geo=Geometry(run,dict(row['input'],key=key))
    subset=[]
    for j,e in enumerate(row['windows']):
        if 'vertex' in e:continue
        sc,raw=original_surface(geo,e)
        if sc is not None:continue
        tri,T=raw
        subset.append((j,e,np.asarray(T)))
    if not subset:return
    print(key,len(subset),flush=True)
    for out in (folder/'gates').glob('*/'+key+'.json'):
        v=out.parent.name;d=read(out)
        if d.get('material_onset_checked'):continue
        src=Path(row['input']['worker']) if v=='before' else folder/('candidate' if v=='after' else v)/key/'worker.npz'
        z=np.load(src);g=fk(z['local'],prior['parents'],z['world_transform'])
        for j,e,all_T in subset:
            a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));s=e['side'][0].upper();sk=skins[s];start=max(0,a-20);T=all_T[start:b];target=target_for(geo,e,z)
            sc,cm=target(a);P=sk.points(g[a])*.001;p=P[sk.tip[1]].mean(0)@cm[:3,:3].T+cm[:3,3];q=sc.compute_closest_points(tensor(p[None]),nthreads=1)['points'].numpy()[0]
            qworld=np.linalg.solve(cm[:3,:3],q-cm[:3,3]);q=np.linalg.solve(all_T[a,:3,:3],qworld-all_T[a,:3,3])
            track=T[:,:3,:3]@q+T[:,:3,3];speed=np.linalg.norm(track[3:]-track[:-3],axis=1)
            if 'conveyor' in key:speed=track[3:,2]-track[:-3,2]
            on=e.get('motion_onset',e.get('source_onset',a));late=None
            for i,h in spans(np.r_[speed>.003,[False]*3],3):
                if abs(start+i-on)>25 or i<=2:continue
                mm=[]
                for t in range(start+max(0,i-5),min(b,start+i+3)):
                    sc,cm=target(t);p=sk.points(g[t])*.001@cm[:3,:3].T+cm[:3,3];mm.append(sc.compute_distance(tensor(p),nthreads=1).numpy().min())
                if min(mm)>.012:late=start+i
                break
            d['events'][j]['early_motion']=late
        d['material_onset_checked']=True;temp=out.with_suffix('.timing');temp.write_text(json.dumps(d));temp.replace(out)
def safe(k):
    try:examine(k)
    except Exception:traceback.print_exc()
if __name__=='__main__':
    with ProcessPoolExecutor(7) as pool:list(pool.map(safe,args or list(specs)))
