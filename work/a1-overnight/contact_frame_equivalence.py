"""Compare the source material mesh used by the fitter and the mesh used by the frame-by-frame release gate."""
from qualification import *
from mesh_parts import extract
def test(k,v):
    z=np.load(worker_path(k,v));gg=fk(z['local'],prior['parents'],z['world_transform']);geo=Geometry(run,dict(specs[k]['input'],key=k));out=[]
    for j,e in enumerate(specs[k]['windows']):
        tri,T=extract(k,j);model=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3));get=target_for(geo,e,z);sk=skins[e['side'][0].upper()];a=e['start'];b=e['end_exclusive'];rows=[]
        for f in np.unique(np.r_[a-1,np.linspace(a,b-1,13,dtype=int),b-1]):
            A=np.linalg.inv(T[f]);sc,M=get(f);P=sk.points(gg[f])*.001;u=P@A[:3,:3].T+A[:3,3];v0=P@M[:3,:3].T+M[:3,3];u0=model.compute_closest_points(tensor(u),nthreads=1)['points'].numpy();v1=sc.compute_closest_points(tensor(v0),nthreads=1)['points'].numpy();du=model.compute_signed_distance(tensor(u),nthreads=1,nsamples=3).numpy()*1000;dv=sc.compute_signed_distance(tensor(v0),nthreads=1,nsamples=3).numpy()*1000
            wx=u0@T[f,:3,:3].T+T[f,:3,3];mi=np.linalg.inv(M);wy=v1@mi[:3,:3].T+mi[:3,3];dis=np.linalg.norm(wx-wy,axis=1)*1000
            rows.append(dict(f=int(f),fit_min=float(du.min()),gate_min=float(dv.min()),unsigned_p95_difference=float(np.percentile(abs(abs(du)-abs(dv)),95)),closest_surface_p95_mm=float(np.percentile(dis,95))))
        print(k,j,'fit vs gate',[(r['f'],round(r['fit_min'],1),round(r['gate_min'],1),round(r['closest_surface_p95_mm'],1)) for r in rows[::5]],flush=True);out.append(rows)
    pp=HERE/'surface_equivalence'/v;pp.mkdir(exist_ok=True,parents=True);(pp/(k+'.json')).write_text(json.dumps(dict(key=k,worker=sha(worker_path(k,v)),events=out)))
if __name__=='__main__':
    for k,v in [('stack_the_boxes_left_right','overnight_block_transfer'),('single_pick_left_arm','overnight_gravity_selected'),('recovery_pick_objects_left_arm','overnight_gravity_selected'),('organize_the_alarm_clocks','overnight_assumed_mass_search')]:
        try:test(k,v)
        except Exception:print(traceback.format_exc(),flush=True)
