"""Separate discontinuities in the recorded material track from those introduced by retargeting."""
from qualification import *
from material_grasp import material
from concurrent.futures import ProcessPoolExecutor
def run_k(k):
    row=specs[k];v=plan[k]['variant'];src=worker_path(k,v);z=dict(np.load(src));g=fk(z['local'],prior['parents'],z['world_transform']);geo=Geometry(run,dict(row['input'],key=k));events=[]
    if v=='registered_drawer':
        return
    for j,e in enumerate(row['windows']):
        a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));mid=(a+b)//2;s=e['side'][0].upper();sk=skins[s]
        try:
            T=material(geo,e,z);P=sk.points(g[mid])*.001;tc=np.concatenate(sk.tip);tr,M=target_for(geo,e,z)(mid)
            q=tr.compute_closest_points(tensor(P[tc]@M[:3,:3].T+M[:3,3]),nthreads=1)
            hit=q['points'].numpy();i=np.linalg.norm(hit-(P[tc]@M[:3,:3].T+M[:3,3]),axis=1).argmin()
            H=(np.linalg.inv(T[mid])@np.linalg.inv(M))@np.r_[hit[i],1.]
            xyz=(T[a:b]@H)[:,:3];delta=np.linalg.norm(np.diff(xyz,axis=0),axis=1)*1000
            acc=np.linalg.norm(np.diff(xyz,n=2,axis=0),axis=1)*1000
            # A pad kept within r mm of this material point can change its second difference by at most 4r.
            bad=spans(acc>26)
            events.append(dict(event=j,side=s,material_point_m=H[:3].tolist(),peak_travel_mm=round(float(delta.max()),2),anchor_accel_p99=round(float(np.quantile(acc,.99)),2),anchor_accel_max=round(float(acc.max()),2),anchor_over26_frames=sum(r-l+1 for l,r in bad),anchor_over26_ranges=[[a+l+1,a+r+1] for l,r in bad]))
        except Exception as ex:events.append(dict(event=j,error=repr(ex)))
    d=HERE/'timing';d.mkdir(exist_ok=True);(d/(k+'.json')).write_text(json.dumps(dict(key=k,source_worker=sha(src),events=events)))
if __name__=='__main__':
    with ProcessPoolExecutor(4) as ex:list(ex.map(run_k,[k for k in plan if not plan[k]['freeze']]))
