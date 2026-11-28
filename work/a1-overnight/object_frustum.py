"""Certify frames where an entire moving target lies outside a plane of the official camera frustum."""
from qualification import *
from mesh_parts import extract
from scipy.spatial import ConvexHull
def task(k):
    row=specs[k];cam=np.load(run/'a1-camera-release/published'/k/row['view']/'extrinsics.npz');n=plan[k]['frames']
    C=np.broadcast_to(np.linalg.inv(cam['T_world_from_camera_usd']),(n,4,4));K=np.broadcast_to(cam['K_fx_fy_cx_cy'],(n,4));events=[]
    for j,e in enumerate(row['windows']):
        if not e.get('object') or e.get('vertex') is not None:continue
        try:
            tri,T=extract(k,j);verts=np.unique(tri.reshape(-1,3),axis=0);hv=verts[ConvexHull(verts,qhull_options='QJ').vertices];a=e.get('start',e.get('begin'));b=e.get('end_exclusive',e.get('end'));bad=[]
            for f in range(a,b):
                xf=C[f]@T[f];V=hv@xf[:3,:3].T+xf[:3,3];depth=-V[:,2];fx,fy,cx,cy=K[f];px=fx*V[:,0]+cx*depth;py=cy*depth-fy*V[:,1]
                planes=np.stack([depth-.012,px,640*depth-px,py,360*depth-py]);bad.append(bool((planes.max(1)<0).any()))
            events.append(dict(event=j,object=e['object'],frames=b-a,certified_outside=sum(bad),spans=[[a+i,a+t] for i,t in spans(bad)]))
        except Exception as error:events.append(dict(event=j,error=repr(error)))
    d=HERE/'camera_target';d.mkdir(exist_ok=True);out=d/(k+'.json');out.write_text(json.dumps(dict(key=k,view=row['view'],camera_sha=sha(run/'a1-camera-release/published'/k/row['view']/'extrinsics.npz'),events=events)))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(task,[k for k in plan if not plan[k]['freeze']]))
