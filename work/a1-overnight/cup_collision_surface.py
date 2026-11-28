"""Split the exact material-coordinate triangles until each convex part preserves the cup and handle opening."""
from cup_table_fit import *
from scipy.spatial import ConvexHull

def surface_parts(tri,tolerance):
    scene=objtree(tri.reshape(-1,3),np.arange(tri.size//3).reshape(-1,3));center=tri.mean(1);parts=[];measurements=[]
    def split(ids,level):
        pts=np.unique(tri[ids].reshape(-1,3).round(8),axis=0);u,sv,vh=np.linalg.svd(pts-pts.mean(0),full_matrices=False)
        if len(sv)<3:raise ValueError('degenerate source facet')
        if len(pts)<4 or sv[-1]<.000022:
            # A single almost-flat CAD face needs thickness for the convex rigid-body solver.
            pts=np.concatenate([pts-vh[-1]*.000035,pts+vh[-1]*.000035])
        hull=ConvexHull(pts);fac=pts[hull.simplices]
        sizes=np.ceil(np.linalg.norm(fac-fac[:,[1,2,0]],axis=2).max(1)/.00145).astype(int).clip(2,110)
        probes=[]
        for n in np.unique(sizes):
            t=fac[sizes==n];u,v=np.triu_indices(n+1);v=(v-u)/n;u=u/n
            probes.append((t[:,None,0]+u[None,:,None]*(t[:,None,1]-t[:,None,0])+v[None,:,None]*(t[:,None,2]-t[:,None,0])).reshape(-1,3))
        xyz=np.concatenate(probes);outside=scene.compute_signed_distance(tensor(xyz),nthreads=2,nsamples=3).numpy()
        maximum=float(outside.max());hulls=pts[hull.vertices]
        if maximum<=tolerance or len(ids)==1 or level>=20:
            parts.append(hulls);measurements.append(dict(faces=len(ids),points=len(hulls),max_outside_mm=maximum*1000,checks=len(xyz)));return
        # Median material coordinates keep each source triangle unbroken. Touching parts share real vertices.
        span=np.ptp(center[ids],axis=0);idx=np.argsort(center[ids,span.argmax()],kind='stable')
        for short in np.array_split(idx,2):split(ids[short],level+1)
    split(np.arange(len(tri)),0)
    return parts,measurements

def build_surface(k=K):
    tri,_=extract(k,0);tri2,_=extract(k,1);assert np.array_equal(tri.round(7),tri2.round(7));out=HERE/'cup_collision'/k;out.mkdir(parents=True,exist_ok=True)
    parts,info=surface_parts(tri,.0010)
    assert sum(v['faces'] for v in info)==len(tri)
    np.savez_compressed(out/'parts.npz',**{'obj_'+str(i):p for i,p in enumerate(parts)})
    rec=dict(asset_faces=len(tri),cad_sha=hashlib.sha256(tri.round(7).tobytes()).hexdigest(),parts=info,solver=sha(__file__),parts_sha=sha(out/'parts.npz'),bbox_error_mm=float(1000*max(np.max(abs(np.concatenate(parts).min(0)-tri.min((0,1)))),np.max(abs(np.concatenate(parts).max(0)-tri.max((0,1)))))))
    (out/'geometry.json').write_text(json.dumps(rec));print(len(parts),max(r['max_outside_mm'] for r in info),rec['bbox_error_mm'],flush=True)
