"""Native palm/digit intersections omitted by the original inter-digit test."""
from functools import lru_cache
import ctypes as ct
import numpy as np
from pathlib import Path


def opposing_segment_residual(vertices, sk, finger_ids, clearance_mm=.3, all_digits=False):
    """Conservative thumb/index segment volumes for optimizer feedback.

    Vertex-to-vertex distances miss a triangle piercing another triangle.
    Native triangle tests remain the final gate; convex segment hulls are
    only smooth-ish, conservative optimization proxies in millimetres.
    """
    from scipy.spatial import ConvexHull
    dominant=sk.bones[sk.coeff[:,:,3].argmax(1)]
    residual=[];cache={}
    pairs=[(a,b) for a in range(5) for b in range(5) if a!=b] if all_digits else [(0,1),(1,0)]
    for digit,other in pairs:
        query=vertices[np.isin(dominant,finger_ids[other,1:])]
        for bone in finger_ids[digit]:
            if bone not in cache:cache[bone]=ConvexHull(vertices[dominant==bone]).equations
            hull=cache[bone]
            signed=(query@hull[:,:3].T+hull[:,3]).max(1)
            residual.extend(np.minimum(np.sort(signed)[:8]-clearance_mm,0))
    return np.asarray(residual)


@lru_cache(None)
def palm_groups(side):
    from solve import skins,A
    sk=skins[side]
    data=np.load(A/'a1-slender-grip/a1-slender-grip'/f'skin-{side}.npz')
    digit=np.unique(np.concatenate(sk.digit))
    faces=data['tri']
    palm=faces[~np.isin(faces,digit).any(1)]
    indices=[*sk.faces,palm]
    return (np.ascontiguousarray(np.concatenate(indices),np.int32),
            np.array([0,*np.cumsum([len(x) for x in indices])],np.int32))


def palm_hits(g,sk):
    from solve import whole_skin,dest
    faces,offset=palm_groups(sk.suffix[0])
    lib=ct.CDLL(str(dest/'native-self.so'));fun=lib.palm_collisions
    P=ct.c_void_p;fun.argtypes=[P,ct.c_int,ct.c_int,P,P,P];fun.restype=None
    result=np.zeros(len(g),np.int32)
    for start in range(0,len(g),80):
        points=np.ascontiguousarray(whole_skin(g[start:start+80],sk)*1000,np.float64)
        fun(points.ctypes.data,len(points),points.shape[1],faces.ctypes.data,
            offset.ctypes.data,result[start:].ctypes.data)
    return result


def audit_pending():
    from solve import dest,read,fk,parents,hashlib,json
    root=dest/'affordance-review';rows=[]
    from solve import skins
    for row in read(root/'audit.json'):
        if row['human_approved']:continue
        key=row['task'];path=dest/key/'worker.npz';z=np.load(path)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['worker_sha256']
        G=fk(z['local'],parents,z['world_transform']);report=dict(task=key,source_sha256=row['worker_sha256'],sides={})
        for side in 'LR':
            hit=palm_hits(G,skins[side])
            report['sides'][side]=dict(frames=np.flatnonzero(hit).tolist(),
                                       by_digit=[int(((hit&(1<<i))!=0).sum()) for i in range(5)])
        rows.append(report)
        print(key,{s:len(v['frames']) for s,v in report['sides'].items()},flush=True)
    (root/'native-palm-audit.json').write_text(json.dumps(dict(scope='full native palm/digit triangle intersections; excludes shared boundary faces, not a penetration depth estimate',reports=rows),indent=2))


if __name__=='__main__':audit_pending()
