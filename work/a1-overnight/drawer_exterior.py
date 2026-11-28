"""Check a point against the first actual CAD intersection seen along the direction of drawer travel."""
import numpy as np
def front_depth(sc,P,M,axis,tensor):
    # Farther than the assembled cabinet depth and arm length. No hit along a ray means clear space.
    look=axis@M[:3,:3].T
    start=(P-2.5*axis)@M[:3,:3].T+M[:3,3]
    ray=np.c_[start,np.broadcast_to(look,start.shape)]
    hit=sc.cast_rays(tensor(ray),nthreads=1)['t_hit'].numpy()
    return 2.5-hit
