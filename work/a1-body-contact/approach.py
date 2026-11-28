"""Reconnect collision-free pregrasp and grasp poses using a smooth native-joint interpolation."""
from orient_chain import *
from replan import temporal
def route(k,source,number):
    src=root/'candidates'/str(source)/k;dst=root/'candidates'/str(number)/k
    d=dict(np.load(src/'worker.npz'));l=d['local'];g=h.fk(l,d['world_transform']);s='R';ix,_=arm(h,l,g,s)
    q=params(h,l,ix);b,z=68,154
    # Cubic Hermite interpolation, with endpoint tangents from the actual approach.
    t=np.linspace(0,1,z-b+1)[:,None];q1=q[b].copy();q2=q[z].copy();v1=np.clip(q[b]-q[b-1],-.013,.013)*(z-b);v2=np.clip(q[z+1]-q[z],-.013,.013)*(z-b)
    q[b:z+1]=(2*t**3-3*t**2+1)*q1+(-2*t**3+3*t*t)*q2+(t**3-2*t*t+t)*v1+(t**3-t*t)*v2
    # Add an ipsilateral elbow waypoint from a safe in-episode carry pose if configured.
    if number==42:
        weight=(4*t*(1-t))**2;q[b:z+1]+=weight*(q[165]-(q1+q2)/2)*.45
    q=project(q,h,ix)
    for i,(start,stop) in enumerate([(0,2),(2,5),(5,7),(7,10)]):
        def make(v):
            full=q.copy();full[:,start:stop]=v;return mats(full)[:,i]
        q[:,start:stop]=temporal(q[:,start:stop],make,h.cap[ix[i],1]-.12,h.cap[ix[i],2]-.4)
    l[:,ix,:3,:3]=h.rest[ix,:3,:3]@mats(q)
    dst.mkdir(parents=True,exist_ok=True);np.savez_compressed(dst/'worker.npz',**d);write(dst/'solver.json',dict(read(src/'solver.json'),approach_range=[b,z],waypoint=(number==42)))
    inspect(k,dst/'worker.npz','audits/'+str(number));check(k,dst,number)
if __name__=='__main__':route(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
