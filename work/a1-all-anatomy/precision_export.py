"""Export native geometry and immutable episode inputs for GPU contact solving."""
from precision_motion import *
from candidate_event import resolve_event


def export(key, filename):
    c=PinchMotion(key, resolve_event(key,filename));out=dest/'affordance-review'/key
    cf=dict(np.load(out/filename));F=c.field
    # Surface samples are projected to the measured object's zero level set.
    cell=np.argwhere(abs(F.d)<.0018);V=cell/F.scale+F.lo
    gradients=np.gradient(F.d,*(1/np.broadcast_to(F.scale,3)))
    N=np.stack([map_coordinates(a,cell.T,order=1) for a in gradients],1)
    N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-9)
    V-=F.d[tuple(cell.T)][:,None]*N
    rng=np.random.default_rng(48112);select=rng.choice(len(V),min(len(V),2400),replace=False)
    V,N=V[select],N[select]
    frames=np.unique(np.r_[np.arange(c.a,c.b,6),c.b-1]);u,e,w=jids(c.s)
    initial=fk(c.z['local'][:1],parents,c.z['world_transform'])[0]
    vertices,shape,B=c.shape(cf['parameters'])
    skin=np.load(A/'a1-slender-grip/a1-slender-grip'/('skin-'+c.s+'.npz'))
    params=np.stack([np.interp(frames,[c.a,(c.a+c.b)//2,c.b-1],v)
                     for v in cf['arm_parameters'].reshape(3,4).T],1)
    data=dict(rest=rest,parents=parents,station=c.station,ids=c.ids,bones=c.sk.bones,
              coeff=c.sk.coeff,tri=skin['tri'],side=np.array(c.s),parameters=cf['parameters'],
              native_vertices=vertices*.001,M=cf['M'],targets=cf['targets']*.001,
              object_axis=cf['object_axis'],section=cf['section'],object_vertices=V,object_normals=N,
              frames=frames,O=c.O[frames],shoulder=initial[u,:3,3],lateral=c.lateral_axis,
              elbow_rest=rest[e],wrist_rest=rest[w],arm_seed=params,
              fitted_shoulder=cf['stance_reference'],camera_body=np.array('camera' in filename),
              support_height=float(((np.argwhere(F.d<0)/F.scale+F.lo)@c.O[c.a,:3,:3].T+c.O[c.a,:3,3])[:,2].min()),
              source_worker_sha256=hashlib.sha256((c.p/'worker.npz').read_bytes()).hexdigest(),
              seed_sha256=hashlib.sha256((out/filename).read_bytes()).hexdigest())
    for i,p in enumerate(c.pads):data['pad_'+str(i)]=p
    for i,p in enumerate(c.sk.digit):data['digit_'+str(i)]=p
    path=out/(Path(filename).stem+'-torch-input.npz');np.savez_compressed(path,**data)
    print(path,flush=True)


if __name__=='__main__':export(*sys.argv[1:])
