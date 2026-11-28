"""Transport a cloth grasp with the recorded local patch using a proper least-squares rotation."""
import numpy as np
def patch_frames(mesh,vertex,frames,reference):
    idx=np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1,3);ring=np.array([vertex])
    for _ in range(2):ring=np.unique(idx[np.isin(idx,ring).any(1)])
    att=mesh.GetPointsAttr();points=np.stack([np.asarray(att.Get(int(f)+1))[ring] for f in frames]).astype(float)
    i=int(np.where(ring==vertex)[0][0]);origin=points[:,i];local=points-origin[:,None];rest=local[reference]
    length=np.linalg.norm(rest,axis=1);weights=np.exp(-.5*(length/max(.003,np.median(length)))**2)
    H=(rest*weights[:,None]).T@local;U,_,V=np.linalg.svd(H);U[:,:,-1]*=np.linalg.det(U@V)[:,None]
    T=np.repeat(np.eye(4)[None],len(frames),axis=0);T[:,:3,:3]=(U@V).transpose(0,2,1);T[:,:3,3]=origin
    return T,ring
