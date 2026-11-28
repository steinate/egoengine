"""Run the original camera renderer with the per-frame, topology-preserving native jacket fit stored in this task's pose."""
import sys
from pathlib import Path
import numpy as np

def fitted(binding):
    from pxr import UsdGeom,Vt
    def bind(run,stage,data,**options):
        pose=binding(run,stage,data,**options)
        if 'jacket_vertex_ids' not in data:return pose
        def apply_to(pose,label,ids,delta):
            matches=[UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh) and p.GetName()==label]
            if len(matches)!=1:raise ValueError('Expected one native Field_Jacket mesh')
            mesh=matches[0]
            if delta.shape!=(len(data['local']),len(ids),3) or not np.isfinite(delta).all():raise ValueError('Invalid garment deformation')
            counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get());idx=np.asarray(mesh.GetFaceVertexIndicesAttr().Get());at=np.r_[0,np.cumsum(counts)[:-1]]
            triangles=np.concatenate([np.stack((idx[t],idx[t+j],idx[t+j+1]),1) for j in range(1,counts.max()-1) for t in [at[counts>j+1]]])
            def step(i):
                pose(i)
                v=np.array(mesh.GetPointsAttr().Get(),dtype='f4',copy=True);v[ids]+=delta[i]
                a,b,c=v[triangles].transpose(1,0,2);norm=np.cross(b-a,c-a)
                N=np.stack([np.bincount(triangles.T.ravel(),np.tile(norm[:,j],3),minlength=len(v)) for j in range(3)],1)
                N/=np.maximum(np.linalg.norm(N,axis=1,keepdims=True),1e-10)
                mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(v));mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(N.astype('f4')))
                mesh.GetExtentAttr().Set(Vt.Vec3fArray.FromNumpy(np.array([v.min(0),v.max(0)],dtype='f4')))
            return step
        pose=apply_to(pose,'Field_Jacket',data['jacket_vertex_ids'],data['jacket_local_offsets'])
        if 'covered_skin_ids' in data:pose=apply_to(pose,'CC_Base_Body',data['covered_skin_ids'],data['covered_skin_offsets'])
        return pose
    return bind
if __name__=='__main__':
    upstream=Path(sys.argv[1]).resolve();sys.argv=sys.argv[1:];sys.path.insert(0,str(upstream.parent))
    source=upstream.read_text()
    anchor='from worker_skin import bind_worker'
    if source.count(anchor)!=1:raise RuntimeError('Unsupported source renderer version')
    wrapped=source.replace(anchor,anchor+'\nbind_worker=fit_jacket_binding(bind_worker)')
    exec(compile(wrapped,str(upstream),'exec'),dict(__name__='__main__',__file__=str(upstream),fit_jacket_binding=fitted))
