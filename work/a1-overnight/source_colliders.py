"""Inspect recorded episode support surfaces and authored collision representations before inferring missing physics."""
from qualification import *
from scipy.spatial import ConvexHull
from mesh_parts import extract
def task(k):
    meta=specs[k]['input'];raw=Path(meta['original']);fit=read(Path(meta['layout'])/'fit.json')
    paths=[('display',meta['stage']),('replay',fit['source'])];res=[]
    for label,stage_file in dict(paths).items():
        stage=Usd.Stage.Open(stage_file);roots=[]
        for p in stage.Traverse():
            if p.GetParent()==stage.GetDefaultPrim() or str(p.GetPath()).count('/')==2:roots.append(str(p.GetPath()))
        candidates=[v for v in roots if any(t in v.lower() for t in ('table','worktop','object','surface'))];objects=[];tablescs=[]
        for v in candidates:
            root=stage.GetPrimAtPath(v);prims=[];verts=[]
            for p in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
                schemas=p.GetAppliedSchemas()
                attrs={a.GetName():str(a.Get(0))[:150] for a in p.GetAttributes() if a.GetName().startswith(('physics:','physxCollision:','physxRigidBody:')) and a.HasAuthoredValueOpinion()}
                if attrs or any('Physics' in n for n in schemas):prims.append(dict(prim=str(p.GetPath()),schemas=schemas,physics=attrs,type=p.GetTypeName()))
                if ('table' in v.lower() or 'worktop' in v.lower()) and p.IsA(UsdGeom.Mesh):
                    tri=triangles(p).reshape(-1,3);mt=np.asarray(UsdGeom.Xformable(p).ComputeLocalToWorldTransform(0)).T;verts.append(tri@mt[:3,:3].T+mt[:3,3])
            if verts:
                vs=np.concatenate(verts);tablescs.append(objtree(vs,np.arange(len(vs)).reshape(-1,3)))
            objects.append(dict(root=v,prims=prims))
        ev=[]
        for j,e in enumerate(specs[k]['windows']):
            if not e.get('object'):continue
            tri,T=extract(k,j);pt=tri.reshape(-1,3)@T[0,:3,:3].T+T[0,:3,3];pp=pt[::max(1,len(pt)//600)]
            rays=np.zeros((len(pp),6));rays[:,:2]=pp[:,:2];rays[:,2]=pt[:,2].max()+.3;rays[:,5]=-1
            if not tablescs:continue
            h=rays[:,2]-np.min([sc.cast_rays(tensor(rays),nthreads=1)['t_hit'].numpy() for sc in tablescs],axis=0);valid=np.isfinite(h)
            if valid.any():ev.append(dict(event=j,table_height_m=np.quantile(h[valid],[0,.5,1]).tolist(),target_clearance_m=float(np.min(pp[valid,2]-h[valid])),target_bounds_m=[pt.min(0).tolist(),pt.max(0).tolist()]))
        res.append(dict(label=label,path=stage_file,roots=roots,physics=objects,ray_measurements=ev))
    dest=HERE/'authored_physics';dest.mkdir(exist_ok=True);(dest/(k+'.json')).write_text(json.dumps(res))
if __name__=='__main__':
    for k in plan:
        if k.startswith(('insert_the_flower','hang_the_cup','insert_the_markpen')):task(k)
