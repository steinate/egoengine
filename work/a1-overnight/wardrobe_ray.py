"""Attribute visible pixels to named native Worker meshes and joints through the recorded pinhole camera."""
from qualification import *
import importlib.util
from pxr import UsdSkel
K='open_the_microwave_part2';V='overnight_table_polish'
def inspect(k=K,v=V,frame=265):
    d=HERE/'media'/v/k/specs[k]['view'];cal=np.load(d/'extrinsics.npz');z=dict(np.load(worker_path(k,v)))
    modspec=importlib.util.spec_from_file_location('recorded_worker_binding',run/'a1-camera-release/worker_skin.py');mod=importlib.util.module_from_spec(modspec);modspec.loader.exec_module(mod)
    binding=mod.bind_worker
    if 'jacket_vertex_ids' in z:
        from render_jacket import fitted
        binding=fitted(binding)
    st=Usd.Stage.CreateInMemory();skin=binding(run,st,z,full_body=True);skin(frame)
    native=Usd.Stage.Open(str(run/'human41/assets/characters/Assets/Characters/Reallusion/Worker/Props/Worker.usd'));cache=UsdSkel.Cache();cache.Populate(UsdSkel.Root(native.GetPrimAtPath('/Worker')),Usd.PrimDefaultPredicate);joints=list(UsdSkel.Skeleton(native.GetPrimAtPath('/Worker/Worker')).GetJointsAttr().Get())
    mat=np.broadcast_to(cal['T_world_from_camera_usd'],(len(z['local']),4,4))[frame];fx,fy,cx,cy=np.broadcast_to(cal['K_fx_fy_cx_cy'],(len(z['local']),4))[frame];pix=np.array([[61,207],[60,214],[68,219],[52,202],[84,214],[107,208],[74,237],[57,189],[68,187],[74,206]]);direc=(np.c_[(pix[:,0]+.5-cx)/fx,-(pix[:,1]+.5-cy)/fy,-np.ones(len(pix))])@mat[:3,:3].T;ray=np.c_[np.broadcast_to(mat[:3,3],direc.shape),direc];hits=[[] for _ in pix]
    for prim in st.Traverse():
        if not prim.IsA(UsdGeom.Mesh):continue
        m=UsdGeom.Mesh(prim)
        if m.ComputeVisibility()=='invisible':continue
        verts=np.asarray(m.GetPointsAttr().Get());M=np.asarray(m.ComputeLocalToWorldTransform(0)).T
        counts=np.asarray(m.GetFaceVertexCountsAttr().Get());idx=np.asarray(m.GetFaceVertexIndicesAttr().Get());starts=np.r_[0,np.cumsum(counts)[:-1]]
        if not len(starts):continue
        tri=np.concatenate([np.stack([idx[t],idx[t+j],idx[t+j+1]],1) for j in range(1,counts.max()-1) for t in [starts[counts>j+1]]]);sc=objtree(verts@M[:3,:3].T+M[:3,3],tri);res=sc.cast_rays(tensor(ray),nthreads=1);tag=str(prim.GetPath());old=native.GetPrimAtPath(tag[6:]);sk=cache.GetSkinningQuery(old);ii,ww=sk.ComputeJointInfluences();ww=np.asarray(ww).reshape(-1,sk.GetNumInfluencesPerComponent());ii=np.asarray(ii).reshape(ww.shape);J=sk.GetJointOrder() or joints
        for j,(hit,face) in enumerate(zip(res['t_hit'].numpy(),res['primitive_ids'].numpy())):
            if np.isfinite(hit):
                ids=tri[face];influence=np.bincount(ii[ids].ravel(),ww[ids].ravel());major=str(J[influence.argmax()]).split('/')[-1]
                hits[j].append([round(float(hit),5),tag.split('/')[-1],major])
    for px,ls in zip(pix,hits):print(px,sorted(ls)[:3],flush=True)
    out=HERE/'wardrobe'/v;out.mkdir(exist_ok=True,parents=True);(out/(k+'.json')).write_text(json.dumps(dict(frame=frame,pixels=pix.tolist(),hits=[sorted(ls) for ls in hits],worker=sha(worker_path(k,v)))))
if __name__=='__main__':inspect()
